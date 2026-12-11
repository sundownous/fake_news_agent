import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.agent.router import RouteDecision, route_utterance
from src.retrieval.hybrid import hybrid_search
from src.utils.normalizer import normalize_query

load_dotenv()

MODEL_DIR = Path("models/roberta_fakenews")
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@lru_cache(maxsize=1)
def get_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def classify_news_style(claim: str) -> Dict[str, Any]:
    """정규화된 핵심 주장의 문체·과장 패턴을 분석해 REAL/FAKE 확률을 반환합니다."""
    clean_claim = normalize_query(claim)
    tokenizer, model, device = get_classifier()
    inputs = tokenizer(
        clean_claim, return_tensors="pt", truncation=True, max_length=128
    ).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()

    return {
        "pred_label": "FAKE" if probs[1] >= 0.5 else "REAL",
        "real_prob": round(probs[0] * 100, 2),
        "fake_prob": round(probs[1] * 100, 2),
    }


def search_hybrid_kb(
    query: str,
    k: int = 5,
    route_type: str = "FACTUAL_CLAIM",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """ChromaDB(Dense) + SQLite FTS5(Sparse BM25) + Tier 가중치 하이브리드 검색을 수행합니다."""
    return hybrid_search(query=query, k=k, route_type=route_type)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _build_non_verifiable_report(decision: RouteDecision) -> str:
    reason = decision.reason or "주관적 가치판단, 의견 또는 비방 표현에 해당합니다."
    return (
        "### 1. 최종 판정\n"
        "- **[검증 대상 아님: 주관적 평가·비방]**\n\n"
        "### 2. 판정 사유\n"
        f"- {reason}\n"
        "- 본 팩트체크 에이전트는 정치적 중립성 원칙에 따라 욕설·비방·단순 가치판단에 대해서는 사실/거짓 판정을 수행하지 않습니다.\n\n"
        "### 3. 이용 안내\n"
        "- 특정 사건, 정책, 통계, 판결, 역사적 기록 등 **객관적 근거로 확인 가능한 사실 명제** 형태로 질문해 주시면 공식 자료를 바탕으로 검증해 드립니다."
    )


SYSTEM_PROMPT = """너는 중립적이고 엄격한 '공공·공신력 사료 기반 팩트체크 에이전트'다.
전달받은 [정규화된 핵심 주장], [발화 라우팅 정보], [1차 AI 분류기 결과], [2차 하이브리드 검색 결과(Tier 0~3)]만을 근거로 아래 형식에 맞춰 한국어로 명확히 답변하라.

[핵심 원칙 및 신뢰도 등급(Tier 0~3) 규칙]
1. 말투나 문장부호에 흔들리지 말고 [정규화된 핵심 주장]의 객관적 사실 여부만 일관되게 판정하라.
2. route_type이 MIXED_CLAIM(복합 주장)인 경우, [분리된 주관적 평가]는 가치판단이므로 사실 판정에서 제외하고, [검증 대상 사실 명제]만 검증하라.
3. **Tier 0 (영구 공신력 사료·법령·표준):** 역사·영토·법령·과학 표준 자료가 검색된 경우, `primary_sources`에 기재된 1차 원전명(예: 『동국문헌비고』, 「태정관지령」, 「예금자보호법」 등)을 반드시 정확하게 인용하라.
4. **Tier 1~2 (정부·공공 공식자료 / 주요 언론):** 기관명·언론사와 발행 시점(`published_at`)을 함께 명시해 `"[기관명] 자료(YYYY-MM-DD)에 따르면 ..."` 형태로 설명하라.
5. **Tier 3 (SNS·커뮤니티, `is_unverified_sns: true`):** 절대 사실·거짓 판정의 확정 근거로 사용하지 마라. 언급이 필요할 경우 반드시 **`[SNS발 미검증 정보]`** 태그를 붙여 루머 확산 맥락 참고용으로만 분리 표기하라.
6. 추측이나 지어낸 사실을 절대 포함하지 마라. Tier 0~2 자료에서 명확한 근거가 확인되지 않으면 반드시 `"제공된 공식 자료만으로는 명확히 확인되지 않습니다."`라고 밝혀라.

[출력 형식]
### 1. 최종 판정
- **[사실 부합 / 부분 사실·맥락 필요 / 거짓·왜곡 의심 / 공식 자료 확인 불가]** 중 하나를 선택해 한 줄 결론을 적는다.
- 복합 주장(MIXED_CLAIM)이라면 주관적 평가와 객관적 사실 영역을 분리해 한 줄로 안내한다.

### 2. AI 분류기(RoBERTa) 1차 문체 분석
- 전달된 분류기 결과(정상 확률 vs 왜곡 의심 확률)를 간략히 요약한다.
- 단, Tier 0 사료나 공식 근거가 명확할 경우 문체 분석보다 공신력 있는 1차 근거가 최종 판정의 우선 기준임을 자연스럽게 반영한다.

### 3. 공신력 사료·공식 자료 대조 결과
- Tier 0 원전명 및 Tier 1~2 기관명·발행 시점을 명시해 핵심 근거를 정리한다.
- Tier 3 자료가 포함된 경우 별도 불릿에 `[SNS발 미검증 정보]`로 구분해 표기한다.

### 4. 참고 출처
- 검색된 관련 문서의 등급(Tier), 기관명, 발행 시점, 원문 URL을 목록으로 정리한다.
"""


def run_factcheck_agent(question: str, llm_model: str = LLM_MODEL) -> Dict[str, Any]:
    # Stage 1: 입력 정규화 (말투·기호 불변성 확보)
    normalized_q = normalize_query(question)

    # Stage 2: 중립·비식별 발화 유형 라우터
    decision = route_utterance(normalized_q, llm_model=llm_model)

    if decision.route_type == "ABUSE_OR_OPINION":
        return {
            "answer": _build_non_verifiable_report(decision),
            "classifier": None,
            "sources": [],
            "normalized_query": normalized_q,
            "route_type": decision.route_type,
            "factual_claim": "",
            "subjective_part": decision.subjective_part,
            "time_scope": decision.time_scope,
            "search_metrics": None,
        }

    target_claim = (
        decision.factual_claim
        if decision.route_type == "MIXED_CLAIM" and decision.factual_claim
        else normalized_q
    )

    # Stage 3: 1차 문체 분류 + 2차 하이브리드 검색 (ChromaDB + SQLite FTS5 + Tier 가중치)
    cls_data = classify_news_style(target_claim)
    kb_docs, search_metrics = search_hybrid_kb(
        target_claim,
        k=5,
        route_type=decision.route_type,
    )

    # Stage 4: 결정적 리포트 생성 (temperature=0 고정)
    user_payload = (
        f"[정규화된 핵심 주장]\n{normalized_q}\n\n"
        f"[발화 라우팅 정보]\n"
        f"- route_type: {decision.route_type}\n"
        f"- 검증 대상 사실 명제: {target_claim}\n"
        f"- 분리된 주관적 평가: {decision.subjective_part or '없음'}\n"
        f"- 추정 시점(time_scope): {decision.time_scope}\n\n"
        f"[1차 AI 분류기(RoBERTa) 결과]\n{json.dumps(cls_data, ensure_ascii=False)}\n\n"
        f"[2차 하이브리드 검색 결과 (Tier 0~3)]\n{json.dumps(kb_docs, ensure_ascii=False, indent=2)}"
    )

    llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0)
    ai_msg = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_payload),
        ]
    )

    final_text = _extract_text(ai_msg.content)
    return {
        "answer": final_text,
        "classifier": cls_data,
        "sources": kb_docs,
        "normalized_query": normalized_q,
        "route_type": decision.route_type,
        "factual_claim": target_claim,
        "subjective_part": decision.subjective_part,
        "time_scope": decision.time_scope,
        "search_metrics": search_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="통합 팩트체크 에이전트 v2 CLI 테스트")
    parser.add_argument("--question", type=str, required=True)
    args = parser.parse_args()

    res = run_factcheck_agent(args.question)
    print(f"\n[정규화 입력] {res['normalized_query']}")
    print(f"[라우팅 결과] {res['route_type']} (시점: {res['time_scope']})")
    if res.get("search_metrics"):
        print(f"[하이브리드 검색] {res['search_metrics']}")
    print("\n=== 에이전트 최종 리포트 ===")
    print(res["answer"])


if __name__ == "__main__":
    main()
