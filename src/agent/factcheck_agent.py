import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import torch
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.agent.router import RouteDecision, route_utterance
from src.utils.normalizer import normalize_query

load_dotenv()

MODEL_DIR = Path("models/roberta_fakenews")
CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "gov_factcheck_kb"
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@lru_cache(maxsize=1)
def get_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model, device


@lru_cache(maxsize=1)
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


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


def search_official_kb(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """정부 및 공공기관 팩트체크 벡터 DB(ChromaDB)에서 관련 공식 자료를 검색합니다."""
    vectorstore = get_vectorstore()
    docs = vectorstore.as_retriever(search_kwargs={"k": k}).invoke(query)
    items = []
    for d in docs:
        meta = d.metadata or {}
        items.append(
            {
                "source": meta.get("source", "미상"),
                "topic": meta.get("topic", ""),
                "content": d.page_content,
                "url": meta.get("url", ""),
            }
        )
    return items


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


SYSTEM_PROMPT = """너는 중립적이고 엄격한 '공공·공신력 자료 기반 팩트체크 에이전트'다.
전달받은 [정규화된 핵심 주장], [발화 라우팅 정보], [1차 AI 분류기 결과], [2차 공식 자료 검색 결과]만을 근거로 아래 형식에 맞춰 한국어로 명확히 답변하라.

[핵심 원칙]
1. 말투나 문장부호에 흔들리지 말고 [정규화된 핵심 주장]의 객관적 사실 여부만 일관되게 판정하라.
2. route_type이 MIXED_CLAIM(복합 주장)인 경우, [분리된 주관적 평가] 영역은 가치판단이므로 사실 판정에서 명시적으로 제외하고, [검증 대상 사실 명제]에 대해서만 공식 자료를 대조하라.
3. 추측이나 지어낸 사실을 절대 포함하지 마라. 검색된 자료에 명확한 근거가 없으면 반드시 `"제공된 공식 자료만으로는 명확히 확인되지 않습니다."`라고 밝혀라.

[출력 형식]
### 1. 최종 판정
- **[사실 부합 / 부분 사실·맥락 필요 / 거짓·왜곡 의심 / 공식 자료 확인 불가]** 중 하나를 선택해 한 줄 결론을 적는다.
- 복합 주장(MIXED_CLAIM)이라면 주관적 평가 표현과 객관적 사실 영역을 분리해 한 줄로 안내한다.

### 2. AI 분류기(RoBERTa) 1차 문체 분석
- 전달된 분류기 결과(정상 확률 vs 왜곡 의심 확률)를 간략히 요약한다.

### 3. 공식 자료 대조 결과
- 반드시 `"[기관명] 자료에 따르면 ..."` 형태로 근거 출처를 명시해 설명한다.
- 근거가 부족하면 솔직히 밝히고 가장 연관된 참고 자료만 언급한다.

### 4. 참고 출처
- 검색된 관련 문서의 기관명과 원문 URL을 목록으로 정리한다.
"""


def run_factcheck_agent(question: str, llm_model: str = LLM_MODEL) -> Dict[str, Any]:
    # Stage 1: 입력 정규화 (말투·기호 불변성 확보)
    normalized_q = normalize_query(question)

    # Stage 2: 중립·비식별 발화 유형 라우터
    decision = route_utterance(normalized_q, llm_model=llm_model)

    # 비방·욕설·단순 의견 -> 즉시 종료 (Early Exit)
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
        }

    # 복합 주장은 분리된 사실 명제만, 그 외는 정규화된 표준 주장을 동일하게 사용
    target_claim = (
        decision.factual_claim
        if decision.route_type == "MIXED_CLAIM" and decision.factual_claim
        else normalized_q
    )

    # Stage 3: 1차 문체 분류 + 2차 공식 DB 검색 (모두 정규화된 target_claim 사용)
    cls_data = classify_news_style(target_claim)
    kb_docs = search_official_kb(target_claim, k=4)

    # Stage 4: 결정적 리포트 생성 (temperature=0 고정, 원문 말투 대신 정규화 명제 전달)
    user_payload = (
        f"[정규화된 핵심 주장]\n{normalized_q}\n\n"
        f"[발화 라우팅 정보]\n"
        f"- route_type: {decision.route_type}\n"
        f"- 검증 대상 사실 명제: {target_claim}\n"
        f"- 분리된 주관적 평가: {decision.subjective_part or '없음'}\n"
        f"- 추정 시점(time_scope): {decision.time_scope}\n\n"
        f"[1차 AI 분류기(RoBERTa) 결과]\n{json.dumps(cls_data, ensure_ascii=False)}\n\n"
        f"[2차 공공기관 공식 자료 검색 결과]\n{json.dumps(kb_docs, ensure_ascii=False, indent=2)}"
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="통합 팩트체크 에이전트 CLI 테스트")
    parser.add_argument("--question", type=str, required=True)
    args = parser.parse_args()

    res = run_factcheck_agent(args.question)
    print(f"\n[정규화 입력] {res['normalized_query']}")
    print(f"[라우팅 결과] {res['route_type']} (시점: {res['time_scope']})")
    if res["subjective_part"]:
        print(f"[분리된 주관적 평가] {res['subjective_part']}")
    print("\n=== 에이전트 최종 리포트 ===")
    print(res["answer"])


if __name__ == "__main__":
    main()