import argparse
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.agent.router import RouteDecision, route_utterance
from src.agent.self_correct_graph import run_self_correct_factcheck
from src.retrieval.hybrid import hybrid_search
from src.utils.normalizer import normalize_query

load_dotenv()

MODEL_DIR = Path("models/roberta_fakenews")
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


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


def _build_non_verifiable_structured(decision: RouteDecision) -> Dict[str, Any]:
    reason = decision.reason or "주관적 가치판단, 의견 또는 비방 표현에 해당합니다."
    return {
        "verdict_code": "NON_VERIFIABLE",
        "verdict_label": "검증 대상 아님 (주관적 평가·비방)",
        "one_line_summary": reason,
        "claim_breakdowns": [],
        "evidence_bullets": [
            "본 팩트체크 에이전트는 정치적 중립성 원칙에 따라 욕설·비방·단순 가치판단에 대해서는 사실/거짓 판정을 수행하지 않습니다.",
            "특정 사건, 정책, 통계, 판결, 역사적 기록 등 객관적 근거로 확인 가능한 사실 명제 형태로 질문해 주시면 공식 자료를 바탕으로 검증해 드립니다.",
        ],
        "cited_doc_indices": [],
        "cited_sources": [],
    }


def run_factcheck_agent(question: str, llm_model: str = LLM_MODEL) -> Dict[str, Any]:
    # Stage 1: 입력 정규화 (말투·기호 불변성 확보)
    normalized_q = normalize_query(question)

    # Stage 2: 중립·비식별 발화 유형 라우터 (복합 주장 원자 분해 + 검색 전용 극성 중립화 포함)
    decision = route_utterance(normalized_q, llm_model=llm_model)

    if decision.route_type == "ABUSE_OR_OPINION":
        return {
            "answer": _build_non_verifiable_report(decision),
            "structured_report": _build_non_verifiable_structured(decision),
            "classifier": None,
            "sources": [],
            "normalized_query": normalized_q,
            "route_type": decision.route_type,
            "factual_claim": "",
            "search_query": "",
            "atomic_claims": [],
            "subjective_part": decision.subjective_part,
            "time_scope": decision.time_scope,
            "search_metrics": None,
            "used_web_fallback": False,
            "hallucination_passed": True,
            "evidence_grade": "SKIPPED",
            "top_rerank_prob": 0.0,
            "agent_trace": [
                {
                    "node": "router",
                    "route_type": decision.route_type,
                    "reason": decision.reason,
                }
            ],
        }

    target_claim = decision.factual_claim or normalized_q
    search_q = decision.search_query or target_claim
    atomic_claims = list(decision.atomic_claims) if decision.atomic_claims else [target_claim]

    # Stage 3: 1차 AI 문체 분류 (KLUE-RoBERTa)
    cls_data = classify_news_style(target_claim)

    # Stage 4: v2.2 LangGraph 자가 교정 검증 루프 (Pydantic JSON 구조화 출력 포함)
    graph_out = run_self_correct_factcheck(
        question=question,
        normalized_query=normalized_q,
        factual_claim=target_claim,
        search_query=search_q,
        atomic_claims=atomic_claims,
        subjective_part=decision.subjective_part or "",
        route_type=decision.route_type,
        time_scope=decision.time_scope,
        classifier_data=cls_data,
        llm_model=llm_model,
    )

    search_metrics = dict(graph_out.get("search_metrics") or {})
    search_metrics["total_agent_ms"] = graph_out.get("total_elapsed_ms", 0.0)

    return {
        "answer": graph_out.get("final_report", ""),
        "structured_report": graph_out.get("structured_report"),
        "classifier": cls_data,
        "sources": graph_out.get("documents") or [],
        "normalized_query": normalized_q,
        "route_type": decision.route_type,
        "factual_claim": target_claim,
        "search_query": search_q,
        "atomic_claims": atomic_claims,
        "subjective_part": decision.subjective_part,
        "time_scope": decision.time_scope,
        "search_metrics": search_metrics,
        "used_web_fallback": bool(graph_out.get("used_web_fallback", False)),
        "hallucination_passed": bool(graph_out.get("hallucination_passed", True)),
        "evidence_grade": str(graph_out.get("evidence_grade", "")),
        "top_rerank_prob": float(graph_out.get("top_rerank_prob", 0.0)),
        "agent_trace": graph_out.get("trace") or [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="통합 팩트체크 에이전트 v2.2 (LangGraph) CLI 테스트")
    parser.add_argument("--question", type=str, required=True)
    args = parser.parse_args()

    res = run_factcheck_agent(args.question)
    print(f"\n[정규화 입력] {res['normalized_query']}")
    print(f"[라우팅 결과] {res['route_type']} (시점: {res['time_scope']})")
    if res.get("search_query"):
        print(f"[중립 검색어] {res['search_query']}")
    if len(res.get("atomic_claims") or []) >= 2:
        print(f"[원자 주장 분해] {res['atomic_claims']}")
    sr = res.get("structured_report") or {}
    if sr:
        print(
            f"[구조화 판정] {sr.get('verdict_code')} ({sr.get('verdict_label')}) | "
            f"세부주장={len(sr.get('claim_breakdowns') or [])}건 | "
            f"인용출처={len(sr.get('cited_sources') or [])}건"
        )
    print(
        f"[자가 교정 상태] 근거평가={res.get('evidence_grade')} | "
        f"웹보강={res.get('used_web_fallback')} | 환각통과={res.get('hallucination_passed')}"
    )
    if res.get("agent_trace"):
        print("[LangGraph 실행 경로]")
        for i, step in enumerate(res["agent_trace"], 1):
            print(f"  {i}. {step}")
    print("\n=== 에이전트 최종 리포트 ===")
    print(res["answer"])


if __name__ == "__main__":
    main()
