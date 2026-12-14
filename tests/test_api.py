from fastapi.testclient import TestClient

from mlops.eval_robustness import extract_verdict_category
from src.api import main as api_main

client = TestClient(api_main.app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "2.1.0-phase3"
    assert data["agent_engine"] == "langgraph-self-correction"


def test_kb_stats_endpoint_structure():
    resp = client.get("/kb/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "total" in data
    assert "tiers" in data


def test_factcheck_validation_rejects_short_or_blank_query():
    r_short = client.post("/factcheck", json={"question": "a"})
    assert r_short.status_code == 422

    r_blank = client.post("/factcheck", json={"question": "   "})
    assert r_blank.status_code == 400


def test_factcheck_endpoint_returns_phase3_schema(monkeypatch):
    def fake_agent(question: str):
        return {
            "answer": "### 1. 최종 판정\n- **사실 부합**\n\n### 4. 참고 출처\n- [Tier 0] 금융위원회",
            "classifier": {"pred_label": "REAL", "real_prob": 97.5, "fake_prob": 2.5},
            "sources": [
                {
                    "source": "금융위원회",
                    "topic": "예금자보호한도 1억 원 상향",
                    "content": "2025년 9월 1일부터 1억 원 상향 시행",
                    "url": "https://www.fsc.go.kr/no010101/84974",
                    "source_tier": 0,
                    "trust_weight": 1.5,
                    "category": "law",
                    "published_at": "2025-09-01",
                    "primary_sources": ["예금자보호법"],
                    "is_unverified_sns": False,
                    "matched_by": "hybrid",
                    "hybrid_score": 0.91,
                    "rerank_prob": 0.99,
                    "rerank_score": 1.48,
                }
            ],
            "normalized_query": "예금자보호한도 1억원 상향",
            "route_type": "HISTORICAL_OR_LEGAL",
            "factual_claim": "예금자보호한도 1억원 상향",
            "subjective_part": "",
            "time_scope": "general",
            "search_metrics": {"total_ms": 15.2, "rerank_ms": 8.4},
            "used_web_fallback": False,
            "hallucination_passed": True,
            "evidence_grade": "SUFFICIENT",
            "top_rerank_prob": 0.99,
            "agent_trace": [{"node": "retrieve_and_rerank"}, {"node": "grade_evidence"}],
        }

    monkeypatch.setattr(api_main, "run_factcheck_agent", fake_agent)

    resp = client.post("/factcheck", json={"question": "예금자보호한도가 1억원으로 올랐나요?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["route_type"] == "HISTORICAL_OR_LEGAL"
    assert body["classifier"]["pred_label"] == "REAL"
    assert body["used_web_fallback"] is False
    assert body["hallucination_passed"] is True
    assert body["top_rerank_prob"] == 0.99
    assert len(body["sources"]) == 1
    assert len(body["agent_trace"]) == 2


def test_extract_verdict_category():
    assert extract_verdict_category("### 1. 최종 판정\n- **사실 부합**\n### 2. 분석") == "TRUE"
    assert extract_verdict_category("### 1. 최종 판정\n- **거짓·왜곡 의심**\n### 2. 분석") == "FALSE"
    assert extract_verdict_category("### 1. 최종 판정\n- **부분 사실·맥락 필요**\n### 2. 분석") == "PARTIAL"
    assert extract_verdict_category("### 1. 최종 판정\n- **공식 자료 확인 불가**\n### 2. 분석") == "UNVERIFIED"
    assert extract_verdict_category("### 1. 최종 판정\n- **[검증 대상 아님: 주관적 평가·비방]**") == "NON_VERIFIABLE"
