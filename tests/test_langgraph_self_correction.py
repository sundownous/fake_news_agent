from src.agent import self_correct_graph as scg


def _sample_doc(doc_id: str, tier: int, prob: float, url: str, pub: str = "2026-08-12"):
    return {
        "doc_id": doc_id,
        "source": "금융위원회" if tier <= 1 else "연합뉴스",
        "topic": "테스트 공식 자료",
        "category": "gov_official",
        "content": "공식 발표 테스트 내용입니다.",
        "url": url,
        "source_tier": tier,
        "trust_weight": 1.5 if tier == 0 else 1.0,
        "primary_sources": ["예금자보호법"] if tier == 0 else [],
        "published_at": pub,
        "is_unverified_sns": False,
        "matched_by": "hybrid",
        "hybrid_score": 0.9,
        "rerank_prob": prob,
        "rerank_score": prob,
    }


def test_extract_json_block_and_dedup_merge():
    parsed = scg._extract_json_block('설명 텍스트 {"status": "PASS", "feedback": "ok"} 끝')
    assert parsed["status"] == "PASS"

    d1 = _sample_doc("doc_a", 1, 0.40, "https://www.fsc.go.kr/a")
    d2 = _sample_doc("doc_a", 1, 0.92, "https://www.fsc.go.kr/a")
    d3 = _sample_doc("doc_b", 2, 0.65, "https://www.yna.co.kr/b")
    merged = scg._merge_and_dedup_docs([d1], [d2, d3], top_k=5)
    assert len(merged) == 2
    assert merged[0]["doc_id"] == "doc_a"
    assert merged[0]["rerank_prob"] == 0.92


def test_langgraph_fast_path_sufficient_skips_web_fallback(monkeypatch):
    doc = _sample_doc("t0_1", tier=0, prob=0.96, url="https://www.fsc.go.kr/no010101/84974", pub="2025-09-01")

    monkeypatch.setattr(scg, "hybrid_search", lambda q, k=15, route_type="FACTUAL_CLAIM": ([doc], {"total_ms": 10.0}))
    monkeypatch.setattr(scg, "rerank_documents", lambda q, cands, top_k=5, route_type="FACTUAL_CLAIM": (cands, {"rerank_ms": 5.0, "rerank_enabled": True}))

    def mock_llm(prompt: str) -> str:
        if "환각(Hallucination) 감사관" in prompt:
            return '{"status": "PASS", "feedback": "근거 일치"}'
        return (
            "### 1. 최종 판정\n- **사실 부합**\n\n"
            "### 4. 참고 출처\n- [Tier 0] 금융위원회, https://www.fsc.go.kr/no010101/84974"
        )

    res = scg.run_self_correct_factcheck(
        question="예금자보호한도가 1억원으로 올랐나요?",
        route_type="HISTORICAL_OR_LEGAL",
        time_scope="general",
        llm_fn=mock_llm,
    )

    nodes = [step["node"] for step in res["trace"]]
    assert nodes == ["retrieve_and_rerank", "grade_evidence", "generate_report", "check_hallucination"]
    assert res["evidence_grade"] == "SUFFICIENT"
    assert res["used_web_fallback"] is False
    assert res["hallucination_passed"] is True


def test_langgraph_low_conf_triggers_rewrite_and_web_fallback(monkeypatch):
    weak_local = _sample_doc("local_weak", tier=2, prob=0.05, url="https://local.example.kr/old", pub="2024-01-01")
    strong_web = _sample_doc("web_strong", tier=1, prob=0.98, url="https://www.korea.kr/news/2027", pub="2026-08-12")

    monkeypatch.setattr(scg, "hybrid_search", lambda q, k=15, route_type="FACTUAL_CLAIM": ([weak_local], {"total_ms": 12.0}))
    monkeypatch.setattr(scg, "web_search_fallback", lambda q, max_results=6, prefer_official=True: ([strong_web], {"web_ms": 50.0, "web_provider": "google_news_rss", "web_returned": 1, "web_query": q}))
    monkeypatch.setattr(scg, "rerank_documents", lambda q, cands, top_k=5, route_type="FACTUAL_CLAIM": (cands, {"rerank_ms": 5.0, "rerank_enabled": True}))

    def mock_llm(prompt: str) -> str:
        if "검색 최적화 전문가" in prompt:
            return "2027년 최저임금 공식 발표"
        if "환각(Hallucination) 감사관" in prompt:
            return '{"status": "PASS", "feedback": "웹 근거와 일치"}'
        return (
            "### 1. 최종 판정\n- **사실 부합**\n\n"
            "### 4. 참고 출처\n- [Tier 1] 정책브리핑, https://www.korea.kr/news/2027"
        )

    res = scg.run_self_correct_factcheck(
        question="최저임금 인상 사실인가요?",
        route_type="FACTUAL_CLAIM",
        time_scope="general",
        llm_fn=mock_llm,
    )

    nodes = [step["node"] for step in res["trace"]]
    assert "rewrite_query" in nodes
    assert "web_fallback" in nodes
    assert res["used_web_fallback"] is True
    assert res["hallucination_passed"] is True


def test_langgraph_fabricated_url_triggers_hallucination_retry(monkeypatch):
    doc = _sample_doc("t0_1", tier=0, prob=0.95, url="https://www.fsc.go.kr/real-url", pub="2025-09-01")
    monkeypatch.setattr(scg, "hybrid_search", lambda q, k=15, route_type="FACTUAL_CLAIM": ([doc], {"total_ms": 8.0}))
    monkeypatch.setattr(scg, "rerank_documents", lambda q, cands, top_k=5, route_type="FACTUAL_CLAIM": (cands, {"rerank_ms": 4.0, "rerank_enabled": True}))

    gen_calls = {"n": 0}

    def mock_llm(prompt: str) -> str:
        if "환각(Hallucination) 감사관" in prompt:
            return '{"status": "PASS", "feedback": "수정 후 근거 일치"}'
        gen_calls["n"] += 1
        if gen_calls["n"] == 1:
            return "### 1. 최종 판정\n- **사실 부합**\n출처: https://fabricated.invalid/fake"
        return "### 1. 최종 판정\n- **사실 부합**\n출처: https://www.fsc.go.kr/real-url"

    res = scg.run_self_correct_factcheck(
        question="예금자보호한도 1억 원 확인",
        route_type="HISTORICAL_OR_LEGAL",
        time_scope="general",
        llm_fn=mock_llm,
    )

    assert gen_calls["n"] == 2
    assert res["hallucination_passed"] is True
    assert "https://www.fsc.go.kr/real-url" in res["final_report"]
    assert "fabricated.invalid" not in res["final_report"]
