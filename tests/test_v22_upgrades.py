from __future__ import annotations

import json
from fastapi.testclient import TestClient

from src.agent import router as router_mod
from src.agent import self_correct_graph as scg
from src.api import main as api_main
from src.retrieval.web_search import (
    _build_wiki_search_queries,
    classify_domain_tier,
    is_noise_board_entry,
)

client = TestClient(api_main.app)


def _make_doc(
    doc_id: str,
    tier: int,
    prob: float,
    url: str,
    source: str = "한국어 위키백과",
    topic: str = "테스트 문서",
    content: str = "공식 테스트 근거 내용입니다.",
    pub: str = "2026-08-12",
):
    return {
        "doc_id": doc_id,
        "source": source,
        "topic": topic,
        "category": "encyclopedia" if tier == 2 else "gov_official",
        "content": content,
        "url": url,
        "source_tier": tier,
        "trust_weight": 1.2 if tier == 0 else (1.0 if tier == 1 else 0.85),
        "primary_sources": [],
        "published_at": pub,
        "is_unverified_sns": tier == 3,
        "matched_by": "web:wikipedia",
        "hybrid_score": 0.5,
        "rerank_prob": prob,
        "rerank_score": prob,
    }


def test_neutralize_polarity_strips_double_negation_and_rhetorical_tails():
    q1 = router_mod.neutralize_polarity_for_search("독도는 한국땅이 아닌게 맞지 않아?")
    assert "독도는 한국땅" in q1
    assert "아닌게" not in q1
    assert "맞지 않아" not in q1

    q2 = router_mod.neutralize_polarity_for_search("대한민국은 대중교통환승제도가 있지 않아?")
    assert "대중교통환승제도" in q2
    assert "있지 않아" not in q2


def test_split_compound_claims_rule_splits_and_restores_year():
    compound = (
        "석굴암과 불국사는 1995년 유네스코 세계문화유산에 등재되었고, "
        "경복궁 역시 같은 해에 유네스코 세계문화유산으로 함께 등재되었다."
    )
    claims = router_mod.split_compound_claims_rule(compound)
    assert len(claims) == 2
    assert claims[0].endswith("등재되었다")
    assert "1995년" in claims[1]
    assert "같은 해" not in claims[1]

    single = "4대강 사업은 2008년부터 2011년까지 시행된 사업이다."
    assert len(router_mod.split_compound_claims_rule(single)) == 1


def test_route_utterance_fallback_handles_compound_and_historical(monkeypatch):
    def broken_llm(*args, **kwargs):
        raise RuntimeError("mock llm offline")

    monkeypatch.setattr(router_mod, "ChatGoogleGenerativeAI", broken_llm)

    compound = (
        "한국은행은 화폐 발행 권한을 독점하고 있으며, "
        "일반 국민도 한국은행 지점에서 주택담보대출을 직접 신청할 수 있다."
    )
    dec_mix = router_mod.route_utterance(compound)
    assert dec_mix.route_type == "MIXED_CLAIM"
    assert len(dec_mix.atomic_claims) == 2

    dec_hist = router_mod.route_utterance("독도는 한국땅이 아닌게 맞지 않아")
    assert dec_hist.route_type == "HISTORICAL_OR_LEGAL"
    assert "아닌게" not in dec_hist.search_query


def test_web_search_noise_board_wiki_tier_and_entity_queries():
    assert is_noise_board_entry("시청 자유게시판 문의글", "https://city.go.kr/freeboard/12") is True
    assert is_noise_board_entry("금융위원회 공식 보도자료", "https://www.fsc.go.kr/news/1") is False

    tier, src = classify_domain_tier("https://ko.wikipedia.org/wiki/4%EB%8C%80%EA%B0%95")
    assert tier == 2
    assert "위키백과" in src

    queries, head = _build_wiki_search_queries("4대강 사업 시행 기간 완공 연도")
    assert any("4대강 사업" in q for q in queries)
    assert all("완공" not in q for q in queries)
    assert head == "4대강"


def test_extract_text_joins_chunks_without_newlines_and_sanitizes_output():
    chunks = [{"text": '{"ver'}, {"text": 'dict_code": "PARTIAL"}'}]
    joined = scg._extract_text(chunks)
    assert joined == '{"verdict_code": "PARTIAL"}'
    assert json.loads(joined)["verdict_code"] == "PARTIAL"

    dirty = "원칙 7에 따라 2008~2012년 기간이며 원문은 https://example.com/~user/doc 입니다."
    cleaned = scg._sanitize_output_text(dirty)
    assert "원칙 7" not in cleaned
    assert "2008–2012년" in cleaned
    assert "https://example.com/~user/doc" in cleaned


def test_filter_by_cutoff_and_balanced_claim_merge():
    d_high = _make_doc("d1", 1, 0.85, "https://gov.kr/1", topic="문서 A1")
    d_low = _make_doc("d2", 1, 0.04, "https://gov.kr/2", topic="무관 노이즈 문서")
    kept, dropped = scg._filter_by_cutoff([d_high, d_low], min_prob=0.12, rerank_enabled=True)
    assert len(kept) == 1
    assert dropped == 1
    assert kept[0]["doc_id"] == "d1"

    c1, c2 = "주장 1", "주장 2"
    claim_docs = {
        c1: [
            _make_doc("a1", 2, 0.99, "https://ex.kr/a1", topic="앞절 핵심 문서 하나"),
            _make_doc("a2", 2, 0.95, "https://ex.kr/a2", topic="앞절 보조 문서 둘"),
            _make_doc("a3", 2, 0.90, "https://ex.kr/a3", topic="앞절 보조 문서 셋"),
        ],
        c2: [
            _make_doc("b1", 2, 0.80, "https://ex.kr/b1", topic="뒷절 핵심 문서 하나"),
        ],
    }
    balanced = scg._merge_balanced_claim_docs(claim_docs, [c1, c2], top_k=3)
    ids = [d["doc_id"] for d in balanced]
    assert "a1" in ids
    assert "b1" in ids
    assert ids[1] == "b1"


def test_structured_report_overrides_mixed_verdict_and_maps_urls_deterministically():
    docs = [
        _make_doc(
            "w1",
            2,
            0.98,
            "https://ko.wikipedia.org/wiki/%EB%B6%88%EA%B5%AD%EC%82%AC",
            topic="불국사",
        )
    ]
    parsed = {
        "verdict_code": "FALSE",  # 의도적 오기입 -> 세부 판정(TRUE+FALSE)으로 PARTIAL 보정 확인
        "one_line_summary": "앞절은 사실이나 뒷절은 사실과 다릅니다.",
        "claim_breakdowns": [
            {"claim": "앞절 주장", "verdict": "TRUE", "explanation": "근거 일치"},
            {"claim": "뒷절 주장", "verdict": "FALSE", "explanation": "근거 불일치"},
        ],
        "evidence_bullets": ["[한국어 위키백과] 불국사는 1995년 등재됨"],
        "cited_doc_indices": [1, 99],  # 범위 초과 인덱스 99는 자동 무시
    }
    report = scg._build_structured_report(parsed, docs)
    assert report.verdict_code == "PARTIAL"
    assert report.verdict_label == "부분 사실·맥락 필요"
    assert report.cited_doc_indices == [1]
    assert len(report.cited_sources) == 1
    assert report.cited_sources[0].url == docs[0]["url"]

    md = scg._render_markdown_from_structured(report, {"pred_label": "REAL", "real_prob": 95.0, "fake_prob": 5.0})
    assert "### 1. 최종 판정" in md
    assert "부분 사실·맥락 필요" in md
    assert docs[0]["url"] in md


def test_langgraph_fast_fallback_skips_second_local_search(monkeypatch):
    weak_local = _make_doc("local_0", 1, 0.02, "https://local.kr/noise", topic="무관 로컬 문서")
    strong_web = _make_doc("web_1", 2, 0.96, "https://ko.wikipedia.org/wiki/test", topic="공식 백과 문서")

    monkeypatch.setattr(scg, "hybrid_search", lambda q, k=15, route_type="FACTUAL_CLAIM": ([weak_local], {"total_ms": 5.0}))
    monkeypatch.setattr(
        scg,
        "web_search_fallback",
        lambda q, max_results=6, prefer_official=True: (
            [strong_web],
            {"web_ms": 20.0, "web_provider": "wikipedia", "web_returned": 1, "web_query": q},
        ),
    )
    monkeypatch.setattr(
        scg,
        "rerank_documents",
        lambda q, cands, top_k=5, route_type="FACTUAL_CLAIM": (
            cands[:top_k],
            {"rerank_ms": 3.0, "rerank_enabled": True},
        ),
    )

    def mock_llm(prompt: str) -> str:
        if "검색 최적화 전문가" in prompt:
            return "2024년 비상계엄 선포"
        if "환각(Hallucination) 감사관" in prompt:
            return '{"status": "PASS", "feedback": "근거 일치"}'
        return json.dumps(
            {
                "verdict_code": "TRUE",
                "one_line_summary": "공식 백과 자료와 일치합니다.",
                "claim_breakdowns": [],
                "evidence_bullets": ["[한국어 위키백과] 2024년 비상계엄 선포 기록 확인"],
                "cited_doc_indices": [1],
            },
            ensure_ascii=False,
        )

    res = scg.run_self_correct_factcheck(
        question="2024년 비상계엄이 선포되었다.",
        route_type="FACTUAL_CLAIM",
        time_scope="past",
        llm_fn=mock_llm,
    )

    nodes = [s["node"] for s in res["trace"]]
    assert nodes.count("retrieve_and_rerank") == 1
    assert "rewrite_query" in nodes
    assert "web_fallback" in nodes
    assert res["used_web_fallback"] is True
    assert res["hallucination_passed"] is True
    assert res["structured_report"]["verdict_code"] == "TRUE"
    assert res["structured_report"]["cited_sources"][0]["url"] == strong_web["url"]


def test_langgraph_multi_claim_parallel_web_and_structured_output(monkeypatch):
    weak_local = _make_doc("local_weak", 1, 0.01, "https://local.kr/weak", topic="무관 문서")
    doc_a = _make_doc("web_a", 2, 0.99, "https://ko.wikipedia.org/wiki/%EB%B6%88%EA%B5%AD%EC%82%AC", topic="불국사")
    doc_b = _make_doc("web_b", 2, 0.91, "https://www.yna.co.kr/view/gyeongbok", source="연합뉴스", topic="경복궁 등재 현황")

    monkeypatch.setattr(scg, "hybrid_search", lambda q, k=10, route_type="FACTUAL_CLAIM": ([weak_local], {"total_ms": 4.0}))

    def mock_web(q: str, max_results: int = 6, prefer_official: bool = True):
        if "불국사" in q or "석굴암" in q:
            return [doc_a], {"web_ms": 15.0, "web_provider": "wikipedia", "web_returned": 1, "web_query": q}
        return [doc_b], {"web_ms": 15.0, "web_provider": "google_news_rss", "web_returned": 1, "web_query": q}

    monkeypatch.setattr(scg, "web_search_fallback", mock_web)
    monkeypatch.setattr(
        scg,
        "rerank_documents",
        lambda q, cands, top_k=5, route_type="FACTUAL_CLAIM": (
            cands[:top_k],
            {"rerank_ms": 2.0, "rerank_enabled": True},
        ),
    )

    def mock_llm(prompt: str) -> str:
        if "검색 최적화 전문가" in prompt:
            return '{"queries": ["석굴암 불국사 유네스코", "경복궁 유네스코 등재"]}'
        if "환각(Hallucination) 감사관" in prompt:
            return '{"status": "PASS", "feedback": "복합 근거 일치"}'
        return json.dumps(
            {
                "verdict_code": "PARTIAL",
                "one_line_summary": "석굴암·불국사는 사실이나 경복궁은 등재되지 않았습니다.",
                "claim_breakdowns": [
                    {"claim": "석굴암과 불국사는 1995년 등재되었다", "verdict": "TRUE", "explanation": "위키 확인"},
                    {"claim": "경복궁은 1995년 등재되었다", "verdict": "FALSE", "explanation": "등재 기록 없음"},
                ],
                "evidence_bullets": ["불국사 1995년 등재", "경복궁 미등재"],
                "cited_doc_indices": [1, 2],
            },
            ensure_ascii=False,
        )

    res = scg.run_self_correct_factcheck(
        question="석굴암과 불국사는 1995년 등재되었고, 경복궁 역시 같은 해에 등재되었다.",
        atomic_claims=["석굴암과 불국사는 1995년 등재되었다", "경복궁은 1995년 등재되었다"],
        route_type="MIXED_CLAIM",
        time_scope="historical",
        llm_fn=mock_llm,
    )

    sr = res["structured_report"]
    assert sr["verdict_code"] == "PARTIAL"
    assert len(sr["claim_breakdowns"]) == 2
    assert len(sr["cited_sources"]) == 2
    assert res["hallucination_passed"] is True
    assert res["min_claim_prob"] >= 0.90


def test_api_factcheck_exposes_v22_structured_report(monkeypatch):
    def fake_agent_v22(question: str):
        return {
            "answer": "### 1. 최종 판정\n- **부분 사실·맥락 필요**",
            "structured_report": {
                "verdict_code": "PARTIAL",
                "verdict_label": "부분 사실·맥락 필요",
                "one_line_summary": "앞절 사실, 뒷절 거짓",
                "claim_breakdowns": [
                    {"claim": "주장 A", "verdict": "TRUE", "explanation": "확인됨"},
                    {"claim": "주장 B", "verdict": "FALSE", "explanation": "불일치"},
                ],
                "evidence_bullets": ["근거 요약 1"],
                "cited_doc_indices": [1],
                "cited_sources": [
                    {
                        "doc_index": 1,
                        "source_tier": 2,
                        "source": "한국어 위키백과",
                        "topic": "불국사",
                        "published_at": "날짜 미상",
                        "url": "https://ko.wikipedia.org/wiki/%EB%B6%88%EA%B5%AD%EC%82%AC",
                    }
                ],
            },
            "classifier": {"pred_label": "REAL", "real_prob": 92.0, "fake_prob": 8.0},
            "sources": [],
            "normalized_query": question,
            "route_type": "MIXED_CLAIM",
            "factual_claim": question,
            "search_query": "불국사 경복궁 유네스코",
            "atomic_claims": ["주장 A", "주장 B"],
            "subjective_part": "",
            "time_scope": "historical",
            "search_metrics": {"total_ms": 10.0, "rerank_ms": 5.0},
            "used_web_fallback": True,
            "hallucination_passed": True,
            "evidence_grade": "SUFFICIENT",
            "top_rerank_prob": 0.98,
            "agent_trace": [],
        }

    monkeypatch.setattr(api_main, "run_factcheck_agent", fake_agent_v22)

    resp = client.post("/factcheck", json={"question": "석굴암은 등재되었고 경복궁도 등재되었다"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["search_query"] == "불국사 경복궁 유네스코"
    assert body["atomic_claims"] == ["주장 A", "주장 B"]
    assert body["structured_report"]["verdict_code"] == "PARTIAL"
    assert len(body["structured_report"]["claim_breakdowns"]) == 2
    assert len(body["structured_report"]["cited_sources"]) == 1
