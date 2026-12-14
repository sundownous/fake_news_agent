from datetime import datetime, timedelta, timezone

from src.retrieval.schema import get_trust_weight, parse_published_date
from src.retrieval.web_search import (
    _relax_query_to_keywords,
    classify_domain_tier,
    prepare_web_query,
)
from src.utils.normalizer import normalize_query

KST = timezone(timedelta(hours=9))


def test_normalize_query_strips_punctuation_and_colloquial_noise():
    q1 = "예금자보호한도가 1억원으로 올랐다!!!"
    q2 = "예금자보호한도가 1억원으로 올랐다???"
    n1 = normalize_query(q1)
    n2 = normalize_query(q2)
    assert n1 == n2
    assert "!" not in n1
    assert "?" not in n1
    assert len(n1) >= 5


def test_prepare_web_query_removes_hearsay_and_resolves_next_year():
    next_year = str(datetime.now(KST).year + 1)
    cleaned = prepare_web_query("내년 최저임금 1만 700원 확정됐다던데 진짜야?!")
    assert next_year in cleaned
    assert "확정됐다던데" not in cleaned
    assert "진짜야" not in cleaned
    assert "확정" in cleaned


def test_prepare_web_query_strips_clickbait_prefixes():
    cleaned = prepare_web_query("충격!! 속보!! 예금자보호한도 1억원 상향 실화임?!")
    assert not cleaned.startswith("충격")
    assert "실화임" not in cleaned
    assert "예금자보호한도" in cleaned


def test_relax_query_to_keywords_drops_stop_tokens():
    relaxed = _relax_query_to_keywords("진짜 사실 2027년 최저임금 1만 700원 확정됐다던데")
    assert "진짜" not in relaxed
    assert "사실" not in relaxed
    assert "확정됐다던데" not in relaxed
    assert "2027년" in relaxed
    assert "최저임금" in relaxed


def test_classify_domain_tier_hierarchy():
    # Tier 1: 정부 공식 도메인 및 정책브리핑 발행처
    t1_url, _ = classify_domain_tier("https://www.fsc.go.kr/no010101/84974")
    assert t1_url == 1

    t1_pub, src_name = classify_domain_tier(
        "https://news.google.com/rss/articles/dummy", publisher="대한민국 정책브리핑"
    )
    assert t1_pub == 1
    assert "정책브리핑" in src_name

    # Tier 2: 주요 언론사
    t2_url, _ = classify_domain_tier("https://www.yna.co.kr/view/AKR20260101")
    assert t2_url == 2

    # Tier 3: 미검증 커뮤니티/블로그
    t3_url, _ = classify_domain_tier("https://random-community.example.net/post/123")
    assert t3_url == 3


def test_schema_trust_weight_and_date_parser():
    assert get_trust_weight(0) > get_trust_weight(1) > get_trust_weight(2) > get_trust_weight(3)
    parsed = parse_published_date("Wed, 12 Aug 2026 09:00:00 GMT")
    assert parsed.startswith("2026-08-12")
