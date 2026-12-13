import hashlib
import html
import re
import time
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.retrieval.schema import get_trust_weight, parse_published_date

KST = timezone(timedelta(hours=9))

# Tier 1: 대한민국 정부·공공기관·법령·국책연구기관 도메인
TIER1_DOMAIN_SUFFIXES = (
    ".go.kr",
    "korea.kr",
    "law.go.kr",
    "history.go.kr",
    "nahf.or.kr",
    "khs.go.kr",
    "kdca.go.kr",
    "mfds.go.kr",
    "fsc.go.kr",
    "fss.or.kr",
    "who.int",
    "un.org",
)

# Google News RSS의 <source> 텍스트 기준 공식 정부·공공 발행처
TIER1_PUBLISHER_KEYWORDS = (
    "대한민국 정책브리핑",
    "정책브리핑",
    "행정안전부",
    "보건복지부",
    "금융위원회",
    "금융감독원",
    "질병관리청",
    "식품의약품안전처",
    "고용노동부",
    "고용부",
    "기획재정부",
    "국세청",
    "외교부",
    "국방부",
    "법무부",
    "교육부",
    "통계청",
    "기상청",
    "국가법령정보센터",
    "대법원",
    "헌법재판소",
)

# Tier 2: 주요 언론사 및 공인 팩트체크 기관 도메인
TIER2_DOMAIN_SUFFIXES = (
    "yna.co.kr",
    "yonhapnewstv.co.kr",
    "kbs.co.kr",
    "imbc.com",
    "sbs.co.kr",
    "ytn.co.kr",
    "jtbc.co.kr",
    "chosun.com",
    "joongang.co.kr",
    "donga.com",
    "hani.co.kr",
    "khan.co.kr",
    "hankookilbo.com",
    "mk.co.kr",
    "hankyung.com",
    "edaily.co.kr",
    "newsis.com",
    "news1.kr",
    "newstof.com",
    "factcheck.snu.ac.kr",
    "bbc.com",
    "reuters.com",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_COLLOQUIAL_TAIL_RE = re.compile(
    r"(이라는\s*게|라는\s*게|다는\s*게|는\s*게)?\s*"
    r"(진짜야|진짜인가요|진짜임|사실이야|사실인가요|사실입니까|맞나요|맞아|맞습니까|실화야|실화인가요|거짓말이야)\s*[\?\!\.\s]*$"
)


def _clean_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def prepare_web_query(query: str) -> str:
    """
    구어체 질문 어미를 제거하고 '내년도/내년/올해/작년' 같은 상대 시점을
    현재 KST 연도로 보강해 검색 정확도를 높입니다.
    """
    now_year = datetime.now(KST).year
    q = (query or "").strip()
    q = _COLLOQUIAL_TAIL_RE.sub("", q).strip(" ?!.\"'")

    # 상대 시점 표현에 명시적 연도 병기 (예: 내년도 -> 2027년 내년도)
    if ("내년도" in q or "내년" in q) and str(now_year + 1) not in q:
        q = f"{now_year + 1}년 {q}"
    elif ("올해" in q or "금년" in q) and str(now_year) not in q:
        q = f"{now_year}년 {q}"
    elif "작년" in q and str(now_year - 1) not in q:
        q = f"{now_year - 1}년 {q}"

    return re.sub(r"\s+", " ", q).strip()


def classify_domain_tier(url: str, publisher: str = "") -> Tuple[int, str]:
    """URL 도메인 및 발행처명을 분석해 (source_tier, 호스트/발행처명)을 반환합니다."""
    pub = (publisher or "").strip()
    if pub and any(k in pub for k in TIER1_PUBLISHER_KEYWORDS):
        return 1, pub

    try:
        host = (urllib.parse.urlparse(url).netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
    except Exception:
        host = ""

    if not host:
        return 3, pub or "웹 검색"

    for suffix in TIER1_DOMAIN_SUFFIXES:
        if host == suffix.lstrip(".") or host.endswith(suffix):
            return 1, pub or host

    for suffix in TIER2_DOMAIN_SUFFIXES:
        if host == suffix.lstrip(".") or host.endswith(suffix):
            return 2, pub or host

    return 3, pub or host


def _search_via_ddg(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """ddgs(신규) 또는 duckduckgo_search(구버전) 패키지로 실시간 웹 검색을 수행합니다."""
    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore
        ddgs_cls = DDGS
    except ImportError:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                from duckduckgo_search import DDGS  # type: ignore
                ddgs_cls = DDGS
        except ImportError:
            return []

    rows: List[Dict[str, str]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with ddgs_cls() as ddgs:
            results = list(ddgs.text(query, region="kr-kr", max_results=max_results))
            for r in results:
                title = _clean_text(r.get("title") or "")
                body = _clean_text(r.get("body") or "")
                href = (r.get("href") or r.get("link") or "").strip()
                if title and href:
                    rows.append(
                        {
                            "title": title,
                            "body": body or title,
                            "url": href,
                            "published_at": "",
                            "publisher": "",
                            "provider": "duckduckgo",
                        }
                    )
    return rows


def _search_via_google_news_rss(query: str, max_results: int = 5, timeout: int = 8) -> List[Dict[str, str]]:
    """Google News 한국어 RSS에서 최신 정부·언론 보도를 조회합니다."""
    params = urllib.parse.urlencode({"q": query, "hl": "ko", "gl": "KR", "ceid": "KR:ko"})
    url = f"https://news.google.com/rss/search?{params}"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FactcheckAgentV2/3.1)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    rows: List[Dict[str, str]] = []
    for item in root.findall("./channel/item")[:max_results]:
        title = _clean_text(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        desc = _clean_text(item.findtext("description") or "")
        source_el = item.find("source")
        publisher = _clean_text(source_el.text) if (source_el is not None and source_el.text) else "언론 보도"
        if title and link:
            rows.append(
                {
                    "title": title,
                    "body": desc if len(desc) > len(title) else title,
                    "url": link,
                    "published_at": parse_published_date(pub_date),
                    "publisher": publisher,
                    "provider": "google_news_rss",
                }
            )
    return rows


def web_search_fallback(
    query: str,
    max_results: int = 6,
    prefer_official: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    로컬 KB에서 근거가 부족할 때 실행되는 실시간 웹 검색 Fallback입니다.
    한국어 공신력 뉴스 커버리지가 높은 Google News RSS와 DuckDuckGo 웹 검색을
    병합·중복 제거하여 Cross-Encoder Reranker에 넘깁니다.
    """
    t0 = time.perf_counter()
    clean_q = prepare_web_query(query)
    raw_rows: List[Dict[str, str]] = []
    providers_used: List[str] = []
    errors: List[str] = []

    # 1) Google News RSS (한국어 최신 정책브리핑·주요 언론 커버리지 우수)
    try:
        rss_rows = _search_via_google_news_rss(clean_q, max_results=max_results)
        if rss_rows:
            raw_rows.extend(rss_rows)
            providers_used.append("google_news_rss")
    except Exception as e:
        errors.append(f"rss:{e}")

    # 2) DuckDuckGo 웹 검색 (비뉴스 공식 페이지·법령·팩트체크 보완)
    try:
        ddg_q = f"{clean_q} 공식 발표" if prefer_official else clean_q
        ddg_rows = _search_via_ddg(ddg_q, max_results=max(3, max_results // 2))
        if ddg_rows:
            raw_rows.extend(ddg_rows)
            providers_used.append("duckduckgo")
    except Exception as e:
        errors.append(f"ddg:{e}")

    if not raw_rows:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [], {
            "web_ms": round(elapsed_ms, 2),
            "web_query": clean_q,
            "web_provider": "failed",
            "web_returned": 0,
            "web_error": "; ".join(errors),
        }

    docs: List[Dict[str, Any]] = []
    seen_titles = set()
    for row in raw_rows:
        title_key = re.sub(r"\s+", "", row["title"]).lower()[:60]
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        url = row["url"]
        publisher = row.get("publisher") or ""
        provider = row.get("provider") or "web"
        tier, source_name = classify_domain_tier(url, publisher=publisher)

        # Google News RSS 리다이렉트 URL인 경우 Tier 1 공식 부처가 아니면 기본 Tier 2(언론 보도)로 분류
        if provider == "google_news_rss" and tier == 3 and "news.google.com" in url:
            tier = 2
            source_name = publisher or "언론 보도"

        doc_hash = hashlib.sha256(f"{url}||{row['title']}".encode("utf-8")).hexdigest()
        prefix = "[SNS발 미검증 정보] " if tier == 3 else "[실시간 웹 검색] "
        docs.append(
            {
                "doc_id": f"web_t{tier}_{doc_hash[:16]}",
                "source": source_name,
                "topic": row["title"],
                "category": "web_fallback",
                "content": f"{prefix}[{source_name}] {row['title']} | {row['body']}",
                "url": url,
                "source_tier": tier,
                "trust_weight": get_trust_weight(tier),
                "primary_sources": [],
                "published_at": row.get("published_at") or "",
                "is_unverified_sns": tier == 3,
                "matched_by": f"web:{provider}",
                "hybrid_score": 0.0,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return docs[: max_results + 2], {
        "web_ms": round(elapsed_ms, 2),
        "web_query": clean_q,
        "web_provider": "+".join(providers_used),
        "web_returned": len(docs[: max_results + 2]),
    }
