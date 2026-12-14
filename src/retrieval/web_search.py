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

# 문두 감탄사/낚시성 접두어 제거
_COLLOQUIAL_HEAD_RE = re.compile(
    r"^(헐+|충격|속보|대박|단독|실화|진짜로?|아니)\s*[\!\?\.\,\s]*"
)

# 문미 의문/확인 어미 제거
_COLLOQUIAL_TAIL_RE = re.compile(
    r"(이라는\s*게|라는\s*게|다는\s*게|는\s*게|라는\s*거|다는\s*거)?\s*"
    r"(진짜야|진짜인가요|진짜임|사실이야|사실인가요|사실입니까|맞나요|맞아|맞습니까|맞냐고|실화야|실화인가요|실화임|거짓말이야|확실한\s*거임)\s*[\?\!\.\s]*$"
)

# 신문 헤드라인에 절대 등장하지 않는 구어체 전언/추측 용언 어미 정리
_HEARSAY_ENDING_PATTERNS = [
    (re.compile(r"확정됐다던데$"), "확정"),
    (re.compile(r"결정됐다던데$"), "결정"),
    (re.compile(r"올랐다던데$"), "인상"),
    (re.compile(r"올랐다는\s*게$"), "인상"),
    (re.compile(r"바뀐다던데$"), "변경"),
    (re.compile(r"시행된다던데$"), "시행"),
    (re.compile(r"(됐다던데|된다던데|한다던데|있다던데|없다던데|라던데|다던데|다더라|라더라|다고\s*함|라고\s*함|한다는\s*게|된다는\s*게|다는\s*게)$"), ""),
]

_STOP_TOKENS = {
    "진짜", "사실", "실화", "정말", "완전", "헐", "충격", "속보", "대박",
    "한국", "우리나라", "게", "거", "것", "수", "등", "및",
}


def _clean_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def prepare_web_query(query: str) -> str:
    """
    구어체 감탄사·의문형·전언형 어미('확정됐다던데', '올랐다는 게' 등)를 제거하고
    '내년도/내년/올해/작년' 같은 상대 시점을 현재 KST 명시 연도로 치환해
    Google News RSS 및 웹 검색 적중률을 극대화합니다.
    """
    now_year = datetime.now(KST).year
    q = (query or "").strip()
    q = re.sub(r"[ㅋㅎㅠㅜ]+", " ", q)
    q = re.sub(r"[\?\!\~]+", " ", q)
    q = _COLLOQUIAL_HEAD_RE.sub("", q).strip()
    q = _COLLOQUIAL_TAIL_RE.sub("", q).strip(" ?!.\"'")

    for pat, repl in _HEARSAY_ENDING_PATTERNS:
        q = pat.sub(repl, q).strip()

    # 상대 시점 표현을 명시적 연도로 치환 (중복 단어 방지)
    if re.search(r"내년도?", q):
        if str(now_year + 1) not in q:
            q = re.sub(r"내년도?", f"{now_year + 1}년", q)
        else:
            q = re.sub(r"내년도?", "", q)
    elif re.search(r"(올해|금년)", q):
        if str(now_year) not in q:
            q = re.sub(r"(올해|금년)", f"{now_year}년", q)
    elif "작년" in q:
        if str(now_year - 1) not in q:
            q = q.replace("작년", f"{now_year - 1}년")

    return re.sub(r"\s+", " ", q).strip()


def _relax_query_to_keywords(query: str, max_tokens: int = 5) -> str:
    """RSS 결과가 0건일 때 서술어·조사를 덜어낸 핵심 명사/숫자 기반 완화 쿼리를 생성합니다."""
    tokens = re.findall(r"[0-9A-Za-z가-힣]+", query)
    kept: List[str] = []
    for tok in tokens:
        if tok in _STOP_TOKENS:
            continue
        # 흔한 구어체 용언/어미 토큰 스킵
        if re.search(r"(던데|더라|는데|나요|인가요|이야|야|임|함)$", tok) and len(tok) >= 3:
            continue
        if tok not in kept:
            kept.append(tok)
        if len(kept) >= max_tokens:
            break
    return " ".join(kept) if kept else query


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
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FactcheckAgentV2/3.2)"}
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
    Google News RSS(필요 시 핵심 키워드 완화 재검색 포함)와 DuckDuckGo 웹 검색을
    병합·중복 제거하여 Cross-Encoder Reranker에 넘깁니다.
    """
    t0 = time.perf_counter()
    clean_q = prepare_web_query(query)
    effective_q = clean_q
    raw_rows: List[Dict[str, str]] = []
    providers_used: List[str] = []
    errors: List[str] = []

    # 1) Google News RSS (0건이면 핵심 키워드로 완화해 1회 자동 재시도)
    try:
        rss_rows = _search_via_google_news_rss(clean_q, max_results=max_results)
        if not rss_rows:
            relaxed_q = _relax_query_to_keywords(clean_q)
            if relaxed_q and relaxed_q != clean_q:
                rss_rows = _search_via_google_news_rss(relaxed_q, max_results=max_results)
                if rss_rows:
                    effective_q = relaxed_q
        if rss_rows:
            raw_rows.extend(rss_rows)
            providers_used.append("google_news_rss")
    except Exception as e:
        errors.append(f"rss:{e}")

    # 2) DuckDuckGo 웹 검색 (비뉴스 공식 페이지·법령·팩트체크 보완)
    try:
        ddg_q = f"{effective_q} 공식 발표" if prefer_official else effective_q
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
            "web_query": effective_q,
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
        "web_query": effective_q,
        "web_provider": "+".join(providers_used),
        "web_returned": len(docs[: max_results + 2]),
    }
