from __future__ import annotations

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

# Tier 2: 주요 언론사, 공인 팩트체크 기관 및 백과사전 도메인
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
    "wikipedia.org",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")

# 공공기관 자유게시판·민원게시판 등 비공식 사용자 글 필터
_NOISE_BOARD_RE = re.compile(
    r"(?:자유게시판|민원게시판|질문답변|묻고답하기|고객의\s*소리|freeboard|qna)",
    re.IGNORECASE,
)

# 중복 기사 판별 시 제거할 접두·접미 태그
_TITLE_PREFIX_NOISE_RE = re.compile(
    r"^(?:\[(?:보도자료|보도참고|설명자료|해명자료|속보|단독|종합|자막뉴스)\]|"
    r"\((?:참고|설명|해명|보도|종합)\))\s*"
)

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
    "팩트체크", "사실체크", "사실여부", "여부",
}

# 위키백과 AND 검색 실패를 유발하는 추상 검증 서술어 (개체 검색 시 제거)
_WIKI_ABSTRACT_WORDS = {
    "시행", "기간", "완공", "연도", "현황", "개수", "사실관계", "법적", "근거",
    "도입", "허용", "지정", "합법", "불법", "처벌", "유무", "가능", "공식",
    "발표", "확정", "유통", "반영", "환전", "신청", "직접", "존재", "포함",
    "제외", "관련", "대한", "내용", "정보", "진위", "검증", "확인", "기준",
    "등재", "함께", "같은", "해에", "역사적", "국제법상", "독점", "지점",
}

# 위키백과 핵심 표제어 축약 시 덜어낼 일반 수식어
_WIKI_GENERIC_MODIFIERS = {
    "대한민국", "한국", "국내", "일반", "국민", "성인", "하루", "일일",
    "건강한", "모든", "전체", "주변", "내년", "내년도", "올해", "작년", "최근",
}

_KO_SIMPLE_PARTICLE_RE = re.compile(r"(?:은|는|이|가|을|를|의|와|과|에서|으로|로|에|도|만)$")


def _clean_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _normalize_title_for_dedup(title: str) -> str:
    t = (title or "").strip()
    t = _TITLE_PREFIX_NOISE_RE.sub("", t).strip()
    t = re.sub(r"\s*[-–|]\s*[^-–|]{2,20}$", "", t).strip()
    return re.sub(r"[^0-9A-Za-z가-힣]", "", t).lower()[:50]


def is_noise_board_entry(title: str, url: str = "") -> bool:
    return bool(_NOISE_BOARD_RE.search(title or "") or _NOISE_BOARD_RE.search(url or ""))


def prepare_web_query(query: str) -> str:
    """
    구어체 감탄사·의문형·전언형 어미('확정됐다던데', '올랐다는 게' 등)를 제거하고
    '내년도/내년/올해/작년' 같은 상대 시점을 현재 KST 명시 연도로 치환해
    Google News RSS 및 웹/위키 검색 적중률을 극대화합니다.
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
    """검색 결과가 0건일 때 서술어·조사를 덜어낸 핵심 명사/숫자 기반 완화 쿼리를 생성합니다."""
    tokens = re.findall(r"[0-9A-Za-z가-힣]+", query)
    kept: List[str] = []
    for tok in tokens:
        if tok in _STOP_TOKENS:
            continue
        if re.search(r"(던데|더라|는데|나요|인가요|이야|야|임|함)$", tok) and len(tok) >= 3:
            continue
        if tok not in kept:
            kept.append(tok)
        if len(kept) >= max_tokens:
            break
    return " ".join(kept) if kept else query


def _strip_particle(tok: str) -> str:
    if len(tok) >= 3 and re.match(r"^[가-힣]+$", tok):
        stripped = _KO_SIMPLE_PARTICLE_RE.sub("", tok)
        if len(stripped) >= 2:
            return stripped
    return tok


def _build_wiki_search_queries(query: str) -> Tuple[List[str], Optional[str]]:
    """
    위키백과 MediaWiki AND-검색에서 긴 서술어 쿼리가 표제어를 놓치는 현상을 막기 위해
    (1) 핵심 개체 쿼리 목록(최대 3개)과 (2) 최후 보완용 대표 주어 개체명(1개)을 생성합니다.
    """
    raw_tokens = re.findall(r"[0-9A-Za-z가-힣]+", query or "")
    norm_tokens: List[str] = []
    for t in raw_tokens:
        st = _strip_particle(t)
        if st in _STOP_TOKENS:
            continue
        if re.search(r"(던데|더라|는데|나요|인가요|이야|야|임|함|했다|한다|된다|이다|였다|으며|았고|었고)$", st) and len(st) >= 3:
            continue
        if st not in norm_tokens:
            norm_tokens.append(st)

    core_tokens = [t for t in norm_tokens if t not in _WIKI_ABSTRACT_WORDS]
    entity_tokens = [
        t for t in core_tokens
        if t not in _WIKI_GENERIC_MODIFIERS and not re.match(r"^\d{1,4}(?:년|월|일)$", t)
    ]

    candidates: List[str] = []

    def _add(q_str: str) -> None:
        s = re.sub(r"\s+", " ", (q_str or "")).strip()
        if len(s) >= 2 and s not in candidates:
            candidates.append(s)

    # 1) 핵심 개체 쿼리 우선 (긴 서술어 7어절 원문 대신 추상어를 제거한 2~4어절)
    if core_tokens:
        _add(" ".join(core_tokens[:4]))
    if entity_tokens:
        _add(" ".join(entity_tokens[:3]))
        if len(entity_tokens) >= 3:
            # 예: "4대강 살리기 사업" -> "4대강 사업", "4대강 살리기"
            _add(f"{entity_tokens[0]} {entity_tokens[-1]}")
            _add(f"{entity_tokens[0]} {entity_tokens[1]}")

    # 짧은 원문이면 원문 자체도 후보에 포함
    if len(raw_tokens) <= 5:
        _add(query)

    if not candidates:
        _add(_relax_query_to_keywords(query, max_tokens=4))

    # 최후 보완용 대표 주어 개체 (예: "한국은행", "경복궁")
    head_entity: Optional[str] = None
    for tok in entity_tokens or core_tokens:
        if len(tok) >= 2 and not tok.isdigit():
            head_entity = tok
            break

    return candidates[:3], head_entity


def classify_domain_tier(url: str, publisher: str = "") -> Tuple[int, str]:
    """URL 도메인 및 발행처명을 분석해 (source_tier, 호스트/발행처명)을 반환합니다."""
    pub = (publisher or "").strip()

    try:
        host = (urllib.parse.urlparse(url).netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
    except Exception:
        host = ""

    # 위키백과는 Tier 2(공인 백과)로 일관 분류
    if host.endswith("wikipedia.org") or "위키백과" in pub:
        return 2, pub or "한국어 위키백과"

    if pub and any(k in pub for k in TIER1_PUBLISHER_KEYWORDS):
        return 1, pub

    if not host:
        return 3, pub or "웹 검색"

    for suffix in TIER1_DOMAIN_SUFFIXES:
        if host == suffix.lstrip(".") or host.endswith(suffix):
            return 1, pub or host

    for suffix in TIER2_DOMAIN_SUFFIXES:
        if host == suffix.lstrip(".") or host.endswith(suffix):
            return 2, pub or host

    return 3, pub or host


def _search_via_wikipedia(query: str, max_results: int = 4, timeout: int = 6) -> List[Dict[str, str]]:
    """
    한국어 위키백과 MediaWiki API 다단계 개체 검색:
    1) 추상 검증어를 제거한 핵심 개체 쿼리(최대 2~3회)로 표제어를 병합 수집하고
    2) 수집된 표제어가 부족하면 대표 주어 개체명(예: 한국은행, 경복궁)으로 보완한 뒤
    3) 단일 배치 요청으로 도입부 본문(최대 1,200자)을 조회합니다.
    """
    api_url = "https://ko.wikipedia.org/w/api.php"
    headers = {"User-Agent": "FactcheckCapstoneBot/2.2 (academic research)"}

    def _query_titles(srsearch: str, limit: int = 3) -> List[str]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": srsearch,
            "srlimit": limit,
            "srnamespace": 0,
            "format": "json",
        }
        r = requests.get(api_url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        hits = r.json().get("query", {}).get("search", [])
        return [str(h.get("title") or "").strip() for h in hits if h.get("title")]

    search_queries, head_entity = _build_wiki_search_queries(query)

    titles: List[str] = []
    seen_titles = set()

    def _append_titles(found: List[str]) -> None:
        for t in found:
            if t not in seen_titles:
                seen_titles.add(t)
                titles.append(t)

    # 1~2단계 핵심 개체 쿼리 병합 수집 (Case 10 같은 긴 쿼리 표제어 누락 차단)
    for idx, sq in enumerate(search_queries):
        try:
            _append_titles(_query_titles(sq, limit=3))
        except Exception:
            continue
        if len(titles) >= max_results and idx >= 1:
            break

    # 3단계: 여전히 후보가 부족(<2건)하면 대표 주어 개체명으로 보완 (Case 28·29 대응)
    if len(titles) < 2 and head_entity and head_entity not in search_queries:
        try:
            _append_titles(_query_titles(head_entity, limit=2))
        except Exception:
            pass

    if not titles:
        return []

    extract_params = {
        "action": "query",
        "prop": "extracts|info",
        "exintro": 1,
        "explaintext": 1,
        "exchars": 1200,
        "inprop": "url",
        "titles": "|".join(titles[: max_results + 1]),
        "format": "json",
    }
    r2 = requests.get(api_url, params=extract_params, headers=headers, timeout=timeout)
    r2.raise_for_status()
    pages = r2.json().get("query", {}).get("pages", {})

    # 원래 검색 순위 순서를 보존해 반환
    by_title: Dict[str, Dict[str, str]] = {}
    for p in pages.values():
        title = str(p.get("title") or "").strip()
        extract = re.sub(r"\s+", " ", str(p.get("extract") or "")).strip()
        fullurl = str(p.get("fullurl") or f"https://ko.wikipedia.org/wiki/{urllib.parse.quote(title)}").strip()
        if not title or len(extract) < 30:
            continue
        by_title[title] = {
            "title": title,
            "body": extract,
            "url": fullurl,
            "published_at": "",
            "publisher": "한국어 위키백과",
            "provider": "wikipedia",
        }

    ordered_rows: List[Dict[str, str]] = []
    for t in titles:
        if t in by_title:
            ordered_rows.append(by_title[t])
        if len(ordered_rows) >= max_results:
            break
    for t, row in by_title.items():
        if len(ordered_rows) >= max_results:
            break
        if row not in ordered_rows:
            ordered_rows.append(row)

    return ordered_rows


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
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FactcheckAgentV2/3.4)"}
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
    로컬 KB에서 근거가 부족할 때 실행되는 실시간 웹·백과 보강 Fallback입니다.
    [1] 한국어 위키백과 API(다단계 개체 검색), [2] Google News RSS(최신 보도),
    [3] DuckDuckGo(일반 웹)를 병합·정제하여 통합 Cross-Encoder Reranker에 넘깁니다.
    """
    t0 = time.perf_counter()
    clean_q = prepare_web_query(query)
    effective_q = clean_q
    raw_rows: List[Dict[str, str]] = []
    providers_used: List[str] = []
    errors: List[str] = []

    # 1) 한국어 위키백과 API (Evergreen 상시·제도·과거 사실 다단계 개체 보강)
    try:
        wiki_rows = _search_via_wikipedia(clean_q, max_results=4)
        if wiki_rows:
            raw_rows.extend(wiki_rows)
            providers_used.append("wikipedia")
    except Exception as e:
        errors.append(f"wiki:{e}")

    # 2) Google News RSS (0건이면 핵심 키워드로 완화해 1회 자동 재시도)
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

    # 3) DuckDuckGo 웹 검색
    try:
        ddg_rows = _search_via_ddg(effective_q, max_results=max(3, max_results // 2))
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
        url = row["url"]
        title = row["title"]

        # 자유게시판·민원게시판 등 비공식 글 제외
        if is_noise_board_entry(title, url):
            continue

        title_key = _normalize_title_for_dedup(title)
        if title_key and title_key in seen_titles:
            continue
        if title_key:
            seen_titles.add(title_key)

        publisher = row.get("publisher") or ""
        provider = row.get("provider") or "web"
        tier, source_name = classify_domain_tier(url, publisher=publisher)

        if provider == "google_news_rss" and tier == 3 and "news.google.com" in url:
            tier = 2
            source_name = publisher or "언론 보도"

        trust_weight = 0.85 if provider == "wikipedia" else get_trust_weight(tier)
        doc_hash = hashlib.sha256(f"{url}||{title}".encode("utf-8")).hexdigest()
        if provider == "wikipedia":
            prefix = "[공인 백과사전] "
            category = "encyclopedia"
        elif tier == 3:
            prefix = "[SNS발 미검증 정보] "
            category = "web_fallback"
        else:
            prefix = "[실시간 웹 검색] "
            category = "web_fallback"

        docs.append(
            {
                "doc_id": f"web_t{tier}_{doc_hash[:16]}",
                "source": source_name,
                "topic": title,
                "category": category,
                "content": f"{prefix}[{source_name}] {title} | {row['body']}",
                "url": url,
                "source_tier": tier,
                "trust_weight": trust_weight,
                "primary_sources": [],
                "published_at": row.get("published_at") or "",
                "is_unverified_sns": tier == 3,
                "matched_by": f"web:{provider}",
                "hybrid_score": 0.0,
            }
        )

    out_limit = max(max_results + 6, 12)
    final_docs = docs[:out_limit]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return final_docs, {
        "web_ms": round(elapsed_ms, 2),
        "web_query": effective_q,
        "web_provider": "+".join(providers_used),
        "web_returned": len(final_docs),
    }
