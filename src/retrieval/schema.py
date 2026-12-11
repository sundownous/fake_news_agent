import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

KST = timezone(timedelta(hours=9))

TIER_CONFIG: Dict[int, Dict[str, Any]] = {
    0: {"name": "Tier 0 (영구 공신력 사료·법령·표준)", "weight": 1.20, "ttl_days": None},
    1: {"name": "Tier 1 (정부·공공 공식자료)", "weight": 1.00, "ttl_days": None},
    2: {"name": "Tier 2 (주요 언론·공인 팩트체크)", "weight": 0.75, "ttl_days": None},
    3: {"name": "Tier 3 (SNS·커뮤니티 미검증)", "weight": 0.25, "ttl_days": 30},
}

_SPAM_PATTERNS = re.compile(
    r"(?:카톡\s*문의|텔레그램\s*입장|무료\s*리딩방|수익률\s*\d{3}%|바카라|토토사이트|대출\s*당일\s*승인|원고료\s*지원)"
)

_PUBLISHED_RFC_RE = re.compile(r"\(발행:\s*([^)]+)\)")
_ISO_DATE_RE = re.compile(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})")

_KO_PARTICLES = (
    "으로부터", "에서부터", "이라고는", "라는것은",
    "입니다", "에서는", "으로는", "에게는", "까지는", "부터는",
    "이라는", "라는", "이다", "에서", "으로", "에게", "까지", "부터",
    "처럼", "보다", "마저", "조차", "밖에", "하고", "이며", "이나",
    "은", "는", "이", "가", "을", "를", "의", "와", "과", "도", "만", "로", "에",
)
_TOKEN_RE = re.compile(r"[가-힣a-zA-Z0-9]{2,}")


def get_trust_weight(tier: int) -> float:
    return float(TIER_CONFIG.get(int(tier), TIER_CONFIG[2])["weight"])


def get_tier_label(tier: int) -> str:
    return str(TIER_CONFIG.get(int(tier), TIER_CONFIG[2])["name"])


def compute_doc_hash(url: str, topic: str, text: str) -> str:
    norm_url = re.sub(r"\s+", "", (url or "").strip().lower())
    norm_topic = re.sub(r"\s+", " ", (topic or "").strip().lower())
    norm_text = re.sub(r"\s+", " ", (text or "").strip().lower())[:500]
    payload = f"{norm_url}||{norm_topic}||{norm_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_published_date(raw_date: Optional[str], fallback_text: str = "") -> str:
    candidates = []
    if raw_date:
        candidates.append(str(raw_date).strip())
    if fallback_text:
        m = _PUBLISHED_RFC_RE.search(fallback_text)
        if m:
            candidates.append(m.group(1).strip())

    for cand in candidates:
        if not cand:
            continue
        m_iso = _ISO_DATE_RE.search(cand)
        if m_iso:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            if 1000 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        try:
            dt = parsedate_to_datetime(cand)
            if dt:
                return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    return ""


def tokenize_korean_for_fts(text: str) -> str:
    if not text:
        return ""
    tokens = _TOKEN_RE.findall(str(text).lower())
    out: List[str] = []
    for tok in tokens:
        out.append(tok)
        if len(tok) >= 3 and re.match(r"^[가-힣]+$", tok):
            for p in _KO_PARTICLES:
                if tok.endswith(p) and len(tok) - len(p) >= 2:
                    out.append(tok[: -len(p)])
                    break
    return " ".join(out)


def build_fts_match_query(user_query: str, max_terms: int = 12) -> str:
    tokens = tokenize_korean_for_fts(user_query).split()
    deduped: List[str] = []
    seen = set()
    for t in tokens:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
        if len(deduped) >= max_terms:
            break
    if not deduped:
        return ""
    return " OR ".join(f'"{t}"' for t in deduped)


def prepare_and_validate_record(
    source: str,
    topic: str,
    text: str,
    url: str,
    source_tier: int,
    category: str = "general",
    published_at: Optional[str] = None,
    primary_sources: Optional[List[str]] = None,
    doc_text: Optional[str] = None,
    ttl_days: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    clean_source = str(source or "미상").strip()
    clean_topic = str(topic or "").strip()
    clean_text = str(text or "").strip()
    clean_url = str(url or "").strip()
    clean_category = str(category or "general").strip()

    content = str(doc_text or "").strip()
    if not content:
        content = f"[{clean_source}] {clean_topic} | {clean_text}".strip()

    if len(content) < 20:
        return None, "too_short"
    if _SPAM_PATTERNS.search(content):
        return None, "spam_detected"

    tier = int(source_tier)
    if tier not in TIER_CONFIG:
        return None, "invalid_tier"

    now_iso = datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
    pub_date = parse_published_date(published_at, fallback_text=clean_text or content)

    effective_ttl = ttl_days if ttl_days is not None else TIER_CONFIG[tier]["ttl_days"]
    expire_at = ""
    if effective_ttl is not None and int(effective_ttl) > 0:
        expire_dt = datetime.now(KST) + timedelta(days=int(effective_ttl))
        expire_at = expire_dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")

    doc_hash = compute_doc_hash(clean_url, clean_topic, clean_text or content)
    doc_id = f"t{tier}_{doc_hash[:24]}"
    ps_list = [str(x).strip() for x in (primary_sources or []) if str(x).strip()]

    record: Dict[str, Any] = {
        "doc_id": doc_id,
        "doc_hash": doc_hash,
        "source": clean_source,
        "topic": clean_topic,
        "category": clean_category,
        "content": content,
        "url": clean_url,
        "source_tier": tier,
        "trust_weight": get_trust_weight(tier),
        "primary_sources": ps_list,
        "primary_sources_json": json.dumps(ps_list, ensure_ascii=False),
        "published_at": pub_date,
        "ingested_at": now_iso,
        "expire_at": expire_at,
    }
    return record, None
