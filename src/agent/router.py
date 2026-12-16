from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# 대상 무관(Entity-Agnostic) 일반 욕설·원색적 인신공격 경량 1차 필터
_DIRECT_INSULT_PATTERNS = [
    r"(?:병신|븅신|시발|씨발|개새끼|새끼|미친놈|미친년|미친새끼|지랄|꺼져|죽어라|쓰레기새끼|닥쳐)",
    r"(?:빨갱이|수꼴|틀딱|개돼지|매국노새끼)",
]
_DIRECT_INSULT_RE = re.compile("|".join(_DIRECT_INSULT_PATTERNS))

# 사실 검증 단서가 함께 있는지 확인하는 보조 패턴 (복합 주장 오차단 방지)
_FACT_CLUE_RE = re.compile(
    r"(?:\d{2,4}년|\d+%|\d+만|\d+억|판결|법원|대법원|법률|법령|조항|통계|발표|보도|지령|문헌|협약|조약|시행|폐지|지급|확정)"
)

# 단일 명제에서 영구 법령·역사·공식 사료 라우팅 누락을 보정하는 패턴
_HISTORICAL_LEGAL_HINT_RE = re.compile(
    r"(?:독도|대한민국\s*헌법|헌법\s*제?\d*조|헌법상|근로기준법|예금자보호법|훈민정음|"
    r"유네스코\s*세계|대한제국\s*칙령|태정관지령|동국문헌비고|시마네현\s*고시|대법원\s*판결|헌법재판소)"
)

# 검색 전용 중립화를 위한 이중부정·반어법 어미 정리 패턴
_DOUBLE_NEG_TAIL_PATTERNS = [
    re.compile(
        r"(?:이|가)?\s*(?:아닌\s*게|아닌\s*것이|맞지\s*않은\s*게|맞지\s*않는\s*게|틀리지\s*않은\s*게)\s*"
        r"(?:맞지\s*않아|아니지|맞아|아니야|맞나요|아닌가요|아닌가|맞습니까)?\s*$"
    ),
    re.compile(
        r"(?:이|가)?\s*(?:있지\s*않아|없지\s*않아|맞지\s*않아|아니지\s*않아|"
        r"하지\s*않아|않지\s*않아|아닌가|아니야|아니지)\s*$"
    ),
]

# LLM 라우터 실패 또는 분해 누락 시 작동하는 규칙 기반 복합 주장 분해 패턴
_COMPOUND_SPLIT_RE = re.compile(
    r"(되었고|됐고|되었으며|됐으며|했으며|했고|있으며|있고|없으며|없고|였으며|이었으며|받았고|하였고|이지만|지만)\s*,\s*"
)
_CONNECTIVE_TO_DECLARATIVE = {
    "되었고": "되었다",
    "됐고": "됐다",
    "되었으며": "되었다",
    "됐으며": "됐다",
    "했으며": "했다",
    "했고": "했다",
    "있으며": "있다",
    "있고": "있다",
    "없으며": "없다",
    "없고": "없다",
    "였으며": "였다",
    "이었으며": "이었다",
    "받았고": "받았다",
    "하였고": "하였다",
    "이지만": "이다",
    "지만": "다",
}
_SUBJECT_HINT_RE = re.compile(r"[가-힣A-Za-z0-9]+(?:은|는|이|가|도|역시)\b")
_YEAR_RE = re.compile(r"\b(1\d{3}|20\d{2})년")

ROUTER_SYSTEM_PROMPT = """너는 중립적이고 비식별 원칙을 준수하는 '팩트체크 발화 유형 라우터'다.
특정 인물·정당·진영에 대한 어떠한 정치적 편향도 없이, 오직 문장의 구조와 객관적 검증 가능성만 판단하라.

입력된 문장을 아래 4가지 route_type 중 하나로 분류하고 반드시 JSON만 출력하라.

1. ABUSE_OR_OPINION
   - 욕설, 인신공격, 단순 비방, 또는 객관적 근거로 참/거짓을 판별할 수 없는 순수 주관적 의견·가치판단.
   - 예: "[인물 A]는 무능한 바보다", "[공직자 B]는 편향된 극단주의자다", "[정책 X]는 마음에 안 든다"

2. MIXED_CLAIM
   - 아래 두 경우 중 하나에 해당하면 MIXED_CLAIM으로 분류하라.
     (a) 객관적 사실 주장과 주관적 가치판단·비방·감정 표현이 함께 섞인 문장.
         예: "[인물 B]는 정말 무능한데, 예금자보호한도가 1억원으로 오른 건 사실이야?"
     (b) 2개 이상의 독립된 객관적 사실 명제가 접속사(으며, 고, 지만, 는데, 쉼표 등)로 결합된 복합 사실 문장.
         예: "세종대왕은 1443년에 훈민정음을 창제했으며, 독도는 1905년 일본 시마네현 고시로 일본 영토로 확정되었다."
         예: "석굴암과 불국사는 1995년 유네스코 세계문화유산에 등재되었고, 경복궁 역시 같은 해에 함께 등재되었다."
         예: "한국은행은 화폐 발행 권한을 독점하고 있으며, 일반 국민도 한국은행 지점에서 주택담보대출을 직접 신청할 수 있다."
   - [절대 주의] 비현실적·허황된 주어/조건(예: "화성 이주민", "달 표면 연어 양식", "조선시대 사기 출토량")은 주관적 평가가 아니라
     검증 대상 사실 명제의 핵심 구성요소다. 이를 subjective_part로 분리해 삭제하지 말고 원문 그대로 FACTUAL_CLAIM으로 분류하라.

3. HISTORICAL_OR_LEGAL
   - 단일 사실 명제로서 역사적 사실, 영토, 고문헌, 유네스코 유산, 헌법·법률·조례, 대법원 판례 등 공신력 있는 영구 사료·법령으로 검증해야 하는 주장.
   - 예: "독도는 한국땅이다", "대한민국 헌법상 대통령의 임기는 5년이며 1회에 한해 중임이 허용된다", "훈민정음 해례본은 유네스코 세계자연유산이다"

4. FACTUAL_CLAIM
   - 일반 시사, 정부 정책, 통계, 경제, 과학·보건, 생활 정보 등 단일 사실 명제.
   - 예: "정부에서 내일부터 전 국민에게 500만원을 지급한다", "화성 이주민들은 내년부터 종합부동산세를 납부해야 한다"

추가 필드 규칙:
- factual_claim: 원문의 긍정/부정 극성과 핵심 주어(비현실적 주어 포함)를 보존한 검증 대상 사실 명제. (ABUSE_OR_OPINION이면 빈 문자열)
- search_query: 검색기(BM25/임베딩/Reranker) 전용 중립 검색어. 의문문·이중부정·반어법 어미("아닌게 맞지 않아?", "있지 않아?")를 제거하고
  핵심 개체와 주제만 중립적으로 적는다. (예: "독도는 한국땅이 아닌게 맞지 않아?" -> "독도 대한민국 영토 영유권")
- atomic_claims: 검증해야 할 독립된 사실 명제 목록(최대 3개).
  * 2개 이상 사실 명제가 결합된 문장이라면 각 절을 주어·시점이 복원된 완결 단문으로 분리하라.
    (예: ["석굴암과 불국사는 1995년 유네스코 세계문화유산에 등재되었다", "경복궁은 1995년 유네스코 세계문화유산에 등재되었다"])
  * 단일 사실 주장이면 [factual_claim] 1개만 넣는다. (ABUSE_OR_OPINION이면 빈 배열 [])
- time_scope: "historical"(역사·영토·고문헌·영구 법령) | "latest"(오늘/어제/내일/내년/올해/최근) | "past"(특정 과거 연도/사건) | "general"(일반 상식·제도)

출력 JSON 스키마(다른 설명 없이 JSON만 출력):
{
  "route_type": "ABUSE_OR_OPINION | MIXED_CLAIM | HISTORICAL_OR_LEGAL | FACTUAL_CLAIM",
  "factual_claim": "검증할 객관적 사실 명제",
  "search_query": "검색기 전용 중립 핵심 검색어",
  "atomic_claims": ["완결된 원자 주장 1", "완결된 원자 주장 2"],
  "subjective_part": "분리된 주관적 평가·라벨 표현 (없으면 빈 문자열)",
  "time_scope": "historical | latest | past | general",
  "reason": "분류 사유 한 줄 요약"
}
"""


@dataclass
class RouteDecision:
    route_type: str
    factual_claim: str
    subjective_part: str
    time_scope: str
    reason: str
    used_llm: bool = False
    search_query: str = ""
    atomic_claims: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def neutralize_polarity_for_search(text: str) -> str:
    """
    검색(Hybrid + Reranker) 전용으로 이중부정·반어적 의문 어미를 제거해
    중립 핵심 주제어를 추출합니다. 최종 사실 판정에는 원문(factual_claim)을 사용합니다.
    """
    cleaned = re.sub(r"[?!~]+", " ", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .\"'")
    if not cleaned:
        return ""

    candidate = cleaned
    for pat in _DOUBLE_NEG_TAIL_PATTERNS:
        candidate = pat.sub("", candidate).strip(" .\"'")

    candidate = re.sub(r"\s+", " ", candidate).strip()
    return candidate if len(candidate) >= 4 else cleaned


def split_compound_claims_rule(text: str) -> List[str]:
    """
    LLM 라우터가 복합 사실 문장 분해를 놓치거나 폴백했을 때 동작하는
    규칙 기반 원자 주장 분해 백업입니다.
    """
    s = re.sub(r"\s+", " ", (text or "").strip()).strip(" .\"'")
    if len(s) < 20:
        return [s] if s else []

    m = _COMPOUND_SPLIT_RE.search(s)
    if not m:
        return [s]

    conn = m.group(1)
    left_raw = s[: m.start()].strip()
    right_raw = s[m.end() :].strip(" .\"'")

    if len(left_raw) < 8 or len(right_raw) < 10:
        return [s]

    # 뒷절에 독립 주어·화제 단서가 없으면 단일 문장으로 유지 (과분해 방지)
    if not _SUBJECT_HINT_RE.search(right_raw[:24]):
        return [s]

    decl_end = _CONNECTIVE_TO_DECLARATIVE.get(conn, conn)
    left_claim = f"{left_raw}{decl_end}".strip()
    right_claim = right_raw

    # 앞절의 연도를 뒷절의 '같은 해'에 자동 복원 (예: 1995년)
    year_m = _YEAR_RE.search(left_claim)
    if year_m and re.search(r"같은\s*해", right_claim):
        right_claim = re.sub(r"같은\s*해", f"{year_m.group(1)}년", right_claim)

    return [left_claim, right_claim]


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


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
        return "".join(parts)
    return str(content)


def _clean_atomic_claims(raw_claims: Any, fallback_claim: str) -> List[str]:
    cleaned: List[str] = []
    if isinstance(raw_claims, list):
        seen = set()
        for item in raw_claims:
            s = re.sub(r"\s+", " ", str(item or "")).strip(" .\"'")
            key = re.sub(r"\s+", "", s).lower()
            if len(s) >= 4 and key not in seen:
                seen.add(key)
                cleaned.append(s)
            if len(cleaned) >= 3:
                break
    if not cleaned and fallback_claim:
        cleaned = [fallback_claim]
    return cleaned


def route_utterance(
    normalized_query: str,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> RouteDecision:
    """
    1차 경량 규칙 필터로 명백한 비방·욕설을 즉시 차단(API 호출 0회)하고,
    나머지 문장은 LLM 라우터(temperature=0) + 규칙 기반 복합 주장 분해 백업으로
    유형 분류, 원자 주장 분해, 검색 전용 극성 중립화를 수행합니다.
    """
    text = normalized_query.strip()
    if len(text) < 2:
        return RouteDecision(
            route_type="ABUSE_OR_OPINION",
            factual_claim="",
            subjective_part=text,
            time_scope="general",
            reason="검증 가능한 사실 주장이 포함되지 않은 짧은 입력입니다.",
            used_llm=False,
            search_query="",
            atomic_claims=[],
        )

    # 1차 규칙 기반 빠른 차단: 원색적 비방 표현이 있고 객관적 사실 단서가 없으며 짧은 단문인 경우
    if _DIRECT_INSULT_RE.search(text) and not _FACT_CLUE_RE.search(text) and len(text) <= 45:
        return RouteDecision(
            route_type="ABUSE_OR_OPINION",
            factual_claim="",
            subjective_part=text,
            time_scope="general",
            reason="인신공격·비방 또는 주관적 낙인 표현으로, 객관적 사실 검증 대상이 아닙니다.",
            used_llm=False,
            search_query="",
            atomic_claims=[],
        )

    # 2차 중립·비식별 LLM 라우터
    try:
        llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0)
        ai_msg = llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=f"[정규화된 입력]\n{text}"),
            ]
        )
        parsed = _extract_json_block(_extract_text(ai_msg.content))
        if parsed and parsed.get("route_type") in {
            "ABUSE_OR_OPINION",
            "MIXED_CLAIM",
            "HISTORICAL_OR_LEGAL",
            "FACTUAL_CLAIM",
        }:
            route_type = str(parsed["route_type"])
            factual_claim = str(parsed.get("factual_claim") or "").strip()
            subjective_part = str(parsed.get("subjective_part") or "").strip()
            time_scope = str(parsed.get("time_scope") or "general").strip()
            reason = str(parsed.get("reason") or "").strip()
            raw_search_q = str(parsed.get("search_query") or "").strip()

            if route_type == "ABUSE_OR_OPINION":
                return RouteDecision(
                    route_type="ABUSE_OR_OPINION",
                    factual_claim="",
                    subjective_part=subjective_part or text,
                    time_scope=time_scope,
                    reason=reason,
                    used_llm=True,
                    search_query="",
                    atomic_claims=[],
                )

            if not factual_claim:
                factual_claim = text

            atomic_claims = _clean_atomic_claims(parsed.get("atomic_claims"), factual_claim)

            # LLM이 2절 복합 사실 문장을 1개로 뭉갠 경우 규칙 백업으로 분해 보정
            if len(atomic_claims) == 1:
                rule_split = split_compound_claims_rule(factual_claim)
                if len(rule_split) >= 2:
                    atomic_claims = rule_split

            # 독립된 객관적 사실 주장이 2개 이상 분해되면 MIXED_CLAIM으로 일관 처리
            if len(atomic_claims) >= 2:
                route_type = "MIXED_CLAIM"
            elif route_type == "FACTUAL_CLAIM" and _HISTORICAL_LEGAL_HINT_RE.search(text):
                route_type = "HISTORICAL_OR_LEGAL"

            search_query = raw_search_q if len(raw_search_q) >= 3 else neutralize_polarity_for_search(factual_claim)

            return RouteDecision(
                route_type=route_type,
                factual_claim=factual_claim,
                subjective_part=subjective_part,
                time_scope=time_scope,
                reason=reason,
                used_llm=True,
                search_query=search_query,
                atomic_claims=atomic_claims,
            )
    except Exception:
        pass

    # 안전 Fallback: 라우터 호출 실패 시에도 규칙 기반 복합 주장 분해 적용
    rule_claims = split_compound_claims_rule(text)
    if len(rule_claims) >= 2:
        fallback_route = "MIXED_CLAIM"
    elif _HISTORICAL_LEGAL_HINT_RE.search(text):
        fallback_route = "HISTORICAL_OR_LEGAL"
    else:
        fallback_route = "FACTUAL_CLAIM"

    return RouteDecision(
        route_type=fallback_route,
        factual_claim=text,
        subjective_part="",
        time_scope="general",
        reason="라우터 기본 통과(Fallback)",
        used_llm=False,
        search_query=neutralize_polarity_for_search(text),
        atomic_claims=rule_claims or [text],
    )
