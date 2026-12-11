import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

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

ROUTER_SYSTEM_PROMPT = """너는 중립적이고 비식별 원칙을 준수하는 '팩트체크 발화 유형 라우터'다.
특정 인물·정당·진영에 대한 어떠한 정치적 편향도 없이, 오직 문장의 구조와 객관적 검증 가능성만 판단하라.

입력된 문장을 아래 4가지 route_type 중 하나로 분류하고 반드시 JSON만 출력하라.

1. ABUSE_OR_OPINION
   - 욕설, 인신공격, 단순 비방, 또는 객관적 근거로 참/거짓을 판별할 수 없는 순수 주관적 의견·가치판단.
   - 예: "[인물 A]는 무능한 바보다", "[공직자 B]는 편향된 극단주의자다", "[정책 X]는 마음에 안 든다"

2. MIXED_CLAIM
   - 객관적으로 검증 가능한 사실(판결·사건·정책·기록 등)과 주관적 가치판단·비방·정치적 라벨이 함께 섞인 문장.
   - 예: "[단체 C]는 과거 불법 판결을 받은 최악의 조직이다"
     -> factual_claim: "[단체 C]의 과거 불법 판결 여부"
     -> subjective_part: "최악의 조직이라는 주관적 평가"

3. HISTORICAL_OR_LEGAL
   - 역사적 사실, 영토, 고문헌, 법률·조례, 대법원 판례 등 공신력 있는 영구 사료·법령으로 검증해야 하는 주장.
   - 예: "독도는 한국땅이다", "헌법상 대한민국의 영토는 한반도와 그 부속도서로 한다"

4. FACTUAL_CLAIM
   - 일반 시사, 정부 정책, 통계, 경제, 생활 정보 등 사실 여부를 검증할 수 있는 객관적 주장.
   - 예: "정부에서 내일부터 전 국민에게 500만원을 지급한다"

time_scope 규칙:
- "historical": 역사·영토·고문헌·영구 법령
- "latest": 오늘/어제/내일/최근/올해 등 최신 시점이 중요한 이슈
- "past": 특정 과거 연도나 과거 사건
- "general": 특정 시점 제한 없는 일반 정책·상식

출력 JSON 스키마(다른 설명 없이 JSON만 출력):
{
  "route_type": "ABUSE_OR_OPINION | MIXED_CLAIM | HISTORICAL_OR_LEGAL | FACTUAL_CLAIM",
  "factual_claim": "검증할 객관적 사실 명제 (ABUSE_OR_OPINION이면 빈 문자열)",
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
        return "\n".join(parts)
    return str(content)


def route_utterance(
    normalized_query: str,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> RouteDecision:
    """
    1차 경량 규칙 필터로 명백한 비방·욕설을 즉시 차단(API 호출 0회)하고,
    나머지 문장은 LLM 라우터(temperature=0)로 유형 분류 및 사실/가치판단 분리를 수행합니다.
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
            route_type = parsed["route_type"]
            factual_claim = str(parsed.get("factual_claim") or "").strip()
            if route_type != "ABUSE_OR_OPINION" and not factual_claim:
                factual_claim = text
            return RouteDecision(
                route_type=route_type,
                factual_claim=factual_claim,
                subjective_part=str(parsed.get("subjective_part") or "").strip(),
                time_scope=str(parsed.get("time_scope") or "general").strip(),
                reason=str(parsed.get("reason") or "").strip(),
                used_llm=True,
            )
    except Exception:
        pass

    # 안전 Fallback: 라우터 호출 실패 시 일반 사실 주장으로 통과
    return RouteDecision(
        route_type="FACTUAL_CLAIM",
        factual_claim=text,
        subjective_part="",
        time_scope="general",
        reason="라우터 기본 통과(Fallback)",
        used_llm=False,
    )