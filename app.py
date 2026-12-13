import os
import requests
import streamlit as st

from src.agent.factcheck_agent import run_factcheck_agent
from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore

API_BASE_URL = os.getenv("FACTCHECK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="공공·공신력 사료 기반 팩트체크 AI v2.1",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ 중립형 공신력 팩트체크 AI 에이전트 (v2.1 · LangGraph)")
st.caption(
    "말투 정규화 · 중립 라우터 · KLUE-RoBERTa · Hybrid Search(ChromaDB+FTS5) · "
    "Cross-Encoder Reranker · 실시간 웹 검색 Fallback · 환각 자가 검증"
)

TIER_BADGES = {
    0: "🏛️ Tier 0 영구 사료·법령",
    1: "🏢 Tier 1 정부·공공 공식",
    2: "📰 Tier 2 주요 언론·팩트체크",
    3: "⚠️ [SNS발 미검증 정보]",
}

NODE_LABELS = {
    "router": "🧭 중립 발화 라우터",
    "retrieve_and_rerank": "🔎 Hybrid 검색 + Cross-Encoder Rerank",
    "grade_evidence": "⚖️ 근거 충분성 심사(Grader)",
    "rewrite_query": "✏️ 검색 쿼리 자가 재작성",
    "web_fallback": "🌐 실시간 웹 검색 보강(Fallback)",
    "generate_report": "📝 팩트체크 리포트 생성",
    "check_hallucination": "🛡️ 환각·URL Grounding 검증",
}


def check_api_alive() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def fetch_kb_stats(api_online: bool) -> dict:
    if api_online:
        try:
            r = requests.get(f"{API_BASE_URL}/kb/stats", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
    try:
        if DEFAULT_FTS_DB.exists():
            return SQLiteFTSStore(DEFAULT_FTS_DB).get_stats()
    except Exception:
        pass
    return {"total": 0, "tiers": {}, "last_updated": ""}


def query_factcheck(question: str) -> dict:
    try:
        r = requests.post(
            f"{API_BASE_URL}/factcheck",
            json={"question": question},
            timeout=90,
        )
        r.raise_for_status()
        data = r.json()
        data["mode"] = "FastAPI REST Server"
        return data
    except Exception:
        res = run_factcheck_agent(question)
        res["mode"] = "Local Direct Fallback"
        return res


def render_meta_and_sources(msg: dict) -> None:
    route_type = msg.get("route_type")
    norm_q = msg.get("normalized_query")
    metrics = msg.get("search_metrics")
    used_web = msg.get("used_web_fallback")
    hallucination_ok = msg.get("hallucination_passed")
    trace = msg.get("agent_trace") or []

    meta_parts = []
    if route_type:
        meta_parts.append(f"라우팅: `{route_type}`")
    if norm_q:
        meta_parts.append(f"정규화: `{norm_q}`")
    if metrics and "total_ms" in metrics:
        rerank_ms = metrics.get("rerank_ms", 0)
        meta_parts.append(
            f"검색: `Hybrid {metrics['total_ms']}ms` · `Rerank {rerank_ms}ms`"
        )
    if used_web is not None and route_type and route_type != "ABUSE_OR_OPINION":
        meta_parts.append("🌐 실시간 웹 보강" if used_web else "📚 로컬 KB 충족")
    if hallucination_ok is not None and route_type and route_type != "ABUSE_OR_OPINION":
        meta_parts.append("✅ 환각 검증 통과" if hallucination_ok else "⚠️ 환각 주의")

    if meta_parts:
        st.caption(" · ".join(meta_parts))

    c = msg.get("classifier")
    if c:
        col1, col2, col3 = st.columns(3)
        col1.metric("1차 AI 판별", c.get("pred_label", "-"))
        col2.metric("정상(REAL) 확률", f"{c.get('real_prob', 0)}%")
        col3.metric("왜곡 의심(FAKE) 확률", f"{c.get('fake_prob', 0)}%")

    st.markdown(msg["content"])

    if trace:
        with st.expander(f"🧠 LangGraph 자가 교정 추론 경로 ({len(trace)}단계)"):
            for idx, step in enumerate(trace, 1):
                node = step.get("node", "step")
                label = NODE_LABELS.get(node, node)
                elapsed = step.get("elapsed_ms")
                elapsed_str = f" (`{elapsed}ms`)" if elapsed is not None else ""
                details = []
                if "query" in step:
                    details.append(f"쿼리: `{step['query']}`")
                if "to_query" in step:
                    details.append(f"`{step.get('from_query', '')}` → `{step['to_query']}`")
                if "grade" in step:
                    details.append(f"판정: **{step['grade']}** ({step.get('reason', '')})")
                if "provider" in step:
                    details.append(f"엔진: `{step['provider']}` ({step.get('web_returned', 0)}건)")
                if "top_rerank_prob" in step:
                    details.append(f"최고 관련도: `{step['top_rerank_prob']}`")
                if "passed" in step:
                    status = "통과(PASS)" if step["passed"] else "재생성(FAIL)"
                    details.append(f"결과: **{status}** — {step.get('feedback', '')}")
                detail_str = " | ".join(details) if details else ""
                st.markdown(f"**{idx}. {label}**{elapsed_str}  \n{detail_str}")

    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"📚 검색된 공신력 근거 ({len(sources)}건)"):
            for i, s in enumerate(sources, 1):
                tier = int(s.get("source_tier", 1))
                badge = TIER_BADGES.get(tier, f"Tier {tier}")
                pub = s.get("published_at") or "시점 미기재"
                matched = s.get("matched_by") or "-"
                r_prob = s.get("rerank_prob")
                prob_str = f" · `Rerank {r_prob:.3f}`" if isinstance(r_prob, (int, float)) else ""
                st.markdown(
                    f"**[{i}] {badge} | [{s.get('source', '미상')}] {s.get('topic', '')}** "
                    f"`{pub}` · `{matched}`{prob_str}"
                )
                if s.get("is_unverified_sns"):
                    st.warning("⚠️ [SNS발 미검증 정보] 사실 판정의 근거가 아닌 루머 확산 맥락 참고용입니다.")
                if s.get("primary_sources"):
                    st.info("1차 원전·법령 근거: " + ", ".join(s["primary_sources"]))
                st.write(s.get("content", ""))
                if s.get("url"):
                    st.markdown(f"원문 링크: {s['url']}")
                st.divider()


api_online = check_api_alive()
kb_stats = fetch_kb_stats(api_online)

with st.sidebar:
    st.header("시스템 아키텍처 (v2.1 · Phase 3)")
    if api_online:
        st.success(f"백엔드 API 연결됨 ({API_BASE_URL})")
    else:
        st.warning("백엔드 API 미실행 (로컬 직접 호출 모드)")

    tiers = kb_stats.get("tiers") or {}
    total_docs = int(kb_stats.get("total", 0))
    last_upd = (kb_stats.get("last_updated") or "-")[:19].replace("T", " ")

    st.metric("지식 DB 총 문서 수", f"{total_docs:,}건")
    st.markdown(
        f"""
        - **Tier 0 (영구 사료·법령):** `{tiers.get('tier_0', 0):,}`건
        - **Tier 1 (정부·공공 공식):** `{tiers.get('tier_1', 0):,}`건
        - **Tier 2 (주요 언론·팩트체크):** `{tiers.get('tier_2', 0):,}`건
        - **Tier 3 (SNS 미검증·TTL):** `{tiers.get('tier_3', 0):,}`건
        - **최근 동기화:** `{last_upd}`
        - **검색 + 재정렬:** ChromaDB + FTS5 + Cross-Encoder
        - **에이전트:** LangGraph 자가 교정 + 실시간 웹 Fallback
        - **1차 판별기:** `klue/roberta-base`
        """
    )

    st.divider()
    st.subheader("시연용 예시 질문 (중립·다분야·최신)")
    sample_questions = [
        "독도는 한국땅이다",
        "예금자보호한도가 1억원으로 올랐다 진짜야?",
        "내년도 최저임금이 시간당 1만 700원으로 올랐다는 게 사실인가요?",
        "백신 맞으면 자폐증에 걸린다는 게 사실인가요?",
        "[인물 A]는 무능한 바보다",
    ]
    for idx, q in enumerate(sample_questions):
        if st.button(q, key=f"sample_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = q

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": (
                "안녕하세요! 사실 여부가 궁금한 뉴스 제목, 역사·법령·과학 주장, 최신 정책 이슈를 입력해 주세요. "
                "로컬 공신력 DB(Tier 0~3)와 Cross-Encoder Reranker, 실시간 웹 검색 Fallback, 환각 검증 루프로 교차 검증해 드립니다."
            ),
            "classifier": None,
            "sources": [],
            "route_type": None,
            "normalized_query": None,
            "search_metrics": None,
            "used_web_fallback": None,
            "hallucination_passed": None,
            "agent_trace": [],
        }
    ]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_meta_and_sources(msg)
        else:
            st.markdown(msg["content"])

user_prompt = st.chat_input("팩트체크할 뉴스 내용이나 주장을 입력하세요...")
if "pending_prompt" in st.session_state:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    st.session_state["messages"].append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("정규화 · 중립 라우팅 · LangGraph 자가 교정 검증(Hybrid + Rerank + Web + 환각검사) 수행 중..."):
            result = query_factcheck(user_prompt)

        assistant_msg = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "classifier": result.get("classifier"),
            "sources": result.get("sources") or [],
            "route_type": result.get("route_type"),
            "normalized_query": result.get("normalized_query"),
            "search_metrics": result.get("search_metrics"),
            "used_web_fallback": result.get("used_web_fallback"),
            "hallucination_passed": result.get("hallucination_passed"),
            "agent_trace": result.get("agent_trace") or [],
        }
        render_meta_and_sources(assistant_msg)

    st.session_state["messages"].append(assistant_msg)
