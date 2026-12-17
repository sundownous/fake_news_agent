import html
import os
from src.ui.bug_report_panel import render_bug_report_sidebar
from typing import Any, Dict, List

import requests
import streamlit as st

from src.agent.factcheck_agent import run_factcheck_agent
from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore

API_BASE_URL = os.getenv("FACTCHECK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="공공·공신력 사료 기반 팩트체크 AI v2.2",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .verdict-hero {
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        border-left: 6px solid #475569;
        background-color: #f8fafc;
        margin-bottom: 0.9rem;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.45rem;
    }
    .verdict-summary {
        font-size: 1.03rem;
        font-weight: 600;
        color: #0f172a;
        line-height: 1.5;
        margin: 0;
    }
    .claim-card {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        background-color: #ffffff;
        margin-bottom: 0.55rem;
    }
    .claim-pill {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-right: 0.45rem;
    }
    .source-card {
        padding: 0.7rem 0.95rem;
        border-radius: 9px;
        border: 1px solid #e2e8f0;
        background-color: #f8fafc;
        margin-bottom: 0.45rem;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

VERDICT_STYLES: Dict[str, Dict[str, str]] = {
    "TRUE": {
        "icon": "✅",
        "border": "#16a34a",
        "bg": "#f0fdf4",
        "pill_bg": "#dcfce7",
        "pill_fg": "#15803d",
    },
    "PARTIAL": {
        "icon": "⚖️",
        "border": "#d97706",
        "bg": "#fffbeb",
        "pill_bg": "#fef3c7",
        "pill_fg": "#b45309",
    },
    "FALSE": {
        "icon": "🚨",
        "border": "#dc2626",
        "bg": "#fef2f2",
        "pill_bg": "#fee2e2",
        "pill_fg": "#b91c1c",
    },
    "UNVERIFIED": {
        "icon": "🔎",
        "border": "#475569",
        "bg": "#f8fafc",
        "pill_bg": "#e2e8f0",
        "pill_fg": "#334155",
    },
    "NON_VERIFIABLE": {
        "icon": "🧭",
        "border": "#7c3aed",
        "bg": "#f5f3ff",
        "pill_bg": "#ede9fe",
        "pill_fg": "#6d28d9",
    },
}

CLAIM_PILL_STYLES: Dict[str, Dict[str, str]] = {
    "TRUE": {"label": "✅ 사실 부합", "bg": "#dcfce7", "fg": "#15803d"},
    "FALSE": {"label": "❌ 거짓·왜곡", "bg": "#fee2e2", "fg": "#b91c1c"},
    "PARTIAL": {"label": "⚠️ 부분 사실", "bg": "#fef3c7", "fg": "#b45309"},
    "UNVERIFIED": {"label": "❓ 확인 불가", "bg": "#e2e8f0", "fg": "#334155"},
}

TIER_BADGES = {
    0: "🏛️ Tier 0 영구 사료·법령",
    1: "🏢 Tier 1 정부·공공 공식",
    2: "📰 Tier 2 주요 언론·백과",
    3: "⚠️ Tier 3 SNS 미검증",
}

NODE_LABELS = {
    "router": "🧭 중립 발화 라우터",
    "retrieve_and_rerank": "🔎 Hybrid 검색 + Cross-Encoder Rerank",
    "grade_evidence": "⚖️ 근거 충분성 심사(Grader)",
    "rewrite_query": "✏️ 검색 쿼리 자가 재작성",
    "web_fallback": "🌐 실시간 웹·위키 보강(Fallback)",
    "generate_report": "📝 구조화 팩트체크 리포트 생성",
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


def _render_verdict_hero(sr: Dict[str, Any]) -> None:
    v_code = str(sr.get("verdict_code") or "UNVERIFIED").upper()
    v_label = html.escape(str(sr.get("verdict_label") or "공식 자료 확인 불가"))
    summary = html.escape(str(sr.get("one_line_summary") or ""))
    st_cfg = VERDICT_STYLES.get(v_code, VERDICT_STYLES["UNVERIFIED"])

    summary_html = f'<p class="verdict-summary">{summary}</p>' if summary else ""
    st.markdown(
        f"""
        <div class="verdict-hero" style="border-left-color: {st_cfg['border']}; background-color: {st_cfg['bg']};">
            <span class="verdict-badge" style="background-color: {st_cfg['pill_bg']}; color: {st_cfg['pill_fg']};">
                {st_cfg['icon']} 최종 판정 · {v_label}
            </span>
            {summary_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_claim_breakdowns(breakdowns: List[Dict[str, Any]]) -> None:
    if not breakdowns:
        return
    st.markdown("#### 🧩 세부 명제별 검증 결과")
    for item in breakdowns:
        v = str(item.get("verdict") or "UNVERIFIED").upper()
        pill = CLAIM_PILL_STYLES.get(v, CLAIM_PILL_STYLES["UNVERIFIED"])
        claim_txt = html.escape(str(item.get("claim") or ""))
        exp_txt = html.escape(str(item.get("explanation") or ""))
        exp_html = (
            f'<div style="color: #334155; font-size: 0.92rem; margin-top: 0.35rem;">{exp_txt}</div>'
            if exp_txt
            else ""
        )
        st.markdown(
            f"""
            <div class="claim-card">
                <span class="claim-pill" style="background-color: {pill['bg']}; color: {pill['fg']};">{pill['label']}</span>
                <strong style="color: #0f172a;">{claim_txt}</strong>
                {exp_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_cited_sources_cards(cited_sources: List[Dict[str, Any]]) -> None:
    if not cited_sources:
        return
    st.markdown("#### 🔗 인용된 공신력 출처")
    for src in cited_sources:
        tier = int(src.get("source_tier", 2))
        badge = html.escape(TIER_BADGES.get(tier, f"Tier {tier}"))
        org = html.escape(str(src.get("source") or "미상"))
        topic = html.escape(str(src.get("topic") or ""))
        pub = html.escape(str(src.get("published_at") or "날짜 미상"))
        url = str(src.get("url") or "").strip()

        link_html = (
            f' · <a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer" '
            f'style="font-weight: 600; text-decoration: none;">원문 보기 ↗</a>'
            if url
            else ""
        )
        st.markdown(
            f"""
            <div class="source-card">
                <strong>{badge}</strong> | <strong>{org}</strong> — {topic}
                <span style="color: #64748b;">({pub})</span>{link_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_assistant_message(msg: Dict[str, Any], dev_mode: bool = False) -> None:
    sr = msg.get("structured_report")
    route_type = msg.get("route_type")
    subjective_part = (msg.get("subjective_part") or "").strip()
    sources = msg.get("sources") or []
    cls_data = msg.get("classifier")
    trace = msg.get("agent_trace") or []

    # 환영 메시지 또는 비구조화 폴백 응답
    if not isinstance(sr, dict) or not sr.get("verdict_code"):
        st.markdown(msg.get("content", ""))
        return

    # 1. 최종 판정 히어로 배너
    _render_verdict_hero(sr)

    # 복합 주장 내 분리된 주관적 표현 안내
    if subjective_part and route_type == "MIXED_CLAIM":
        st.info(f"💬 **분리된 주관적 평가(검증 제외):** “{subjective_part}” — 객관적 사실 명제만 검증했습니다.")

    # 2. 복합 주장 세부 명제별 O/X 카드
    breakdowns = sr.get("claim_breakdowns") or []
    if len(breakdowns) >= 2:
        _render_claim_breakdowns(breakdowns)

    # 3. 공신력 사료·공식 자료 대조 결과
    bullets = sr.get("evidence_bullets") or []
    if bullets:
        st.markdown("#### 📋 공신력 사료·공식 자료 대조 결과")
        for b in bullets:
            st.markdown(f"- {b}")

    # 4. 인용 출처 카드 (긴 Raw URL 숨김 처리)
    cited = sr.get("cited_sources") or []
    if cited:
        _render_cited_sources_cards(cited)

    # 5. 보조 탭 (전체 검색 근거 / RoBERTa 문체 보조 분석 / 개발자 진단 모드)
    if route_type == "ABUSE_OR_OPINION" and not dev_mode:
        return

    tab_titles = [f"📚 전체 검색 근거 ({len(sources)}건)", "🤖 AI 문체 보조 분석"]
    if dev_mode:
        tab_titles.append(f"🛠️ LangGraph 진단 ({len(trace)}단계)")

    tabs = st.tabs(tab_titles)

    with tabs[0]:
        if not sources:
            st.caption("검색된 공식 근거 문서가 없습니다.")
        else:
            for i, s in enumerate(sources, 1):
                tier = int(s.get("source_tier", 1))
                badge = TIER_BADGES.get(tier, f"Tier {tier}")
                pub = s.get("published_at") or "시점 미기재"
                r_prob = s.get("rerank_prob")
                prob_str = f" · `Rerank {r_prob:.3f}`" if (dev_mode and isinstance(r_prob, (int, float))) else ""
                matched_str = f" · `{s.get('matched_by')}`" if (dev_mode and s.get("matched_by")) else ""

                st.markdown(
                    f"**[{i}] {badge} | [{s.get('source', '미상')}] {s.get('topic', '')}** "
                    f"`{pub}`{matched_str}{prob_str}"
                )
                if s.get("is_unverified_sns"):
                    st.warning("⚠️ [SNS발 미검증 정보] 사실 판정의 근거가 아닌 루머 확산 맥락 참고용입니다.")
                if s.get("primary_sources"):
                    st.info("1차 원전·법령 근거: " + ", ".join(s["primary_sources"]))
                st.write(s.get("content", ""))
                if s.get("url"):
                    st.markdown(f"[원문 기사·사료 열기 ↗]({s['url']})")
                if i < len(sources):
                    st.divider()

    with tabs[1]:
        if not cls_data:
            st.caption("문체 보조 분석 정보가 없습니다.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("1차 문체 판별", cls_data.get("pred_label", "-"))
            c2.metric("정상(REAL) 확률", f"{cls_data.get('real_prob', 0)}%")
            c3.metric("왜곡 의심(FAKE) 확률", f"{cls_data.get('fake_prob', 0)}%")
            st.caption(
                "※ KLUE-RoBERTa 1차 분류기는 문장의 어조·자극성을 측정하는 보조 지표이며, "
                "최종 판정은 공신력 사료 및 공식 근거 대조 결과를 최우선으로 확정합니다."
            )

    if dev_mode and len(tabs) >= 3:
        with tabs[2]:
            norm_q = msg.get("normalized_query") or "-"
            search_q = msg.get("search_query") or "-"
            atomic = msg.get("atomic_claims") or []
            metrics = msg.get("search_metrics") or {}
            used_web = msg.get("used_web_fallback")
            hall_ok = msg.get("hallucination_passed")

            st.markdown(
                f"- **라우팅 유형:** `{route_type}` | **웹·위키 보강:** `{used_web}` | **환각 검증:** `{hall_ok}`\n"
                f"- **정규화 입력:** `{norm_q}`\n"
                f"- **중립 검색어:** `{search_q}`"
            )
            if len(atomic) >= 2:
                st.markdown("- **원자 주장 분해:** " + " / ".join(f"`{c}`" for c in atomic))
            if metrics:
                st.caption(
                    f"지연 시간: Hybrid `{metrics.get('total_ms', 0)}ms` · "
                    f"Rerank `{metrics.get('rerank_ms', 0)}ms` · "
                    f"Web `{metrics.get('web_ms', 0)}ms` · "
                    f"Total `{metrics.get('total_agent_ms', 0)}ms` | "
                    f"저관련도 폐기: `{metrics.get('dropped_low_relevance', 0)}건`"
                )
            st.divider()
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
                if "min_claim_prob" in step:
                    details.append(f"최저 절 관련도: `{step['min_claim_prob']}`")
                if "dropped_low_relevance" in step:
                    details.append(f"컷오프 폐기: `{step['dropped_low_relevance']}건`")
                if "passed" in step:
                    status = "통과(PASS)" if step["passed"] else "재생성(FAIL)"
                    details.append(f"결과: **{status}** — {step.get('feedback', '')}")
                detail_str = " | ".join(details) if details else ""
                st.markdown(f"**{idx}. {label}**{elapsed_str}  \n{detail_str}")


api_online = check_api_alive()
kb_stats = fetch_kb_stats(api_online)

st.title("🛡️ 중립형 공신력 팩트체크 AI 에이전트 (v2.2)")
st.caption(
    "원자 주장 분해 · 극성 중립 검색 · KLUE-RoBERTa · Hybrid Search · "
    "Cross-Encoder Reranker · 실시간 웹·위키 보강 · 구조화 환각 검증"
)

with st.sidebar:
    st.header("제어 및 지식 DB 현황")
    dev_mode = (
        st.toggle("🛠️ 개발자 진단 모드", value=False)
        if hasattr(st, "toggle")
        else st.checkbox("🛠️ 개발자 진단 모드", value=False)
    )

    if api_online:
        st.success("FastAPI 서버 연결됨")
    else:
        st.info("로컬 에이전트 직접 실행 모드")

    tiers = kb_stats.get("tiers") or {}
    total_docs = int(kb_stats.get("total", 0))
    last_upd = (kb_stats.get("last_updated") or "-")[:10]

    st.metric("공신력 지식 DB 규모", f"{total_docs:,}건", delta=f"동기화 {last_upd}")
    with st.expander("Tier별 문서 분포 상세", expanded=False):
        st.markdown(
            f"- **Tier 0 (영구 사료·법령):** `{tiers.get('tier_0', 0):,}`건\n"
            f"- **Tier 1 (정부·공공 공식):** `{tiers.get('tier_1', 0):,}`건\n"
            f"- **Tier 2 (주요 언론·백과):** `{tiers.get('tier_2', 0):,}`건\n"
            f"- **Tier 3 (SNS 미검증·TTL):** `{tiers.get('tier_3', 0):,}`건"
        )

    st.divider()
    st.subheader("시연용 예시 질문")
    sample_questions = [
        "독도는 한국땅이 아닌게 맞지 않아?",
        "석굴암과 불국사는 1995년 유네스코 세계문화유산에 등재되었고, 경복궁 역시 같은 해에 유네스코 세계문화유산으로 함께 등재되었다.",
        "내년도 한국 최저임금이 시간당 1만 700원으로 올랐다는 게 사실인가요?",
        "백신 맞으면 자폐증에 걸린다는 게 사실인가요?",
        "[인물 A]는 무능한 바보다",
    ]
    for idx, q in enumerate(sample_questions):
        label = q if len(q) <= 34 else q[:33] + "…"
        if st.button(label, key=f"sample_{idx}", help=q, use_container_width=True):
            st.session_state["pending_prompt"] = q

    if st.button("🗑️ 대화 기록 초기화", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()
    render_bug_report_sidebar(
        api_base_url=API_BASE_URL,
        api_online=api_online,
        messages=st.session_state.get("messages", []),
    )

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": (
                "안녕하세요! 사실 여부가 궁금한 뉴스, 역사·법령·과학 주장, 복합 명제를 입력해 주세요.\n\n"
                "로컬 공신력 DB(Tier 0–3)와 실시간 웹·위키 보강, Cross-Encoder 재정렬, "
                "자가 교정 환각 검증을 거쳐 판정 근거와 원문 출처를 정리해 드립니다."
            ),
            "structured_report": None,
            "classifier": None,
            "sources": [],
            "route_type": None,
            "normalized_query": None,
            "search_query": None,
            "atomic_claims": [],
            "subjective_part": None,
            "search_metrics": None,
            "used_web_fallback": None,
            "hallucination_passed": None,
            "agent_trace": [],
        }
    ]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_assistant_message(msg, dev_mode=dev_mode)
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
        with st.spinner("원자 명제 분해 · 중립 검색 · 공신력 사료 대조 및 환각 검증 중..."):
            result = query_factcheck(user_prompt)

        assistant_msg = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "structured_report": result.get("structured_report"),
            "classifier": result.get("classifier"),
            "sources": result.get("sources") or [],
            "route_type": result.get("route_type"),
            "normalized_query": result.get("normalized_query"),
            "search_query": result.get("search_query"),
            "atomic_claims": result.get("atomic_claims") or [],
            "subjective_part": result.get("subjective_part"),
            "search_metrics": result.get("search_metrics"),
            "used_web_fallback": result.get("used_web_fallback"),
            "hallucination_passed": result.get("hallucination_passed"),
            "agent_trace": result.get("agent_trace") or [],
        }
        render_assistant_message(assistant_msg, dev_mode=dev_mode)

    st.session_state["messages"].append(assistant_msg)
