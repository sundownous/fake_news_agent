import os
import requests
import streamlit as st
from src.agent.factcheck_agent import run_factcheck_agent

API_BASE_URL = os.getenv("FACTCHECK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="공공 데이터 기반 가짜뉴스 팩트체크 AI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ 공공 데이터 기반 가짜뉴스 팩트체크 챗봇")
st.caption("1차 KLUE-RoBERTa 문체 판별 + 2차 정부·공공기관 RAG 교차 검증 에이전트")


def check_api_alive() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def query_factcheck(question: str) -> dict:
    try:
        r = requests.post(
            f"{API_BASE_URL}/factcheck",
            json={"question": question},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        data["mode"] = "FastAPI REST Server"
        return data
    except Exception:
        res = run_factcheck_agent(question)
        res["mode"] = "Local Direct Fallback"
        return res


api_online = check_api_alive()

with st.sidebar:
    st.header("시스템 아키텍처")
    if api_online:
        st.success(f"백엔드 API 연결됨 ({API_BASE_URL})")
    else:
        st.warning("백엔드 API 미실행 (로컬 직접 호출 모드)")

    st.markdown(
        """
        - **1차 판별기:** `klue/roberta-base` (편향 제거 재학습 완료)
        - **임베딩 모델:** `jhgan/ko-sroberta-multitask`
        - **벡터 DB:** ChromaDB (`2,648`건 공공·정부 자료)
        - **백엔드 서빙:** FastAPI (`/factcheck`)
        """
    )
    st.divider()
    st.subheader("시연용 예시 질문")
    sample_questions = [
        "한미 정상 통화 관련 공식 브리핑이 진짜야?",
        "정부에서 전 국민에게 내일부터 500만원 현금을 일괄 지급한다는 게 사실인가요?",
        "최근 식약처나 교육부에서 발표한 주요 공식 안내 내용이 궁금해",
    ]
    for idx, q in enumerate(sample_questions):
        if st.button(q, key=f"sample_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = q

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "안녕하세요! 사실 여부가 궁금한 뉴스 제목이나 주장을 입력해 주세요. AI 분류기와 공공기관 공식 자료를 대조해 팩트체크해 드립니다.",
            "classifier": None,
            "sources": [],
            "mode": None,
        }
    ]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("classifier"):
            c = msg["classifier"]
            col1, col2, col3 = st.columns(3)
            col1.metric("1차 AI 판별", c.get("pred_label", "-"))
            col2.metric("정상(REAL) 확률", f"{c.get('real_prob', 0)}%")
            col3.metric("왜곡 의심(FAKE) 확률", f"{c.get('fake_prob', 0)}%")

        st.markdown(msg["content"])

        if msg.get("sources"):
            with st.expander(f"검색된 공공·정부 원문 근거 ({len(msg['sources'])}건)"):
                for i, s in enumerate(msg["sources"], 1):
                    st.markdown(f"**[{i}] [{s.get('source', '미상')}] {s.get('topic', '')}**")
                    st.write(s.get("content", ""))
                    if s.get("url"):
                        st.markdown(f"원문 링크: {s['url']}")
                    st.divider()

user_prompt = st.chat_input("팩트체크할 뉴스 내용이나 질문을 입력하세요...")
if "pending_prompt" in st.session_state:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    st.session_state["messages"].append(
        {"role": "user", "content": user_prompt, "classifier": None, "sources": [], "mode": None}
    )
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("FastAPI 서버 통해 1차 분류 및 공공기관 RAG 검색 중..."):
            result = query_factcheck(user_prompt)

        c = result.get("classifier") or {}
        if c:
            col1, col2, col3 = st.columns(3)
            col1.metric("1차 AI 판별", c.get("pred_label", "-"))
            col2.metric("정상(REAL) 확률", f"{c.get('real_prob', 0)}%")
            col3.metric("왜곡 의심(FAKE) 확률", f"{c.get('fake_prob', 0)}%")

        st.markdown(result["answer"])

        sources = result.get("sources") or []
        if sources:
            with st.expander(f"검색된 공공·정부 원문 근거 ({len(sources)}건)"):
                for i, s in enumerate(sources, 1):
                    st.markdown(f"**[{i}] [{s.get('source', '미상')}] {s.get('topic', '')}**")
                    st.write(s.get("content", ""))
                    if s.get("url"):
                        st.markdown(f"원문 링크: {s['url']}")
                    st.divider()

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "classifier": c,
            "sources": sources,
            "mode": result.get("mode"),
        }
    )