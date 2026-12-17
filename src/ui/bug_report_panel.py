from __future__ import annotations

import os
from typing import Any, Dict, List

import requests
import streamlit as st

from src.utils.bug_report_store import BugReportStore


def _format_remaining(seconds: int) -> str:
    sec = max(0, int(seconds))
    hours, rem = divmod(sec, 3600)
    minutes, _ = divmod(rem, 60)
    if hours > 0:
        return f"{hours}시간 {minutes}분"
    return f"{max(1, minutes)}분"


def _get_last_user_question(messages: List[Dict[str, Any]]) -> str:
    for msg in reversed(messages or []):
        if msg.get("role") == "user" and msg.get("content"):
            return str(msg["content"])[:500]
    return ""


def render_bug_report_sidebar(
    api_base_url: str,
    api_online: bool,
    messages: List[Dict[str, Any]],
) -> None:
    st.divider()
    with st.expander("🐛 버그 신고", expanded=False):
        cooldown_h = os.getenv("BUG_REPORT_COOLDOWN_HOURS", "24")
        st.caption(f"매크로 방지를 위해 1회 신고 후 {cooldown_h}시간 동안 재신고가 제한됩니다.")

        default_q = _get_last_user_question(messages)
        with st.form("bug_report_form", clear_on_submit=True):
            category = st.selectbox(
                "신고 유형",
                ["판정 오류", "근거/출처 오류", "UI/화면 버그", "응답 지연/에러", "기타"],
            )
            question = st.text_input("관련 질문 (선택)", value=default_q)
            description = st.text_area(
                "상세 내용 (5자 이상)",
                placeholder="어떤 문제가 발생했는지 간단히 적어주세요.",
                height=90,
            )
            submitted = st.form_submit_button("신고 접수", use_container_width=True)

        if not submitted:
            return

        if len((description or "").strip()) < 5:
            st.warning("상세 내용을 5자 이상 입력해 주세요.")
            return

        payload = {
            "category": category,
            "question": (question or "").strip(),
            "description": description.strip(),
        }

        if api_online:
            try:
                resp = requests.post(
                    f"{api_base_url}/bug-report",
                    json=payload,
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"접수 완료 (#{data.get('report_id')}). 제보 감사합니다.")
                elif resp.status_code == 429:
                    detail = resp.json().get("detail") or {}
                    rem_str = _format_remaining(detail.get("remaining_seconds", 0))
                    st.warning(f"최근 신고 이력이 있습니다. 약 {rem_str} 후 다시 신고할 수 있습니다.")
                else:
                    st.error(f"신고 접수 실패 (HTTP {resp.status_code})")
                return
            except Exception:
                pass

        # API 오프라인 시 로컬 SQLite 직접 저장 폴백
        result = BugReportStore().submit_report(
            reporter_id="local-streamlit-user",
            category=payload["category"],
            description=payload["description"],
            question=payload["question"],
        )
        if result.get("accepted"):
            st.success(f"로컬 접수 완료 (#{result.get('report_id')}). 제보 감사합니다.")
        else:
            rem_str = _format_remaining(result.get("remaining_seconds", 0))
            st.warning(f"최근 신고 이력이 있습니다. 약 {rem_str} 후 다시 신고할 수 있습니다.")
