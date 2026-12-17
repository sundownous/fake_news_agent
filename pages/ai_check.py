from __future__ import annotations

import os

import requests
import streamlit as st

from src.vision.image_detector import analyze_image_bytes

API_BASE_URL = os.getenv("FACTCHECK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI 이미지 판별", page_icon="🖼️", layout="wide")
st.title("🖼️ AI 이미지 진위 판별")
st.caption("사진 파일을 올리면 메타데이터(EXIF/PNG)와 오픈소스 ViT 모델을 결합해 일반 사진 · AI 수정 · AI 생성을 구분합니다.")

uploaded = st.file_uploader(
    "검사할 사진 파일을 드래그하거나 선택하세요 (JPG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded is not None:
    col_img, col_res = st.columns([1, 1.2], gap="large")
    raw_bytes = uploaded.getvalue()

    with col_img:
        st.image(raw_bytes, caption=uploaded.name, use_container_width=True)

    with col_res:
        if st.button("🔍 사진 검사하기", type="primary", use_container_width=True):
            result = None
            with st.spinner("이미지 메타데이터 및 AI 생성 흔적을 분석 중입니다... (최초 1회는 모델 다운로드로 시간이 걸릴 수 있습니다)"):
                try:
                    resp = requests.post(
                        f"{API_BASE_URL}/image-check",
                        files={"file": (uploaded.name, raw_bytes, uploaded.type or "image/jpeg")},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        result = resp.json()
                except Exception:
                    result = None

                if result is None:
                    result = analyze_image_bytes(raw_bytes, filename=uploaded.name)

            code = result.get("verdict_code")
            label = result.get("verdict_label", "판정 완료")
            if code == "AI_GENERATED":
                st.error(f"### 🤖 {label}")
            elif code == "AI_EDITED":
                st.warning(f"### 🪄 {label}")
            else:
                st.success(f"### 📷 {label}")

            m1, m2 = st.columns(2)
            m1.metric("AI 생성 확률", f"{result.get('ai_prob', 0.0):.1f}%")
            m2.metric("일반 사진 확률", f"{result.get('human_prob', 0.0):.1f}%")

            st.subheader("판정 근거")
            for reason in result.get("reasons") or []:
                st.markdown(f"- {reason}")

            with st.expander("메타데이터 상세 보기"):
                st.json(result.get("metadata") or {})
