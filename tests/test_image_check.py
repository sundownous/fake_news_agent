from __future__ import annotations

import io
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from src.api import image_check_router as ic_router
from src.api import main as api_main
from src.vision.image_detector import analyze_image_bytes

client = TestClient(api_main.app)


def _make_png_bytes(meta_kv=None) -> bytes:
    img = Image.new("RGB", (64, 64), color=(120, 150, 200))
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in (meta_kv or {}).items():
        pnginfo.add_text(k, v)
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def test_analyze_image_three_classes():
    raw = _make_png_bytes()

    # 1) AI 생성 (고확률)
    res_ai = analyze_image_bytes(
        raw,
        filename="ai.png",
        classifier_fn=lambda _: [{"label": "artificial", "score": 0.92}, {"label": "human", "score": 0.08}],
    )
    assert res_ai["verdict_code"] == "AI_GENERATED"

    # 2) AI 수정·편집 의심 (경계 구간)
    res_edit = analyze_image_bytes(
        raw,
        filename="edit.png",
        classifier_fn=lambda _: [{"label": "artificial", "score": 0.55}, {"label": "human", "score": 0.45}],
    )
    assert res_edit["verdict_code"] == "AI_EDITED"

    # 3) 일반 촬영 사진
    res_real = analyze_image_bytes(
        raw,
        filename="real.png",
        classifier_fn=lambda _: [{"label": "artificial", "score": 0.09}, {"label": "human", "score": 0.91}],
    )
    assert res_real["verdict_code"] == "REAL_PHOTO"

    # 4) PNG 메타데이터에 Stable Diffusion 파라미터 존재 시 즉시 AI 생성 판정
    sd_raw = _make_png_bytes({"parameters": "masterpiece, best quality, Steps: 20"})
    res_meta = analyze_image_bytes(
        sd_raw,
        filename="sd.png",
        classifier_fn=lambda _: [{"label": "artificial", "score": 0.10}, {"label": "human", "score": 0.90}],
    )
    assert res_meta["verdict_code"] == "AI_GENERATED"


def test_image_check_api_upload_and_extension_validation(monkeypatch):
    monkeypatch.setattr(
        ic_router,
        "run_image_check",
        lambda b, filename="": {
            "filename": filename,
            "verdict_code": "REAL_PHOTO",
            "verdict_label": "일반 촬영 사진",
            "ai_prob": 8.5,
            "human_prob": 91.5,
            "reasons": ["테스트 통과"],
            "metadata": {},
            "model_name": "mock",
        },
    )

    png_bytes = _make_png_bytes()
    ok_resp = client.post("/image-check", files={"file": ("sample.png", png_bytes, "image/png")})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["verdict_code"] == "REAL_PHOTO"

    bad_resp = client.post("/image-check", files={"file": ("malware.exe", b"1234", "application/octet-stream")})
    assert bad_resp.status_code == 400
