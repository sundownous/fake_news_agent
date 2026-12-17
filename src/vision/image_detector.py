from __future__ import annotations

import io
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import ExifTags, Image

DEFAULT_MODEL_ID = os.getenv("IMAGE_DETECTOR_MODEL", "umm-maybe/AI-image-detector")

_AI_META_KEYWORDS = (
    "stable diffusion",
    "comfyui",
    "midjourney",
    "dall-e",
    "dalle",
    "novelai",
    "invokeai",
    "automatic1111",
    "adobe firefly",
    "generative fill",
    "ai generated",
    "c2pa",
)

_EDIT_SOFTWARE_KEYWORDS = (
    "photoshop",
    "lightroom",
    "gimp",
    "snapseed",
    "facetune",
    "snow",
    "meitu",
    "picsart",
    "canva",
    "affinity photo",
    "pixelmator",
)

_VERDICT_LABELS = {
    "AI_GENERATED": "AI 생성 사진 의심",
    "AI_EDITED": "AI 수정·편집 의심",
    "REAL_PHOTO": "일반 촬영 사진",
}

_PIPELINE = None


def _get_classifier():
    global _PIPELINE
    if _PIPELINE is None:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        _PIPELINE = pipeline(
            "image-classification",
            model=DEFAULT_MODEL_ID,
            device=device,
        )
    return _PIPELINE


def extract_image_metadata(img: Image.Image) -> Dict[str, Any]:
    info_dict: Dict[str, str] = {}
    for k, v in (img.info or {}).items():
        if isinstance(v, (str, int, float)):
            info_dict[str(k)] = str(v)[:300]

    exif_dict: Dict[str, str] = {}
    try:
        raw_exif = img.getexif()
        if raw_exif:
            for tag_id, val in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_dict[str(tag_name)] = str(val)[:200]
    except Exception:
        pass

    combined_text = " ".join(
        [f"{k} {v}" for k, v in info_dict.items()] + [f"{k} {v}" for k, v in exif_dict.items()]
    ).lower()

    has_camera_exif = any(k in exif_dict for k in ("Make", "Model", "LensModel", "DateTimeOriginal"))
    software = exif_dict.get("Software") or info_dict.get("Software") or ""
    ai_hits = [kw for kw in _AI_META_KEYWORDS if kw in combined_text]
    if any(k in info_dict for k in ("parameters", "prompt", "workflow")):
        if "sd_png_chunk" not in ai_hits:
            ai_hits.append("sd_png_chunk")

    edit_hits = [kw for kw in _EDIT_SOFTWARE_KEYWORDS if kw in combined_text]

    return {
        "format": img.format or "UNKNOWN",
        "width": img.width,
        "height": img.height,
        "has_camera_exif": has_camera_exif,
        "camera_model": exif_dict.get("Model", ""),
        "software": software,
        "ai_meta_hits": ai_hits,
        "edit_software_hits": edit_hits,
    }


def _parse_model_scores(outputs: List[Dict[str, Any]]) -> Tuple[float, float]:
    ai_prob = 0.0
    human_prob = 0.0
    for item in outputs or []:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))
        if any(k in label for k in ("artificial", "ai", "fake", "generated")):
            ai_prob = max(ai_prob, score)
        elif any(k in label for k in ("human", "real", "natural")):
            human_prob = max(human_prob, score)

    if ai_prob == 0.0 and human_prob > 0.0:
        ai_prob = max(0.0, 1.0 - human_prob)
    elif human_prob == 0.0 and ai_prob > 0.0:
        human_prob = max(0.0, 1.0 - ai_prob)
    return round(ai_prob, 4), round(human_prob, 4)


def analyze_image_bytes(
    image_bytes: bytes,
    filename: str = "",
    classifier_fn: Optional[Callable[[Image.Image], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        meta = extract_image_metadata(raw_img)
        rgb_img = raw_img.convert("RGB")

    clf = classifier_fn or _get_classifier()
    raw_outputs = clf(rgb_img)
    ai_prob, human_prob = _parse_model_scores(raw_outputs)

    reasons: List[str] = []
    if meta["ai_meta_hits"]:
        verdict_code = "AI_GENERATED"
        reasons.append(f"AI 생성기 메타데이터 흔적 감지 ({', '.join(meta['ai_meta_hits'])})")
    elif ai_prob >= 0.75:
        verdict_code = "AI_GENERATED"
        reasons.append(f"ViT 판별 모델의 AI 생성 확률이 높음 ({ai_prob * 100:.1f}%)")
    elif (meta["has_camera_exif"] and meta["edit_software_hits"]) or (0.35 <= ai_prob < 0.75):
        verdict_code = "AI_EDITED"
        if meta["edit_software_hits"]:
            reasons.append(f"편집 소프트웨어 메타데이터 감지 ({', '.join(meta['edit_software_hits'])})")
        if 0.35 <= ai_prob < 0.75:
            reasons.append(f"AI 생성 확률이 경계 구간({ai_prob * 100:.1f}%)으로 부분 수정·보정 가능성 존재")
    else:
        verdict_code = "REAL_PHOTO"
        reasons.append(f"AI 생성 확률이 낮음 ({ai_prob * 100:.1f}%)")
        if meta["has_camera_exif"]:
            reasons.append(f"카메라 촬영 EXIF 정보 확인 ({meta['camera_model'] or '기종 기록 있음'})")

    if not meta["has_camera_exif"] and verdict_code == "REAL_PHOTO":
        reasons.append("EXIF 촬영 정보는 없으나(메신저·SNS 재저장 시 삭제 가능) 시각적 AI 흔적이 낮음")

    return {
        "filename": filename,
        "verdict_code": verdict_code,
        "verdict_label": _VERDICT_LABELS[verdict_code],
        "ai_prob": round(ai_prob * 100.0, 2),
        "human_prob": round(human_prob * 100.0, 2),
        "reasons": reasons,
        "metadata": meta,
        "model_name": DEFAULT_MODEL_ID,
    }
