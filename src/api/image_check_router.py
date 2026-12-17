from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.vision.image_detector import analyze_image_bytes

router = APIRouter(prefix="/image-check", tags=["image-check"])

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15MB
ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def run_image_check(image_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    return analyze_image_bytes(image_bytes=image_bytes, filename=filename)


@router.post("")
async def check_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    fname = (file.filename or "").strip()
    if fname and not fname.lower().endswith(ALLOWED_EXTS):
        raise HTTPException(status_code=400, detail="지원하지 않는 이미지 형식입니다. (jpg, jpeg, png, webp만 가능)")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="이미지 크기는 최대 15MB까지 지원합니다.")

    try:
        return run_image_check(raw_bytes, filename=fname)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"이미지 분석 중 오류가 발생했습니다: {e}")
