from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.utils.bug_report_store import BugReportStore

router = APIRouter(prefix="/bug-report", tags=["bug-report"])


def get_bug_store() -> BugReportStore:
    return BugReportStore()


def _resolve_reporter_id(request: Request, explicit_id: Optional[str] = None) -> str:
    if explicit_id and explicit_id.strip():
        return explicit_id.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "anonymous"


class BugReportRequest(BaseModel):
    category: str = Field(default="판정 오류", max_length=50)
    question: str = Field(default="", max_length=500)
    description: str = Field(..., min_length=5, max_length=2000)
    reporter_id: Optional[str] = Field(default=None, max_length=128)


@router.get("/status")
def bug_report_status(request: Request, reporter_id: Optional[str] = None) -> Dict[str, Any]:
    store = get_bug_store()
    rid = _resolve_reporter_id(request, reporter_id)
    cooldown_hours = float(os.getenv("BUG_REPORT_COOLDOWN_HOURS", "24"))
    allowed, remaining_sec, next_allowed = store.check_cooldown(
        reporter_id=rid,
        cooldown_hours=cooldown_hours,
    )
    return {
        "allowed": allowed,
        "remaining_seconds": remaining_sec,
        "next_allowed_at": next_allowed,
        "cooldown_hours": cooldown_hours,
    }


@router.post("")
def submit_bug_report(payload: BugReportRequest, request: Request) -> Dict[str, Any]:
    store = get_bug_store()
    rid = _resolve_reporter_id(request, payload.reporter_id)
    cooldown_hours = float(os.getenv("BUG_REPORT_COOLDOWN_HOURS", "24"))
    result = store.submit_report(
        reporter_id=rid,
        category=payload.category,
        description=payload.description,
        question=payload.question,
        cooldown_hours=cooldown_hours,
    )
    if not result.get("accepted"):
        raise HTTPException(
            status_code=429,
            detail={
                "message": result.get("message"),
                "remaining_seconds": result.get("remaining_seconds", 0),
                "next_allowed_at": result.get("next_allowed_at"),
            },
        )
    return result
