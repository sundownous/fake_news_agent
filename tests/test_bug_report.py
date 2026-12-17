from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import bug_report_router as br_router
from src.api import main as api_main
from src.utils.bug_report_store import BugReportStore

client = TestClient(api_main.app)


def test_bug_report_store_cooldown_blocks_duplicate_and_allows_zero(tmp_path):
    store = BugReportStore(db_path=tmp_path / "bugs.db")

    first = store.submit_report(
        reporter_id="127.0.0.1",
        category="판정 오류",
        description="독도 관련 테스트 버그 신고입니다.",
        question="독도는 한국땅인가?",
        cooldown_hours=24,
    )
    assert first["accepted"] is True
    assert first["report_id"] == 1

    second = store.submit_report(
        reporter_id="127.0.0.1",
        category="판정 오류",
        description="중복 매크로 신고 테스트입니다.",
        cooldown_hours=24,
    )
    assert second["accepted"] is False
    assert second["remaining_seconds"] > 0

    # 쿨다운 0시간 설정 시 즉시 재신고 허용
    third = store.submit_report(
        reporter_id="127.0.0.1",
        category="기타",
        description="쿨다운 0시간 테스트 신고입니다.",
        cooldown_hours=0,
    )
    assert third["accepted"] is True
    assert len(store.list_recent(limit=10)) == 2


def test_bug_report_api_returns_429_within_cooldown(tmp_path, monkeypatch):
    test_store = BugReportStore(db_path=tmp_path / "api_bugs.db")
    monkeypatch.setattr(br_router, "get_bug_store", lambda: test_store)
    monkeypatch.setenv("BUG_REPORT_COOLDOWN_HOURS", "24")

    payload = {
        "category": "UI/화면 버그",
        "question": "테스트 질문",
        "description": "버튼이 겹쳐 보이는 화면 오류입니다.",
        "reporter_id": "test-client-1",
    }

    r1 = client.post("/bug-report", json=payload)
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    r2 = client.post("/bug-report", json=payload)
    assert r2.status_code == 429
    assert r2.json()["detail"]["remaining_seconds"] > 0

    status_resp = client.get("/bug-report/status", params={"reporter_id": "test-client-1"})
    assert status_resp.status_code == 200
    assert status_resp.json()["allowed"] is False
