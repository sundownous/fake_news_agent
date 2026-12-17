from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KST = timezone(timedelta(hours=9))
DEFAULT_BUG_DB = Path("data/bug_reports.db")
DEFAULT_COOLDOWN_HOURS = float(os.getenv("BUG_REPORT_COOLDOWN_HOURS", "24"))


def _hash_reporter(reporter_id: str) -> str:
    raw = (reporter_id or "anonymous").strip().encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class BugReportStore:
    def __init__(self, db_path: Path = DEFAULT_BUG_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bug_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reporter_hash TEXT NOT NULL,
                    category TEXT NOT NULL,
                    question TEXT DEFAULT '',
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bug_reporter_time ON bug_reports (reporter_hash, created_at DESC)"
            )

    def check_cooldown(
        self,
        reporter_id: str,
        cooldown_hours: Optional[float] = None,
    ) -> Tuple[bool, int, Optional[str]]:
        """
        신고 가능 여부를 확인합니다.
        반환: (신고 가능 여부, 남은 대기 시간(초), 다음 신고 가능 시각 ISO 문자열)
        """
        hours = DEFAULT_COOLDOWN_HOURS if cooldown_hours is None else float(cooldown_hours)
        if hours <= 0:
            return True, 0, None

        r_hash = _hash_reporter(reporter_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT created_at FROM bug_reports WHERE reporter_hash = ? ORDER BY created_at DESC LIMIT 1",
                (r_hash,),
            ).fetchone()

        if not row:
            return True, 0, None

        last_dt = datetime.fromisoformat(row["created_at"])
        next_allowed = last_dt + timedelta(hours=hours)
        now = datetime.now(KST)
        if now < next_allowed:
            remaining_sec = max(1, int((next_allowed - now).total_seconds()))
            return False, remaining_sec, next_allowed.isoformat()
        return True, 0, None

    def submit_report(
        self,
        reporter_id: str,
        category: str,
        description: str,
        question: str = "",
        cooldown_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        allowed, remaining_sec, next_allowed = self.check_cooldown(
            reporter_id=reporter_id,
            cooldown_hours=cooldown_hours,
        )
        if not allowed:
            return {
                "accepted": False,
                "remaining_seconds": remaining_sec,
                "next_allowed_at": next_allowed,
                "message": "이미 최근에 버그를 신고하셨습니다. 쿨다운 종료 후 다시 시도해 주세요.",
            }

        now_iso = datetime.now(KST).isoformat()
        r_hash = _hash_reporter(reporter_id)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bug_reports (reporter_hash, category, question, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    r_hash,
                    (category or "기타").strip(),
                    (question or "").strip(),
                    description.strip(),
                    now_iso,
                ),
            )
            report_id = cur.lastrowid

        return {
            "accepted": True,
            "report_id": report_id,
            "created_at": now_iso,
            "cooldown_hours": DEFAULT_COOLDOWN_HOURS if cooldown_hours is None else float(cooldown_hours),
            "message": "버그 신고가 정상 접수되었습니다.",
        }

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, question, description, created_at
                FROM bug_reports
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]
