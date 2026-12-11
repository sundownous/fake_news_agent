import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

from src.retrieval.schema import (
    TIER_CONFIG,
    build_fts_match_query,
    tokenize_korean_for_fts,
)

KST = timezone(timedelta(hours=9))
DEFAULT_FTS_DB = Path("data/fts_index.db")


class SQLiteFTSStore:
    """10만 건 규모 대응 디스크 기반 SQLite FTS5(BM25) + 증분 Upsert + TTL 저장소"""

    def __init__(self, db_path: Path = DEFAULT_FTS_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS docs_meta (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT UNIQUE NOT NULL,
                    doc_hash TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    url TEXT NOT NULL,
                    source_tier INTEGER NOT NULL,
                    trust_weight REAL NOT NULL,
                    primary_sources_json TEXT NOT NULL DEFAULT '[]',
                    published_at TEXT NOT NULL DEFAULT '',
                    ingested_at TEXT NOT NULL DEFAULT '',
                    expire_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_docs_tier ON docs_meta(source_tier);
                CREATE INDEX IF NOT EXISTS idx_docs_category ON docs_meta(category);
                CREATE INDEX IF NOT EXISTS idx_docs_expire ON docs_meta(expire_at);

                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    content_tokens,
                    tokenize='unicode61'
                );
                """
            )

    def get_existing_hashes(self, hashes: Sequence[str]) -> Set[str]:
        if not hashes:
            return set()
        found: Set[str] = set()
        chunk_size = 500
        with self._connect() as conn:
            for i in range(0, len(hashes), chunk_size):
                chunk = list(hashes[i : i + chunk_size])
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT doc_hash FROM docs_meta WHERE doc_hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    found.add(r["doc_hash"])
        return found

    def upsert_batch(self, records: Sequence[Dict[str, Any]]) -> int:
        if not records:
            return 0
        inserted = 0
        with self._connect() as conn:
            cur = conn.cursor()
            for rec in records:
                existing = cur.execute(
                    "SELECT id FROM docs_meta WHERE doc_hash = ? OR doc_id = ?",
                    (rec["doc_hash"], rec["doc_id"]),
                ).fetchone()
                if existing:
                    continue

                cur.execute(
                    """
                    INSERT INTO docs_meta (
                        doc_id, doc_hash, source, topic, category, content, url,
                        source_tier, trust_weight, primary_sources_json,
                        published_at, ingested_at, expire_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["doc_id"],
                        rec["doc_hash"],
                        rec["source"],
                        rec["topic"],
                        rec.get("category", "general"),
                        rec["content"],
                        rec["url"],
                        int(rec["source_tier"]),
                        float(rec["trust_weight"]),
                        rec.get("primary_sources_json", "[]"),
                        rec.get("published_at", ""),
                        rec.get("ingested_at", ""),
                        rec.get("expire_at", ""),
                    ),
                )
                rowid = cur.lastrowid
                ps_text = " ".join(rec.get("primary_sources") or [])
                raw_index_text = f"{rec['source']} {rec['topic']} {ps_text} {rec['content']}"
                tokens = tokenize_korean_for_fts(raw_index_text)
                cur.execute(
                    "INSERT INTO docs_fts(rowid, content_tokens) VALUES (?, ?)",
                    (rowid, tokens),
                )
                inserted += 1
            conn.commit()
        return inserted

    def search_bm25(
        self,
        query: str,
        k: int = 20,
        max_tier: int = 3,
    ) -> List[Dict[str, Any]]:
        fts_query = build_fts_match_query(query)
        if not fts_query:
            return []

        now_iso = datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
        sql = """
            SELECT
                m.doc_id, m.source, m.topic, m.category, m.content, m.url,
                m.source_tier, m.trust_weight, m.primary_sources_json,
                m.published_at, m.ingested_at, m.expire_at,
                bm25(docs_fts) AS bm25_score
            FROM docs_fts
            JOIN docs_meta m ON m.id = docs_fts.rowid
            WHERE docs_fts MATCH ?
              AND m.source_tier <= ?
              AND (m.expire_at = '' OR m.expire_at > ?)
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        with self._connect() as conn:
            try:
                rows = conn.execute(sql, (fts_query, int(max_tier), now_iso, int(k))).fetchall()
            except sqlite3.OperationalError:
                return []

        results: List[Dict[str, Any]] = []
        for rank, r in enumerate(rows, start=1):
            try:
                ps_list = json.loads(r["primary_sources_json"] or "[]")
            except json.JSONDecodeError:
                ps_list = []
            results.append(
                {
                    "doc_id": r["doc_id"],
                    "source": r["source"],
                    "topic": r["topic"],
                    "category": r["category"],
                    "content": r["content"],
                    "url": r["url"],
                    "source_tier": int(r["source_tier"]),
                    "trust_weight": float(r["trust_weight"]),
                    "primary_sources": ps_list,
                    "published_at": r["published_at"],
                    "expire_at": r["expire_at"],
                    "bm25_rank": rank,
                    "bm25_score": float(r["bm25_score"]),
                }
            )
        return results

    def prune_expired(self) -> List[str]:
        now_iso = datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, doc_id FROM docs_meta WHERE expire_at != '' AND expire_at <= ?",
                (now_iso,),
            ).fetchall()
            if not rows:
                return []
            ids = [r["id"] for r in rows]
            doc_ids = [r["doc_id"] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM docs_fts WHERE rowid IN ({placeholders})", ids)
            conn.execute(f"DELETE FROM docs_meta WHERE id IN ({placeholders})", ids)
            conn.commit()
            return doc_ids

    def get_stats(self) -> Dict[str, Any]:
        counts = {f"tier_{t}": 0 for t in TIER_CONFIG}
        categories: Dict[str, int] = {}
        total = 0
        last_updated = ""
        if not self.db_path.exists():
            return {"total": 0, "tiers": counts, "categories": categories, "last_updated": ""}

        with self._connect() as conn:
            for r in conn.execute("SELECT source_tier, COUNT(*) AS cnt FROM docs_meta GROUP BY source_tier"):
                counts[f"tier_{int(r['source_tier'])}"] = int(r["cnt"])
                total += int(r["cnt"])
            for r in conn.execute("SELECT category, COUNT(*) AS cnt FROM docs_meta GROUP BY category"):
                categories[str(r["category"])] = int(r["cnt"])
            row_ts = conn.execute("SELECT MAX(ingested_at) AS last_ts FROM docs_meta").fetchone()
            if row_ts and row_ts["last_ts"]:
                last_updated = str(row_ts["last_ts"])

        return {
            "total": total,
            "tiers": counts,
            "categories": categories,
            "last_updated": last_updated,
        }
