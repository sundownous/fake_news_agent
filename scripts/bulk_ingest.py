import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore
from src.retrieval.schema import prepare_and_validate_record

CHROMA_DIR = Path("data/chroma_db")
STATS_PATH = Path("data/kb_stats.json")
COLLECTION_NAME = "gov_factcheck_kb"
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"


def load_tier0_dir(tier0_dir: Path) -> List[Dict[str, Any]]:
    if not tier0_dir.exists():
        return []
    records: List[Dict[str, Any]] = []
    for jsonl_path in sorted(tier0_dir.glob("*.jsonl")):
        file_count = 0
        default_cat = jsonl_path.stem
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                rec, _ = prepare_and_validate_record(
                    source=raw.get("source", "공식 사료"),
                    topic=raw.get("topic", ""),
                    text=raw.get("text", ""),
                    url=raw.get("url", ""),
                    source_tier=int(raw.get("source_tier", 0)),
                    category=raw.get("category", default_cat),
                    published_at=raw.get("published_at"),
                    primary_sources=raw.get("primary_sources"),
                )
                if rec:
                    records.append(rec)
                    file_count += 1
        print(f"[Tier 0 로드] {jsonl_path.name}: {file_count}건")
    return records


def load_csv_records(path: Path, default_tier: int = 1, default_category: str = "gov_official") -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    records: List[Dict[str, Any]] = []
    rejected = 0
    for _, row in df.iterrows():
        rec, _ = prepare_and_validate_record(
            source=row.get("source", "공공기관"),
            topic=row.get("topic", ""),
            text=row.get("text", ""),
            url=row.get("url", ""),
            source_tier=int(row.get("source_tier", default_tier)) if "source_tier" in df.columns and pd.notna(row.get("source_tier")) else default_tier,
            category=str(row.get("category", default_category)) if "category" in df.columns and pd.notna(row.get("category")) else default_category,
            published_at=row.get("published_at") if "published_at" in df.columns and pd.notna(row.get("published_at")) else None,
            doc_text=row.get("doc_text") if "doc_text" in df.columns and pd.notna(row.get("doc_text")) else None,
        )
        if rec:
            records.append(rec)
        else:
            rejected += 1
    print(f"[CSV 로드] {path}: 유효 {len(records)}건 / Quality Gate 탈락 {rejected}건")
    return records


def load_extra_jsonl(path: Path, default_tier: int = 2, default_category: str = "news") -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    rejected = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rec, _ = prepare_and_validate_record(
                source=raw.get("source", "언론·외부"),
                topic=raw.get("topic", ""),
                text=raw.get("text", ""),
                url=raw.get("url", ""),
                source_tier=int(raw.get("source_tier", default_tier)),
                category=raw.get("category", default_category),
                published_at=raw.get("published_at"),
                primary_sources=raw.get("primary_sources"),
                doc_text=raw.get("doc_text"),
                ttl_days=raw.get("ttl_days"),
            )
            if rec:
                records.append(rec)
            else:
                rejected += 1
    print(f"[JSONL 로드] {path}: 유효 {len(records)}건 / Quality Gate 탈락 {rejected}건")
    return records


def ingest_records(
    records: List[Dict[str, Any]],
    chroma_dir: Path = CHROMA_DIR,
    fts_db_path: Path = DEFAULT_FTS_DB,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = 64,
    device: str = "auto",
    reset: bool = False,
) -> Dict[str, Any]:
    if reset:
        if chroma_dir.exists():
            shutil.rmtree(chroma_dir)
        if fts_db_path.exists():
            fts_db_path.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(fts_db_path) + suffix)
            if sidecar.exists():
                sidecar.unlink()
        print("[초기화 완료] 기존 ChromaDB 및 FTS5 인덱스를 초기화했습니다.")

    fts_store = SQLiteFTSStore(fts_db_path)

    unique_map: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        unique_map.setdefault(rec["doc_hash"], rec)
    deduped = list(unique_map.values())

    existing_hashes = fts_store.get_existing_hashes([r["doc_hash"] for r in deduped])
    new_records = [r for r in deduped if r["doc_hash"] not in existing_hashes]
    skipped = len(records) - len(new_records)
    print(f"[중복 검사] 입력 {len(records)}건 중 신규 적재 대상 {len(new_records)}건 (중복/기적재 스킵 {skipped}건)")

    if not new_records:
        stats = fts_store.get_stats()
        STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"inserted": 0, "skipped": skipped, "stats": stats}

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    print(f"[임베딩 모델 로드] {model_name} (device={resolved_device}, batch_size={batch_size})")
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": resolved_device},
        encode_kwargs={"batch_size": batch_size, "normalize_embeddings": True},
    )

    chroma_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
        collection_name=collection_name,
    )

    t0 = time.perf_counter()
    total = len(new_records)
    inserted_total = 0

    for start in range(0, total, batch_size):
        batch = new_records[start : start + batch_size]
        lc_docs = []
        ids = []
        for rec in batch:
            ids.append(rec["doc_id"])
            lc_docs.append(
                Document(
                    page_content=rec["content"],
                    metadata={
                        "doc_id": rec["doc_id"],
                        "doc_hash": rec["doc_hash"],
                        "source": rec["source"],
                        "topic": rec["topic"],
                        "category": rec["category"],
                        "url": rec["url"],
                        "source_tier": int(rec["source_tier"]),
                        "trust_weight": float(rec["trust_weight"]),
                        "primary_sources_json": rec["primary_sources_json"],
                        "published_at": rec["published_at"],
                        "ingested_at": rec["ingested_at"],
                        "expire_at": rec["expire_at"],
                    },
                )
            )
        vectorstore.add_documents(documents=lc_docs, ids=ids)
        inserted_total += fts_store.upsert_batch(batch)

        done = min(start + batch_size, total)
        if done % (batch_size * 5) == 0 or done == total:
            elapsed = time.perf_counter() - t0
            speed = done / max(elapsed, 0.001)
            print(f"적재 진행: {done:,} / {total:,} ({elapsed:.1f}초, {speed:.1f} docs/s)")

    stats = fts_store.get_stats()
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed_total = time.perf_counter() - t0
    print(f"[완료] 신규 {inserted_total:,}건 적재 ({elapsed_total:.1f}초) | 전체 DB 규모: {stats['total']:,}건")
    print(f"[Tier별 현황] {json.dumps(stats['tiers'], ensure_ascii=False)}")
    print(f"[분야별 현황] {json.dumps(stats['categories'], ensure_ascii=False)}")
    return {"inserted": inserted_total, "skipped": skipped, "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="10만 건 대응 하이브리드 KB 대량 적재기 (ChromaDB + SQLite FTS5)")
    parser.add_argument("--tier0-dir", type=str, default="data/tier0")
    parser.add_argument("--csv-path", type=str, default="data/processed/kb_clean.csv")
    parser.add_argument("--extra-jsonl", type=str, default="", help="추가 대량 적재 JSONL 경로 (선택)")
    parser.add_argument("--extra-tier", type=int, default=2)
    parser.add_argument("--extra-category", type=str, default="news")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--reset", action="store_true", help="기존 ChromaDB·FTS5 초기화 후 재구축")
    args = parser.parse_args()

    all_records: List[Dict[str, Any]] = []
    all_records.extend(load_tier0_dir(Path(args.tier0_dir)))
    all_records.extend(load_csv_records(Path(args.csv_path), default_tier=1))
    if args.extra_jsonl:
        all_records.extend(
            load_extra_jsonl(
                Path(args.extra_jsonl),
                default_tier=args.extra_tier,
                default_category=args.extra_category,
            )
        )

    ingest_records(
        records=all_records,
        batch_size=args.batch_size,
        device=args.device,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
