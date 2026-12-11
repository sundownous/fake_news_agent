import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore
from src.retrieval.schema import get_trust_weight

CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "gov_factcheck_kb"
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"


@lru_cache(maxsize=1)
def get_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore(
    persist_dir: str = str(CHROMA_DIR),
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=get_embeddings(),
        collection_name=collection_name,
    )


@lru_cache(maxsize=1)
def get_fts_store(db_path: str = str(DEFAULT_FTS_DB)) -> SQLiteFTSStore:
    return SQLiteFTSStore(Path(db_path))


def _parse_primary_sources(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x]
        except json.JSONDecodeError:
            return [x.strip() for x in raw.split("|") if x.strip()]
    return []


def hybrid_search(
    query: str,
    k: int = 5,
    route_type: str = "FACTUAL_CLAIM",
    dense_k: int = 20,
    sparse_k: int = 20,
    rrf_k: int = 60,
    dense_weight: float = 0.55,
    sparse_weight: float = 0.45,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.perf_counter()

    t_dense_start = time.perf_counter()
    vectorstore = get_vectorstore()
    dense_docs = vectorstore.similarity_search_with_score(query, k=dense_k)
    dense_ms = (time.perf_counter() - t_dense_start) * 1000.0

    t_sparse_start = time.perf_counter()
    fts_store = get_fts_store()
    sparse_docs = fts_store.search_bm25(query, k=sparse_k)
    sparse_ms = (time.perf_counter() - t_sparse_start) * 1000.0

    merged: Dict[str, Dict[str, Any]] = {}

    for rank, (doc, _) in enumerate(dense_docs, start=1):
        meta = doc.metadata or {}
        doc_id = str(meta.get("doc_id") or f"dense_{rank}_{hash(doc.page_content)}")
        tier = int(meta.get("source_tier", 1))
        weight = float(meta.get("trust_weight", get_trust_weight(tier)))
        item = merged.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "source": str(meta.get("source", "미상")),
                "topic": str(meta.get("topic", "")),
                "category": str(meta.get("category", "general")),
                "content": doc.page_content,
                "url": str(meta.get("url", "")),
                "source_tier": tier,
                "trust_weight": weight,
                "primary_sources": _parse_primary_sources(meta.get("primary_sources_json")),
                "published_at": str(meta.get("published_at", "")),
                "is_unverified_sns": tier == 3,
                "rrf_score": 0.0,
                "matched_by": set(),
            },
        )
        item["rrf_score"] += dense_weight / (rrf_k + rank)
        item["matched_by"].add("dense")

    for rank, sdoc in enumerate(sparse_docs, start=1):
        doc_id = sdoc["doc_id"]
        tier = int(sdoc["source_tier"])
        weight = float(sdoc["trust_weight"])
        item = merged.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "source": sdoc["source"],
                "topic": sdoc["topic"],
                "category": sdoc.get("category", "general"),
                "content": sdoc["content"],
                "url": sdoc["url"],
                "source_tier": tier,
                "trust_weight": weight,
                "primary_sources": sdoc.get("primary_sources") or [],
                "published_at": sdoc.get("published_at", ""),
                "is_unverified_sns": tier == 3,
                "rrf_score": 0.0,
                "matched_by": set(),
            },
        )
        item["rrf_score"] += sparse_weight / (rrf_k + rank)
        item["matched_by"].add("bm25")

    ranked: List[Dict[str, Any]] = []
    for item in merged.values():
        route_boost = 1.35 if (route_type == "HISTORICAL_OR_LEGAL" and item["source_tier"] == 0) else 1.0
        final_score = item["rrf_score"] * item["trust_weight"] * route_boost
        item["hybrid_score"] = round(final_score, 6)
        item["matched_by"] = "+".join(sorted(item["matched_by"]))
        ranked.append(item)

    ranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
    top_docs = ranked[:k]

    total_ms = (time.perf_counter() - t0) * 1000.0
    metrics = {
        "total_ms": round(total_ms, 2),
        "dense_ms": round(dense_ms, 2),
        "sparse_ms": round(sparse_ms, 2),
        "candidates": len(merged),
        "returned": len(top_docs),
    }
    return top_docs, metrics
