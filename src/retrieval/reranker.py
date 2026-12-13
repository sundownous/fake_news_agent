import math
import os
import time
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import torch
from sentence_transformers import CrossEncoder

# CPU 환경(Docker/로컬)에서도 0.2~0.5초 내로 동작하는 경량 다국어 Cross-Encoder 기본값
# GPU 여유가 있으면 환경변수 RERANKER_MODEL=BAAI/bge-reranker-v2-m3 등으로 교체 가능
DEFAULT_RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-float(x)))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


@lru_cache(maxsize=1)
def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(model_name, device=device, max_length=256)


def rerank_documents(
    query: str,
    docs: List[Dict[str, Any]],
    top_k: int = 5,
    route_type: str = "FACTUAL_CLAIM",
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Hybrid Search 후보 문서를 Cross-Encoder로 정밀 재정렬합니다.
    최종 점수 = sigmoid(raw_logit) * trust_weight * route_boost
    """
    if not docs:
        return [], {"rerank_ms": 0.0, "rerank_candidates": 0, "rerank_enabled": True}

    t0 = time.perf_counter()
    try:
        model = get_reranker(model_name)
        pairs = [
            (query, f"{d.get('topic', '')} {d.get('content', '')}"[:500])
            for d in docs
        ]
        raw_scores = model.predict(pairs)

        scored_docs: List[Dict[str, Any]] = []
        for doc, raw_s in zip(docs, raw_scores):
            norm_s = _sigmoid(float(raw_s))
            tier = int(doc.get("source_tier", 1))
            trust_w = float(doc.get("trust_weight", 1.0))
            route_boost = 1.25 if (route_type == "HISTORICAL_OR_LEGAL" and tier == 0) else 1.0

            item = dict(doc)
            item["rerank_raw"] = round(float(raw_s), 4)
            item["rerank_prob"] = round(norm_s, 4)
            item["rerank_score"] = round(norm_s * trust_w * route_boost, 4)
            scored_docs.append(item)

        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scored_docs[:top_k], {
            "rerank_ms": round(elapsed_ms, 2),
            "rerank_candidates": len(docs),
            "rerank_enabled": True,
            "reranker_model": model_name,
        }
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return docs[:top_k], {
            "rerank_ms": round(elapsed_ms, 2),
            "rerank_candidates": len(docs),
            "rerank_enabled": False,
            "rerank_error": str(e),
        }
