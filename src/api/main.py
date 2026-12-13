import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.factcheck_agent import run_factcheck_agent
from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore

STATS_JSON_PATH = Path("data/kb_stats.json")

app = FastAPI(
    title="공공·공신력 사료 기반 가짜뉴스 팩트체크 API",
    description=(
        "입력 정규화, 중립 발화 라우터, KLUE-RoBERTa, Hybrid Search(ChromaDB+FTS5), "
        "Cross-Encoder Reranker, 실시간 웹 검색 Fallback 및 LangGraph 자가 교정 팩트체크 REST API"
    ),
    version="2.1.0-phase3",
)


class FactCheckRequest(BaseModel):
    question: str = Field(..., min_length=2, description="팩트체크할 뉴스 제목, 주장 또는 질문")


class ClassifierResult(BaseModel):
    pred_label: str
    real_prob: float
    fake_prob: float


class SourceItem(BaseModel):
    source: str
    topic: str
    content: str
    url: str
    source_tier: int = 1
    trust_weight: float = 1.0
    category: str = "general"
    published_at: str = ""
    primary_sources: List[str] = []
    is_unverified_sns: bool = False
    matched_by: str = ""
    hybrid_score: float = 0.0
    rerank_prob: Optional[float] = None
    rerank_score: Optional[float] = None


class FactCheckResponse(BaseModel):
    question: str
    normalized_query: str = ""
    route_type: str = "FACTUAL_CLAIM"
    factual_claim: str = ""
    subjective_part: str = ""
    time_scope: str = "general"
    search_metrics: Optional[Dict[str, Any]] = None
    answer: str
    classifier: Optional[ClassifierResult] = None
    sources: List[SourceItem] = []
    used_web_fallback: bool = False
    hallucination_passed: bool = True
    evidence_grade: str = ""
    top_rerank_prob: float = 0.0
    agent_trace: List[Dict[str, Any]] = []


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.1.0-phase3",
        "service": "fake-news-factcheck-api",
        "classifier_model": "models/roberta_fakenews",
        "vector_db": "data/chroma_db",
        "fts_db": str(DEFAULT_FTS_DB),
        "agent_engine": "langgraph-self-correction",
    }


@app.get("/kb/stats")
def kb_stats() -> Dict[str, Any]:
    try:
        if DEFAULT_FTS_DB.exists():
            return SQLiteFTSStore(DEFAULT_FTS_DB).get_stats()
    except Exception:
        pass
    if STATS_JSON_PATH.exists():
        try:
            return json.loads(STATS_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "total": 0,
        "tiers": {"tier_0": 0, "tier_1": 0, "tier_2": 0, "tier_3": 0},
        "categories": {},
        "last_updated": "",
    }


@app.post("/factcheck", response_model=FactCheckResponse)
def factcheck_endpoint(req: FactCheckRequest) -> FactCheckResponse:
    query = req.question.strip()
    if not query:
        raise HTTPException(status_code=400, detail="질문 내용이 비어 있습니다.")

    try:
        result = run_factcheck_agent(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"팩트체크 처리 중 오류 발생: {e}")

    cls_raw = result.get("classifier")
    cls_obj = ClassifierResult(**cls_raw) if cls_raw else None

    src_objs: List[SourceItem] = []
    for s in result.get("sources") or []:
        src_objs.append(
            SourceItem(
                source=s.get("source", "미상"),
                topic=s.get("topic", ""),
                content=s.get("content", ""),
                url=s.get("url", ""),
                source_tier=int(s.get("source_tier", 1)),
                trust_weight=float(s.get("trust_weight", 1.0)),
                category=str(s.get("category", "general")),
                published_at=str(s.get("published_at", "")),
                primary_sources=list(s.get("primary_sources") or []),
                is_unverified_sns=bool(s.get("is_unverified_sns", False)),
                matched_by=str(s.get("matched_by", "")),
                hybrid_score=float(s.get("hybrid_score", 0.0)),
                rerank_prob=s.get("rerank_prob"),
                rerank_score=s.get("rerank_score"),
            )
        )

    return FactCheckResponse(
        question=query,
        normalized_query=result.get("normalized_query", ""),
        route_type=result.get("route_type", "FACTUAL_CLAIM"),
        factual_claim=result.get("factual_claim", ""),
        subjective_part=result.get("subjective_part", ""),
        time_scope=result.get("time_scope", "general"),
        search_metrics=result.get("search_metrics"),
        answer=result.get("answer", ""),
        classifier=cls_obj,
        sources=src_objs,
        used_web_fallback=bool(result.get("used_web_fallback", False)),
        hallucination_passed=bool(result.get("hallucination_passed", True)),
        evidence_grade=str(result.get("evidence_grade", "")),
        top_rerank_prob=float(result.get("top_rerank_prob", 0.0)),
        agent_trace=list(result.get("agent_trace") or []),
    )
