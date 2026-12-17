import json
from pathlib import Path
from src.api.image_check_router import router as image_check_router
from typing import Any, Dict, List, Optional
from src.api.bug_report_router import router as bug_report_router


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.factcheck_agent import run_factcheck_agent
from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore

STATS_JSON_PATH = Path("data/kb_stats.json")

app = FastAPI(
    title="공공·공신력 사료 기반 가짜뉴스 팩트체크 API",
    description=(
        "입력 정규화, 중립 발화 라우터(원자 주장 분해·극성 중립화), KLUE-RoBERTa, "
        "Hybrid Search(ChromaDB+FTS5), Cross-Encoder Reranker, 실시간 웹·위키 보강, "
        "Pydantic 구조화 출력 및 LangGraph 자가 교정 팩트체크 REST API"
    ),
    version="2.2.0",
)
app.include_router(bug_report_router)
app.include_router(image_check_router)

class FactCheckRequest(BaseModel):
    question: str = Field(..., min_length=2, description="팩트체크할 뉴스 제목, 주장 또는 질문")


class ClassifierResult(BaseModel):
    pred_label: str
    real_prob: float
    fake_prob: float


class ClaimBreakdownResponse(BaseModel):
    claim: str
    verdict: str = "UNVERIFIED"
    explanation: str = ""


class CitedSourceResponse(BaseModel):
    doc_index: int
    source_tier: int = 2
    source: str = "미상"
    topic: str = ""
    published_at: str = ""
    url: str = ""


class StructuredReportResponse(BaseModel):
    verdict_code: str = "UNVERIFIED"
    verdict_label: str = "공식 자료 확인 불가"
    one_line_summary: str = ""
    claim_breakdowns: List[ClaimBreakdownResponse] = Field(default_factory=list)
    evidence_bullets: List[str] = Field(default_factory=list)
    cited_doc_indices: List[int] = Field(default_factory=list)
    cited_sources: List[CitedSourceResponse] = Field(default_factory=list)


class SourceItem(BaseModel):
    source: str
    topic: str
    content: str
    url: str
    source_tier: int = 1
    trust_weight: float = 1.0
    category: str = "general"
    published_at: str = ""
    primary_sources: List[str] = Field(default_factory=list)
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
    search_query: str = ""
    atomic_claims: List[str] = Field(default_factory=list)
    subjective_part: str = ""
    time_scope: str = "general"
    search_metrics: Optional[Dict[str, Any]] = None
    answer: str
    structured_report: Optional[StructuredReportResponse] = None
    classifier: Optional[ClassifierResult] = None
    sources: List[SourceItem] = Field(default_factory=list)
    used_web_fallback: bool = False
    hallucination_passed: bool = True
    evidence_grade: str = ""
    top_rerank_prob: float = 0.0
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)


def _parse_structured_report(raw: Any) -> Optional[StructuredReportResponse]:
    if not isinstance(raw, dict):
        return None
    try:
        breakdowns = [
            ClaimBreakdownResponse(
                claim=str(b.get("claim", "")),
                verdict=str(b.get("verdict", "UNVERIFIED")),
                explanation=str(b.get("explanation", "")),
            )
            for b in (raw.get("claim_breakdowns") or [])
            if isinstance(b, dict) and b.get("claim")
        ]
        cited = [
            CitedSourceResponse(
                doc_index=int(c.get("doc_index", idx)),
                source_tier=int(c.get("source_tier", 2)),
                source=str(c.get("source", "미상")),
                topic=str(c.get("topic", "")),
                published_at=str(c.get("published_at", "")),
                url=str(c.get("url", "")),
            )
            for idx, c in enumerate(raw.get("cited_sources") or [], 1)
            if isinstance(c, dict)
        ]
        return StructuredReportResponse(
            verdict_code=str(raw.get("verdict_code", "UNVERIFIED")),
            verdict_label=str(raw.get("verdict_label", "공식 자료 확인 불가")),
            one_line_summary=str(raw.get("one_line_summary", "")),
            claim_breakdowns=breakdowns,
            evidence_bullets=[str(x) for x in (raw.get("evidence_bullets") or []) if str(x).strip()],
            cited_doc_indices=[int(i) for i in (raw.get("cited_doc_indices") or []) if isinstance(i, int)],
            cited_sources=cited,
        )
    except Exception:
        return None


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.1.0-phase3",
        "pipeline_version": "2.2.0",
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
    structured_obj = _parse_structured_report(result.get("structured_report"))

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
        search_query=result.get("search_query", ""),
        atomic_claims=list(result.get("atomic_claims") or []),
        subjective_part=result.get("subjective_part", ""),
        time_scope=result.get("time_scope", "general"),
        search_metrics=result.get("search_metrics"),
        answer=result.get("answer", ""),
        structured_report=structured_obj,
        classifier=cls_obj,
        sources=src_objs,
        used_web_fallback=bool(result.get("used_web_fallback", False)),
        hallucination_passed=bool(result.get("hallucination_passed", True)),
        evidence_grade=str(result.get("evidence_grade", "")),
        top_rerank_prob=float(result.get("top_rerank_prob", 0.0)),
        agent_trace=list(result.get("agent_trace") or []),
    )
