from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.factcheck_agent import run_factcheck_agent

app = FastAPI(
    title="공공 데이터 기반 가짜뉴스 팩트체크 API",
    description="입력 정규화, 중립 발화 라우터, KLUE-RoBERTa 분류기, ChromaDB RAG를 결합한 팩트체크 REST API",
    version="2.0.0-phase1",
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


class FactCheckResponse(BaseModel):
    question: str
    normalized_query: str = ""
    route_type: str = "FACTUAL_CLAIM"
    factual_claim: str = ""
    subjective_part: str = ""
    time_scope: str = "general"
    answer: str
    classifier: Optional[ClassifierResult] = None
    sources: List[SourceItem] = []


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.0.0-phase1",
        "service": "fake-news-factcheck-api",
        "classifier_model": "models/roberta_fakenews",
        "vector_db": "data/chroma_db",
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
    src_objs = [SourceItem(**s) for s in (result.get("sources") or [])]

    return FactCheckResponse(
        question=query,
        normalized_query=result.get("normalized_query", ""),
        route_type=result.get("route_type", "FACTUAL_CLAIM"),
        factual_claim=result.get("factual_claim", ""),
        subjective_part=result.get("subjective_part", ""),
        time_scope=result.get("time_scope", "general"),
        answer=result.get("answer", ""),
        classifier=cls_obj,
        sources=src_objs,
    )