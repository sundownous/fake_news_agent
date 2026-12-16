from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.router import neutralize_polarity_for_search
from src.retrieval.hybrid import hybrid_search
from src.retrieval.reranker import rerank_documents
from src.retrieval.web_search import web_search_fallback

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

KST = timezone(timedelta(hours=9))
DEFAULT_LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_TITLE_PREFIX_NOISE_RE = re.compile(
    r"^(?:\[(?:보도자료|보도참고|설명자료|해명자료|속보|단독|종합|자막뉴스)\]|"
    r"\((?:참고|설명|해명|보도|종합)\))\s*"
)


def _today_context() -> Dict[str, Any]:
    now = datetime.now(KST)
    return {
        "date_str": now.strftime("%Y년 %m월 %d일"),
        "iso_date": now.strftime("%Y-%m-%d"),
        "year": now.year,
        "next_year": now.year + 1,
        "prev_year": now.year - 1,
    }


# --- State Schema ---
class FactCheckState(TypedDict, total=False):
    raw_query: str
    normalized_query: str
    factual_claim: str
    search_query: str
    atomic_claims: List[str]
    subjective_part: str
    current_query: str
    route_type: str
    time_scope: str
    classifier_data: Optional[Dict[str, Any]]

    documents: List[Dict[str, Any]]
    claim_docs: Dict[str, List[Dict[str, Any]]]
    claim_top_probs: Dict[str, float]
    claim_queries: Dict[str, str]
    top_rerank_prob: float
    min_claim_prob: float
    evidence_grade: str
    grade_reason: str

    retry_count: int
    used_web_fallback: bool

    draft_report: str
    hallucination_passed: bool
    hallucination_feedback: str
    hallucination_retries: int
    final_report: str

    search_metrics: Dict[str, Any]
    trace: List[Dict[str, Any]]
    timings: Dict[str, float]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _make_llm_caller(model_name: str = DEFAULT_LLM_MODEL, temperature: float = 0.0) -> Callable[[str], str]:
    resolved_model = model_name or DEFAULT_LLM_MODEL

    def _call(prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")

        try:
            from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore

            llm = ChatGoogleGenerativeAI(
                model=resolved_model,
                google_api_key=api_key,
                temperature=temperature,
            )
            resp = llm.invoke(prompt)
            return _extract_text(getattr(resp, "content", resp)).strip()
        except ImportError:
            pass

        import google.generativeai as genai  # type: ignore

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(resolved_model)
        resp = model.generate_content(
            prompt,
            generation_config={"temperature": temperature},
        )
        return (getattr(resp, "text", "") or "").strip()

    return _call


def _format_docs_for_prompt(docs: List[Dict[str, Any]], max_docs: int = 5) -> str:
    if not docs:
        return "(검색된 근거 문서 없음)"
    lines: List[str] = []
    for idx, d in enumerate(docs[:max_docs], 1):
        tier = d.get("source_tier", 2)
        src = d.get("source", "출처 미상")
        topic = d.get("topic", "")
        pub = d.get("published_at") or "날짜 미상"
        url = d.get("url") or ""
        prob = d.get("rerank_prob", "-")
        primary = d.get("primary_sources") or []
        primary_str = f" | 1차 원전: {', '.join(primary)}" if primary else ""
        sns_flag = " | [SNS발 미검증 정보]" if d.get("is_unverified_sns") else ""
        content = str(d.get("content", ""))[:650]
        lines.append(
            f"[문서 {idx}] [Tier {tier}] 출처: {src} | 발행일: {pub} | 관련도: {prob}{primary_str}{sns_flag}\n"
            f"제목: {topic}\n내용: {content}\nURL: {url}"
        )
    return "\n\n".join(lines)


def _normalize_title_key(topic: str) -> str:
    t = (topic or "").strip()
    t = _TITLE_PREFIX_NOISE_RE.sub("", t).strip()
    t = re.sub(r"\s*[-–|]\s*[^-–|]{2,20}$", "", t).strip()
    norm = re.sub(r"[^0-9A-Za-z가-힣]", "", t).lower()
    return norm[:48]


def _merge_and_dedup_docs(
    existing: List[Dict[str, Any]],
    incoming: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    for d in existing + incoming:
        key = d.get("doc_id") or d.get("url") or d.get("topic") or str(id(d))
        prev = by_key.get(key)
        if prev is None or float(d.get("rerank_score", 0.0)) > float(prev.get("rerank_score", 0.0)):
            by_key[key] = d

    candidates = list(by_key.values())
    candidates.sort(key=lambda x: float(x.get("rerank_score", x.get("hybrid_score", 0.0))), reverse=True)

    deduped: List[Dict[str, Any]] = []
    seen_titles = set()
    seen_urls = set()
    for d in candidates:
        url = str(d.get("url") or "").strip()
        if url and url in seen_urls:
            continue
        tkey = _normalize_title_key(str(d.get("topic") or ""))
        if len(tkey) >= 8 and tkey in seen_titles:
            continue
        if url:
            seen_urls.add(url)
        if len(tkey) >= 8:
            seen_titles.add(tkey)
        deduped.append(d)
        if len(deduped) >= top_k:
            break

    return deduped


def _merge_balanced_claim_docs(
    claim_docs: Dict[str, List[Dict[str, Any]]],
    atomic_claims: List[str],
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """
    복합 주장의 각 원자 주장이 컨텍스트 슬롯을 공정하게 배분받도록
    주장별 상위 문서를 라운드 로빈으로 선택·중복 제거합니다.
    """
    merged: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_urls = set()
    seen_titles = set()

    max_depth = max((len(claim_docs.get(c) or []) for c in atomic_claims), default=0)
    for depth in range(max_depth):
        for c in atomic_claims:
            docs_for_c = claim_docs.get(c) or []
            if depth >= len(docs_for_c):
                continue
            d = docs_for_c[depth]
            doc_id = str(d.get("doc_id") or "")
            url = str(d.get("url") or "").strip()
            tkey = _normalize_title_key(str(d.get("topic") or ""))

            if doc_id and doc_id in seen_ids:
                continue
            if url and url in seen_urls:
                continue
            if len(tkey) >= 8 and tkey in seen_titles:
                continue

            if doc_id:
                seen_ids.add(doc_id)
            if url:
                seen_urls.add(url)
            if len(tkey) >= 8:
                seen_titles.add(tkey)
            merged.append(d)
            if len(merged) >= top_k:
                return merged

    return merged


def _filter_by_cutoff(
    docs: List[Dict[str, Any]],
    min_prob: float,
    rerank_enabled: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """관련도(rerank_prob)가 임계치 미만인 노이즈 문서를 컨텍스트에서 강제 폐기합니다."""
    if not docs or not rerank_enabled or min_prob <= 0.0:
        return list(docs), 0

    kept: List[Dict[str, Any]] = []
    dropped = 0
    for d in docs:
        prob = d.get("rerank_prob")
        if isinstance(prob, (int, float)) and float(prob) < min_prob:
            dropped += 1
            continue
        kept.append(d)
    return kept, dropped


def _extract_json_block(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _needs_fresh_web_check(query: str, docs: List[Dict[str, Any]], time_scope: str) -> Tuple[bool, str]:
    """최신 시점·내년도 정책/수치 질문인데 로컬 문서가 과거 연도뿐인지 점검합니다."""
    ctx = _today_context()
    cur_y = str(ctx["year"])
    nxt_y = str(ctx["next_year"])
    is_fresh_query = (
        time_scope in ("latest", "recent", "current")
        or any(k in query for k in ("내년", "내년도", "올해", "금년", "최근", "방금", nxt_y))
    )
    if not is_fresh_query or not docs:
        return False, ""

    top_doc = docs[0]
    top_tier = int(top_doc.get("source_tier", 2))
    mentions_next_year = ("내년" in query or "내년도" in query or nxt_y in query)
    if top_tier == 0 and not mentions_next_year:
        return False, ""

    pub_year = str(top_doc.get("published_at") or "")[:4]
    blob = f"{top_doc.get('topic', '')} {top_doc.get('content', '')}"
    if mentions_next_year and (nxt_y not in blob and pub_year != cur_y):
        return True, f"내년도({nxt_y}년) 시점 질문이나 상위 로컬 문서({pub_year or '미상'})에 해당 연도 근거 부족"

    if pub_year not in (cur_y, nxt_y):
        return True, f"최신 시점 질문이나 상위 로컬 문서 발행연도({pub_year or '미상'})가 {cur_y}년 기준 최신이 아님"

    return False, ""


def _sanitize_rewritten_query(raw_q: str, fallback: str) -> str:
    cleaned = (raw_q or "").strip().splitlines()[0].strip(" \"'`")
    cleaned = re.sub(r"\b(?:팩트체크|사실체크)\b", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or len(cleaned.split()) < 2:
        return fallback
    return cleaned


def build_self_correct_graph(
    llm_fn: Optional[Callable[[str], str]] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    high_conf_threshold: float = 0.70,
    low_conf_threshold: float = 0.15,
    min_rerank_prob: float = 0.12,
    fast_fallback_threshold: float = 0.05,
    max_query_rewrites: int = 1,
    max_hallucination_retries: int = 1,
):
    """
    v2.2 Sprint 2 LangGraph 자가 교정 팩트체크 파이프라인:
    - 극성 중립 검색어(search_query)로 Rerank 급락 방지 + 원문 극성(factual_claim) 판정 유지
    - 복합 주장(atomic_claims >= 2) 절별 독립 검색·병렬 웹 보강·라운드 로빈 공정 병합
    - Hard Cutoff(0.12) + 통합 Rerank + Fast-Fallback(0.05)
    """
    call_llm = llm_fn or _make_llm_caller(model_name=llm_model, temperature=0.0)

    # 1) Hybrid Search + Cross-Encoder Rerank 노드
    def retrieve_and_rerank(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        route_type = state.get("route_type", "FACTUAL_CLAIM")
        atomic_claims = list(state.get("atomic_claims") or [])
        retry_count = int(state.get("retry_count", 0))
        is_multi = len(atomic_claims) >= 2

        if not is_multi:
            query = (
                state.get("current_query")
                if retry_count > 0 and state.get("current_query")
                else state.get("search_query")
                or state.get("current_query")
                or state.get("factual_claim")
                or state.get("normalized_query")
                or state["raw_query"]
            )
            cands, hm = hybrid_search(query, k=15, route_type=route_type)
            reranked, rm = rerank_documents(query, cands, top_k=8, route_type=route_type)

            raw_top_prob = max((float(d.get("rerank_prob", 0.0)) for d in reranked), default=0.0)
            kept_docs, dropped_cnt = _filter_by_cutoff(
                reranked,
                min_prob=min_rerank_prob,
                rerank_enabled=bool(rm.get("rerank_enabled", True)),
            )
            merged = _merge_and_dedup_docs(state.get("documents") or [], kept_docs, top_k=5)
            top_prob = max(
                max((float(d.get("rerank_prob", 0.0)) for d in merged), default=0.0),
                raw_top_prob if not merged else 0.0,
            )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = list(state.get("trace") or [])
            trace.append(
                {
                    "node": "retrieve_and_rerank",
                    "query": query,
                    "hybrid_ms": hm.get("total_ms", 0.0),
                    "rerank_ms": rm.get("rerank_ms", 0.0),
                    "returned": len(merged),
                    "dropped_low_relevance": dropped_cnt,
                    "top_rerank_prob": round(top_prob, 4),
                    "elapsed_ms": elapsed_ms,
                }
            )
            timings = dict(state.get("timings") or {})
            timings["retrieve_and_rerank_ms"] = round(timings.get("retrieve_and_rerank_ms", 0.0) + elapsed_ms, 2)

            metrics = dict(hm)
            metrics["rerank_ms"] = rm.get("rerank_ms", 0.0)
            metrics["rerank_enabled"] = rm.get("rerank_enabled", True)
            metrics["dropped_low_relevance"] = dropped_cnt

            return {
                "documents": merged,
                "top_rerank_prob": round(top_prob, 4),
                "min_claim_prob": round(top_prob, 4),
                "search_metrics": metrics,
                "trace": trace,
                "timings": timings,
            }

        # --- 복합 주장(Atomic Claims >= 2) 절별 독립 검색 ---
        claim_docs = {c: list(v) for c, v in (state.get("claim_docs") or {}).items()}
        claim_top_probs = dict(state.get("claim_top_probs") or {})
        claim_queries = dict(state.get("claim_queries") or {})

        total_hybrid_ms = 0.0
        total_rerank_ms = 0.0
        total_dropped = 0
        rerank_enabled_any = True
        searched_queries: List[str] = []

        for claim in atomic_claims:
            # 2차 재검색 시 이미 고신뢰 확보된 절은 재검색 생략
            if retry_count > 0 and claim_top_probs.get(claim, 0.0) >= high_conf_threshold:
                continue

            sub_q = claim_queries.get(claim) or neutralize_polarity_for_search(claim)
            searched_queries.append(sub_q)

            cands, hm = hybrid_search(sub_q, k=10, route_type=route_type)
            reranked, rm = rerank_documents(sub_q, cands, top_k=6, route_type=route_type)

            total_hybrid_ms += float(hm.get("total_ms", 0.0))
            total_rerank_ms += float(rm.get("rerank_ms", 0.0))
            rerank_enabled_any = rerank_enabled_any and bool(rm.get("rerank_enabled", True))

            raw_top = max((float(d.get("rerank_prob", 0.0)) for d in reranked), default=0.0)
            kept, dropped = _filter_by_cutoff(
                reranked,
                min_prob=min_rerank_prob,
                rerank_enabled=bool(rm.get("rerank_enabled", True)),
            )
            total_dropped += dropped

            merged_c = _merge_and_dedup_docs(claim_docs.get(claim) or [], kept, top_k=4)
            claim_docs[claim] = merged_c
            c_top = max(
                max((float(d.get("rerank_prob", 0.0)) for d in merged_c), default=0.0),
                raw_top if not merged_c else 0.0,
            )
            claim_top_probs[claim] = round(max(claim_top_probs.get(claim, 0.0), c_top), 4)

        merged = _merge_balanced_claim_docs(claim_docs, atomic_claims, top_k=6)
        top_prob = max(claim_top_probs.values(), default=0.0)
        min_prob = min((claim_top_probs.get(c, 0.0) for c in atomic_claims), default=0.0)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "retrieve_and_rerank",
                "query": " | ".join(searched_queries) if searched_queries else state.get("factual_claim", ""),
                "atomic_claims": len(atomic_claims),
                "claim_top_probs": {c[:24]: p for c, p in claim_top_probs.items()},
                "hybrid_ms": round(total_hybrid_ms, 2),
                "rerank_ms": round(total_rerank_ms, 2),
                "returned": len(merged),
                "dropped_low_relevance": total_dropped,
                "top_rerank_prob": round(top_prob, 4),
                "min_claim_prob": round(min_prob, 4),
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["retrieve_and_rerank_ms"] = round(timings.get("retrieve_and_rerank_ms", 0.0) + elapsed_ms, 2)

        metrics = dict(state.get("search_metrics") or {})
        metrics["total_ms"] = round(total_hybrid_ms, 2)
        metrics["rerank_ms"] = round(total_rerank_ms, 2)
        metrics["rerank_enabled"] = rerank_enabled_any
        metrics["dropped_low_relevance"] = total_dropped

        return {
            "documents": merged,
            "claim_docs": claim_docs,
            "claim_top_probs": claim_top_probs,
            "top_rerank_prob": round(top_prob, 4),
            "min_claim_prob": round(min_prob, 4),
            "search_metrics": metrics,
            "trace": trace,
            "timings": timings,
        }

    # 2) 근거 충분성 평가(Grader) 노드
    def grade_evidence(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        docs = state.get("documents") or []
        atomic_claims = list(state.get("atomic_claims") or [])
        is_multi = len(atomic_claims) >= 2
        top_prob = float(state.get("top_rerank_prob", 0.0))
        min_prob = float(state.get("min_claim_prob", top_prob))
        effective_prob = min_prob if is_multi else top_prob
        time_scope = state.get("time_scope", "general")
        query = state.get("factual_claim") or state.get("normalized_query") or state["raw_query"]
        used_web = bool(state.get("used_web_fallback", False))
        ctx = _today_context()

        grade = "INSUFFICIENT"
        reason = ""

        need_fresh, fresh_reason = _needs_fresh_web_check(query, docs, time_scope)

        if not docs or effective_prob < low_conf_threshold:
            grade = "INSUFFICIENT"
            if is_multi:
                claim_probs = state.get("claim_top_probs") or {}
                weak_cnt = sum(1 for c in atomic_claims if claim_probs.get(c, 0.0) < low_conf_threshold)
                reason = f"복합 주장 중 근거 부족 절 존재 ({weak_cnt}/{len(atomic_claims)}건, 최저 관련도 {min_prob:.3f})"
            else:
                reason = f"최고 관련도({top_prob:.3f})가 임계치({low_conf_threshold}) 미만"
        elif need_fresh and not used_web:
            grade = "INSUFFICIENT"
            reason = fresh_reason
        elif effective_prob >= high_conf_threshold:
            top_tier = int(docs[0].get("source_tier", 2))
            grade = "SUFFICIENT"
            if is_multi:
                reason = f"복합 주장 전 절 고신뢰 근거 확보 (최저 관련도={min_prob:.3f})"
            else:
                reason = f"고신뢰 근거 확보 (Tier {top_tier}, rerank_prob={top_prob:.3f})"
        else:
            claims_block = (
                "\n".join(f"- 세부 주장 {i}: {c}" for i, c in enumerate(atomic_claims, 1))
                if is_multi
                else query
            )
            multi_rule = (
                "복합 주장의 모든 세부 주장을 각각 검증할 근거가 충분해야 SUFFICIENT이며, 어느 하나라도 근거가 빠지면 INSUFFICIENT로 판정하세요.\n"
                if is_multi
                else ""
            )
            prompt = (
                f"당신은 팩트체크 근거 충분성 심사관입니다. 현재 기준 날짜는 {ctx['date_str']}입니다 "
                f"(올해={ctx['year']}년, 내년/내년도={ctx['next_year']}년).\n"
                "아래 [주장/질문]의 사실 여부를 현재 시점 기준으로 정확히 판정하기에 [검색된 근거]가 직접적이고 충분한지 평가하세요.\n"
                f"{multi_rule}"
                "질문이 요구하는 연도·사건과 문서의 연도·대상이 어긋나면 INSUFFICIENT로 판정하세요.\n"
                "반드시 JSON 형식으로만 답하세요: {\"grade\": \"SUFFICIENT\" 또는 \"INSUFFICIENT\", \"reason\": \"한 줄 이유\"}\n\n"
                f"[주장/질문]\n{claims_block}\n\n"
                f"[검색된 근거]\n{_format_docs_for_prompt(docs, max_docs=6 if is_multi else 4)}"
            )
            try:
                raw = call_llm(prompt)
                parsed = _extract_json_block(raw)
                g = str(parsed.get("grade", "")).upper().strip()
                if g in ("SUFFICIENT", "INSUFFICIENT"):
                    grade = g
                    reason = str(parsed.get("reason") or "LLM Grader 판정")
                else:
                    grade = "SUFFICIENT" if "SUFFICIENT" in raw.upper() and "INSUFFICIENT" not in raw.upper() else "INSUFFICIENT"
                    reason = "LLM Grader 텍스트 판정"
            except Exception as e:
                grade = "SUFFICIENT" if effective_prob >= 0.45 else "INSUFFICIENT"
                reason = f"LLM Grader 예외로 점수 기반 폴백 ({e})"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "grade_evidence",
                "grade": grade,
                "reason": reason,
                "top_rerank_prob": top_prob,
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["grade_evidence_ms"] = round(timings.get("grade_evidence_ms", 0.0) + elapsed_ms, 2)

        return {
            "evidence_grade": grade,
            "grade_reason": reason,
            "trace": trace,
            "timings": timings,
        }

    # 3) 쿼리 재작성(Query Rewrite) 노드
    def rewrite_query(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        atomic_claims = list(state.get("atomic_claims") or [])
        is_multi = len(atomic_claims) >= 2
        ctx = _today_context()

        if not is_multi:
            orig = state.get("factual_claim") or state.get("normalized_query") or state["raw_query"]
            prev_q = state.get("search_query") or state.get("current_query") or orig
            prompt = (
                f"당신은 한국어 팩트체크 검색 최적화 전문가입니다. 현재 날짜는 {ctx['date_str']}입니다 "
                f"(올해={ctx['year']}년, 내년/내년도={ctx['next_year']}년, 작년={ctx['prev_year']}년).\n"
                "아래 질문에서 구어체·이중부정·추측 표현을 제거하고, 상대적 시간('내년도', '올해' 등)을 구체적 연도로 치환하여 "
                "정부 공식 자료·위키백과·언론 기사 검색에 가장 유리한 핵심 개체 중심 검색어(2~5개 단어, 8자~30자) 1줄만 출력하세요.\n"
                "단일 단어 축약 금지, '팩트체크'/'사실체크' 같은 메타 단어 추가 금지, 설명 금지.\n\n"
                f"원래 질문: {orig}\n이전 검색어: {prev_q}"
            )
            try:
                rewritten = _sanitize_rewritten_query(call_llm(prompt), fallback=prev_q)
            except Exception:
                rewritten = prev_q

            retry_count = int(state.get("retry_count", 0)) + 1
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = list(state.get("trace") or [])
            trace.append(
                {
                    "node": "rewrite_query",
                    "from_query": prev_q,
                    "to_query": rewritten,
                    "retry_count": retry_count,
                    "elapsed_ms": elapsed_ms,
                }
            )
            timings = dict(state.get("timings") or {})
            timings["rewrite_query_ms"] = round(timings.get("rewrite_query_ms", 0.0) + elapsed_ms, 2)

            return {
                "current_query": rewritten,
                "retry_count": retry_count,
                "trace": trace,
                "timings": timings,
            }

        # --- 복합 주장: 근거 부족 절만 선별하여 일괄 재작성 (LLM 1회 호출) ---
        claim_probs = state.get("claim_top_probs") or {}
        claim_queries = dict(state.get("claim_queries") or {})
        weak_claims = [c for c in atomic_claims if claim_probs.get(c, 0.0) < high_conf_threshold] or list(atomic_claims)

        numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(weak_claims, 1))
        prompt = (
            f"당신은 한국어 팩트체크 검색 최적화 전문가입니다. 현재 날짜는 {ctx['date_str']}입니다 "
            f"(올해={ctx['year']}년, 내년/내년도={ctx['next_year']}년).\n"
            "아래 각 세부 사실 명제를 위키백과·정부 공식 자료·언론 기사에서 가장 잘 찾을 수 있는 "
            "핵심 개체 중심 검색어(각 2~5개 단어, 단일 단어 축약 금지, '팩트체크' 단어 금지)로 각각 1개씩 변환하세요.\n"
            "반드시 입력 개수와 동일한 순서의 JSON 객체만 출력하세요: {\"queries\": [\"검색어1\", \"검색어2\"]}\n\n"
            f"{numbered}"
        )
        rewritten_list: List[str] = []
        try:
            parsed = _extract_json_block(call_llm(prompt))
            raw_list = parsed.get("queries")
            if isinstance(raw_list, list):
                rewritten_list = [str(x or "").strip() for x in raw_list]
        except Exception:
            rewritten_list = []

        for idx, claim in enumerate(weak_claims):
            fallback_q = neutralize_polarity_for_search(claim)
            cand_q = rewritten_list[idx] if idx < len(rewritten_list) else ""
            claim_queries[claim] = _sanitize_rewritten_query(cand_q, fallback=fallback_q)

        joined_to = " | ".join(claim_queries[c] for c in weak_claims)
        retry_count = int(state.get("retry_count", 0)) + 1
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "rewrite_query",
                "from_query": " | ".join(weak_claims),
                "to_query": joined_to,
                "retry_count": retry_count,
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["rewrite_query_ms"] = round(timings.get("rewrite_query_ms", 0.0) + elapsed_ms, 2)

        return {
            "current_query": joined_to,
            "claim_queries": claim_queries,
            "retry_count": retry_count,
            "trace": trace,
            "timings": timings,
        }

    # 4) 실시간 웹·위키 검색 Fallback + 통합 Rerank 노드
    def web_fallback(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        route_type = state.get("route_type", "FACTUAL_CLAIM")
        atomic_claims = list(state.get("atomic_claims") or [])
        is_multi = len(atomic_claims) >= 2

        if not is_multi:
            query = (
                state.get("current_query")
                or state.get("search_query")
                or state.get("factual_claim")
                or state.get("normalized_query")
                or state["raw_query"]
            )
            web_docs, wm = web_search_fallback(query, max_results=6, prefer_official=True)

            existing_docs = list(state.get("documents") or [])
            combined_pool = _merge_and_dedup_docs(existing_docs, web_docs, top_k=15)
            rerank_q = state.get("search_query") or wm.get("web_query") or state.get("factual_claim") or query

            reranked_all, rm = rerank_documents(
                rerank_q,
                combined_pool,
                top_k=10,
                route_type=route_type,
            )
            raw_top_prob = max((float(d.get("rerank_prob", 0.0)) for d in reranked_all), default=0.0)
            kept_docs, dropped_cnt = _filter_by_cutoff(
                reranked_all,
                min_prob=min_rerank_prob,
                rerank_enabled=bool(rm.get("rerank_enabled", True)),
            )
            merged = _merge_and_dedup_docs([], kept_docs, top_k=5)
            top_prob = max((float(d.get("rerank_prob", 0.0)) for d in merged), default=raw_top_prob)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = list(state.get("trace") or [])
            trace.append(
                {
                    "node": "web_fallback",
                    "query": wm.get("web_query", query),
                    "provider": wm.get("web_provider", "unknown"),
                    "web_returned": wm.get("web_returned", 0),
                    "rerank_ms": rm.get("rerank_ms", 0.0),
                    "returned": len(merged),
                    "dropped_low_relevance": dropped_cnt,
                    "top_rerank_prob": round(top_prob, 4),
                    "elapsed_ms": elapsed_ms,
                }
            )
            timings = dict(state.get("timings") or {})
            timings["web_fallback_ms"] = round(timings.get("web_fallback_ms", 0.0) + elapsed_ms, 2)

            metrics = dict(state.get("search_metrics") or {})
            metrics["web_ms"] = wm.get("web_ms", 0.0)
            metrics["web_provider"] = wm.get("web_provider", "")
            metrics["dropped_low_relevance"] = dropped_cnt

            return {
                "documents": merged,
                "top_rerank_prob": round(top_prob, 4),
                "min_claim_prob": round(top_prob, 4),
                "used_web_fallback": True,
                "search_metrics": metrics,
                "trace": trace,
                "timings": timings,
            }

        # --- 복합 주장: 근거 부족 절별 병렬 웹·위키 보강 + 메인 스레드 통합 Rerank ---
        claim_docs = {c: list(v) for c, v in (state.get("claim_docs") or {}).items()}
        claim_top_probs = dict(state.get("claim_top_probs") or {})
        claim_queries = dict(state.get("claim_queries") or {})

        target_claims = [c for c in atomic_claims if claim_top_probs.get(c, 0.0) < high_conf_threshold] or list(atomic_claims)

        def _fetch_claim_web(claim: str) -> Tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]:
            q = claim_queries.get(claim) or neutralize_polarity_for_search(claim)
            w_docs, w_meta = web_search_fallback(q, max_results=5, prefer_official=True)
            return claim, q, w_docs, w_meta

        fetched_results: List[Tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]] = []
        if len(target_claims) == 1:
            fetched_results.append(_fetch_claim_web(target_claims[0]))
        else:
            with ThreadPoolExecutor(max_workers=min(3, len(target_claims))) as executor:
                fetched_results = list(executor.map(_fetch_claim_web, target_claims))

        total_web_returned = 0
        total_web_ms = 0.0
        total_rerank_ms = 0.0
        total_dropped = 0
        providers_set: List[str] = []
        used_queries: List[str] = []

        for claim, q_used, w_docs, wm in fetched_results:
            total_web_returned += int(wm.get("web_returned", 0))
            total_web_ms += float(wm.get("web_ms", 0.0))
            used_queries.append(wm.get("web_query", q_used))
            prov = str(wm.get("web_provider") or "")
            for p in prov.split("+"):
                if p and p != "failed" and p not in providers_set:
                    providers_set.append(p)

            existing_c = list(claim_docs.get(claim) or [])
            combined_c = _merge_and_dedup_docs(existing_c, w_docs, top_k=12)
            rerank_q = neutralize_polarity_for_search(claim) or q_used

            reranked_c, rm = rerank_documents(rerank_q, combined_c, top_k=8, route_type=route_type)
            total_rerank_ms += float(rm.get("rerank_ms", 0.0))

            raw_top = max((float(d.get("rerank_prob", 0.0)) for d in reranked_c), default=0.0)
            kept_c, dropped_c = _filter_by_cutoff(
                reranked_c,
                min_prob=min_rerank_prob,
                rerank_enabled=bool(rm.get("rerank_enabled", True)),
            )
            total_dropped += dropped_c
            merged_c = _merge_and_dedup_docs([], kept_c, top_k=4)
            claim_docs[claim] = merged_c
            claim_top_probs[claim] = round(
                max((float(d.get("rerank_prob", 0.0)) for d in merged_c), default=raw_top),
                4,
            )

        merged = _merge_balanced_claim_docs(claim_docs, atomic_claims, top_k=6)
        top_prob = max(claim_top_probs.values(), default=0.0)
        min_prob = min((claim_top_probs.get(c, 0.0) for c in atomic_claims), default=0.0)
        provider_str = "+".join(providers_set) if providers_set else "failed"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "web_fallback",
                "query": " | ".join(used_queries),
                "provider": provider_str,
                "web_returned": total_web_returned,
                "rerank_ms": round(total_rerank_ms, 2),
                "returned": len(merged),
                "dropped_low_relevance": total_dropped,
                "top_rerank_prob": round(top_prob, 4),
                "min_claim_prob": round(min_prob, 4),
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["web_fallback_ms"] = round(timings.get("web_fallback_ms", 0.0) + elapsed_ms, 2)

        metrics = dict(state.get("search_metrics") or {})
        metrics["web_ms"] = round(total_web_ms, 2)
        metrics["web_provider"] = provider_str
        metrics["dropped_low_relevance"] = total_dropped

        return {
            "documents": merged,
            "claim_docs": claim_docs,
            "claim_top_probs": claim_top_probs,
            "top_rerank_prob": round(top_prob, 4),
            "min_claim_prob": round(min_prob, 4),
            "used_web_fallback": True,
            "search_metrics": metrics,
            "trace": trace,
            "timings": timings,
        }

    # 5) 최종 팩트체크 리포트 생성 노드
    def generate_report(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        raw_q = state["raw_query"]
        norm_q = state.get("normalized_query") or raw_q
        target_claim = state.get("factual_claim") or norm_q
        atomic_claims = list(state.get("atomic_claims") or [])
        is_multi = len(atomic_claims) >= 2
        subjective_part = state.get("subjective_part") or "없음"
        route_type = state.get("route_type", "FACTUAL_CLAIM")
        time_scope = state.get("time_scope", "general")
        docs = state.get("documents") or []
        cls_data = state.get("classifier_data")
        feedback = state.get("hallucination_feedback") or ""
        used_web = bool(state.get("used_web_fallback", False))
        ctx = _today_context()

        cls_summary = (
            json.dumps(cls_data, ensure_ascii=False)
            if cls_data
            else "1차 문체 분석 정보 없음(공식 근거 자료 중심으로 판정)"
        )
        correction_block = (
            f"\n[이전 초안 환각 검증 피드백 - 반드시 반영해 수정할 것 (단, 사용자에게 피드백/규칙 번호를 언급하지 말 것)]\n{feedback}\n"
            if feedback
            else ""
        )
        atomic_block = (
            "- 분해된 세부 사실 명제:\n" + "\n".join(f"  {i}. {c}" for i, c in enumerate(atomic_claims, 1))
            if is_multi
            else ""
        )

        prompt = (
            "너는 중립적이고 엄격한 대한민국 '공공·공신력 사료 기반 팩트체크 에이전트'다.\n"
            f"현재 기준 날짜는 **{ctx['date_str']}**이다 (올해={ctx['year']}년, 내년/내년도={ctx['next_year']}년, 작년={ctx['prev_year']}년).\n"
            "반드시 아래 [검색된 근거 자료]에만 기반해 답변하고, 근거에 없는 수치·법령·URL을 절대 지어내지 마라.\n\n"
            "[핵심 원칙 및 신뢰도 등급(Tier 0~3) 규칙]\n"
            "1. 말투나 문장부호·이중부정에 흔들리지 말고 [검증 대상 사실 명제] 원문의 실제 논리적 의미(긍정/부정 극성)가 사실과 일치하는지 판정하라.\n"
            "2. 복합 주장(분해된 세부 사실 명제가 2개 이상)인 경우: 각 세부 명제의 참/거짓/미확인 여부를 개별적으로 대조하라. "
            "참(사실 부합)과 거짓(거짓·왜곡)이 함께 섞여 있으면 최종 판정은 반드시 **`부분 사실·맥락 필요`**로 통일하고, "
            "어느 부분이 사실이고 어느 부분이 거짓인지 한눈에 구분해 서술하라.\n"
            "3. 주관적 평가가 분리된 경우([분리된 주관적 평가])는 사실 판정에서 제외하고 객관적 사실 명제만 검증하라.\n"
            "4. 정량 수치·단위 대조: 근거 자료에 `g↔mg`(예: 2g=2,000mg), `만↔억`, `제외↔포함`, 연도·기간 등 환산·대조 가능한 수치가 있으면 "
            "반드시 환산하여 주장과의 일치·모순 여부를 명확히 판정하라.\n"
            "5. 시점 정확성: 현재 기준 날짜를 기준으로 '내년도/올해/작년'의 정확한 연도를 대조하라. "
            "더 최신 발행일의 공식 자료(Tier 1/2)가 있다면 과거 연도 기사와 혼동하지 말고 해당 연도에 맞는 최신 근거를 우선 적용하라.\n"
            "6. Tier 0(영구 사료·법령): `1차 원전`에 기재된 원전명(예: 『동국문헌비고』, 「예금자보호법」 등)을 반드시 정확히 인용하라.\n"
            "7. Tier 1~2(정부·공공 / 주요 언론·공인 백과): 기관명·언론사와 발행 시점을 명시해 `\"[기관명] 자료(YYYY-MM-DD)에 따르면 ...\"` 형태로 설명하라.\n"
            "8. Tier 3(SNS 미검증): 절대 사실·거짓 확정 근거로 쓰지 말고 반드시 `[SNS발 미검증 정보]` 태그를 붙여 맥락 참고용으로만 분리 표기하라.\n"
            "9. 1차 문체 분석(RoBERTa)과 Tier 0/1/2 공식 근거가 충돌하면 반드시 공식 근거를 최우선으로 채택하라.\n"
            "10. Tier 0~2 근거에서 명확한 확인이 불가능하면 반드시 `공식 자료 확인 불가(판단 유보)`로 판정하라.\n"
            "11. 리포트 본문에 '원칙 7', '규칙 8', '제7항', '환각 감사 피드백' 같은 내부 지침 용어를 절대 노출하지 마라.\n"
            f"{correction_block}\n"
            f"[사용자 원문 질문]\n{raw_q}\n"
            f"[정규화된 핵심 주장]\n{norm_q}\n"
            f"[발화 라우팅 정보]\n"
            f"- route_type: {route_type}\n"
            f"- 검증 대상 사실 명제: {target_claim}\n"
            f"{atomic_block}\n"
            f"- 분리된 주관적 평가: {subjective_part}\n"
            f"- 추정 시점(time_scope): {time_scope}\n"
            f"- 실시간 웹 검색 보강 여부: {'사용함' if used_web else '미사용(로컬 KB 충족)'}\n\n"
            f"[1차 AI 분류기(RoBERTa) 결과]\n{cls_summary}\n\n"
            f"[검색된 근거 자료 (Tier 0~3)]\n{_format_docs_for_prompt(docs, max_docs=6 if is_multi else 5)}\n\n"
            "아래 4개 마크다운 섹션 형식을 정확히 지켜 한국어로 작성하라:\n"
            "### 1. 최종 판정\n"
            "- **[사실 부합 / 부분 사실·맥락 필요 / 거짓·왜곡 의심 / 공식 자료 확인 불가]** 중 하나를 굵게 선택해 한 줄 결론 작성\n\n"
            "### 2. AI 분류기(RoBERTa) 1차 문체 분석\n"
            "- 전달된 분류기 결과(정상 확률 vs 왜곡 의심 확률) 요약 및 공식 근거와의 관계 설명\n\n"
            "### 3. 공신력 사료·공식 자료 대조 결과\n"
            "- 근거 문서의 출처·발행일·1차 원전명·핵심 내용을 인용해 구체적으로 대조 설명 (복합 주장은 세부 주장별로 구분, Tier 3는 `[SNS발 미검증 정보]` 구분)\n\n"
            "### 4. 참고 출처\n"
            "- 검색된 근거 자료에 실제로 존재하는 항목만 `[Tier X] 출처, 제목 (발행일), URL` 형식으로 나열"
        )

        draft = call_llm(prompt).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "generate_report",
                "doc_count": len(docs),
                "is_retry": bool(feedback),
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["generate_report_ms"] = round(timings.get("generate_report_ms", 0.0) + elapsed_ms, 2)

        return {
            "draft_report": draft,
            "final_report": draft,
            "trace": trace,
            "timings": timings,
        }

    # 6) 환각 검증(Hallucination & Grounding Check) 노드
    def check_hallucination(state: FactCheckState) -> FactCheckState:
        t0 = time.perf_counter()
        docs = state.get("documents") or []
        atomic_claims = list(state.get("atomic_claims") or [])
        is_multi = len(atomic_claims) >= 2
        draft = state.get("draft_report") or ""
        retries = int(state.get("hallucination_retries", 0))
        ctx = _today_context()

        allowed_urls = {str(d.get("url") or "").strip() for d in docs if d.get("url")}
        cited_urls = set(re.findall(r"https?://[^\s\)\]>]+", draft))
        fabricated_urls = [u for u in cited_urls if u.rstrip(".,;") not in allowed_urls]

        passed = True
        feedback = ""

        if fabricated_urls:
            passed = False
            feedback = f"근거 문서에 없는 URL이 포함됨: {', '.join(fabricated_urls[:2])}. 반드시 제공된 근거 URL만 인용하세요."
        elif docs:
            prompt = (
                f"당신은 팩트체크 리포트 환각(Hallucination) 감사관입니다. 현재 날짜는 {ctx['date_str']}입니다 "
                f"(올해={ctx['year']}년, 내년/내년도={ctx['next_year']}년).\n"
                "[작성된 리포트]의 핵심 사실 주장과 최종 판정이 [근거 문서]에 의해 정확히 뒷받침되는지 검사하세요.\n"
                "단위 환산(예: 2g=2,000mg)과 기간·수치 대조는 정당한 논리 추론으로 허용됩니다.\n"
                "근거 문서에 없는 연도·수치·기관명·사건을 임의로 지어냈거나, 근거 문서와 반대로 판정했다면 FAIL, 충실하면 PASS입니다.\n"
                "반드시 JSON으로만 답하세요: {\"status\": \"PASS\" 또는 \"FAIL\", \"feedback\": \"수정 지시 또는 통과 사유\"}\n\n"
                f"[근거 문서]\n{_format_docs_for_prompt(docs, max_docs=6 if is_multi else 5)}\n\n"
                f"[작성된 리포트]\n{draft}"
            )
            try:
                raw = call_llm(prompt)
                parsed = _extract_json_block(raw)
                status = str(parsed.get("status", "PASS")).upper().strip()
                if status == "FAIL":
                    passed = False
                    feedback = str(parsed.get("feedback") or "근거 문서에 없는 내용을 제거하고 근거에 충실하게 수정하세요.")
                else:
                    passed = True
                    feedback = str(parsed.get("feedback") or "근거 일치 확인")
            except Exception as e:
                passed = True
                feedback = f"환각 검증 예외로 기본 통과 처리 ({e})"
        else:
            passed = True
            feedback = "근거 없음 상태(판단 유보 출력)"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace") or [])
        trace.append(
            {
                "node": "check_hallucination",
                "passed": passed,
                "feedback": feedback,
                "retry": retries,
                "elapsed_ms": elapsed_ms,
            }
        )
        timings = dict(state.get("timings") or {})
        timings["check_hallucination_ms"] = round(timings.get("check_hallucination_ms", 0.0) + elapsed_ms, 2)

        return {
            "hallucination_passed": passed,
            "hallucination_feedback": "" if passed else feedback,
            "hallucination_retries": retries if passed else retries + 1,
            "final_report": draft,
            "trace": trace,
            "timings": timings,
        }

    # --- Conditional Edges ---
    def route_after_grade(state: FactCheckState) -> str:
        if state.get("evidence_grade") == "SUFFICIENT":
            return "generate_report"

        retry_count = int(state.get("retry_count", 0))
        used_web = bool(state.get("used_web_fallback", False))
        time_scope = state.get("time_scope", "general")
        query = state.get("factual_claim") or state.get("normalized_query") or state["raw_query"]
        docs = state.get("documents") or []

        need_fresh, _ = _needs_fresh_web_check(query, docs, time_scope)

        if need_fresh and not used_web:
            return "web_fallback"

        if retry_count < max_query_rewrites:
            return "rewrite_query"

        if not used_web:
            return "web_fallback"

        return "generate_report"

    def route_after_rewrite(state: FactCheckState) -> str:
        """
        Fast-Fallback: 1차 로컬 검색 관련도(복합 주장은 최저 절 관련도)가
        fast_fallback_threshold(0.05) 미만이면 2차 로컬 재검색을 생략하고 웹·위키 보강으로 직행합니다.
        """
        used_web = bool(state.get("used_web_fallback", False))
        atomic_claims = list(state.get("atomic_claims") or [])
        prob = (
            float(state.get("min_claim_prob", 0.0))
            if len(atomic_claims) >= 2
            else float(state.get("top_rerank_prob", 0.0))
        )
        if not used_web and prob < fast_fallback_threshold:
            return "web_fallback"
        return "retrieve_and_rerank"

    def route_after_hallucination(state: FactCheckState) -> str:
        if state.get("hallucination_passed", True):
            return END
        if int(state.get("hallucination_retries", 0)) <= max_hallucination_retries:
            return "generate_report"
        return END

    # --- Build & Compile Graph ---
    builder = StateGraph(FactCheckState)
    builder.add_node("retrieve_and_rerank", retrieve_and_rerank)
    builder.add_node("grade_evidence", grade_evidence)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("web_fallback", web_fallback)
    builder.add_node("generate_report", generate_report)
    builder.add_node("check_hallucination", check_hallucination)

    builder.add_edge(START, "retrieve_and_rerank")
    builder.add_edge("retrieve_and_rerank", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {
            "generate_report": "generate_report",
            "rewrite_query": "rewrite_query",
            "web_fallback": "web_fallback",
        },
    )
    builder.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "web_fallback": "web_fallback",
            "retrieve_and_rerank": "retrieve_and_rerank",
        },
    )
    builder.add_edge("web_fallback", "generate_report")
    builder.add_edge("generate_report", "check_hallucination")
    builder.add_conditional_edges(
        "check_hallucination",
        route_after_hallucination,
        {
            "generate_report": "generate_report",
            END: END,
        },
    )

    return builder.compile()


def run_self_correct_factcheck(
    question: str,
    normalized_query: Optional[str] = None,
    factual_claim: Optional[str] = None,
    search_query: Optional[str] = None,
    atomic_claims: Optional[List[str]] = None,
    subjective_part: str = "",
    route_type: str = "FACTUAL_CLAIM",
    time_scope: str = "general",
    classifier_data: Optional[Dict[str, Any]] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    graph = build_self_correct_graph(llm_fn=llm_fn, llm_model=llm_model)
    target = factual_claim or normalized_query or question
    resolved_search = search_query or neutralize_polarity_for_search(target) or target
    resolved_claims = [c for c in (atomic_claims or []) if c] or [target]

    init_state: FactCheckState = {
        "raw_query": question,
        "normalized_query": normalized_query or question,
        "factual_claim": target,
        "search_query": resolved_search,
        "atomic_claims": resolved_claims,
        "subjective_part": subjective_part,
        "current_query": resolved_search,
        "route_type": route_type,
        "time_scope": time_scope,
        "classifier_data": classifier_data,
        "documents": [],
        "claim_docs": {},
        "claim_top_probs": {},
        "claim_queries": {},
        "retry_count": 0,
        "used_web_fallback": False,
        "hallucination_retries": 0,
        "search_metrics": {},
        "trace": [],
        "timings": {},
    }
    t0 = time.perf_counter()
    result = graph.invoke(init_state)
    result["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v2.2 LangGraph 자가 교정 팩트체크 단독 테스트")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--route-type", type=str, default="FACTUAL_CLAIM")
    parser.add_argument("--time-scope", type=str, default="general")
    args = parser.parse_args()

    out = run_self_correct_factcheck(
        question=args.question,
        route_type=args.route_type,
        time_scope=args.time_scope,
    )
    print("\n=== [LangGraph 실행 추적(Trace)] ===")
    for i, step in enumerate(out.get("trace", []), 1):
        print(f"  {i}. {step}")
    print(
        f"\n[총 소요 시간] {out.get('total_elapsed_ms')} ms | "
        f"웹 보강: {out.get('used_web_fallback')} | 환각 통과: {out.get('hallucination_passed')}"
    )
    print("\n=== [최종 팩트체크 리포트] ===")
    print(out.get("final_report", ""))
