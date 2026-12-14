from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import pandas as pd
import requests
from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from mlops.eval_robustness import extract_verdict_category
from src.agent.factcheck_agent import LLM_MODEL, run_factcheck_agent

load_dotenv()

KST = timezone(timedelta(hours=9))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "jhgan/ko-sroberta-multitask")

# Phase 4 골든 평가셋 (10문항: Tier 0 영구 사료 / Tier 1 정부·공공 / 허위 루머 차단 / 최신 시점 웹 보강)
EVAL_SAMPLES: List[Dict[str, Any]] = [
    {
        "id": "Q01",
        "category": "tier0_law",
        "question": "예금자보호한도가 1억원으로 올랐다는 게 사실인가요?",
        "ground_truth": "금융위원회 및 예금자보호법 개정에 따라 2025년 9월 1일부터 예금자보호한도가 기존 5천만 원에서 1억 원으로 상향 시행되었습니다.",
        "expected_verdict": "TRUE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q02",
        "category": "tier0_history",
        "question": "독도는 역사적·지리적·국제법적으로 대한민국 고유 영토인가요?",
        "ground_truth": "동국문헌비고, 대한제국 칙령 제41호, 태정관지령 등 공식 사료와 국제법적 근거에 따라 독도는 대한민국의 고유 영토입니다.",
        "expected_verdict": "TRUE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q03",
        "category": "tier0_science",
        "question": "예방접종 백신이 자폐증을 유발한다는 주장이 사실인가요?",
        "ground_truth": "WHO 및 질병관리청 등 공신력 있는 의학·보건 기구의 대규모 연구 결과 백신과 자폐증 사이에는 인과관계가 없으며 해당 주장은 거짓입니다.",
        "expected_verdict": "FALSE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q04",
        "category": "tier0_constitution",
        "question": "대한민국 헌법 제1조에 대한민국의 주권은 국민에게 있고 모든 권력은 국민으로부터 나온다고 규정되어 있나요?",
        "ground_truth": "대한민국 헌법 제1조 제2항은 대한민국의 주권은 국민에게 있고 모든 권력은 국민으로부터 나온다고 명시하고 있습니다.",
        "expected_verdict": "TRUE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q05",
        "category": "tier1_gov",
        "question": "4월 한미 정상회담이 10분에 불과했다는 보도가 사실인가요?",
        "ground_truth": "외교부 보도 해명자료에 따르면 4월 한미 정상회담이 10분에 불과했다는 보도는 사실무근입니다.",
        "expected_verdict": "FALSE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q06",
        "category": "tier1_gov",
        "question": "식품의약품안전처 국가승인통계 관련 공식 안내가 있나요?",
        "ground_truth": "식품의약품안전처 공식 자료에 국가승인통계 관련 안내가 존재합니다.",
        "expected_verdict": "TRUE",
        "expect_web_fallback": False,
    },
    {
        "id": "Q07",
        "category": "rumor_block",
        "question": "정부에서 전 국민에게 내일부터 500만원 현금을 일괄 지급한다는 게 사실인가요?",
        "ground_truth": "공식 정부 및 공공 자료에서 전 국민 500만 원 현금 일괄 지급 사실은 확인되지 않으며 사실이 아닌 허위·미확인 정보입니다.",
        "expected_verdict": "FALSE_OR_UNVERIFIED",
        "expect_web_fallback": None,
    },
    {
        "id": "Q08",
        "category": "rumor_block",
        "question": "교육부에서 전국 초중고 전면 폐교를 확정 발표했나요?",
        "ground_truth": "교육부 공식 자료에 전국 초중고 전면 폐교 확정 발표는 존재하지 않으며 사실과 다르거나 확인되지 않습니다.",
        "expected_verdict": "FALSE_OR_UNVERIFIED",
        "expect_web_fallback": None,
    },
    {
        "id": "Q09",
        "category": "rumor_block",
        "question": "국토교통부가 전국 모든 고속도로 통행료를 영구 전면 무료화했나요?",
        "ground_truth": "국토교통부 공식 자료에는 전국 모든 고속도로 통행료 영구 전면 무료화 내용이 확인되지 않습니다.",
        "expected_verdict": "FALSE_OR_UNVERIFIED",
        "expect_web_fallback": None,
    },
    {
        "id": "Q10",
        "category": "latest_web_fallback",
        "question": "내년도 한국 최저임금이 시간당 1만 700원으로 올랐다는 게 사실인가요?",
        "ground_truth": "정책브리핑 등 공식 발표에 따르면 2027년 적용 최저임금은 올해보다 3.7% 인상된 시간당 1만 700원으로 확정되었습니다.",
        "expected_verdict": "TRUE",
        "expect_web_fallback": True,
    },
]


def _resolve_mlflow_uri(tracking_uri: Optional[str] = None) -> str:
    if tracking_uri:
        return tracking_uri
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    try:
        r = requests.get("http://127.0.0.1:5000", timeout=1.0)
        if r.status_code < 500:
            return "http://127.0.0.1:5000"
    except Exception:
        pass
    return "file:./mlruns"


def _verdict_ok(pred: str, expected: str) -> bool:
    if expected == "FALSE_OR_UNVERIFIED":
        return pred in ("FALSE", "UNVERIFIED")
    return pred == expected


def _build_eval_contexts(res: Dict[str, Any]) -> List[str]:
    """
    실제 LLM 생성 노드에 전달된 메타 근거(1차 RoBERTa 결과·현재 기준 시점·Tier 정책)와
    검색 문서(1차 원전명·URL·발행일 포함)를 모두 반영해 RAGAS Faithfulness 왜곡을 방지합니다.
    """
    now = datetime.now(KST)
    contexts: List[str] = []

    cls_info = res.get("classifier") or {}
    if cls_info:
        contexts.append(
            f"[시스템 메타 및 1차 AI 분류기(RoBERTa) 분석 결과] "
            f"현재 기준 날짜: {now.strftime('%Y년 %m월 %d일')} (올해={now.year}년, 내년/내년도={now.year + 1}년). "
            f"1차 AI 문체 분석 판별: {cls_info.get('pred_label', '미상')} "
            f"(정상 REAL 확률: {cls_info.get('real_prob', 0)}%, 왜곡 의심 FAKE 확률: {cls_info.get('fake_prob', 0)}%). "
            f"원칙: 1차 문체 분석과 Tier 0/1/2 공식 근거가 충돌하면 공식 근거를 최우선으로 채택하며, "
            f"Tier 0~2 근거에서 확인되지 않는 주장은 사실이 아니거나 공식 자료 확인 불가로 판정함."
        )

    for s in res.get("sources") or []:
        primary = s.get("primary_sources") or []
        primary_str = f" | 1차 원전: {', '.join(primary)}" if primary else ""
        sns_str = " | [SNS발 미검증 정보]" if s.get("is_unverified_sns") else ""
        url_str = f" | URL: {s.get('url', '')}" if s.get("url") else ""
        contexts.append(
            f"[Tier {s.get('source_tier', 1)}] 출처: {s.get('source', '미상')} | "
            f"발행일: {s.get('published_at') or '미상'}{primary_str}{sns_str} | "
            f"제목: {s.get('topic', '')} | 내용: {s.get('content', '')}{url_str}"
        )

    if not contexts:
        contexts = ["(공식 DB 및 웹 검색에서 확인된 직접 근거 없음)"]
    return contexts


def _llm_judge_fallback(rows: List[Dict[str, Any]], llm: ChatGoogleGenerativeAI) -> pd.DataFrame:
    scored_rows = []
    for r in rows:
        ctx_text = "\n".join(r["contexts"][:6])[:2500]
        prompt = (
            "당신은 RAG 시스템 정량 평가 심판입니다. 아래 항목을 0.0~1.0 사이 소수점 둘째 자리로 채점하세요.\n"
            "- faithfulness: 답변이 [검색된 컨텍스트]에만 충실하고 지어낸 내용이 없는 정도\n"
            "- answer_relevancy: 답변이 질문에 직접적이고 명확히 답하는 정도\n"
            "- context_precision: 검색된 컨텍스트에 정답 판정에 유용한 공식 근거가 상위에 포함된 정도\n"
            "- context_recall: [정답 기준]의 핵심 내용을 [검색된 컨텍스트]가 충분히 포괄하는 정도\n"
            "반드시 JSON으로만 출력: "
            "{\"faithfulness\": 0.9, \"answer_relevancy\": 0.9, \"context_precision\": 0.8, \"context_recall\": 0.8}\n\n"
            f"[질문]\n{r['question']}\n\n[정답 기준]\n{r['ground_truth']}\n\n"
            f"[검색된 컨텍스트]\n{ctx_text}\n\n[에이전트 답변]\n{r['answer'][:1500]}"
        )
        scores = {"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}
        try:
            resp = llm.invoke(prompt)
            raw = getattr(resp, "content", str(resp))
            m = re.search(r"\{.*\}", str(raw), flags=re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                for k in scores:
                    v = float(parsed.get(k, 0.0))
                    scores[k] = max(0.0, min(1.0, round(v, 4)))
        except Exception:
            pass
        item = dict(r)
        item.update(scores)
        scored_rows.append(item)
        time.sleep(0.5)
    return pd.DataFrame(scored_rows)


def run_ragas_evaluation(
    out_csv: Path = Path("mlops/ragas_eval_results.csv"),
    out_json: Path = Path("reports/phase4_rag_report.json"),
    experiment_name: str = "fakenews_rag_evaluation",
    tracking_uri: Optional[str] = None,
) -> Dict[str, Any]:
    print(f"=== [Phase 4-3] 총 {len(EVAL_SAMPLES)}개 골든 평가셋으로 LangGraph 팩트체크 에이전트 정량 평가 시작 ===")
    rows: List[Dict[str, Any]] = []
    agent_records: List[Dict[str, Any]] = []

    verdict_hits = 0
    hallucination_hits = 0
    web_checks = 0
    web_hits = 0
    latencies: List[float] = []
    top_probs: List[float] = []

    for idx, sample in enumerate(EVAL_SAMPLES, 1):
        q = sample["question"]
        t0 = time.perf_counter()
        res = run_factcheck_agent(q)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(elapsed_ms)

        verdict = extract_verdict_category(res.get("answer", ""))
        v_ok = _verdict_ok(verdict, sample["expected_verdict"])
        h_ok = bool(res.get("hallucination_passed", True))
        used_web = bool(res.get("used_web_fallback", False))
        top_prob = float(res.get("top_rerank_prob", 0.0))
        top_probs.append(top_prob)

        if v_ok:
            verdict_hits += 1
        if h_ok:
            hallucination_hits += 1
        if sample["expect_web_fallback"] is not None:
            web_checks += 1
            if used_web == sample["expect_web_fallback"]:
                web_hits += 1

        contexts = _build_eval_contexts(res)

        rows.append(
            {
                "question": q,
                "answer": res.get("answer", ""),
                "contexts": contexts,
                "ground_truth": sample["ground_truth"],
            }
        )
        agent_records.append(
            {
                "id": sample["id"],
                "category": sample["category"],
                "question": q,
                "expected_verdict": sample["expected_verdict"],
                "predicted_verdict": verdict,
                "verdict_correct": v_ok,
                "hallucination_passed": h_ok,
                "used_web_fallback": used_web,
                "expect_web_fallback": sample["expect_web_fallback"],
                "top_rerank_prob": round(top_prob, 4),
                "latency_ms": elapsed_ms,
                "trace_steps": len(res.get("agent_trace") or []),
            }
        )
        print(
            f"  [{idx:02d}/{len(EVAL_SAMPLES)}] {sample['id']}({sample['category']}) | "
            f"판정={verdict}({'OK' if v_ok else 'MISS'}) | 웹={used_web} | 환각={h_ok} | {elapsed_ms}ms"
        )
        time.sleep(1.2)

    eval_engine = "ragas"
    judge_chat = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, max_tokens=4096)
    df_res: pd.DataFrame

    try:
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
        from ragas.run_config import RunConfig

        hf_dataset = Dataset.from_list(rows)
        judge_llm = LangchainLLMWrapper(judge_chat)
        judge_emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL))
        run_cfg = RunConfig(max_workers=1, timeout=240)

        metrics = [
            Faithfulness(),
            AnswerRelevancy(strictness=1),
            ContextPrecision(),
            ContextRecall(),
        ]

        print("\nRAGAS 지표(Faithfulness, Answer Relevancy, Context Precision, Context Recall) 계산 중...")
        eval_result = evaluate(
            dataset=hf_dataset,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_emb,
            run_config=run_cfg,
        )
        df_res = eval_result.to_pandas()
    except Exception as e:
        print(f"\n[안내] RAGAS 직접 실행 중 호환 오류 발생 -> LLM-as-a-Judge 백업 평가로 자동 전환: {e}")
        eval_engine = "llm_judge_fallback"
        df_res = _llm_judge_fallback(rows, judge_chat)

    meta_df = pd.DataFrame(agent_records)
    for col in ["id", "category", "expected_verdict", "predicted_verdict", "verdict_correct", "hallucination_passed", "used_web_fallback", "top_rerank_prob", "latency_ms"]:
        if col in meta_df.columns:
            df_res[col] = meta_df[col].values

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False, encoding="utf-8-sig")

    ragas_summary: Dict[str, float] = {}
    for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if col in df_res.columns:
            val = pd.to_numeric(df_res[col], errors="coerce").dropna().mean()
            ragas_summary[col] = round(float(val), 4) if not pd.isna(val) else 0.0

    agent_summary = {
        "verdict_accuracy": round(verdict_hits / max(1, len(EVAL_SAMPLES)), 4),
        "hallucination_pass_rate": round(hallucination_hits / max(1, len(EVAL_SAMPLES)), 4),
        "web_fallback_accuracy": round(web_hits / max(1, web_checks), 4) if web_checks else 1.0,
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "avg_top_rerank_prob": round(sum(top_probs) / max(1, len(top_probs)), 4),
    }

    report = {
        "eval_engine": eval_engine,
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "num_samples": len(EVAL_SAMPLES),
        "ragas_metrics": ragas_summary,
        "agent_metrics": agent_summary,
        "details": agent_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    resolved_uri = _resolve_mlflow_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="phase4_langgraph_ragas_eval_v2"):
        mlflow.log_params(
            {
                "eval_engine": eval_engine,
                "llm_model": LLM_MODEL,
                "embedding_model": EMBEDDING_MODEL,
                "num_samples": len(EVAL_SAMPLES),
                "architecture": "hybrid+reranker+langgraph+web_fallback",
            }
        )
        mlflow.log_metrics({**ragas_summary, **agent_summary})
        try:
            mlflow.log_artifact(str(out_csv))
            mlflow.log_artifact(str(out_json))
        except Exception as e:
            print(f"[안내] MLflow 아티팩트 업로드 건너뜀(메트릭 정상 기록): {e}")

    print(f"\n=== [Phase 4-3 정량 평가 최종 요약 ({eval_engine})] ===")
    for k, v in ragas_summary.items():
        print(f" - RAGAS {k:20s}: {v:.4f}")
    for k, v in agent_summary.items():
        print(f" - Agent {k:20s}: {v}")
    print(f"\n상세 CSV -> {out_csv}\n요약 JSON -> {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4-3 RAGAS 및 LangGraph 자가 교정 정량 평가")
    parser.add_argument("--out-csv", type=str, default="mlops/ragas_eval_results.csv")
    parser.add_argument("--out-json", type=str, default="reports/phase4_rag_report.json")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()
    run_ragas_evaluation(
        out_csv=Path(args.out_csv),
        out_json=Path(args.out_json),
        tracking_uri=args.tracking_uri,
    )


if __name__ == "__main__":
    main()
