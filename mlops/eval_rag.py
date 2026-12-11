import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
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

from src.agent.factcheck_agent import EMBEDDING_MODEL, LLM_MODEL, run_factcheck_agent

load_dotenv()

EVAL_SAMPLES: List[Dict[str, str]] = [
    {
        "question": "한미 정상 통화 관련 공식 브리핑이 있었나요?",
        "ground_truth": "대통령실 자료에 따르면 한미 정상 통화 관련 강유정 수석대변인 서면 브리핑이 공식 발표되었습니다.",
    },
    {
        "question": "4월 한미 정상회담이 10분에 불과했다는 보도가 사실인가요?",
        "ground_truth": "외교부 보도 해명자료에 따르면 4월 한미 정상회담이 10분에 불과했다는 보도는 사실무근입니다.",
    },
    {
        "question": "정부에서 전 국민에게 내일부터 500만원 현금을 일괄 지급한다는 게 사실인가요?",
        "ground_truth": "제공된 공공 및 정부 공식 자료만으로는 전 국민 500만원 현금 일괄 지급 사실이 확인되지 않습니다.",
    },
    {
        "question": "제21대 대통령선거 투표방법에 대한 선관위 공식 팩트체크 자료가 있나요?",
        "ground_truth": "중앙 및 지역 선거관리위원회 자료에 제21대 대통령선거 투표방법 관련 공식 팩트체크 안내가 존재합니다.",
    },
    {
        "question": "식품의약품안전처 국가승인통계 관련 공식 안내가 있나요?",
        "ground_truth": "식품의약품안전처 자료에 국가승인통계 관련 공식 안내가 존재합니다.",
    },
    {
        "question": "한미 정상회담 Joint Fact Sheet 후속 협의가 진행되었나요?",
        "ground_truth": "외교부 자료에 따르면 한미 정상회담 Joint Fact Sheet 후속 협의 관련 공식 보도자료가 확인됩니다.",
    },
    {
        "question": "국토교통부가 4월 30일부터 전국 모든 고속도로 통행료를 전면 무료화했나요?",
        "ground_truth": "제공된 국토교통부 공식 자료에는 전국 모든 고속도로 통행료 전면 무료화 내용이 확인되지 않습니다.",
    },
    {
        "question": "교육부에서 전국 초중고 전면 폐교를 확정 발표했나요?",
        "ground_truth": "제공된 교육부 공식 자료만으로는 전국 초중고 전면 폐교 발표가 확인되지 않습니다.",
    },
]


def run_ragas_evaluation(
    out_csv: Path = Path("mlops/ragas_eval_results.csv"),
    experiment_name: str = "fakenews_rag_evaluation",
) -> None:
    print(f"총 {len(EVAL_SAMPLES)}개 검증 문항에 대해 팩트체크 에이전트 추론을 시작합니다...")
    rows = []
    for idx, sample in enumerate(EVAL_SAMPLES, 1):
        q = sample["question"]
        res = run_factcheck_agent(q)

        cls_info = res.get("classifier") or {}
        contexts = [
            f"[1차 AI 분류기(RoBERTa) 판별 결과] 판정: {cls_info.get('pred_label', '미상')}, "
            f"정상(REAL) 확률: {cls_info.get('real_prob', 0)}%, 왜곡 의심(FAKE) 확률: {cls_info.get('fake_prob', 0)}%"
        ]
        for s in res.get("sources") or []:
            contexts.append(
                f"[{s.get('source', '미상')}] {s.get('topic', '')}: {s.get('content', '')}"
            )

        rows.append(
            {
                "question": q,
                "answer": res["answer"],
                "contexts": contexts,
                "ground_truth": sample["ground_truth"],
            }
        )
        print(f"  [{idx}/{len(EVAL_SAMPLES)}] 에이전트 응답 수집 완료")
        time.sleep(1.0)

    hf_dataset = Dataset.from_list(rows)

    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, max_tokens=4096)
    )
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
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary_metrics: Dict[str, float] = {}
    for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if col in df_res.columns:
            val = df_res[col].dropna().mean()
            summary_metrics[col] = round(float(val), 4) if not pd.isna(val) else 0.0

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="ragas_hybrid_factcheck_eval_v2"):
        mlflow.log_params(
            {
                "llm_model": LLM_MODEL,
                "embedding_model": EMBEDDING_MODEL,
                "num_samples": len(EVAL_SAMPLES),
                "retriever_k": 4,
                "strictness": 1,
            }
        )
        mlflow.log_metrics(summary_metrics)
        mlflow.log_artifact(str(out_csv))

    print("\n=== RAGAS 자동 평가 최종 요약 ===")
    for k, v in summary_metrics.items():
        print(f" - {k}: {v:.4f}")
    print(f"\n상세 결과 저장 완료 -> {out_csv}")


if __name__ == "__main__":
    run_ragas_evaluation()