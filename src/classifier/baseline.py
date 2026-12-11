from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def run_baseline(
    data_csv: Path,
    model_out: Path,
    experiment_name: str = "fakenews_classifier",
) -> None:
    if not data_csv.exists():
        raise FileNotFoundError(f"학습 데이터가 없습니다: {data_csv}")

    df = pd.read_csv(data_csv).dropna(subset=["text", "label"])
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"].astype(str).tolist(),
        df["label"].astype(int).tolist(),
        test_size=0.2,
        stratify=df["label"].astype(int).tolist(),
        random_state=42,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="baseline_tfidf_logreg"):
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 4)

        preds = pipeline.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")

        mlflow.log_params(
            {
                "model_type": "TF-IDF + LogisticRegression",
                "ngram_range": "(1, 2)",
                "max_features": 10000,
                "dataset": str(data_csv),
                "train_size": len(X_train),
                "val_size": len(X_val),
            }
        )
        mlflow.log_metrics(
            {
                "val_accuracy": round(acc, 4),
                "val_macro_f1": round(f1, 4),
                "train_time_sec": train_sec,
            }
        )

        model_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_out)
        mlflow.log_artifact(str(model_out))

        print(f"[Baseline] Train Time: {train_sec}s | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")
        print("\n=== Baseline 검증 리포트 ===")
        print(classification_report(y_val, preds, target_names=["REAL(0)", "FAKE(1)"], digits=4))
        print(f"모델 저장 완료 -> {model_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + LogisticRegression 베이스라인 학습 및 MLflow 기록")
    parser.add_argument("--data-csv", type=str, default="data/processed/cls_dataset_clean.csv")
    parser.add_argument("--model-out", type=str, default="models/baseline_tfidf.joblib")
    parser.add_argument("--experiment", type=str, default="fakenews_classifier")
    args = parser.parse_args()

    run_baseline(
        data_csv=Path(args.data_csv),
        model_out=Path(args.model_out),
        experiment_name=args.experiment,
    )


if __name__ == "__main__":
    main()