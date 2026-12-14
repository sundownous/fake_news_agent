from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
import requests
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.normalizer import normalize_query


class NewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def count_parameters(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def _resolve_mlflow_tracking_uri(tracking_uri: Optional[str] = None) -> str:
    if tracking_uri:
        return tracking_uri
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    # Docker MLflow 서버(localhost:5000)가 떠 있으면 우선 연결
    try:
        r = requests.get("http://127.0.0.1:5000", timeout=1.0)
        if r.status_code < 500:
            return "http://127.0.0.1:5000"
    except Exception:
        pass
    return "file:./mlruns"


def _compute_metrics(trues: List[int], preds: List[int], fake_probs: List[float]) -> Dict[str, Any]:
    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, average="macro")
    try:
        auc = roc_auc_score(trues, fake_probs) if len(set(trues)) > 1 else 0.0
    except Exception:
        auc = 0.0

    cm = confusion_matrix(trues, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_model_on_csv(
    model_dir: Path,
    eval_csv: Path,
    batch_size: int = 16,
    apply_normalizer: bool = True,
) -> Dict[str, Any]:
    if not model_dir.exists():
        raise FileNotFoundError(f"평가할 모델 디렉터리가 없습니다: {model_dir}")
    if not eval_csv.exists():
        raise FileNotFoundError(f"평가 CSV가 없습니다: {eval_csv}")

    df = pd.read_csv(eval_csv).dropna(subset=["text", "label"]).copy()
    texts = df["text"].astype(str).tolist()
    if apply_normalizer:
        texts = [normalize_query(t) for t in texts]
    labels = df["label"].astype(int).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    ds = NewsDataset(texts, labels, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size)

    preds: List[int] = []
    fake_probs: List[float] = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            probs = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
            fake_probs.extend(probs[:, 1].tolist())
            preds.extend(np.argmax(probs, axis=-1).tolist())

    metrics = _compute_metrics(labels, preds, fake_probs)
    metrics["num_samples"] = len(labels)
    metrics["model_dir"] = str(model_dir)
    metrics["eval_csv"] = str(eval_csv)

    # 세부 sample_type별 정확도 집계
    if "sample_type" in df.columns:
        by_type: Dict[str, Any] = {}
        df_eval = df.copy()
        df_eval["pred"] = preds
        for stype, grp in df_eval.groupby("sample_type"):
            by_type[str(stype)] = {
                "count": int(len(grp)),
                "accuracy": round(float((grp["label"] == grp["pred"]).mean()), 4),
            }
        metrics["by_sample_type"] = by_type

    return metrics


def train_model(
    data_csv: Path,
    model_dir: Path,
    mode: str = "full",
    pretrained_name: str = "klue/roberta-base",
    epochs: int = 3,
    batch_size: int = 16,
    lr: Optional[float] = None,
    experiment_name: str = "fakenews_classifier",
    apply_normalizer: bool = True,
    hard_test_csv: Optional[Path] = None,
    backup_before_dir: Optional[Path] = None,
    comparison_out: Optional[Path] = None,
    tracking_uri: Optional[str] = None,
    run_tag: str = "v2_hardneg",
) -> None:
    if not data_csv.exists():
        raise FileNotFoundError(f"학습 데이터가 없습니다: {data_csv}")

    # 1) 기존 모델이 존재하면 Before 백업 및 Hard Test 사전 벤치마크
    before_metrics: Optional[Dict[str, Any]] = None
    if model_dir.exists() and (model_dir / "config.json").exists():
        if backup_before_dir and not backup_before_dir.exists():
            shutil.copytree(model_dir, backup_before_dir)
            print(f"[백업 완료] 기존 모델 -> {backup_before_dir}")
        if hard_test_csv and hard_test_csv.exists():
            before_metrics = evaluate_model_on_csv(
                model_dir=model_dir,
                eval_csv=hard_test_csv,
                batch_size=batch_size,
                apply_normalizer=apply_normalizer,
            )
            print("\n=== [BEFORE] 기존 모델 Hard Test 벤치마크 ===")
            print(
                f"  Acc: {before_metrics['accuracy']:.4f} | Macro-F1: {before_metrics['macro_f1']:.4f} | "
                f"ROC-AUC: {before_metrics['roc_auc']:.4f} | FPR(사실->가짜 오탐률): {before_metrics['fpr']:.4f}"
            )

    df = pd.read_csv(data_csv).dropna(subset=["text", "label"]).copy()
    if apply_normalizer:
        df["text"] = df["text"].astype(str).apply(normalize_query)
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    model = AutoModelForSequenceClassification.from_pretrained(pretrained_name, num_labels=2)

    if mode == "lora":
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query", "value"],
        )
        model = get_peft_model(model, lora_cfg)
        effective_lr = lr if lr is not None else 3e-4
        run_name = f"klue_roberta_lora_{run_tag}"
    else:
        effective_lr = lr if lr is not None else 2e-5
        run_name = f"klue_roberta_full_{run_tag}"

    model.to(device)
    trainable_params, total_params = count_parameters(model)
    trainable_ratio = round((trainable_params / total_params) * 100, 2)

    print(
        f"\n모드: {mode.upper()} | 디바이스: {device} | 정규화 일치: {apply_normalizer} | "
        f"학습 파라미터: {trainable_params:,} / {total_params:,} ({trainable_ratio}%)"
    )
    print(f"학습셋: {len(train_df)}건 | 검증셋: {len(val_df)}건")

    train_ds = NewsDataset(
        train_df["text"].astype(str).tolist(),
        train_df["label"].astype(int).tolist(),
        tokenizer,
    )
    val_ds = NewsDataset(
        val_df["text"].astype(str).tolist(),
        val_df["label"].astype(int).tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=0.01)
    best_f1 = -1.0
    best_metrics: Dict[str, Any] = {}
    model_dir.mkdir(parents=True, exist_ok=True)

    resolved_uri = _resolve_mlflow_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    print(f"MLflow Tracking URI: {resolved_uri} (Experiment: {experiment_name})")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_type": f"{pretrained_name} ({mode})",
                "mode": mode,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": effective_lr,
                "apply_normalizer": apply_normalizer,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_ratio_pct": trainable_ratio,
                "dataset": str(data_csv),
                "train_size": len(train_df),
                "val_size": len(val_df),
            }
        )

        t0 = time.perf_counter()
        last_trues: List[int] = []
        last_preds: List[int] = []

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            model.eval()
            preds, trues, fake_probs = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    labels = batch.pop("labels").numpy().tolist()
                    batch = {k: v.to(device) for k, v in batch.items()}
                    probs = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
                    fake_probs.extend(probs[:, 1].tolist())
                    preds.extend(np.argmax(probs, axis=-1).tolist())
                    trues.extend(labels)

            avg_loss = total_loss / max(1, len(train_loader))
            m = _compute_metrics(trues, preds, fake_probs)
            last_trues, last_preds = trues, preds

            mlflow.log_metrics(
                {
                    "train_loss": round(avg_loss, 4),
                    "epoch_val_acc": m["accuracy"],
                    "epoch_val_f1": m["macro_f1"],
                    "epoch_val_auc": m["roc_auc"],
                    "epoch_val_fpr": m["fpr"],
                },
                step=epoch,
            )
            print(
                f"[Epoch {epoch}/{epochs}] Loss: {avg_loss:.4f} | "
                f"Val Acc: {m['accuracy']:.4f} | Val F1: {m['macro_f1']:.4f} | "
                f"AUC: {m['roc_auc']:.4f} | FPR: {m['fpr']:.4f}"
            )

            if m["macro_f1"] >= best_f1:
                best_f1 = m["macro_f1"]
                best_metrics = m
                if mode == "lora":
                    merged_model = copy.deepcopy(model).merge_and_unload()
                    merged_model.save_pretrained(model_dir)
                else:
                    model.save_pretrained(model_dir)
                tokenizer.save_pretrained(model_dir)

        train_sec = round(time.perf_counter() - t0, 2)
        final_log_metrics: Dict[str, float] = {
            "val_accuracy": best_metrics.get("accuracy", 0.0),
            "val_macro_f1": best_metrics.get("macro_f1", 0.0),
            "val_roc_auc": best_metrics.get("roc_auc", 0.0),
            "val_fpr": best_metrics.get("fpr", 0.0),
            "train_time_sec": train_sec,
        }

        after_metrics: Optional[Dict[str, Any]] = None
        if hard_test_csv and hard_test_csv.exists():
            after_metrics = evaluate_model_on_csv(
                model_dir=model_dir,
                eval_csv=hard_test_csv,
                batch_size=batch_size,
                apply_normalizer=apply_normalizer,
            )
            final_log_metrics["hard_test_acc"] = after_metrics["accuracy"]
            final_log_metrics["hard_test_f1"] = after_metrics["macro_f1"]
            final_log_metrics["hard_test_auc"] = after_metrics["roc_auc"]
            final_log_metrics["hard_test_fpr"] = after_metrics["fpr"]
            if before_metrics:
                final_log_metrics["hard_test_acc_gain"] = round(
                    after_metrics["accuracy"] - before_metrics["accuracy"], 4
                )
                final_log_metrics["hard_test_fpr_drop"] = round(
                    before_metrics["fpr"] - after_metrics["fpr"], 4
                )

        mlflow.log_metrics(final_log_metrics)
        try:
            mlflow.log_artifacts(str(model_dir), artifact_path="model")
        except Exception as e:
            print(f"[안내] MLflow 원격 아티팩트 업로드 건너뜀(메트릭은 정상 기록됨): {e}")

        print(f"\n=== 최종 검증 리포트 ({mode.upper()}, 소요시간: {train_sec}s) ===")
        print(classification_report(last_trues, last_preds, target_names=["REAL(0)", "FAKE(1)"], digits=4))
        print(f"최고 성능 모델 저장 완료 -> {model_dir}")

        if after_metrics:
            print("\n=== [AFTER] 재학습 모델 Hard Test 벤치마크 ===")
            print(
                f"  Acc: {after_metrics['accuracy']:.4f} | Macro-F1: {after_metrics['macro_f1']:.4f} | "
                f"ROC-AUC: {after_metrics['roc_auc']:.4f} | FPR(사실->가짜 오탐률): {after_metrics['fpr']:.4f}"
            )
            if after_metrics.get("by_sample_type"):
                print("  유형별 정확도:", after_metrics["by_sample_type"])

        if comparison_out:
            comparison_out.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "mode": mode,
                "epochs": epochs,
                "train_time_sec": train_sec,
                "val_best": best_metrics,
                "hard_test_before": before_metrics,
                "hard_test_after": after_metrics,
            }
            comparison_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Before/After 비교 리포트 저장 완료 -> {comparison_out}")


def predict_text(text: str, model_dir: Path, apply_normalizer: bool = True) -> dict:
    clean_text = normalize_query(text) if apply_normalizer else text
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    inputs = tokenizer(clean_text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()

    return {
        "normalized_text": clean_text,
        "real_prob": round(probs[0], 4),
        "fake_prob": round(probs[1], 4),
        "pred_label": "FAKE" if probs[1] >= 0.5 else "REAL",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KLUE-RoBERTa Full / LoRA 가짜뉴스 분류기 학습 및 평가")
    parser.add_argument("--data-csv", type=str, default="data/processed/cls_dataset_v2.csv")
    parser.add_argument("--model-dir", type=str, default="models/roberta_fakenews")
    parser.add_argument("--mode", type=str, choices=["full", "lora"], default="lora")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--experiment", type=str, default="fakenews_classifier")
    parser.add_argument("--hard-test-csv", type=str, default="data/processed/cls_hard_test.csv")
    parser.add_argument("--backup-dir", type=str, default="models/roberta_fakenews_v1_backup")
    parser.add_argument("--comparison-out", type=str, default="reports/phase4_classifier_comparison.json")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--predict", type=str, default=None)
    args = parser.parse_args()

    apply_norm = not args.no_normalize

    if args.predict:
        res = predict_text(args.predict, Path(args.model_dir), apply_normalizer=apply_norm)
        print("예측 결과:", res)
    elif args.eval_only:
        res = evaluate_model_on_csv(
            model_dir=Path(args.model_dir),
            eval_csv=Path(args.hard_test_csv),
            batch_size=args.batch_size,
            apply_normalizer=apply_norm,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        train_model(
            data_csv=Path(args.data_csv),
            model_dir=Path(args.model_dir),
            mode=args.mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            experiment_name=args.experiment,
            apply_normalizer=apply_norm,
            hard_test_csv=Path(args.hard_test_csv) if args.hard_test_csv else None,
            backup_before_dir=Path(args.backup_dir) if args.backup_dir else None,
            comparison_out=Path(args.comparison_out) if args.comparison_out else None,
            tracking_uri=args.tracking_uri,
        )


if __name__ == "__main__":
    main()
