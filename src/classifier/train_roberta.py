import argparse
import copy
import time
from pathlib import Path
from typing import Optional

import mlflow
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class NewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 128):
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


def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def train_model(
    data_csv: Path,
    model_dir: Path,
    mode: str = "full",
    pretrained_name: str = "klue/roberta-base",
    epochs: int = 3,
    batch_size: int = 16,
    lr: Optional[float] = None,
    experiment_name: str = "fakenews_classifier",
) -> None:
    if not data_csv.exists():
        raise FileNotFoundError(f"학습 데이터가 없습니다: {data_csv}")

    df = pd.read_csv(data_csv).dropna(subset=["text", "label"])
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
        run_name = "klue_roberta_lora"
    else:
        effective_lr = lr if lr is not None else 2e-5
        run_name = "klue_roberta_full"

    model.to(device)
    trainable_params, total_params = count_parameters(model)
    trainable_ratio = round((trainable_params / total_params) * 100, 2)

    print(
        f"모드: {mode.upper()} | 디바이스: {device} | "
        f"학습 파라미터: {trainable_params:,} / {total_params:,} ({trainable_ratio}%)"
    )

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr)
    best_f1 = 0.0
    best_acc = 0.0
    model_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_type": f"{pretrained_name} ({mode})",
                "mode": mode,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": effective_lr,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_ratio_pct": trainable_ratio,
                "dataset": str(data_csv),
                "train_size": len(train_df),
                "val_size": len(val_df),
            }
        )

        t0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for batch in val_loader:
                    labels = batch.pop("labels").numpy()
                    batch = {k: v.to(device) for k, v in batch.items()}
                    logits = model(**batch).logits
                    pred = torch.argmax(logits, dim=-1).cpu().numpy()
                    preds.extend(pred)
                    trues.extend(labels)

            avg_loss = total_loss / len(train_loader)
            acc = accuracy_score(trues, preds)
            f1 = f1_score(trues, preds, average="macro")

            mlflow.log_metrics(
                {
                    "train_loss": round(avg_loss, 4),
                    "epoch_val_acc": round(acc, 4),
                    "epoch_val_f1": round(f1, 4),
                },
                step=epoch,
            )
            print(
                f"[Epoch {epoch}/{epochs}] Loss: {avg_loss:.4f} | "
                f"Val Acc: {acc:.4f} | Val F1: {f1:.4f}"
            )

            if f1 >= best_f1:
                best_f1 = f1
                best_acc = acc
                if mode == "lora":
                    merged_model = copy.deepcopy(model).merge_and_unload()
                    merged_model.save_pretrained(model_dir)
                else:
                    model.save_pretrained(model_dir)
                tokenizer.save_pretrained(model_dir)

        train_sec = round(time.perf_counter() - t0, 2)
        mlflow.log_metrics(
            {
                "val_accuracy": round(best_acc, 4),
                "val_macro_f1": round(best_f1, 4),
                "train_time_sec": train_sec,
            }
        )
        mlflow.log_artifacts(str(model_dir), artifact_path="model")

        print(f"\n=== 최종 검증 리포트 ({mode.upper()}, 소요시간: {train_sec}s) ===")
        print(classification_report(trues, preds, target_names=["REAL(0)", "FAKE(1)"], digits=4))
        print(f"최고 성능 모델 저장 완료 -> {model_dir}")


def predict_text(text: str, model_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()

    return {
        "real_prob": round(probs[0], 4),
        "fake_prob": round(probs[1], 4),
        "pred_label": "FAKE" if probs[1] >= 0.5 else "REAL",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KLUE-RoBERTa Full / LoRA 가짜뉴스 분류기 학습")
    parser.add_argument("--data-csv", type=str, default="data/processed/cls_dataset_clean.csv")
    parser.add_argument("--model-dir", type=str, default="models/roberta_fakenews")
    parser.add_argument("--mode", type=str, choices=["full", "lora"], default="full")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--experiment", type=str, default="fakenews_classifier")
    parser.add_argument("--predict", type=str, default=None)
    args = parser.parse_args()

    if args.predict:
        res = predict_text(args.predict, Path(args.model_dir))
        print("예측 결과:", res)
    else:
        train_model(
            data_csv=Path(args.data_csv),
            model_dir=Path(args.model_dir),
            mode=args.mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            experiment_name=args.experiment,
        )


if __name__ == "__main__":
    main()