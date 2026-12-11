import argparse
import re
from pathlib import Path
import pandas as pd


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def run_preprocess(input_csv: Path, out_dir: Path) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"입력 파일이 없습니다: {input_csv}")

    df = pd.read_csv(input_csv)
    expected_cols = ["source", "topic", "text", "url"]
    for col in expected_cols:
        if col not in df.columns:
            raise ValueError(f"필수 컬럼 '{col}'이 없습니다. 현재 컬럼: {df.columns.tolist()}")

    for col in expected_cols:
        df[col] = df[col].fillna("").astype(str).map(clean_text)

    df = df[df["text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["source", "topic", "text"]).reset_index(drop=True)
    df["doc_text"] = (
        "[" + df["source"] + "] " + df["topic"] + " | " + df["text"]
    ).str.strip()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "kb_clean.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"전처리 완료: {out_path} (총 {len(df)}건)")


def main() -> None:
    parser = argparse.ArgumentParser(description="정부/공공 팩트체크 KB 전처리")
    parser.add_argument(
        "--input-csv", type=str, default="data/raw/knowledge_base.csv"
    )
    parser.add_argument("--out-dir", type=str, default="data/processed")
    args = parser.parse_args()
    run_preprocess(Path(args.input_csv), Path(args.out_dir))


if __name__ == "__main__":
    main()
