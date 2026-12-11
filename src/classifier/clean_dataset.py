from pathlib import Path
import pandas as pd


def strip_agency_tag(text: str) -> str:
    s = str(text).strip()
    if s.startswith("[") and "]" in s:
        s = s.split("]", 1)[1].strip()
    return s


def main() -> None:
    in_path = Path("data/processed/cls_dataset.csv")
    out_path = Path("data/processed/cls_dataset_clean.csv")

    if not in_path.exists():
        raise FileNotFoundError(f"원본 데이터가 없습니다: {in_path}")

    df = pd.read_csv(in_path).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].apply(strip_agency_tag)
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"정제 완료 -> {out_path} (총 {len(df)}건)")
    print("라벨 분포:", df["label"].value_counts().to_dict())
    print("\n[REAL(0) 샘플 3건]")
    for t in df[df["label"] == 0]["text"].head(3):
        print(" -", t)
    print("\n[FAKE(1) 샘플 3건]")
    for t in df[df["label"] == 1]["text"].head(3):
        print(" -", t)


if __name__ == "__main__":
    main()