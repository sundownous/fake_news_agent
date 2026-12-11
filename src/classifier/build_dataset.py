import argparse
import json
import re
import time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

AUGMENT_PROMPT = """너는 한국어 가짜뉴스 탐지 모델 학습을 위한 데이터 증강 생성기다.
아래 주어지는 [공식 사실 문장] 각각에 대해, 일반 온라인 커뮤니티나 낚시성 기사에서 유포될 법한 '거짓·왜곡·과장 버전' 문장을 1개씩 만들어라.

조건:
1. 각 문장은 원문과 같은 주제/기관을 다루되, 핵심 수치 변경, 대상/조건 왜곡, 없는 지원금·규제 신설, 단정적 과장 중 하나를 포함해 사실과 다르게 만들어라.
2. 원문과 동일한 개수의 문자열만 JSON 배열 형태로 출력하라. 다른 설명이나 마크다운 코드블록은 쓰지 마라.

[공식 사실 문장 목록]
{items}
"""


def parse_json_list(raw: str) -> list[str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("JSON 리스트 형식이 아닙니다.")
    return [str(x).strip() for x in data if str(x).strip()]


def build_classification_dataset(
    kb_csv: Path,
    out_csv: Path,
    sample_size: int = 300,
    batch_size: int = 15,
    sleep_sec: float = 2.0,
    model_name: str = "gemini-3.5-flash-lite",
) -> None:
    if not kb_csv.exists():
        raise FileNotFoundError(f"파일이 없습니다: {kb_csv}")

    df = pd.read_csv(kb_csv).dropna(subset=["topic", "source"]).reset_index(drop=True)
    n = min(sample_size, len(df))
    sampled = df.sample(n=n, random_state=42).reset_index(drop=True)

    real_texts = (
        "[" + sampled["source"].astype(str) + "] " + sampled["topic"].astype(str)
    ).tolist()

    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.7)
    records = []

    for start in range(0, len(real_texts), batch_size):
        batch = real_texts[start : start + batch_size]
        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(batch))
        try:
            resp = llm.invoke(AUGMENT_PROMPT.format(items=numbered))
            fake_batch = parse_json_list(resp.content)
        except Exception as e:
            print(f"배치 {start} 생성 건너뜀 ({e})")
            time.sleep(sleep_sec)
            continue

        pair_count = min(len(batch), len(fake_batch))
        for i in range(pair_count):
            records.append({"text": batch[i], "label": 0})
            records.append({"text": fake_batch[i], "label": 1})

        print(f"데이터 생성 진행: {min(start + batch_size, len(real_texts))} / {len(real_texts)}")
        time.sleep(sleep_sec)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(records).drop_duplicates(subset=["text"]).reset_index(drop=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"분류 학습 데이터 저장 완료: {out_csv} (총 {len(out_df)}건)")


def main() -> None:
    parser = argparse.ArgumentParser(description="가짜뉴스 분류기 학습 데이터셋 생성")
    parser.add_argument("--kb-csv", type=str, default="data/processed/kb_clean.csv")
    parser.add_argument("--out-csv", type=str, default="data/processed/cls_dataset.csv")
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--sleep-sec", type=float, default=2.0)
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    args = parser.parse_args()

    build_classification_dataset(
        kb_csv=Path(args.kb_csv),
        out_csv=Path(args.out_csv),
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        sleep_sec=args.sleep_sec,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()