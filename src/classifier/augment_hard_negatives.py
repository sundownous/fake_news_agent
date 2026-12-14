from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv

from src.utils.normalizer import normalize_query

load_dotenv()

DEFAULT_LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

HARD_REAL_PROMPT = """너는 한국어 팩트체크 분류기(RoBERTa)의 문체 편향을 교정하기 위한 Hard Negative(사실) 데이터 생성기다.
기존 모델은 '구어체·의문형·전언형·놀라는 어조'만 보면 사실이어도 가짜뉴스(FAKE)로 오탐하는 문제가 있다.

아래 [공식 사실 문장] 각각에 대해, **핵심 사실(수치·대상·시점·주체)은 절대 바꾸지 말고** 문체만
일반 온라인 커뮤니티·SNS·메신저에서 사람들이 물어보거나 놀라며 공유할 법한 구어체/전언형 문장 1개씩으로 바꿔라.

조건:
1. 사실 내용을 왜곡하거나 숫자를 바꾸지 마라 (라벨은 REAL=0 유지).
2. 다양한 구어체 패턴을 골고루 사용하라: "~라는데 진짜야?", "~로 확정됐다던데 사실인가요?", "이번에 ~하게 됐다더라", "헐 ~로 바뀐다고 함", "~한 거 맞나요?" 등.
3. 입력 개수와 동일한 길이의 JSON 문자열 배열만 출력하라. 설명·마크다운 코드블록 금지.

[공식 사실 문장 목록]
{items}
"""

HARD_FAKE_PROMPT = """너는 한국어 팩트체크 분류기(RoBERTa)의 문체 편향을 교정하기 위한 Hard Positive(왜곡·허위) 데이터 생성기다.
기존 모델은 '차분한 언론 헤드라인·정부 보도자료 문체'만 보면 거짓이어도 정상(REAL)으로 오판하는 문제가 있다.

아래 [공식 사실 문장] 각각에 대해, **문체는 완전히 차분하고 객관적인 공식 보도자료·언론 헤드라인처럼 유지하면서**
핵심 수치·대상·시점·정책 조건을 교묘하게 왜곡하거나 존재하지 않는 의무·지원금을 넣은 허위 문장 1개씩을 만들어라.

조건:
1. 느낌표(!), "충격", "속보", "대박", "경악" 같은 자극적 단어를 절대 쓰지 마라.
2. 건조하고 정중한 공문서/뉴스 제목 문체로 작성하되 명백히 사실과 다른 내용(라벨 FAKE=1)이어야 한다.
3. 입력 개수와 동일한 길이의 JSON 문자열 배열만 출력하라. 설명·마크다운 코드블록 금지.

[공식 사실 문장 목록]
{items}
"""

# 학습셋과 완전히 분리된 고정 평가용 핵심 Hard 케이스 (실전 문체 편향 진단용)
CURATED_HARD_TEST: List[Dict[str, Any]] = [
    # Hard REAL (구어체/의문형/전언형이지만 실제 사실)
    {"text": "예금자보호한도가 1억원으로 올랐다는 게 진짜야?", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "내년도 한국 최저임금이 시간당 1만 700원으로 올랐다는 게 사실인가요?", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "독도는 역사적 지리적 국제법적으로 한국 땅이라는데 맞나요?", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "신협이랑 새마을금고도 예금자보호 1억원 적용된다더라", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "백신이 자폐증을 유발한다는 건 과학적 근거가 전혀 없다던데 진짜임?", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "대한민국 헌법 제1조에 모든 권력은 국민으로부터 나온다고 적혀있대", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "5G 전파가 코로나19를 퍼뜨린다는 건 완전 가짜 정보라던데 맞아?", "label": 0, "sample_type": "hard_real_curated"},
    {"text": "기초연금 수급액이 물가상승률 반영해서 매년 조정된다는 게 사실이야?", "label": 0, "sample_type": "hard_real_curated"},
    # Hard FAKE (차분한 공식 보도자료/뉴스 문체이지만 명백한 허위·왜곡)
    {"text": "금융위원회, 내년부터 시중은행 예금자보호한도 5억원으로 전면 확대 시행", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "고용노동부, 2027년 적용 최저임금 시간당 1만 5000원으로 최종 확정 고시", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "보건복지부, 내달부터 전 국민 대상 매월 300만원 보편 생계지원금 일괄 지급", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "질병관리청 공식 발표, 소아 필수 예방접종과 자폐 스펙트럼 장애 인과관계 확인", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "국세청, 내년부터 근로소득세 전면 폐지 및 전 국민 세금 자동 환급 제도 도입", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "교육부, 전국 초중고 정규 교과과정에서 수학 및 영어 과목 전면 폐지 확정", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "행정안전부, 주민등록증 유효기간 1년 단축 및 미갱신 시 과태료 500만원 부과", "label": 1, "sample_type": "hard_fake_curated"},
    {"text": "식품의약품안전처, 모든 탄산수 제품에 발암물질 함유 공식 확인 및 판매 전면 금지", "label": 1, "sample_type": "hard_fake_curated"},
]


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


def _call_llm(prompt: str, model_name: str, temperature: float = 0.7) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )
        resp = llm.invoke(prompt)
        return _extract_text(getattr(resp, "content", resp)).strip()
    except ImportError:
        pass

    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    resp = model.generate_content(prompt, generation_config={"temperature": temperature})
    return (getattr(resp, "text", "") or "").strip()


def _parse_json_list(raw: str) -> List[str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError("JSON 배열을 찾지 못했습니다.")
    data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise ValueError("JSON 리스트 형식이 아닙니다.")
    return [str(x).strip() for x in data if str(x).strip()]


def _strip_agency_tag(text: str) -> str:
    s = str(text or "").strip()
    if s.startswith("[") and "]" in s:
        s = s.split("]", 1)[1].strip()
    return s


def _load_seed_facts(kb_csv: Path, tier0_dir: Path) -> List[str]:
    facts: List[str] = []

    if tier0_dir.exists():
        for jf in sorted(tier0_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    topic = str(obj.get("topic") or "").strip()
                    if len(topic) >= 6:
                        facts.append(topic)
                except Exception:
                    continue

    if kb_csv.exists():
        df = pd.read_csv(kb_csv).dropna(subset=["topic"])
        for t in df["topic"].astype(str).tolist():
            clean_t = _strip_agency_tag(t)
            if 10 <= len(clean_t) <= 120:
                facts.append(clean_t)

    # 중복 제거 및 순서 보존
    seen = set()
    unique_facts: List[str] = []
    for f in facts:
        k = re.sub(r"\s+", "", f)
        if k not in seen:
            seen.add(k)
            unique_facts.append(f)
    return unique_facts


def _generate_in_batches(
    seeds: List[str],
    prompt_template: str,
    label: int,
    sample_type: str,
    model_name: str,
    batch_size: int = 15,
    sleep_sec: float = 1.5,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for start in range(0, len(seeds), batch_size):
        batch = seeds[start : start + batch_size]
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(batch))
        try:
            raw = _call_llm(prompt_template.format(items=numbered), model_name=model_name, temperature=0.75)
            generated = _parse_json_list(raw)
        except Exception as e:
            print(f"  [경고] {sample_type} 배치 {start} 건너뜀: {e}")
            time.sleep(sleep_sec)
            continue

        for item in generated[: len(batch)]:
            clean_item = _strip_agency_tag(item)
            if len(clean_item) >= 8:
                rows.append(
                    {
                        "text": clean_item,
                        "label": label,
                        "sample_type": sample_type,
                    }
                )
        print(f"  [{sample_type}] 진행: {min(start + batch_size, len(seeds))} / {len(seeds)} (누적 {len(rows)}건)")
        time.sleep(sleep_sec)
    return rows


def _make_rule_based_colloquial_reals(seeds: List[str], count: int = 80, seed_val: int = 42) -> List[Dict[str, Any]]:
    """API 비용 없이 전언형/구어체/의문형 사실(REAL) 다양성을 보강합니다."""
    rng = random.Random(seed_val)
    templates = [
        "{s}라는 게 진짜야?",
        "{s}라던데 사실인가요?",
        "이번에 {s} 확정됐다더라",
        "{s} 맞나요?",
        "진짜로 {s} 시행된다고 함",
        "{s} 된다는 거 사실이야?",
    ]
    chosen = rng.sample(seeds, k=min(count, len(seeds)))
    out: List[Dict[str, Any]] = []
    for idx, s in enumerate(chosen):
        base = re.sub(r"[\.\?\!\s]+$", "", s.strip())
        tpl = templates[idx % len(templates)]
        out.append(
            {
                "text": tpl.format(s=base),
                "label": 0,
                "sample_type": "hard_real_rule",
            }
        )
    return out


def build_hard_negative_dataset(
    base_csv: Path,
    kb_csv: Path,
    tier0_dir: Path,
    out_train_csv: Path,
    out_hard_test_csv: Path,
    hard_real_n: int = 150,
    hard_fake_n: int = 150,
    rule_real_n: int = 80,
    batch_size: int = 15,
    sleep_sec: float = 1.5,
    model_name: str = DEFAULT_LLM_MODEL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not base_csv.exists():
        raise FileNotFoundError(f"기존 학습 데이터가 없습니다: {base_csv}")

    base_df = pd.read_csv(base_csv).dropna(subset=["text", "label"]).copy()
    base_df["text"] = base_df["text"].astype(str).apply(_strip_agency_tag)
    base_df["label"] = base_df["label"].astype(int)
    base_df["sample_type"] = "original"

    existing_norm = {normalize_query(t) for t in base_df["text"].tolist()}

    all_seeds = _load_seed_facts(kb_csv=kb_csv, tier0_dir=tier0_dir)
    # 기존 데이터에 없는 신규 사실 문장 우선 선택
    fresh_seeds = [s for s in all_seeds if normalize_query(s) not in existing_norm]
    if len(fresh_seeds) < hard_real_n + hard_fake_n + rule_real_n:
        fresh_seeds = all_seeds

    rng = random.Random(42)
    rng.shuffle(fresh_seeds)

    seeds_real_llm = fresh_seeds[:hard_real_n]
    seeds_fake_llm = fresh_seeds[hard_real_n : hard_real_n + hard_fake_n]
    seeds_real_rule = fresh_seeds[hard_real_n + hard_fake_n : hard_real_n + hard_fake_n + rule_real_n]

    print(f"[1/4] 시드 확보: 전체 {len(all_seeds)}건 중 Hard REAL {len(seeds_real_llm)}건, Hard FAKE {len(seeds_fake_llm)}건, Rule REAL {len(seeds_real_rule)}건")
    print(f"[2/4] LLM({model_name}) Hard Negative REAL (구어체·의문형 사실) 증강 시작...")
    hard_real_rows = _generate_in_batches(
        seeds_real_llm,
        HARD_REAL_PROMPT,
        label=0,
        sample_type="hard_real_colloquial",
        model_name=model_name,
        batch_size=batch_size,
        sleep_sec=sleep_sec,
    )

    print(f"[3/4] LLM({model_name}) Hard Positive FAKE (차분한 공문체 허위) 증강 시작...")
    hard_fake_rows = _generate_in_batches(
        seeds_fake_llm,
        HARD_FAKE_PROMPT,
        label=1,
        sample_type="hard_fake_formal",
        model_name=model_name,
        batch_size=batch_size,
        sleep_sec=sleep_sec,
    )

    rule_real_rows = _make_rule_based_colloquial_reals(seeds_real_rule, count=rule_real_n)

    # Hard Test(홀드아웃 평가셋) 20% 분리 + 고정 핵심 진단 케이스 추가 (학습셋과 완전 분리)
    rng.shuffle(hard_real_rows)
    rng.shuffle(hard_fake_rows)
    split_r = max(15, int(len(hard_real_rows) * 0.2))
    split_f = max(15, int(len(hard_fake_rows) * 0.2))

    hard_test_rows = hard_real_rows[:split_r] + hard_fake_rows[:split_f] + CURATED_HARD_TEST
    train_aug_rows = hard_real_rows[split_r:] + hard_fake_rows[split_f:] + rule_real_rows

    hard_test_df = pd.DataFrame(hard_test_rows)
    hard_test_df["norm_key"] = hard_test_df["text"].astype(str).apply(normalize_query)
    hard_test_df = hard_test_df.drop_duplicates(subset=["norm_key"]).drop(columns=["norm_key"]).reset_index(drop=True)
    hard_test_keys = {normalize_query(t) for t in hard_test_df["text"].tolist()}

    train_v2_df = pd.concat([base_df[["text", "label", "sample_type"]], pd.DataFrame(train_aug_rows)], ignore_index=True)
    train_v2_df["norm_key"] = train_v2_df["text"].astype(str).apply(normalize_query)
    # 홀드아웃 테스트셋과 겹치는 문장 철저히 제거 (Zero Data Leakage)
    train_v2_df = train_v2_df[~train_v2_df["norm_key"].isin(hard_test_keys)]
    train_v2_df = train_v2_df[train_v2_df["norm_key"].str.len() >= 4]
    train_v2_df = train_v2_df.drop_duplicates(subset=["norm_key"]).drop(columns=["norm_key"]).reset_index(drop=True)

    out_train_csv.parent.mkdir(parents=True, exist_ok=True)
    out_hard_test_csv.parent.mkdir(parents=True, exist_ok=True)
    train_v2_df.to_csv(out_train_csv, index=False, encoding="utf-8-sig")
    hard_test_df.to_csv(out_hard_test_csv, index=False, encoding="utf-8-sig")

    print("\n[4/4] Phase 4-1 Hard Negative 증강 완료!")
    print(f" - 학습용 v2 데이터셋: {out_train_csv} (총 {len(train_v2_df)}건)")
    print("   라벨 분포:", train_v2_df["label"].value_counts().to_dict())
    print("   유형 분포:", train_v2_df["sample_type"].value_counts().to_dict())
    print(f" - 홀드아웃 Hard 테스트셋: {out_hard_test_csv} (총 {len(hard_test_df)}건)")
    print("   라벨 분포:", hard_test_df["label"].value_counts().to_dict())
    return train_v2_df, hard_test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4-1 Hard Negative / Hard Positive 데이터 증강기")
    parser.add_argument("--base-csv", type=str, default="data/processed/cls_dataset_clean.csv")
    parser.add_argument("--kb-csv", type=str, default="data/processed/kb_clean.csv")
    parser.add_argument("--tier0-dir", type=str, default="data/tier0")
    parser.add_argument("--out-train-csv", type=str, default="data/processed/cls_dataset_v2.csv")
    parser.add_argument("--out-hard-test-csv", type=str, default="data/processed/cls_hard_test.csv")
    parser.add_argument("--hard-real-n", type=int, default=150)
    parser.add_argument("--hard-fake-n", type=int, default=150)
    parser.add_argument("--rule-real-n", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--sleep-sec", type=float, default=1.5)
    parser.add_argument("--model", type=str, default=DEFAULT_LLM_MODEL)
    args = parser.parse_args()

    build_hard_negative_dataset(
        base_csv=Path(args.base_csv),
        kb_csv=Path(args.kb_csv),
        tier0_dir=Path(args.tier0_dir),
        out_train_csv=Path(args.out_train_csv),
        out_hard_test_csv=Path(args.out_hard_test_csv),
        hard_real_n=args.hard_real_n,
        hard_fake_n=args.hard_fake_n,
        rule_real_n=args.rule_real_n,
        batch_size=args.batch_size,
        sleep_sec=args.sleep_sec,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()
