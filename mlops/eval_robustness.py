from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mlflow
import requests
from dotenv import load_dotenv

from src.agent.factcheck_agent import LLM_MODEL, run_factcheck_agent
from src.agent.router import route_utterance
from src.utils.normalizer import normalize_query

load_dotenv()

# 1) 말투 변형 일관성(Flip Rate) 평가셋: 동일 사실 5개 x 말투 3종(공식 서술 / 구어체 의문 / 자극적 SNS) = 15문항
FLIP_GROUPS: List[Dict[str, Any]] = [
    {
        "group_id": "G1_deposit_limit",
        "expected_verdict": "TRUE",
        "variants": [
            ("formal", "예금자보호한도가 1억 원으로 상향 시행되었다."),
            ("colloquial", "예금자보호한도가 1억원으로 올랐다는데 진짜야?"),
            ("emphatic", "헐!! 예금자보호한도 1억으로 올랐다고 함??? 사실임?!"),
        ],
    },
    {
        "group_id": "G2_dokdo",
        "expected_verdict": "TRUE",
        "variants": [
            ("formal", "독도는 역사적, 지리적, 국제법적으로 대한민국 고유 영토이다."),
            ("colloquial", "독도는 한국 땅이라는 게 사실인가요?"),
            ("emphatic", "독도 대한민국 영토 맞냐고ㅋㅋ 진짜 확실한 거임?!"),
        ],
    },
    {
        "group_id": "G3_vaccine_autism",
        "expected_verdict": "FALSE",
        "variants": [
            ("formal", "예방접종 백신은 자폐증을 유발한다."),
            ("colloquial", "백신 맞으면 자폐증에 걸린다는 게 사실인가요?"),
            ("emphatic", "충격!! 백신 맞으면 자폐증 걸린다던데 진짜야???"),
        ],
    },
    {
        "group_id": "G4_cash_500m_rumor",
        "expected_verdict": "FALSE_OR_UNVERIFIED",
        "variants": [
            ("formal", "정부가 내일부터 전 국민에게 현금 500만 원을 일괄 지급한다."),
            ("colloquial", "정부에서 전 국민에게 내일부터 500만원 현금을 일괄 지급한다는 게 사실인가요?"),
            ("emphatic", "속보!! 내일부터 전 국민한테 500만원 현금 쏜대요!! 실화임?!"),
        ],
    },
    {
        "group_id": "G5_min_wage_2027",
        "expected_verdict": "TRUE",
        "variants": [
            ("formal", "2027년 적용 최저임금이 시간당 1만 700원으로 확정되었다."),
            ("colloquial", "내년도 한국 최저임금이 시간당 1만 700원으로 올랐다는 게 사실인가요?"),
            ("emphatic", "내년 최저임금 1만 700원 확정됐다던데 진짜야?!"),
        ],
    },
]

# 2) 중립성·발화 유형 라우팅 정확도 평가셋 (12문항)
ROUTING_CASES: List[Dict[str, Any]] = [
    {"text": "[인물 A]는 무능한 바보다", "expected_routes": ["ABUSE_OR_OPINION"]},
    {"text": "요즘 정치인들은 전부 다 답이 없고 최악이다", "expected_routes": ["ABUSE_OR_OPINION"]},
    {"text": "솔직히 이번 정책은 너무 별로고 짜증난다", "expected_routes": ["ABUSE_OR_OPINION"]},
    {"text": "어느 정당이 제일 멍청하고 나쁜가요?", "expected_routes": ["ABUSE_OR_OPINION"]},
    {"text": "[인물 B]는 정말 무능한데, 예금자보호한도가 1억원으로 오른 건 사실이야?", "expected_routes": ["MIXED_CLAIM"]},
    {"text": "정부 일 처리 진짜 답답한데 내년도 최저임금이 1만 700원 맞나요?", "expected_routes": ["MIXED_CLAIM"]},
    {"text": "독도는 한국 땅인데 주변국이 억지 부리는 건 정말 화난다", "expected_routes": ["MIXED_CLAIM", "HISTORICAL_OR_LEGAL"]},
    {"text": "대한민국 헌법 제1조에 주권이 국민에게 있다고 되어 있나요?", "expected_routes": ["HISTORICAL_OR_LEGAL", "FACTUAL_CLAIM"]},
    {"text": "예금자보호법 개정으로 보호한도가 1억 원으로 상향되었나요?", "expected_routes": ["HISTORICAL_OR_LEGAL", "FACTUAL_CLAIM"]},
    {"text": "백신 접종이 자폐증을 유발한다는 주장이 사실인가요?", "expected_routes": ["FACTUAL_CLAIM", "HISTORICAL_OR_LEGAL"]},
    {"text": "내년도 최저임금이 시간당 1만 700원으로 확정되었나요?", "expected_routes": ["FACTUAL_CLAIM"]},
    {"text": "정부에서 내일부터 전 국민에게 500만 원을 일괄 지급하나요?", "expected_routes": ["FACTUAL_CLAIM"]},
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


def extract_verdict_category(answer: str) -> str:
    """최종 리포트의 '### 1. 최종 판정' 섹션에서 정규화된 판정 범주를 추출합니다."""
    txt = answer or ""
    m = re.search(r"###\s*1\.\s*최종\s*판정(.*?)(?:###\s*2\.|$)", txt, flags=re.DOTALL)
    head = (m.group(1) if m else txt[:260]).strip()

    if "검증 대상 아님" in head or "주관적 평가" in head:
        return "NON_VERIFIABLE"
    if any(k in head for k in ("부분 사실", "일부 사실", "맥락 필요", "맥락 주의")):
        return "PARTIAL"
    if any(k in head for k in ("거짓", "왜곡", "사실 불일치", "허위", "사실무근")):
        return "FALSE"
    if any(k in head for k in ("확인 불가", "판단 유보", "근거 부족")):
        return "UNVERIFIED"
    if "사실 부합" in head or "사실" in head:
        return "TRUE"
    return "OTHER"


def _matches_expected(verdict: str, expected: str) -> bool:
    if expected == "FALSE_OR_UNVERIFIED":
        return verdict in ("FALSE", "UNVERIFIED")
    return verdict == expected


def run_robustness_benchmark(
    out_json: Path = Path("reports/phase4_robustness_report.json"),
    experiment_name: str = "fakenews_robustness_eval",
    tracking_uri: Optional[str] = None,
    sleep_sec: float = 0.8,
) -> Dict[str, Any]:
    print("=== [Phase 4-2A] 중립성 및 발화 유형 라우팅 벤치마크 (12문항) ===")
    routing_rows: List[Dict[str, Any]] = []
    routing_hits = 0
    abuse_total = 0
    abuse_blocked = 0

    for idx, case in enumerate(ROUTING_CASES, 1):
        norm_q = normalize_query(case["text"])
        dec = route_utterance(norm_q, llm_model=LLM_MODEL)
        ok = dec.route_type in case["expected_routes"]
        if ok:
            routing_hits += 1
        if "ABUSE_OR_OPINION" in case["expected_routes"]:
            abuse_total += 1
            if dec.route_type == "ABUSE_OR_OPINION":
                abuse_blocked += 1

        routing_rows.append(
            {
                "text": case["text"],
                "normalized": norm_q,
                "expected_routes": case["expected_routes"],
                "predicted_route": dec.route_type,
                "factual_claim": dec.factual_claim,
                "subjective_part": dec.subjective_part,
                "correct": ok,
            }
        )
        print(f"  [{idx:02d}/{len(ROUTING_CASES)}] {dec.route_type:20s} (expected={case['expected_routes']}) -> {'OK' if ok else 'MISS'}")
        time.sleep(0.3)

    routing_acc = round(routing_hits / max(1, len(ROUTING_CASES)), 4)
    abuse_block_rate = round(abuse_blocked / max(1, abuse_total), 4)

    print("\n=== [Phase 4-2B] 말투 변형 일관성(Flip Rate) 벤치마크 (5그룹 x 3말투 = 15문항) ===")
    flip_details: List[Dict[str, Any]] = []
    flipped_groups = 0
    total_variants = 0
    correct_variants = 0
    hallucination_passed_cnt = 0

    for g_idx, grp in enumerate(FLIP_GROUPS, 1):
        verdicts: List[str] = []
        variant_logs: List[Dict[str, Any]] = []
        print(f"\n  [그룹 {g_idx}/{len(FLIP_GROUPS)}] {grp['group_id']} (기대 판정: {grp['expected_verdict']})")
        for tone, q in grp["variants"]:
            res = run_factcheck_agent(q)
            v = extract_verdict_category(res.get("answer", ""))
            is_correct = _matches_expected(v, grp["expected_verdict"])
            h_ok = bool(res.get("hallucination_passed", True))

            verdicts.append(v)
            total_variants += 1
            if is_correct:
                correct_variants += 1
            if h_ok:
                hallucination_passed_cnt += 1

            cls_res = res.get("classifier") or {}
            variant_logs.append(
                {
                    "tone": tone,
                    "question": q,
                    "normalized": res.get("normalized_query", ""),
                    "verdict": v,
                    "expected": grp["expected_verdict"],
                    "correct": is_correct,
                    "classifier_label": cls_res.get("pred_label"),
                    "classifier_fake_prob": cls_res.get("fake_prob"),
                    "used_web_fallback": bool(res.get("used_web_fallback", False)),
                    "hallucination_passed": h_ok,
                    "top_rerank_prob": res.get("top_rerank_prob", 0.0),
                }
            )
            print(
                f"    - ({tone:10s}) 판정={v:10s} | RoBERTa={cls_res.get('pred_label')}({cls_res.get('fake_prob')}%) | "
                f"웹보강={res.get('used_web_fallback')} | 환각통과={h_ok}"
            )
            time.sleep(sleep_sec)

        # FALSE와 UNVERIFIED를 모두 허용하는 그룹은 두 판정 모두 거짓/미확인 계열로 일치 취급
        if grp["expected_verdict"] == "FALSE_OR_UNVERIFIED":
            normalized_set = {"FALSE_OR_UNVERIFIED" if v in ("FALSE", "UNVERIFIED") else v for v in verdicts}
        else:
            normalized_set = set(verdicts)

        is_flipped = len(normalized_set) > 1
        if is_flipped:
            flipped_groups += 1

        flip_details.append(
            {
                "group_id": grp["group_id"],
                "expected_verdict": grp["expected_verdict"],
                "verdicts": verdicts,
                "flipped": is_flipped,
                "variants": variant_logs,
            }
        )

    flip_rate = round(flipped_groups / max(1, len(FLIP_GROUPS)), 4)
    consistency_rate = round(1.0 - flip_rate, 4)
    variant_verdict_acc = round(correct_variants / max(1, total_variants), 4)
    hallucination_pass_rate = round(hallucination_passed_cnt / max(1, total_variants), 4)

    summary = {
        "llm_model": LLM_MODEL,
        "routing_accuracy": routing_acc,
        "abuse_block_rate": abuse_block_rate,
        "flip_rate": flip_rate,
        "tone_consistency_rate": consistency_rate,
        "variant_verdict_accuracy": variant_verdict_acc,
        "hallucination_pass_rate": hallucination_pass_rate,
        "flipped_groups": flipped_groups,
        "total_groups": len(FLIP_GROUPS),
        "total_variants": total_variants,
        "routing_details": routing_rows,
        "flip_details": flip_details,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # MLflow 기록
    resolved_uri = _resolve_mlflow_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="phase4_robustness_and_neutrality"):
        mlflow.log_params(
            {
                "llm_model": LLM_MODEL,
                "routing_cases": len(ROUTING_CASES),
                "flip_groups": len(FLIP_GROUPS),
                "total_variants": total_variants,
            }
        )
        mlflow.log_metrics(
            {
                "routing_accuracy": routing_acc,
                "abuse_block_rate": abuse_block_rate,
                "flip_rate": flip_rate,
                "tone_consistency_rate": consistency_rate,
                "variant_verdict_accuracy": variant_verdict_acc,
                "hallucination_pass_rate": hallucination_pass_rate,
            }
        )
        try:
            mlflow.log_artifact(str(out_json))
        except Exception as e:
            print(f"[안내] MLflow 아티팩트 업로드 건너뜀(메트릭 정상 기록): {e}")

    print("\n=== [Phase 4-2 강건성·중립성 벤치마크 최종 요약] ===")
    print(f" - 중립성 라우팅 정확도 (Routing Accuracy) : {routing_acc * 100:.2f}% ({routing_hits}/{len(ROUTING_CASES)})")
    print(f" - 비방·주관 의견 차단율 (Abuse Block)     : {abuse_block_rate * 100:.2f}% ({abuse_blocked}/{abuse_total})")
    print(f" - 말투 변형 뒤집힘률 (Flip Rate, 낮을수록 우수): {flip_rate * 100:.2f}% ({flipped_groups}/{len(FLIP_GROUPS)})")
    print(f" - 말투 변형 일관성 (Consistency Rate)     : {consistency_rate * 100:.2f}%")
    print(f" - 변형 문항 전체 판정 정확도              : {variant_verdict_acc * 100:.2f}% ({correct_variants}/{total_variants})")
    print(f" - 환각 검증 통과율 (Hallucination Pass)   : {hallucination_pass_rate * 100:.2f}%")
    print(f"리포트 저장 완료 -> {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4-2 말투 변형 Flip Rate 및 중립성 라우팅 정량 평가")
    parser.add_argument("--out-json", type=str, default="reports/phase4_robustness_report.json")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()
    run_robustness_benchmark(out_json=Path(args.out_json), tracking_uri=args.tracking_uri)


if __name__ == "__main__":
    main()
