from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mlops.eval_robustness import extract_verdict_category
from src.agent.factcheck_agent import run_factcheck_agent

KST = timezone(timedelta(hours=9))

_LEADING_INDEX_RE = re.compile(
    r"^(?:(?:case|q)\s*\d+\s*[:\.\)\-]\s*|\d+\s*[\.\)\-:]\s*|[-*•]\s+)",
    re.IGNORECASE,
)
_SECTION_ONLY_RE = re.compile(r"^(?:#+|={3,}|-{3,}|\[[^\]]+\]\s*$)")


def _label_to_code(label: str) -> str:
    s = (label or "").strip()
    if not s:
        return ""
    if any(k in s for k in ("부분 사실", "일부 사실", "맥락 필요")):
        return "PARTIAL"
    if any(k in s for k in ("거짓", "왜곡", "허위")):
        return "FALSE"
    if any(k in s for k in ("확인 불가", "판단 유보")):
        return "UNVERIFIED"
    if "사실" in s:
        return "TRUE"
    return ""


def load_cases(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"질문 파일을 찾을 수 없습니다: {path}")

    raw_text = ""
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            raw_text = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    cases: List[Dict[str, str]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or _SECTION_ONLY_RE.match(s):
            continue

        # 파이프(|) 구분 테이블 형식 자동 파싱: id|failure_type|query|expected_verdict|v21_verdict|root_cause
        if "|" in s:
            cols = [c.strip() for c in s.split("|")]
            if cols[0].lower() == "id" or (len(cols) >= 3 and cols[2].lower() == "query"):
                continue
            query = cols[2] if len(cols) >= 3 else ""
            if len(query) < 4:
                continue
            cases.append(
                {
                    "case_id": cols[0],
                    "failure_type": cols[1] if len(cols) >= 2 else "",
                    "query": query,
                    "expected_label": cols[3] if len(cols) >= 4 else "",
                    "expected_code": _label_to_code(cols[3]) if len(cols) >= 4 else "",
                    "v21_label": cols[4] if len(cols) >= 5 else "",
                }
            )
            continue

        cleaned = _LEADING_INDEX_RE.sub("", s).strip()
        if len(cleaned) >= 4:
            cases.append(
                {
                    "case_id": str(len(cases) + 1),
                    "failure_type": "",
                    "query": cleaned,
                    "expected_label": "",
                    "expected_code": "",
                    "v21_label": "",
                }
            )
    return cases


def _is_match(pred_code: str, expected_code: str, failure_type: str) -> bool:
    if not expected_code:
        return True
    if pred_code == expected_code:
        return True
    # 어휘 함정(근거 부재 허위)은 보수적 UNVERIFIED도 환각 차단 관점에서 허용 집계용으로 별도 체크
    return False


def run_hard_case_eval(
    input_path: Path,
    out_txt: Path,
    out_json: Path,
    sleep_sec: float = 1.0,
) -> None:
    cases = load_cases(input_path)
    if not cases:
        print(f"추출된 질문이 없습니다: {input_path}")
        return

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    started_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    records: List[Dict[str, Any]] = []
    verdict_counter: Counter = Counter()
    hall_pass_cnt = 0
    web_used_cnt = 0
    strict_hits = 0
    safe_hits = 0
    labeled_cnt = 0
    latencies: List[float] = []

    print(f"=== [v2.2 Hard Cases E2E 무오염 평가] 총 {len(cases)}건 시작 ({started_str}) ===")
    print(f"로그 저장 경로: {out_txt}")

    with out_txt.open("w", encoding="utf-8") as f:
        f.write("===== Fake News Agent v2.2 Hard Cases E2E 로그 (Clean Query) =====\n")
        f.write(f"실행 시각: {started_str}\n")
        f.write(f"입력 파일: {input_path} (유효 문항 {len(cases)}건)\n")
        f.write("=" * 60 + "\n\n")
        f.flush()

        for idx, item in enumerate(cases, 1):
            q = item["query"]
            cid = item["case_id"]
            ftype = item["failure_type"]
            exp_code = item["expected_code"]

            t0 = time.perf_counter()
            try:
                res = run_factcheck_agent(q)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                latencies.append(elapsed_ms)

                sr = res.get("structured_report") or {}
                v_code = sr.get("verdict_code") or extract_verdict_category(res.get("answer", ""))
                v_label = sr.get("verdict_label") or v_code
                hall_ok = bool(res.get("hallucination_passed", True))
                used_web = bool(res.get("used_web_fallback", False))
                top_prob = float(res.get("top_rerank_prob", 0.0))

                verdict_counter[v_code] += 1
                if hall_ok:
                    hall_pass_cnt += 1
                if used_web:
                    web_used_cnt += 1

                strict_ok = _is_match(v_code, exp_code, ftype)
                safe_ok = strict_ok or (exp_code == "FALSE" and v_code == "UNVERIFIED")
                if exp_code:
                    labeled_cnt += 1
                    if strict_ok:
                        strict_hits += 1
                    if safe_ok:
                        safe_hits += 1

                rec = {
                    "case_id": cid,
                    "failure_type": ftype,
                    "question": q,
                    "expected_code": exp_code,
                    "v21_label": item["v21_label"],
                    "route_type": res.get("route_type"),
                    "search_query": res.get("search_query"),
                    "atomic_claims": res.get("atomic_claims") or [],
                    "verdict_code": v_code,
                    "verdict_label": v_label,
                    "strict_match": strict_ok,
                    "safe_match": safe_ok,
                    "one_line_summary": sr.get("one_line_summary", ""),
                    "claim_breakdowns": sr.get("claim_breakdowns") or [],
                    "cited_sources_count": len(sr.get("cited_sources") or []),
                    "used_web_fallback": used_web,
                    "hallucination_passed": hall_ok,
                    "top_rerank_prob": round(top_prob, 4),
                    "elapsed_ms": elapsed_ms,
                    "trace_steps": len(res.get("agent_trace") or []),
                }
                records.append(rec)

                mark = "OK" if strict_ok else ("SAFE" if safe_ok else "DIFF")
                print(
                    f"[{idx:02d}/{len(cases)}] #{cid:>2s}({ftype:14s}) | pred={v_code:10s} vs exp={exp_code or '-':7s} ({mark:4s}) | "
                    f"prob={top_prob:.3f} | web={str(used_web):5s} | hall={str(hall_ok):5s} | {elapsed_ms:,.0f}ms"
                )

                f.write(f"--- [Case #{cid} | {ftype}] {q} ---\n")
                f.write(
                    f"기대: {exp_code or '-'} | v2.1: {item['v21_label'] or '-'} | v2.2: {v_code} ({v_label}) [{mark}]\n"
                    f"라우팅: {res.get('route_type')} (시점: {res.get('time_scope')}) | "
                    f"최고관련도: {top_prob:.4f} | 웹보강: {used_web} | 환각통과: {hall_ok} | 소요: {elapsed_ms:,.1f}ms\n"
                )
                if res.get("search_query"):
                    f.write(f"중립 검색어: {res['search_query']}\n")
                if len(res.get("atomic_claims") or []) >= 2:
                    f.write(f"원자 주장 분해: {res['atomic_claims']}\n")

                f.write("\n[LangGraph 실행 경로]\n")
                for s_idx, step in enumerate(res.get("agent_trace") or [], 1):
                    f.write(f"  {s_idx}. {step}\n")

                f.write("\n[최종 리포트]\n")
                f.write((res.get("answer") or "").strip() + "\n\n")
                f.write("=" * 60 + "\n\n")
                f.flush()

            except Exception as e:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                verdict_counter["ERROR"] += 1
                records.append(
                    {
                        "case_id": cid,
                        "failure_type": ftype,
                        "question": q,
                        "verdict_code": "ERROR",
                        "error": str(e),
                        "elapsed_ms": elapsed_ms,
                    }
                )
                print(f"[{idx:02d}/{len(cases)}] #{cid:>2s} ERROR | {e}")
                f.write(f"--- [Case #{cid}] {q} ---\nERROR: {e}\n\n" + "=" * 60 + "\n\n")
                f.flush()

            if sleep_sec > 0 and idx < len(cases):
                time.sleep(sleep_sec)

        avg_ms = round(sum(latencies) / max(1, len(latencies)), 1)
        strict_rate = (strict_hits / labeled_cnt * 100.0) if labeled_cnt else 0.0
        safe_rate = (safe_hits / labeled_cnt * 100.0) if labeled_cnt else 0.0
        summary_block = (
            "===== 전체 요약 통계 (Clean Query) =====\n"
            f"- 유효 문항 수: {len(cases)}건\n"
            f"- 판정 분포: {dict(verdict_counter)}\n"
            f"- 엄격 일치율 (Strict): {strict_hits}/{labeled_cnt} ({strict_rate:.1f}%)\n"
            f"- 안전 일치율 (FALSE->UNVERIFIED 허용): {safe_hits}/{labeled_cnt} ({safe_rate:.1f}%)\n"
            f"- 환각 검증 통과율: {hall_pass_cnt}/{len(cases)} ({hall_pass_cnt / len(cases) * 100:.1f}%)\n"
            f"- 웹·위키 보강 사용률: {web_used_cnt}/{len(cases)} ({web_used_cnt / len(cases) * 100:.1f}%)\n"
            f"- 평균 응답 시간: {avg_ms:,.1f} ms\n"
        )
        f.write(summary_block)

    summary_payload = {
        "timestamp": started_str,
        "input_file": str(input_path),
        "total": len(cases),
        "verdict_counts": dict(verdict_counter),
        "strict_accuracy": round(strict_hits / max(1, labeled_cnt), 4),
        "safe_accuracy": round(safe_hits / max(1, labeled_cnt), 4),
        "hallucination_pass_rate": round(hall_pass_cnt / len(cases), 4),
        "web_fallback_rate": round(web_used_cnt / len(cases), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "results": records,
    }
    out_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + summary_block)
    print(f"상세 로그 저장 완료 -> {out_txt}")
    print(f"요약 JSON 저장 완료 -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.2 Hard Cases 자동 실행 및 텍스트 로그 생성기")
    parser.add_argument("--input", type=str, default="data/eval/v22_hard_cases.txt", help="질문 목록 파일 경로")
    parser.add_argument("--out-txt", type=str, default="reports/v22_hard_cases_log.txt", help="상세 로그 출력 경로")
    parser.add_argument("--out-json", type=str, default="reports/v22_hard_cases_summary.json", help="요약 JSON 출력 경로")
    parser.add_argument("--sleep", type=float, default=1.0, help="문항 간 대기 시간(초)")
    args = parser.parse_args()

    run_hard_case_eval(
        input_path=Path(args.input),
        out_txt=Path(args.out_txt),
        out_json=Path(args.out_json),
        sleep_sec=args.sleep,
    )


if __name__ == "__main__":
    main()
