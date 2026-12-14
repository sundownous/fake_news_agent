from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    cls_rep = _load_json(Path("reports/phase4_classifier_comparison.json"))
    rob_rep = _load_json(Path("reports/phase4_robustness_report.json"))
    rag_rep = _load_json(Path("reports/phase4_rag_report.json"))
    kb_stats = _load_json(Path("data/kb_stats.json"))

    b = cls_rep.get("hard_test_before") or {}
    a = cls_rep.get("hard_test_after") or {}
    ragas = rag_rep.get("ragas_metrics") or {}
    agent = rag_rep.get("agent_metrics") or {}

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    md = f"""# Phase 4 정량 평가 벤치마크 리포트

- **생성 시각:** {now_str}
- **지식 DB 규모:** 총 {kb_stats.get('total', 0):,}건 ({kb_stats.get('tiers', {})})
- **아키텍처:** 입력 정규화 → 중립 라우터 → KLUE-RoBERTa(LoRA) → Hybrid Search(ChromaDB+FTS5) → Cross-Encoder Reranker → LangGraph 자가 교정 + 실시간 웹 Fallback

---

## 1. 1차 분류기 (KLUE-RoBERTa) Hard Negative 재학습 Before / After

> 홀드아웃 Hard Test 70건 (구어체·의문형 사실 35건 + 차분한 공문체 허위 35건) 기준

| 지표 | Before (Phase 1) | After (Phase 4 LoRA) | 변화량 |
| :--- | :---: | :---: | :---: |
| **Accuracy** | {b.get('accuracy', 0)*100:.2f}% | **{a.get('accuracy', 0)*100:.2f}%** | {(a.get('accuracy', 0)-b.get('accuracy', 0))*100:+.2f}%p |
| **Macro-F1** | {b.get('macro_f1', 0)*100:.2f}% | **{a.get('macro_f1', 0)*100:.2f}%** | {(a.get('macro_f1', 0)-b.get('macro_f1', 0))*100:+.2f}%p |
| **ROC-AUC** | {b.get('roc_auc', 0):.4f} | **{a.get('roc_auc', 0):.4f}** | {(a.get('roc_auc', 0)-b.get('roc_auc', 0)):+.4f} |
| **FPR (사실→가짜 오탐률)** | {b.get('fpr', 0)*100:.2f}% | **{a.get('fpr', 0)*100:.2f}%** | {(a.get('fpr', 0)-b.get('fpr', 0))*100:+.2f}%p |

---

## 2. 강건성(Flip Rate) 및 정치적 중립성 라우팅 벤치마크

| 평가 항목 | 결과 | 비고 |
| :--- | :---: | :--- |
| **중립성 라우팅 정확도 (Routing Accuracy)** | **{rob_rep.get('routing_accuracy', 0)*100:.2f}%** | 12개 발화 유형(비방/복합/역사·법령/사실) |
| **비방·주관 의견 차단율 (Abuse Block Rate)** | **{rob_rep.get('abuse_block_rate', 0)*100:.2f}%** | 판단 유보·중립 안내 원칙 준수 |
| **말투 변형 뒤집힘률 (Flip Rate)** | **{rob_rep.get('flip_rate', 0)*100:.2f}%** | 낮을수록 우수 (목표 0%) |
| **말투 변형 일관성 (Consistency Rate)** | **{rob_rep.get('tone_consistency_rate', 0)*100:.2f}%** | 5개 핵심 사실 × 3종 말투 (15문항) |
| **변형 문항 전체 판정 정확도** | **{rob_rep.get('variant_verdict_accuracy', 0)*100:.2f}%** | 구어체·자극적 어조 포함 최종 정확도 |
| **환각 검증 통과율 (Hallucination Pass)** | **{rob_rep.get('hallucination_pass_rate', 0)*100:.2f}%** | URL·근거 Grounding 감사 통과 |

---

## 3. RAGAS & LangGraph 자가 교정 정량 평가 ({rag_rep.get('num_samples', 0)}문항)

- **평가 엔진:** `{rag_rep.get('eval_engine', '-')}` | **LLM:** `{rag_rep.get('llm_model', '-')}`

| 지표 | 점수 |
| :--- | :---: |
| **RAGAS Faithfulness (근거 충실도)** | **{ragas.get('faithfulness', 0):.4f}** |
| **RAGAS Answer Relevancy (답변 관련성)** | **{ragas.get('answer_relevancy', 0):.4f}** |
| **RAGAS Context Precision (검색 정밀도)** | **{ragas.get('context_precision', 0):.4f}** |
| **RAGAS Context Recall (검색 재현율)** | **{ragas.get('context_recall', 0):.4f}** |
| **최종 판정 정확도 (Verdict Accuracy)** | **{agent.get('verdict_accuracy', 0)*100:.2f}%** |
| **환각 검증 통과율 (Hallucination Pass)** | **{agent.get('hallucination_pass_rate', 0)*100:.2f}%** |
| **웹 보강 트리거 적중률 (Web Fallback Acc)** | **{agent.get('web_fallback_accuracy', 0)*100:.2f}%** |
| **평균 응답 지연 (Avg Latency)** | **{agent.get('avg_latency_ms', 0):,.1f} ms** |
"""

    out_path = Path("reports/PHASE4_BENCHMARK_REPORT.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"포트폴리오용 통합 리포트 생성 완료 -> {out_path}")


if __name__ == "__main__":
    main()
