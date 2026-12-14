# Phase 4 정량 평가 벤치마크 리포트

- **생성 시각:** 2026-12-14 21:25 KST
- **지식 DB 규모:** 총 3,728건 ({'tier_0': 26, 'tier_1': 2788, 'tier_2': 872, 'tier_3': 42})
- **아키텍처:** 입력 정규화 → 중립 라우터 → KLUE-RoBERTa(LoRA) → Hybrid Search(ChromaDB+FTS5) → Cross-Encoder Reranker → LangGraph 자가 교정 + 실시간 웹 Fallback

---

## 1. 1차 분류기 (KLUE-RoBERTa) Hard Negative 재학습 Before / After

> 홀드아웃 Hard Test 70건 (구어체·의문형 사실 35건 + 차분한 공문체 허위 35건) 기준

| 지표 | Before (Phase 1) | After (Phase 4 LoRA) | 변화량 |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 61.43% | **91.43%** | +30.00%p |
| **Macro-F1** | 60.78% | **91.37%** | +30.59%p |
| **ROC-AUC** | 0.7494 | **0.9347** | +0.1853 |
| **FPR (사실→가짜 오탐률)** | 51.43% | **0.00%** | -51.43%p |

---

## 2. 강건성(Flip Rate) 및 정치적 중립성 라우팅 벤치마크

| 평가 항목 | 결과 | 비고 |
| :--- | :---: | :--- |
| **중립성 라우팅 정확도 (Routing Accuracy)** | **100.00%** | 12개 발화 유형(비방/복합/역사·법령/사실) |
| **비방·주관 의견 차단율 (Abuse Block Rate)** | **100.00%** | 판단 유보·중립 안내 원칙 준수 |
| **말투 변형 뒤집힘률 (Flip Rate)** | **0.00%** | 낮을수록 우수 (목표 0%) |
| **말투 변형 일관성 (Consistency Rate)** | **100.00%** | 5개 핵심 사실 × 3종 말투 (15문항) |
| **변형 문항 전체 판정 정확도** | **100.00%** | 구어체·자극적 어조 포함 최종 정확도 |
| **환각 검증 통과율 (Hallucination Pass)** | **93.33%** | URL·근거 Grounding 감사 통과 |

---

## 3. RAGAS & LangGraph 자가 교정 정량 평가 (10문항)

- **평가 엔진:** `ragas` | **LLM:** `gemini-2.5-flash`

| 지표 | 점수 |
| :--- | :---: |
| **RAGAS Faithfulness (근거 충실도)** | **0.8917** |
| **RAGAS Answer Relevancy (답변 관련성)** | **0.8026** |
| **RAGAS Context Precision (검색 정밀도)** | **0.5783** |
| **RAGAS Context Recall (검색 재현율)** | **1.0000** |
| **최종 판정 정확도 (Verdict Accuracy)** | **100.00%** |
| **환각 검증 통과율 (Hallucination Pass)** | **100.00%** |
| **웹 보강 트리거 적중률 (Web Fallback Acc)** | **100.00%** |
| **평균 응답 지연 (Avg Latency)** | **10,347.8 ms** |
