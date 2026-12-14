# 🛡️ 중립형 공신력 사료 기반 가짜뉴스 팩트체크 AI 에이전트 (v2.1)

대한민국 헌법·법령·공식 사료(**Tier 0**), 정부·공공기관 보도자료(**Tier 1**), 주요 언론·팩트체크(**Tier 2**), 그리고 실시간 웹 검색 Fallback을 결합한 **LangGraph 자가 교정(Self-Correction) 팩트체크 에이전트**입니다.

단순 RAG나 문체 기반 분류기의 한계를 넘어 **① 말투 불변성(Flip Rate 0%)**, **② 정치적 중립성(비방·주관 의견 100% 차단)**, **③ 시점 인식 실시간 웹 보강**, **④ 환각·URL Grounding 자동 검증**을 엔드투엔드 마이크로서비스(FastAPI · Streamlit · MLflow · Docker Compose)로 구현했습니다.

---

## 1. 시스템 아키텍처

```text
[사용자 질문 / 뉴스 주장]
        │
        ▼
[Stage 1] 입력 정규화 (src/utils/normalizer.py)
        │  └─ 구어체·문장부호·감탄사 편향 제거
        ▼
[Stage 2] 중립·비식별 발화 라우터 (src/agent/router.py)
        ├─ ABUSE_OR_OPINION ──▶ [판단 유보 · 중립 이용 안내 즉시 반환]
        └─ FACTUAL / MIXED / HISTORICAL_OR_LEGAL
                │
                ▼
[Stage 3] 1차 AI 문체 분석 (KLUE-RoBERTa + Hard Negative LoRA)
                │
                ▼
[Stage 4] LangGraph 자가 교정 검증 루프 (src/agent/self_correct_graph.py)
        │
        ├─▶ retrieve_and_rerank : ChromaDB(Dense) + SQLite FTS5(BM25) + Cross-Encoder Reranker
        ├─▶ grade_evidence      : 신뢰도·시점 충분성 심사 (Fast-Path + LLM Grader)
        │     ├─ INSUFFICIENT (재작성) ─▶ rewrite_query ──▶ retrieve_and_rerank
        │     └─ INSUFFICIENT (최신/부족) ─▶ web_fallback (Google News RSS + DuckDuckGo)
        ├─▶ generate_report     : 현재 KST 날짜 주입 + Tier 0~3 우선순위 기반 4단 리포트 생성
        └─▶ check_hallucination : 프로그램적 URL 환각 검사 + LLM Grounding 감사 (실패 시 1회 재생성)
```

---

## 2. 정량 평가 벤치마크 (Phase 4 최종 결과)

> 상세 리포트: [`reports/PHASE4_BENCHMARK_REPORT.md`](reports/PHASE4_BENCHMARK_REPORT.md) · 실험 추적: MLflow (`http://localhost:5000`)

### 2-1. 1차 분류기 (KLUE-RoBERTa) Hard Negative LoRA 재학습 Before / After
* **학습 전략:** 전체 파라미터의 **0.8%**(`887K / 111.5M`)만 LoRA 학습, 구어체·의문형 사실(**Hard Negative REAL**) + 차분한 공문체 허위(**Hard Positive FAKE**) 증강
* **평가 기준:** 학습셋과 완전 분리된 홀드아웃 Hard Test **70건** (사실 35건 + 허위 35건)

| 지표 | Before (Phase 1) | After (Phase 4 LoRA) | 개선 폭 |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 61.43% | **91.43%** | **+30.00%p** |
| **Macro-F1** | 60.78% | **91.37%** | **+30.59%p** |
| **ROC-AUC** | 0.7494 | **0.9347** | **+0.1853** |
| **FPR (사실 → 가짜 오탐률)** | 51.43% | **0.00%** | **-51.43%p (완전 해소)** |

### 2-2. 강건성(Flip Rate) · 중립성 라우팅 · RAGAS 자가 교정 평가

| 평가 영역 | 핵심 지표 | 측정 결과 |
| :--- | :--- | :---: |
| **정치적 중립성** | 발화 유형 라우팅 정확도 (12문항) | **100.00%** |
| **정치적 중립성** | 비방·주관 의견 차단율 (Abuse Block Rate) | **100.00%** |
| **말투 강건성** | 말투 변형 뒤집힘률 (**Flip Rate**, 낮을수록 우수) | **0.00%** (5그룹 × 3말투) |
| **말투 강건성** | 변형 문항 전체 판정 정확도 (15문항) | **100.00%** |
| **RAGAS 평가** | Faithfulness (근거 충실도) | **0.8917** |
| **RAGAS 평가** | Answer Relevancy (답변 관련성) | **0.8026** |
| **RAGAS 평가** | Context Recall (검색 재현율) | **1.0000** |
| **RAGAS 평가** | Context Precision (검색 정밀도) | **0.7908** *(문서 단독)* / **0.5783** *(메타 포함)* |
| **에이전트 신뢰도** | 골든셋 최종 판정 정확도 / 환각 검증 통과율 / 웹 보강 적중률 | **100.00%** / **100.00%** / **100.00%** |

---

## 3. 지식 베이스 신뢰도 등급제 (Tier 0~3)

현재 로컬 하이브리드 DB(ChromaDB + SQLite FTS5)는 SHA-256 해시 중복 제거 파이프라인을 통해 **총 3,728건**을 적재하고 있습니다.

| 등급 | 대상 자료 | 현재 적재량 | 팩트체크 적용 규칙 |
| :--- | :--- | :---: | :--- |
| **Tier 0** | 헌법·법령·역사 사료·WHO/과학 표준 (`data/tier0/*.jsonl`) | 26건 | 영구 보존, 최우선 가중치, 1차 원전명 의무 인용 |
| **Tier 1** | 대한민국 정책브리핑·정부 부처·공공기관 공식 자료 | 2,788건 | 발행 시점 명시, 공식 근거 우선 채택 |
| **Tier 2** | 주요 언론사 보도 및 공인 팩트체크 | 872건 | 교차 검증 및 최신 동향 보강 |
| **Tier 3** | 온라인 커뮤니티·SNS 확산 루머 (TTL 만료 관리) | 42건 | 확정 근거 사용 금지, `[SNS발 미검증 정보]` 태그 의무 표기 |

---

## 4. 기술 스택

| 계층 | 사용 기술 |
| :--- | :--- |
| **LLM & Agent** | LangGraph (Self-Correction StateGraph), LangChain, Google Gemini (`gemini-2.5-flash`) |
| **1차 분류기 & PEFT** | PyTorch, Hugging Face Transformers (`klue/roberta-base`), PEFT (LoRA) |
| **하이브리드 검색 & 재정렬** | ChromaDB (`jhgan/ko-sroberta-multitask`), SQLite FTS5 (BM25), Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`) |
| **실시간 웹 보강** | Google News RSS + DuckDuckGo (`duckduckgo-search` / `ddgs`) 이중 병합 Fallback |
| **서빙 · UI · MLOps** | FastAPI, Streamlit, MLflow, RAGAS, Docker Compose, Pytest, GitHub Actions CI |

---

## 5. 디렉터리 구조

```text
fake_news_agent/
├── app.py                              # Streamlit UI (LangGraph 추론 경로 및 근거 카드 시각화)
├── Dockerfile & docker-compose.yml     # 3-컨테이너 구성 (FastAPI:8000 / Streamlit:8501 / MLflow:5000)
├── .github/workflows/ci.yml            # GitHub Actions 문법 검사 및 Pytest 자동화 CI
├── src/
│   ├── agent/
│   │   ├── router.py                   # 중립·비식별 발화 유형 라우터
│   │   ├── self_correct_graph.py       # Phase 3 LangGraph 자가 교정 검증 그래프
│   │   └── factcheck_agent.py          # 통합 팩트체크 에이전트 엔트리포인트
│   ├── api/main.py                     # FastAPI REST API (/health, /kb/stats, /factcheck)
│   ├── classifier/
│   │   ├── augment_hard_negatives.py   # Hard Negative REAL / Hard Positive FAKE 증강기
│   │   └── train_roberta.py            # KLUE-RoBERTa Full/LoRA 학습 + MLflow 로깅
│   ├── retrieval/
│   │   ├── schema.py                   # Tier 0~3 스키마·신뢰 가중치·날짜 파서
│   │   ├── fts_store.py                # SQLite FTS5(BM25) 인덱스 및 통계 스토어
│   │   ├── hybrid.py                   # Dense + Sparse(BM25) + Tier 가중치 RRF 융합 검색
│   │   ├── reranker.py                 # Cross-Encoder 다국어 재정렬기
│   │   └── web_search.py               # 구어체·시점 정규화 + Google News RSS/DDG 이중 Fallback
│   └── utils/normalizer.py             # 입력 문체·기호 정규화
├── scripts/
│   ├── sync_kb.py                      # 공식 RSS 증분 동기화 및 Tier 3 TTL 정리
│   └── expand_kb.py                    # 대용량 추가 지식 DB 확장 적재 파이프라인
├── mlops/
│   ├── eval_robustness.py              # 말투 변형 Flip Rate 및 중립성 라우팅 벤치마크
│   └── eval_rag.py                     # RAGAS 4대 지표 + 자가 교정 정량 평가
├── reports/PHASE4_BENCHMARK_REPORT.md  # Phase 4 정량 벤치마크 최종 리포트
└── tests/                              # Pytest 단위·통합 테스트 스위트 (API 키 불필요)
```

---

## 6. 실행 방법 (Quick Start)

### 6-1. 환경 변수 설정
프로젝트 루트에 `.env` 파일을 생성하고 Gemini API 키를 입력합니다.
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 6-2. Docker Compose로 전체 서비스 기동 (권장)
```powershell
docker compose up -d --build
```
* **Streamlit 팩트체크 UI:** `http://localhost:8501`
* **FastAPI Swagger 문서:** `http://localhost:8000/docs`
* **MLflow 실험 대시보드:** `http://localhost:5000`

### 6-3. 자동화 테스트 실행 (Pytest)
```powershell
pip install pytest httpx
pytest
```

### 6-4. 정량 평가 벤치마크 재실행
```powershell
$env:PYTHONPATH = "."
python mlops/eval_robustness.py
python mlops/eval_rag.py
python reports/generate_phase4_summary.py
```

### 6-5. (선택) 지식 베이스 추가 적재
에이전트 코드 수정 없이 언제든 `docker compose stop` 상태에서 새 공식·언론 데이터를 SHA-256 중복 검사 기반으로 이어 붙일 수 있습니다.
```powershell
docker compose stop
python scripts/sync_kb.py
docker compose start
```
