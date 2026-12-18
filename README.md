# 가짜뉴스 팩트체크 에이전트 (v2.3.0)

공식 사료(Tier 0), 정부·공공기관 보도자료(Tier 1), 언론·위키(Tier 2)와 실시간 웹 검색을 결합한 팩트체크 프로젝트입니다.\
FastAPI 백엔드와 Streamlit UI를 Docker Compose로 묶어 로컬에서 바로 띄워볼 수 있게 구성했습니다.

v2.2에서 복합 주장 분해와 구조화 출력을 보강했고, v2.3에서 버그 신고(쿨다운 적용)와 AI 이미지 판별 페이지를 추가했습니다.

---

## 주요 기능

* **팩트체크 파이프라인 (FastAPI `/factcheck`)**
  * 입력 정규화 및 발화 라우팅: 구어체나 기호 편향을 정리하고, 단순 비방이나 주관적 의견은 판단을 유보합니다.
  * 원자 주장 분해 및 극성 중립화: 여러 사실이 섞인 문장을 개별 주장으로 쪼개고, 유도 질문의 어조를 중립화해 검색합니다.
  * 하이브리드 검색 + 재정렬: ChromaDB(Dense)와 SQLite FTS5(BM25) 결과를 합친 뒤 Cross-Encoder로 재정렬합니다. 근거가 부족하거나 최신 이슈면 Google News RSS, DuckDuckGo, 위키 검색으로 보강합니다.
  * 자가 교정 및 구조화 출력: LangGraph 루프에서 근거 충분성과 URL 환각 여부를 검사하고, Pydantic 스키마 기반으로 판정 결과와 출처를 반환합니다.
* **버그 신고 (`/bug-report`)**
  * SQLite(`data/bug_reports.db`)에 신고 내역을 저장합니다.
  * 매크로성 도배를 막기 위해 기본 24시간 쿨다운(`HTTP 429`)이 걸려 있으며, `BUG_REPORT_COOLDOWN_HOURS` 환경변수로 조정할 수 있습니다.
* **AI 이미지 판별 (`/image-check`, `pages/ai_check.py`)**
  * 사진 파일(JPG, PNG, WEBP)을 올리면 EXIF/PNG 메타데이터와 경량 ViT 모델(`umm-maybe/AI-image-detector`) 결과를 합쳐 일반 사진 / AI 수정 의심 / AI 생성 의심 3단계로 분류합니다.
  * 기본 모델은 가벼운 프로토타입 용도이며, `IMAGE_DETECTOR_MODEL` 환경변수로 다른 Hugging Face 체크포인트로 교체할 수 있습니다.

---

## 처리 흐름

```text
[사용자 입력]
    │
    ▼
입력 정규화 (src/utils/normalizer.py)
    │
    ▼
발화 라우터 (src/agent/router.py)
    ├─ 비방 / 주관 의견 ──▶ 판단 유보 반환
    └─ 사실 확인 대상 (원자 주장 분해 · 극성 중립화)
            │
            ▼
    1차 문체 분류 (KLUE-RoBERTa + LoRA)
            │
            ▼
    LangGraph 검증 루프 (src/agent/self_correct_graph.py)
      ├─ retrieve_and_rerank : ChromaDB + FTS5 + Cross-Encoder
      ├─ grade_evidence      : 근거 충분성 심사 (부족 시 쿼리 재작성 또는 웹·위키 보강)
      ├─ generate_report     : KST 날짜 주입 + Tier 0~3 우선순위 기반 구조화 리포트 생성
      └─ check_hallucination : URL 실존 검사 및 근거 대조 (실패 시 1회 재생성)
```

---

## 지식 베이스 구성 (Tier 0\~3)

SHA-256 해시 기반 중복 제거를 거쳐 로컬 하이브리드 DB에 총 3,728건이 적재되어 있습니다.

| 등급 | 대상 자료 | 적재량 | 적용 규칙 |
| :--- | :--- | :---: | :--- |
| Tier 0 | 헌법·법령·역사 사료·과학 표준 (`data/tier0/*.jsonl`) | 26건 | 영구 보존, 최우선 가중치, 원전명 인용 |
| Tier 1 | 정책브리핑·정부 부처·공공기관 자료 | 2,788건 | 발행 시점 명시, 공식 근거 우선 |
| Tier 2 | 주요 언론사 보도·팩트체크·위키 보강 | 872건 | 교차 검증 및 최신 동향 보강 |
| Tier 3 | 커뮤니티·SNS 확산 루머 (TTL 만료) | 42건 | 확정 근거 사용 금지, 미검증 태그 표기 |

---

## 평가 결과 (Phase 4 기준)

상세 로그는 `reports/PHASE4_BENCHMARK_REPORT.md`와 MLflow(`http://localhost:5000`)에서 확인할 수 있습니다.

### 1차 분류기 (KLUE-RoBERTa LoRA)

전체 파라미터의 0.8%(887K)만 LoRA로 학습하고, 학습셋과 분리된 Hard Test 70건(사실 35 / 허위 35)으로 측정했습니다.

| 지표 | Before | After (LoRA) | 변화 |
| :--- | :---: | :---: | :---: |
| Accuracy | 61.43% | 91.43% | +30.00%p |
| Macro-F1 | 60.78% | 91.37% | +30.59%p |
| ROC-AUC | 0.7494 | 0.9347 | +0.1853 |
| FPR (사실 오탐률) | 51.43% | 0.00% | \-51.43%p |

### 라우팅 · 말투 강건성 · RAGAS

| 항목 | 측정 결과 |
| :--- | :---: |
| 발화 유형 라우팅 정확도 (12문항) | 100.00% |
| 비방·주관 의견 차단율 | 100.00% |
| 말투 변형 뒤집힘률 (Flip Rate, 5그룹 × 3말투) | 0.00% |
| RAGAS Faithfulness / Answer Relevancy | 0.8917 / 0.8026 |
| RAGAS Context Recall / Context Precision (문서 단독) | 1.0000 / 0.7908 |

---

## 기술 스택

* **Backend / UI**: FastAPI, Streamlit, SQLite
* **Agent / LLM**: LangGraph, LangChain, Gemini (`gemini-2.5-flash`)
* **Models**: PyTorch, Transformers (`klue/roberta-base` + PEFT LoRA, `umm-maybe/AI-image-detector`)
* **Retrieval**: ChromaDB (`jhgan/ko-sroberta-multitask`), SQLite FTS5, Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`), Google News RSS, DuckDuckGo
* **Infra / Test**: Docker Compose, MLflow, Pytest, GitHub Actions

---

## 디렉터리 구조

```text
fake_news_agent/
├── app.py                              # Streamlit 메인 UI (팩트체크 + 사이드바 버그 신고)
├── pages/
│   └── ai_check.py                     # Streamlit AI 이미지 판별 페이지
├── Dockerfile & docker-compose.yml     # FastAPI(8000) / Streamlit(8501) / MLflow(5000)
├── src/
│   ├── agent/
│   │   ├── router.py                   # 발화 라우터 및 원자 주장 분해
│   │   ├── self_correct_graph.py       # LangGraph 자가 교정 그래프
│   │   └── factcheck_agent.py          # 에이전트 진입점
│   ├── api/
│   │   ├── main.py                     # FastAPI 앱 및 /factcheck, /health, /kb/stats
│   │   ├── bug_report_router.py        # 버그 신고 API (/bug-report)
│   │   └── image_check_router.py       # 이미지 판별 API (/image-check)
│   ├── classifier/                     # KLUE-RoBERTa LoRA 학습 및 데이터 증강
│   ├── retrieval/                      # Tier 스키마, FTS5, 하이브리드 검색, 리랭커, 웹 검색
│   ├── ui/
│   │   └── bug_report_panel.py         # Streamlit 버그 신고 폼
│   ├── utils/
│   │   ├── normalizer.py               # 입력 정규화
│   │   └── bug_report_store.py         # 버그 신고 SQLite 저장소 및 쿨다운
│   └── vision/
│       └── image_detector.py           # EXIF 메타데이터 + ViT 이미지 판별
├── scripts/                            # 지식 DB 동기화(sync_kb.py), 확장, Hard Cases 실행
├── mlops/                              # 말투 강건성 및 RAGAS 평가 스크립트
├── reports/                            # 벤치마크 및 Hard Cases 요약 리포트
└── tests/                              # Pytest 단위·통합 테스트 (29건)
```

---

## 실행 방법

### 1. 환경 변수 설정

프로젝트 루트에 `.env` 파일을 만들고 아래 값을 채웁니다.

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# 선택 설정
BUG_REPORT_COOLDOWN_HOURS=24
IMAGE_DETECTOR_MODEL=umm-maybe/AI-image-detector
```

### 2. Docker Compose 실행

```powershell
docker compose up -d --build
```

* Streamlit UI: `http://localhost:8501`
* FastAPI Swagger: `http://localhost:8000/docs`
* MLflow: `http://localhost:5000`

### 3. 테스트 실행

API 키 없이 로컬에서 전체 29건의 단위·통합 테스트를 돌릴 수 있습니다.

```powershell
pytest -q
```

### 4. 지식 DB 증분 업데이트 (선택)

```powershell
docker compose stop
python scripts/sync_kb.py
docker compose start
```