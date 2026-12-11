import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import torch
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()

MODEL_DIR = Path("models/roberta_fakenews")
CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "gov_factcheck_kb"
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
LLM_MODEL = "gemini-3.5-flash-lite"


@lru_cache(maxsize=1)
def get_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model, device


@lru_cache(maxsize=1)
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def normalize_claim_for_classifier(text: str) -> str:
    """질문형 어미('~가 진짜야?', '~사실인가요?' 등)를 제거해 핵심 주장 문구만 추출합니다."""
    s = str(text).strip()
    s = re.sub(
        r"(이|가|라는\s*게|한다는\s*게|라는\s*말이|한다는\s*소문이)?\s*(진짜야|진짜인가요|사실이야|사실인가요|맞나요|맞아)\??$",
        "",
        s,
    ).strip()
    return s if s else str(text).strip()


def classify_news_style(claim: str) -> Dict[str, Any]:
    """입력된 뉴스 제목이나 주장의 문체·과장 패턴을 분석해 REAL/FAKE 확률을 반환합니다."""
    clean_claim = normalize_claim_for_classifier(claim)
    tokenizer, model, device = get_classifier()
    inputs = tokenizer(
        clean_claim, return_tensors="pt", truncation=True, max_length=128
    ).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()

    return {
        "pred_label": "FAKE" if probs[1] >= 0.5 else "REAL",
        "real_prob": round(probs[0] * 100, 2),
        "fake_prob": round(probs[1] * 100, 2),
    }


def search_official_kb(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """정부 및 공공기관 팩트체크 벡터 DB(ChromaDB)에서 관련 공식 자료를 검색합니다."""
    vectorstore = get_vectorstore()
    docs = vectorstore.as_retriever(search_kwargs={"k": k}).invoke(query)
    items = []
    for d in docs:
        meta = d.metadata or {}
        items.append(
            {
                "source": meta.get("source", "미상"),
                "topic": meta.get("topic", ""),
                "content": d.page_content,
                "url": meta.get("url", ""),
            }
        )
    return items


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


SYSTEM_PROMPT = """너는 '공공·정부 자료 기반 가짜뉴스 팩트체크 에이전트'다.
전달받은 [1차 AI 분류기 결과]와 [2차 공공기관 공식 자료 검색 결과]만을 근거로 아래 형식에 맞춰 한국어로 명확히 답변하라.

[출력 형식]
### 1. 최종 판정
- **[사실 부합 / 거짓·왜곡 의심 / 공식 자료 확인 불가]** 중 하나를 선택해 한 줄 결론을 적는다.

### 2. AI 분류기(RoBERTa) 1차 문체 분석
- 전달된 분류기 결과(정상 확률 vs 왜곡 의심 확률)를 간략히 요약한다.

### 3. 공공기관 공식 자료 대조 결과
- 반드시 `"[기관명] 자료에 따르면 ..."` 형태로 근거 출처를 명시해 설명한다.
- 검색된 자료만으로 직접 확인이 어려우면 `"제공된 공공/정책 자료만으로는 명확히 확인되지 않습니다."`라고 솔직하게 밝히고, 가장 연관된 참고 자료만 언급한다.
- 추측이나 지어낸 사실을 절대 포함하지 마라.

### 4. 참고 출처
- 검색된 관련 문서의 기관명과 원문 URL을 목록으로 정리한다.
"""


def run_factcheck_agent(question: str, llm_model: str = LLM_MODEL) -> Dict[str, Any]:
    cls_data = classify_news_style(question)
    kb_docs = search_official_kb(question, k=4)

    user_payload = (
        f"[사용자 질문]\n{question}\n\n"
        f"[1차 AI 분류기(RoBERTa) 결과]\n{json.dumps(cls_data, ensure_ascii=False)}\n\n"
        f"[2차 공공기관 공식 자료 검색 결과]\n{json.dumps(kb_docs, ensure_ascii=False, indent=2)}"
    )

    llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0)
    ai_msg = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_payload),
        ]
    )

    final_text = _extract_text(ai_msg.content)
    return {
        "answer": final_text,
        "classifier": cls_data,
        "sources": kb_docs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="통합 팩트체크 에이전트 CLI 테스트")
    parser.add_argument("--question", type=str, required=True)
    args = parser.parse_args()

    res = run_factcheck_agent(args.question)
    print("\n=== 에이전트 최종 리포트 ===")
    print(res["answer"])


if __name__ == "__main__":
    main()