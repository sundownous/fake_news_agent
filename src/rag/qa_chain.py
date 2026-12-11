import argparse
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PROMPT = ChatPromptTemplate.from_template(
    """너는 공공·정부 자료 기반 팩트체크 도우미다.
아래 [참고 자료]에 있는 내용만 근거로 사용자의 질문과 관련된 공식 자료가 있는지 판단해 답하라.

규칙:
1. 반드시 "[기관명] 자료에 따르면" 형태로 근거 출처를 명시하라.
2. 참고 자료에 명확한 근거가 부족하거나 직접 확인되지 않으면 "제공된 공공/정책 자료만으로는 명확히 확인되지 않습니다."라고 말하고, 가장 가까운 관련 자료만 참고용으로 언급하라.
3. 추측이나 지어낸 사실을 쓰지 마라.
4. 답변 마지막에 참고한 출처의 기관명과 URL을 정리해라.

[참고 자료]
{context}

[사용자 질문]
{question}
"""
)


def format_docs(docs) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        blocks.append(
            f"[{i}] 기관: {meta.get('source', '미상')} | 주제: {meta.get('topic', '')} | "
            f"내용: {d.page_content} | URL: {meta.get('url', '')}"
        )
    return "\n".join(blocks)


def answer_question(
    question: str,
    persist_dir: Path,
    collection_name: str = "gov_factcheck_kb",
    embedding_model: str = "jhgan/ko-sroberta-multitask",
    llm_model: str = "gemini-3.5-flash-lite",
    k: int = 4,
) -> str:
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vectorstore = Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(question)

    llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    return chain.invoke({"context": format_docs(docs), "question": question})


def main() -> None:
    parser = argparse.ArgumentParser(description="팩트체크 RAG 챗봇 테스트 (Gemini)")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--persist-dir", type=str, default="data/chroma_db")
    parser.add_argument("--collection-name", type=str, default="gov_factcheck_kb")
    parser.add_argument("--embedding-model", type=str, default="jhgan/ko-sroberta-multitask")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    result = answer_question(
        question=args.question,
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        llm_model=args.model,
        k=args.k,
    )
    print("\n=== 팩트체크 응답 ===")
    print(result)


if __name__ == "__main__":
    main()