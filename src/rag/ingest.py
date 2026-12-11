import argparse
from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def build_vectorstore(
    csv_path: Path,
    persist_dir: Path,
    collection_name: str = "gov_factcheck_kb",
    model_name: str = "jhgan/ko-sroberta-multitask",
    batch_size: int = 128,
) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"전처리된 CSV가 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["source", "topic", "text", "url"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"필수 컬럼 '{col}'이 없습니다: {df.columns.tolist()}")

    docs = []
    for idx, row in df.iterrows():
        content = str(row.get("doc_text") or "").strip()
        if not content:
            content = f"[{row['source']}] {row['topic']} | {row['text']}".strip()

        metadata = {
            "row_id": int(idx),
            "source": str(row["source"]),
            "topic": str(row["topic"]),
            "url": str(row["url"]),
        }
        docs.append(Document(page_content=content, metadata=metadata))

    print(f"로컬 임베딩 모델 로딩 중: {model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    persist_dir.mkdir(parents=True, exist_ok=True)

    vectorstore = None
    total = len(docs)
    for start in range(0, total, batch_size):
        batch = docs[start : start + batch_size]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=str(persist_dir),
                collection_name=collection_name,
            )
        else:
            vectorstore.add_documents(batch)
        print(f"적재 진행: {min(start + batch_size, total)} / {total}")

    print(f"ChromaDB 적재 완료 -> {persist_dir} (컬렉션: {collection_name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="로컬 임베딩 기반 팩트체크 KB ChromaDB 적재")
    parser.add_argument("--csv-path", type=str, default="data/processed/kb_clean.csv")
    parser.add_argument("--persist-dir", type=str, default="data/chroma_db")
    parser.add_argument("--collection-name", type=str, default="gov_factcheck_kb")
    parser.add_argument("--model-name", type=str, default="jhgan/ko-sroberta-multitask")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    build_vectorstore(
        csv_path=Path(args.csv_path),
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection_name,
        model_name=args.model_name,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()