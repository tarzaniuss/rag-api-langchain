"""
Batch-index all PDF/TXT/MD files from data/documents/ into ChromaDB using LangChain.

Usage:
    uv run python scripts/populate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "api"))

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from chunker import chunk_file
from embedder import get_embeddings
from vector_store import VectorStore

DOCUMENTS_DIR = Path(__file__).parent.parent / "data" / "documents"


def populate() -> None:
    embeddings = get_embeddings()
    store = VectorStore(embeddings)

    files = (
        list(DOCUMENTS_DIR.glob("**/*.pdf"))
        + list(DOCUMENTS_DIR.glob("**/*.txt"))
        + list(DOCUMENTS_DIR.glob("**/*.md"))
    )

    if not files:
        print(f"No files found in {DOCUMENTS_DIR}")
        print("Put PDF/TXT/MD files there and re-run.")
        return

    total_chunks = 0
    for file_path in files:
        print(f"Indexing: {file_path.name} ...", end=" ", flush=True)
        try:
            docs = chunk_file(str(file_path))
            if not docs:
                print("SKIP (no text)")
                continue

            for doc in docs:
                doc.metadata["source"] = file_path.name

            store.add_documents(docs)
            print(f"{len(docs)} chunks")
            total_chunks += len(docs)
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\nDone. Total chunks indexed: {total_chunks}")
    print(f"Total chunks in store: {store.count()}")


if __name__ == "__main__":
    populate()
