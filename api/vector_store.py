import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "documents"


class VectorStore:
    def __init__(self, embeddings: HuggingFaceEmbeddings):
        self.store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
        )

    def add_documents(self, docs: list[Document]) -> None:
        self.store.add_documents(docs)

    def search(self, query: str, k: int = 5) -> list[dict]:
        results = self.store.similarity_search_with_score(query, k=k)
        return [
            {
                "text": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "distance": float(score),
            }
            for doc, score in results
        ]

    def search_by_vector(self, vector: list[float], k: int = 5) -> list[dict]:
        results = self.store.similarity_search_by_vector_with_relevance_scores(vector, k=k)
        return [
            {
                "text": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "distance": float(score),
            }
            for doc, score in results
        ]

    def count(self) -> int:
        return self.store._collection.count()
