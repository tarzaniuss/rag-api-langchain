import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from chunker import chunk_file
from embedder import get_embeddings
from vector_store import VectorStore

router = APIRouter()


class QueryRequest(BaseModel):
    query: str | list[float]
    k: int = 5


@router.post("/add_document")
async def add_document(file: UploadFile = File(...)):
    """Accept a file (PDF or TXT), split into chunks via LangChain, embed, and store."""
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in (".pdf", ".txt", ".md"):
        raise HTTPException(status_code=400, detail="Only PDF, TXT, MD files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        docs = chunk_file(tmp_path)
        for doc in docs:
            doc.metadata["source"] = file.filename
    finally:
        os.unlink(tmp_path)

    if not docs:
        raise HTTPException(status_code=400, detail="Could not extract text from document")

    store = VectorStore(get_embeddings())
    store.add_documents(docs)

    return {"status": "ok", "chunks_added": len(docs)}


@router.post("/query")
def query(body: QueryRequest):
    """Accept a text query or raw vector, return top-K closest chunks."""
    store = VectorStore(get_embeddings())

    if store.count() == 0:
        raise HTTPException(status_code=404, detail="Index is empty. Add documents first.")

    if isinstance(body.query, str):
        chunks = store.search(body.query, k=body.k)
    else:
        chunks = store.search_by_vector(body.query, k=body.k)

    return {"chunks": chunks}
