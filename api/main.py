import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from fastapi import FastAPI

from index_router import router as index_router
from qa_router import router as qa_router

app = FastAPI(title="RAG API (LangChain)")

app.include_router(index_router)
app.include_router(qa_router)


@app.get("/health")
def health():
    return {"status": "ok"}
