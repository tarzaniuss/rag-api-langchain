# rag-api-langchain

A lightweight RAG (Retrieval-Augmented Generation) API that lets you upload documents and ask questions about them. The system finds relevant passages from your documents and uses a local LLM to generate a grounded answer.

## How it works

```
Document → split into chunks → embed → store in ChromaDB
                                                  ↓
Question → embed → find top-K similar chunks → LLM → Answer
```

1. **Indexing** — documents (PDF, TXT) are split into overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`, then each chunk is converted into a vector embedding using `all-MiniLM-L6-v2` and stored in ChromaDB.

2. **Retrieval** — when a question comes in, it is embedded the same way and ChromaDB finds the top-K most similar chunks using cosine similarity.

3. **Generation** — the retrieved chunks are injected into a prompt template alongside the user's question, and a local LLM (via Ollama) generates the final answer strictly based on the provided context.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/add_document` | Upload a PDF or TXT file to index |
| `POST` | `/query` | Return top-K relevant chunks for a text or vector query |
| `POST` | `/qa/query` | Ask a question, get an LLM-generated answer with sources |
| `GET`  | `/health` | Health check |

## Stack

| Component | Technology |
|-----------|-----------|
| API | FastAPI |
| RAG pipeline | LangChain (LCEL) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector store | ChromaDB via `langchain-chroma` |
| LLM | Ollama (`llama3.2`) via `langchain-ollama` |
| Package manager | uv |

## Project structure

```
api/
├── main.py           # FastAPI app
├── index_router.py   # /add_document and /query endpoints
├── qa_router.py      # /qa/query endpoint with LCEL chain
├── embedder.py       # HuggingFace embeddings wrapper
├── chunker.py        # LangChain document loaders + text splitter
├── vector_store.py   # ChromaDB wrapper
└── llm.py            # Ollama LLM wrapper
scripts/
└── populate.py       # Batch index documents from data/documents/
```

## Getting started

**Prerequisites:** [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/)

```bash
# Install dependencies
uv sync

# Pull the LLM model
ollama pull llama3.2

# Configure environment
cp .env.example .env

# Add documents to data/documents/ and index them
uv run python scripts/populate.py

# Start the API
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

## Docker

```bash
docker compose up --build
```
