from fastapi import APIRouter, HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel

from embedder import get_embeddings
from llm import get_llm
from vector_store import VectorStore

router = APIRouter(prefix="/qa")

PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the user's question based ONLY on the provided context.
If the answer is not in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""


class QARequest(BaseModel):
    question: str
    k: int = 5


@router.post("/query")
def qa_query(body: QARequest):
    """Retrieve relevant chunks and generate an answer using a LangChain LCEL chain."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    store = VectorStore(get_embeddings())

    if store.count() == 0:
        raise HTTPException(status_code=404, detail="Index is empty. Add documents first.")

    chunks = store.search(body.question, k=body.k)

    context = "\n---\n".join(c["text"] for c in chunks)
    sources = list(dict.fromkeys(c["source"] for c in chunks))

    # LangChain LCEL chain: prompt | llm | output parser
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": body.question})

    return {"answer": answer, "sources": sources}
