"""FastAPI wrapper around the RAG pipeline.

    uvicorn rag_qa.app:app --reload                 # offline extractive answers
    ANTHROPIC_API_KEY=sk-... uvicorn rag_qa.app:app # Claude-generated answers

POST /ask {"question": "...", "k": 4} -> {"answer": "...", "sources": [...]}
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .generate import Answerer
from .rag import RAG, Answer, load_docs

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class Question(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


class AnswerOut(BaseModel):
    answer: str
    sources: list[str]
    scores: list[float]


def create_app(docs: dict[str, str] | None = None, answerer: Answerer | None = None) -> FastAPI:
    docs = docs if docs is not None else load_docs(DATA_DIR)
    rag = RAG(docs, answerer=answerer)
    app = FastAPI(title="RAG Document Q&A")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "documents": len(docs)}

    @app.post("/ask", response_model=AnswerOut)
    def ask(q: Question) -> AnswerOut:
        ans: Answer = rag.answer(q.question, k=q.k)
        return AnswerOut(answer=ans.text, sources=ans.sources, scores=ans.scores)

    return app


app = create_app()
