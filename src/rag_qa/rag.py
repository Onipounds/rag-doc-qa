"""The RAG pipeline: chunk -> retrieve -> answer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_documents
from .generate import Answerer, default_answerer
from .index import TfidfIndex


@dataclass
class Answer:
    text: str
    sources: list[str]          # distinct source documents the answer drew on
    scores: list[float]         # retrieval scores of the passages used


class RAG:
    def __init__(self, docs: dict[str, str], answerer: Answerer | None = None,
                 chunk_size: int = 120, overlap: int = 30) -> None:
        chunks = chunk_documents(docs, chunk_size, overlap)
        self.index = TfidfIndex().build(chunks)
        self.answerer = answerer or default_answerer()

    def answer(self, question: str, k: int = 4) -> Answer:
        hits = self.index.search(question, k)
        contexts = [c for c, _ in hits]
        text = self.answerer.answer(question, contexts)
        sources = list(dict.fromkeys(c.source for c in contexts))  # de-dup, keep order
        return Answer(text=text, sources=sources, scores=[s for _, s in hits])


def load_docs(directory: str | Path) -> dict[str, str]:
    """Read every .txt/.md file in a directory into a ``{filename: text}`` map."""
    directory = Path(directory)
    docs: dict[str, str] = {}
    for path in sorted(directory.glob("*")):
        if path.suffix.lower() in {".txt", ".md"}:
            docs[path.name] = path.read_text(encoding="utf-8")
    return docs
