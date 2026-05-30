"""rag_qa: a small retrieval-augmented document Q&A pipeline."""

from .chunking import Chunk, chunk_documents, chunk_text
from .generate import ClaudeAnswerer, ExtractiveAnswerer, default_answerer
from .index import TfidfIndex
from .rag import RAG, Answer, load_docs

__all__ = [
    "Chunk",
    "chunk_text",
    "chunk_documents",
    "TfidfIndex",
    "ExtractiveAnswerer",
    "ClaudeAnswerer",
    "default_answerer",
    "RAG",
    "Answer",
    "load_docs",
]

__version__ = "0.1.0"
