"""Tests for chunking and retrieval - hermetic, no network or API key."""

import pytest

from rag_qa import TfidfIndex, chunk_documents, chunk_text


def test_chunk_text_overlap():
    words = " ".join(str(i) for i in range(100))
    chunks = chunk_text(words, size=40, overlap=10)
    assert len(chunks) >= 2
    # consecutive chunks share the overlap
    first = chunks[0].split()
    second = chunks[1].split()
    assert first[-10:] == second[:10]


def test_chunk_text_empty():
    assert chunk_text("") == []


def test_chunk_text_validates_params():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=10, overlap=10)   # overlap must be < size


def test_chunk_documents_preserves_source():
    docs = {"a.md": "one two three four five", "b.md": "six seven eight"}
    chunks = chunk_documents(docs, size=3, overlap=1)
    sources = {c.source for c in chunks}
    assert sources == {"a.md", "b.md"}
    assert all(c.text for c in chunks)


def test_index_retrieves_relevant_chunk():
    docs = {
        "kalman.md": "The Kalman filter estimates hidden state from noisy measurements.",
        "maint.md": "Predictive maintenance detects equipment faults before failure.",
    }
    index = TfidfIndex().build(chunk_documents(docs, size=50, overlap=0))
    hits = index.search("how is state estimated from noisy sensors", k=1)
    assert hits
    top_chunk, score = hits[0]
    assert top_chunk.source == "kalman.md"
    assert score > 0


def test_index_returns_empty_for_unrelated_query():
    docs = {"a.md": "apples bananas cherries"}
    index = TfidfIndex().build(chunk_documents(docs, size=50, overlap=0))
    assert index.search("quantum chromodynamics", k=3) == []


def test_index_requires_build():
    with pytest.raises(RuntimeError):
        TfidfIndex().search("anything")
