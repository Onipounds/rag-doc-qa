"""Split documents into overlapping chunks for retrieval.

Retrieval works best on passages rather than whole documents, so each source
document is cut into overlapping windows of words. The overlap keeps sentences
that straddle a boundary retrievable from both chunks.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str       # which document this came from
    ordinal: int      # position of the chunk within that document


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split ``text`` into word windows of ``size`` with ``overlap`` words shared."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if window:
            chunks.append(" ".join(window))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs: dict[str, str], size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Chunk a ``{source: text}`` mapping into a flat list of :class:`Chunk`."""
    out: list[Chunk] = []
    for source, text in docs.items():
        for ordinal, piece in enumerate(chunk_text(text, size, overlap)):
            out.append(Chunk(text=piece, source=source, ordinal=ordinal))
    return out
