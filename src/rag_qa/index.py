"""A small TF-IDF retrieval index.

Chunks are vectorised with TF-IDF and queries are matched by cosine similarity.
TF-IDF is a transparent, dependency-light choice that needs no model downloads,
so the whole pipeline runs offline and deterministically - good for a demo and
for CI. (Swapping in dense embeddings later would mean only changing this file.)
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .chunking import Chunk


class TfidfIndex:
    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> "TfidfIndex":
        if not chunks:
            raise ValueError("cannot build an index from zero chunks")
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english")
        # TfidfVectorizer L2-normalises rows, so a linear kernel == cosine similarity
        self._matrix = self._vectorizer.fit_transform(c.text for c in chunks)
        return self

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to ``k`` (chunk, score) pairs with score > 0, best first."""
        if self._vectorizer is None or self._matrix is None:
            raise RuntimeError("call build() before search()")
        qv = self._vectorizer.transform([query])
        sims = linear_kernel(qv, self._matrix).ravel()
        order = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] > 0]
