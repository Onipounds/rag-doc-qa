"""Turn retrieved passages into an answer.

Two interchangeable answerers behind one interface:

* :class:`ExtractiveAnswerer` - no LLM, no network: returns the most relevant
  retrieved passages. Lets the whole app and its tests run with no API key.
* :class:`ClaudeAnswerer` - sends the retrieved passages to the Anthropic API
  and asks Claude to write a grounded answer that cites its sources.

``default_answerer()`` picks Claude when ``ANTHROPIC_API_KEY`` is set, otherwise
the extractive fallback.
"""

from __future__ import annotations

import os
from typing import Protocol

from .chunking import Chunk

NO_CONTEXT = "No relevant information was found in the documents."

_PROMPT = """\
Answer the question using ONLY the context passages below. Cite the passages you
use with their bracket numbers, e.g. [1]. If the context does not contain the
answer, say you don't know rather than guessing.

Context:
{context}

Question: {question}

Answer:"""


class Answerer(Protocol):
    def answer(self, question: str, contexts: list[Chunk]) -> str: ...


class ExtractiveAnswerer:
    """Returns the top retrieved passages verbatim - no model required."""

    def __init__(self, max_passages: int = 2) -> None:
        self.max_passages = max_passages

    def answer(self, question: str, contexts: list[Chunk]) -> str:
        if not contexts:
            return NO_CONTEXT
        picked = contexts[: self.max_passages]
        return "\n\n".join(f"(from {c.source}) {c.text}" for c in picked)


def _format_context(contexts: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {c.source}) {c.text}" for i, c in enumerate(contexts)
    )


class ClaudeAnswerer:
    """Generates a grounded answer with the Anthropic API."""

    def __init__(self, model: str | None = None, max_tokens: int = 600) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self.max_tokens = max_tokens
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            import anthropic  # imported lazily so it isn't required for offline use
            self._client = anthropic.Anthropic()
        return self._client

    def build_prompt(self, question: str, contexts: list[Chunk]) -> str:
        return _PROMPT.format(context=_format_context(contexts), question=question)

    def answer(self, question: str, contexts: list[Chunk]) -> str:
        if not contexts:
            return NO_CONTEXT
        msg = self._client_lazy().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": self.build_prompt(question, contexts)}],
        )
        return msg.content[0].text


def default_answerer() -> Answerer:
    return ClaudeAnswerer() if os.environ.get("ANTHROPIC_API_KEY") else ExtractiveAnswerer()
