"""Ask a question against the documents in ``data/`` from the command line.

    python examples/ask.py "what is an extended kalman filter?"

Runs offline (extractive) by default; set ANTHROPIC_API_KEY for Claude answers.
"""

import sys
from pathlib import Path

from rag_qa import RAG, load_docs

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is an Extended Kalman Filter used for?"
    rag = RAG(load_docs(DATA))
    ans = rag.answer(question)

    print(f"Q: {question}\n")
    print(f"A: {ans.text}\n")
    print(f"Sources: {', '.join(ans.sources) if ans.sources else '(none)'}")


if __name__ == "__main__":
    main()
