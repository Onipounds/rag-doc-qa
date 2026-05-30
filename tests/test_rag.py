"""Tests for answer generation and the RAG pipeline (offline)."""

from rag_qa import RAG, Chunk, ExtractiveAnswerer
from rag_qa.generate import NO_CONTEXT, ClaudeAnswerer

DOCS = {
    "state_estimation.md": "The Extended Kalman Filter linearises nonlinear models "
                           "using Jacobians and is used in navigation and tracking.",
    "maintenance.md": "Predictive maintenance uses anomaly detection to catch faults "
                      "before failure, trading off precision against recall.",
}


def test_extractive_answerer_returns_passages():
    ans = ExtractiveAnswerer()
    chunks = [Chunk("some relevant text", "doc.md", 0)]
    out = ans.answer("q", chunks)
    assert "relevant text" in out
    assert "doc.md" in out


def test_extractive_answerer_handles_no_context():
    assert ExtractiveAnswerer().answer("q", []) == NO_CONTEXT


def test_rag_end_to_end_extractive():
    rag = RAG(DOCS, answerer=ExtractiveAnswerer())
    ans = rag.answer("what does the extended kalman filter do?")
    assert "state_estimation.md" in ans.sources
    assert "Kalman" in ans.text
    assert ans.scores and ans.scores[0] > 0


def test_rag_unrelated_question_says_dont_know():
    rag = RAG(DOCS, answerer=ExtractiveAnswerer())
    ans = rag.answer("what is the capital of France?")
    assert ans.text == NO_CONTEXT
    assert ans.sources == []


def test_claude_answerer_builds_grounded_prompt():
    """Prompt construction is testable without calling the API."""
    chunks = [Chunk("EKF uses Jacobians", "a.md", 0), Chunk("anomaly detection", "b.md", 0)]
    prompt = ClaudeAnswerer().build_prompt("how does the EKF work?", chunks)
    assert "[1]" in prompt and "[2]" in prompt        # passages are numbered for citation
    assert "a.md" in prompt and "EKF uses Jacobians" in prompt
    assert "how does the EKF work?" in prompt
    assert "ONLY" in prompt                            # instructed to stay grounded
