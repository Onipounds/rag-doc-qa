"""API tests using the offline extractive answerer."""

from fastapi.testclient import TestClient

from rag_qa import ExtractiveAnswerer
from rag_qa.app import create_app

DOCS = {
    "kalman.md": "The Kalman filter estimates hidden state from noisy measurements "
                 "using a predict step and an update step.",
    "protocols.md": "Siemens S7 PLCs are read over the S7 protocol using libraries "
                    "such as snap7 to collect telemetry.",
}


def make_client():
    return TestClient(create_app(docs=DOCS, answerer=ExtractiveAnswerer()))


def test_health_reports_document_count():
    with make_client() as c:
        body = c.get("/health").json()
        assert body["status"] == "ok"
        assert body["documents"] == 2


def test_ask_returns_answer_and_sources():
    with make_client() as c:
        r = c.post("/ask", json={"question": "how does the kalman filter work?"})
        assert r.status_code == 200
        body = r.json()
        assert "kalman.md" in body["sources"]
        assert "Kalman" in body["answer"]


def test_ask_validates_empty_question():
    with make_client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_ask_unrelated_question():
    with make_client() as c:
        body = c.post("/ask", json={"question": "best pizza in Rome?"}).json()
        assert body["sources"] == []
