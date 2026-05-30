# rag-doc-qa

A small **retrieval-augmented generation (RAG)** service for question answering
over your own documents. It chunks the documents, retrieves the most relevant
passages with TF-IDF, and produces an answer that cites its sources.

It runs in two modes:

- **Offline (default)** — an extractive answerer returns the most relevant
  passages. No API key, no network, fully deterministic, so the app and its
  tests run anywhere.
- **Claude-generated** — set `ANTHROPIC_API_KEY` and it sends the retrieved
  passages to the Anthropic API and asks Claude for a grounded answer that cites
  the passages and declines to guess when the documents don't contain the answer.

## The pipeline

```
documents → chunk (overlapping windows) → TF-IDF index → retrieve top-k → answer (+ sources)
```

```
src/rag_qa/
  chunking.py   # split documents into overlapping passages
  index.py      # TF-IDF retrieval (cosine similarity)
  generate.py   # ExtractiveAnswerer (offline) + ClaudeAnswerer (Anthropic API)
  rag.py        # ties it together: RAG(docs).answer(question) -> Answer
  app.py        # FastAPI: POST /ask
data/           # sample documents to query
```

The retrieval and generation layers are swappable behind small interfaces:
moving from TF-IDF to dense embeddings means changing only `index.py`, and the
answerer is chosen at runtime by `default_answerer()`.

## Run it

```bash
pip install -e ".[dev]"

# ask from the command line (offline)
python examples/ask.py "what is an extended kalman filter used for?"

# serve the API
uvicorn rag_qa.app:app --reload          # http://localhost:8000/docs

# real Claude answers
pip install -e ".[llm]"
ANTHROPIC_API_KEY=sk-... uvicorn rag_qa.app:app
```

Example (offline) answer to *"how do you read data from a Siemens PLC?"* cites
`industrial_protocols.md` and returns the relevant passage; an unrelated
question returns *"No relevant information was found in the documents."*

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "what does the EKF do?", "k": 4}'
```

## Tests & CI

```bash
pytest -v        # 16 passing
```

The suite is hermetic: retrieval is deterministic and the Claude path is covered
by testing prompt construction, so no API key or network is needed. The
grounded-answer prompt (numbered, citable passages; instructed not to guess) is
asserted directly in the tests. GitHub Actions runs on Python 3.10–3.12.

## License

MIT — see [LICENSE](LICENSE).
