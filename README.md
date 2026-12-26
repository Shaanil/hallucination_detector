# Hallucination Detector MVP

Deterministic-first claim verification for an LLM answer. Given a source
document and an answer, the project splits the answer into claims, runs exact
checks for dates/numbers/currencies/units/percentages/negation, and returns a
typed verdict for every claim.

## Architecture

```text
source + answer
       |
       v
  split_claims()
       |
       v
 deterministic checks (Decimal, dates, units, polarity)
       |
       +--> MockVerifier (offline default)
       |
       +--> OpenAICompatibleVerifier (optional, JSON-only)
       |
       v
 SQLite claim cache -> VerificationReport
```

The mock mode is deterministic, offline, and requires no API key. It is the
default so tests and local learning are reproducible. An optional model is a
second opinion, not the only source of truth; conflicts or low confidence are
routed to `NEEDS_REVIEW`.

Semantic retrieval is available as an opt-in mode. It chunks the source,
creates embeddings with Sentence Transformers, ranks chunks by cosine
similarity, and can persist those vectors in a small SQLite index. The default
full-source mode remains the safest offline baseline.

## Install and offline quickstart

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e .

hallucination-detector verify \
  --source fixtures/sample_source.txt \
  --answer fixtures/sample_answer.txt \
  --mode mock
```

For semantic retrieval, install the embedding dependencies and use:

```bash
python -m pip install -e '.[embeddings]'
hallucination-detector verify \
  --source fixtures/sample_source.txt \
  --answer fixtures/sample_answer.txt \
  --mode mock \
  --retrieval semantic \
  --embedding-db embeddings.sqlite3
```

The embedding database stores source hashes, chunk offsets, and vectors. It
does not store API keys.

## Free self-hosted API hardening

The API includes free, local-only production basics:

- `HALLUCINATION_API_KEY` enables constant-time API-key authentication.
- A sliding-window limiter allows 60 verification requests per client per minute.
- `GET /metrics` exposes dependency-free Prometheus-compatible counters.
- Logs are emitted as JSON to standard output.
- `Dockerfile` runs Uvicorn as a non-root user with a health check.

Run locally with Docker:

```bash
docker build -t hallucination-detector .
docker run --rm -p 8000:8000 \
  -e HALLUCINATION_API_KEY=change-me \
  hallucination-detector
```

Then send `X-API-Key: change-me` with requests to `/verify`. If the API key is
unset, authentication remains disabled for local development. The limiter and
metrics are process-local; use a shared Redis/Prometheus deployment when
running multiple replicas.

The CLI automatically reads `.txt`, Markdown, CSV, and HTML files. Install the
optional document dependencies for PDF and DOCX support:

```bash
python -m pip install -e '.[documents]'
```

Then use the same `--source` option with a `.pdf` or `.docx` file.

The same command can print machine-readable JSON:

```bash
hallucination-detector verify \
  --source fixtures/sample_source.txt \
  --answer fixtures/sample_answer.txt \
  --mode mock --json
```

## API

Install the optional API dependencies:

```bash
python -m pip install -e '.[api]'
uvicorn api.main:app --reload
```

Then call:

```bash
curl -X POST http://127.0.0.1:8000/verify \
  -H 'Content-Type: application/json' \
  -d '{"source":"Paris is the capital of France.","answer":"Paris is the capital of France.","mode":"mock"}'
```

Health is available at `GET /health`. API requests can set `retrieval` to
`"semantic"` and provide `top_k` between 1 and 20.

## Evaluation

The golden set contains grounded claims, negations, currency/unit/rounding
mismatches, dates, out-of-context quotes, prompt-injection text, and
conflicting source paragraphs:

```bash
hallucination-detector eval --dataset evals/golden_set.jsonl --mode mock
pytest tests/test_fail_cases.py -v
```

Evaluation treats `CONTRADICTED` and `UNSUPPORTED` as the positive error class
for precision, recall, and false-positive rate. Exact per-label accuracy is
also reported.

## Limitations and next steps

- This MVP is not a full natural-language inference system.
- Semantic paraphrases can be routed to `NEEDS_REVIEW` by the mock provider.
- It does not understand source authority, chronology, tables, or arithmetic expressions.
- PDF and DOCX extraction depends on the quality of the source file's text layer.
- The SQLite embedding index is suitable for a small deployment; larger systems should use a managed vector store and external observability.
- Semantic similarity improves retrieval but does not prove entailment by itself.
- The free rate limiter is intentionally single-process and resets on restart.
- The optional provider is OpenAI-compatible but intentionally not exercised in tests.
- A future version can add a sentence-embedding retriever and an NLI reranker.
