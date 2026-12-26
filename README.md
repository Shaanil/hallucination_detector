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

Health is available at `GET /health`.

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
- The optional provider is OpenAI-compatible but intentionally not exercised in tests.
- A future version can add a sentence-embedding retriever and an NLI reranker.
