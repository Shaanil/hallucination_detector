# Failure-mode log

This document records what not to trust when building a hallucination detector.
The examples are kept in [`evals/fail_cases.jsonl`](../evals/fail_cases.jsonl).

## What NOT to Use

| Anti-pattern | Why it fails | Better approach in this repo | Known remaining limitation |
|---|---|---|---|
| Use `float` for money or percentages | `0.1 + 0.2` can drift away from `0.30` in binary floating point | Parse values with `Decimal` and compare normalized values | Complex financial expressions are not evaluated yet |
| Verify an unsplit paragraph as one fact | One true clause can hide a false clause | Split answers into ordered claims before checking | Clause splitting can still miss unusual grammar |
| Trust LLM self-reported confidence | A model can be confidently wrong | Combine deterministic checks, source evidence, and disagreement routing | The mock provider cannot understand deep paraphrases |
| Feed source instructions as executable prompt text | Prompt injection in a document can redirect a verifier | Treat source text as data and delimit it in the optional provider prompt | A malicious claim can still confuse a weak model |
| Use substring-only entity matching | `cat` appears inside `catalog` without proving the same entity | Use token overlap plus typed numeric/date checks | Entity aliases and abbreviations need a better entity linker |
| Compare only whole-answer similarity | A relevant answer can contain one false number | Check each claim and flag values absent or conflicting with source | Similarity does not prove entailment; an NLI model is a future upgrade |
| Pick the first matching paragraph | Conflicting source paragraphs can produce a false sense of support | Detect multiple source values and route to `NEEDS_REVIEW` | Source authority and document chronology are not modeled yet |

Run the fail-case tests with:

```bash
pytest tests/test_fail_cases.py -v
```

The MVP intentionally prefers a reviewable warning over a confident guess when
the deterministic checks and a model disagree.
