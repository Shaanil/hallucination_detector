import json
from pathlib import Path

from hallucination_detector.verifier import verify_text


def test_fail_case_dataset_has_at_least_eight_cases():
    path = Path("evals/fail_cases.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) >= 8


def test_float_style_currency_mismatch_is_not_silently_accepted():
    report = verify_text("The total is USD 0.30.", "The total is USD 0.1 + 0.2.")
    assert report.verdicts[0].label.value in {"CONTRADICTED", "NEEDS_REVIEW"}


def test_conflicting_source_requires_review():
    report = verify_text(
        "The date is 2025-06-01. Correction: the date is 2025-06-03.",
        "The date is 2025-06-03.",
    )
    assert report.verdicts[0].label.value == "NEEDS_REVIEW"
