from pydantic import ValidationError
import pytest

from hallucination_detector.schemas import Claim, ClaimVerdict, VerdictLabel


def test_claim_verdict_validates_confidence_range():
    verdict = ClaimVerdict(
        claim=Claim(id="claim-1", text="A fact", index=0),
        label=VerdictLabel.SUPPORTED,
        confidence=0.9,
        reason="evidence",
    )
    assert verdict.confidence == 0.9


def test_claim_verdict_rejects_invalid_confidence():
    with pytest.raises(ValidationError):
        ClaimVerdict(
            claim=Claim(id="claim-1", text="A fact", index=0),
            label=VerdictLabel.SUPPORTED,
            confidence=1.1,
            reason="bad",
        )
