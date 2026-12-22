"""Deterministic-first hallucination verification."""

from .schemas import (
    Claim,
    ClaimVerdict,
    DeterministicFinding,
    SourceSpan,
    VerdictLabel,
    VerificationReport,
)
from .verifier import verify_text

__all__ = [
    "Claim",
    "ClaimVerdict",
    "DeterministicFinding",
    "SourceSpan",
    "VerdictLabel",
    "VerificationReport",
    "verify_text",
]
