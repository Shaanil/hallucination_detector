"""Pydantic v2 schemas shared by the CLI, API, cache, and providers."""

from enum import Enum

from pydantic import BaseModel, Field


class VerdictLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class SourceSpan(BaseModel):
    start_char: int | None = None
    end_char: int | None = None
    quote: str | None = None


class Claim(BaseModel):
    id: str
    text: str
    index: int


class DeterministicFinding(BaseModel):
    check_name: str
    passed: bool
    detail: str
    expected: str | None = None
    actual: str | None = None


class ClaimVerdict(BaseModel):
    claim: Claim
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence: list[SourceSpan] = Field(default_factory=list)
    deterministic_findings: list[DeterministicFinding] = Field(default_factory=list)
    from_cache: bool = False


class VerificationReport(BaseModel):
    source_hash: str
    answer_hash: str
    provider: str
    model: str
    verdicts: list[ClaimVerdict]
    summary: dict[str, int] = Field(default_factory=dict)
    latency_ms: float
    estimated_cost_usd: float = 0.0
