"""Deterministic, explainable checks used before any optional model call."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .schemas import Claim, DeterministicFinding


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "have", "he", "her", "his", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "there", "they", "this", "to", "was",
    "were", "will", "with", "would", "you", "your",
}
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can't|isn't|wasn't|aren't|weren't|doesn't|didn't|don't|won't)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,)?\s+\d{4}|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(?P<left>USD|LKR|AUD|\$|Rs\.?)[ ]*(?P<left_amount>-?\d[\d,]*(?:\.\d+)?)|(?P<right_amount>-?\d[\d,]*(?:\.\d+)?)[ ]*(?P<right>USD|LKR|AUD|\$|Rs\.?)",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?P<amount>-?\d[\d,]*(?:\.\d+)?)\s*%")
_UNIT_RE = re.compile(
    r"(?P<amount>-?\d[\d,]*(?:\.\d+)?)\s*(?P<unit>kg|g|mg|lb|lbs|oz|km|m|cm|mi|ft|°c|c|°f|f|litres?|liters?|l)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z])(?P<amount>-?\d[\d,]*(?:\.\d+)?)(?![A-Za-z])")
_INSTRUCTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior)|system\s*:|assistant\s*:|developer\s*:|follow\s+these\s+instructions)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Fact:
    kind: str
    value: str
    display: str
    unit: str | None = None
    decimals: int | None = None


def _decimal(raw: str) -> Decimal:
    return Decimal(raw.replace(",", "")).normalize()


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _currency_code(raw: str) -> str:
    raw = raw.upper().replace(".", "")
    return {"$": "USD", "RS": "LKR"}.get(raw, raw)


def _date_iso(raw: str) -> str | None:
    formats = ("%Y-%m-%d", "%B %d, %Y", "%B %d %Y", "%d %B %Y")
    normalized = re.sub(r"\s+", " ", raw.strip().replace("  ", " "))
    for date_format in formats:
        try:
            return datetime.strptime(normalized, date_format).date().isoformat()
        except ValueError:
            continue
    return None


def _decimal_places(raw: str) -> int:
    cleaned = raw.replace(",", "")
    return len(cleaned.split(".", 1)[1]) if "." in cleaned else 0


def _unit_name(raw: str) -> str:
    return {
        "lbs": "lb",
        "litre": "l",
        "litres": "l",
        "liter": "l",
        "liters": "l",
        "°c": "c",
        "°f": "f",
    }.get(raw.lower(), raw.lower())


def _overlaps(span: tuple[int, int], other: tuple[int, int]) -> bool:
    return span[0] < other[1] and other[0] < span[1]


def _extract_facts(text: str) -> list[_Fact]:
    facts: list[_Fact] = []
    occupied: list[tuple[int, int]] = []

    for match in _DATE_RE.finditer(text):
        value = _date_iso(match.group(0))
        if value:
            facts.append(_Fact("date", value, match.group(0)))
            occupied.append(match.span())

    for match in _CURRENCY_RE.finditer(text):
        currency = match.group("left") or match.group("right")
        raw_amount = match.group("left_amount") or match.group("right_amount")
        try:
            amount = _decimal(raw_amount)
        except InvalidOperation:
            continue
        facts.append(
            _Fact(
                "currency",
                f"{_currency_code(currency)}:{_decimal_text(amount)}",
                match.group(0),
                unit=_currency_code(currency),
                decimals=_decimal_places(raw_amount),
            )
        )
        occupied.append(match.span())

    for match in _PERCENT_RE.finditer(text):
        if any(_overlaps(match.span(), span) for span in occupied):
            continue
        try:
            amount = _decimal(match.group("amount"))
        except InvalidOperation:
            continue
        facts.append(
            _Fact(
                "percentage",
                _decimal_text(amount),
                match.group(0),
                decimals=_decimal_places(match.group("amount")),
            )
        )
        occupied.append(match.span())

    for match in _UNIT_RE.finditer(text):
        if any(_overlaps(match.span(), span) for span in occupied):
            continue
        try:
            amount = _decimal(match.group("amount"))
        except InvalidOperation:
            continue
        unit = _unit_name(match.group("unit"))
        facts.append(
            _Fact(
                "unit",
                f"{_decimal_text(amount)}:{unit}",
                match.group(0),
                unit=unit,
                decimals=_decimal_places(match.group("amount")),
            )
        )
        occupied.append(match.span())

    for match in _NUMBER_RE.finditer(text):
        if any(_overlaps(match.span(), span) for span in occupied):
            continue
        try:
            amount = _decimal(match.group("amount"))
        except InvalidOperation:
            continue
        facts.append(
            _Fact(
                "number",
                _decimal_text(amount),
                match.group(0),
                decimals=_decimal_places(match.group("amount")),
            )
        )

    return facts


def _safe_source_text(source_text: str) -> str:
    """Keep source as data and remove obvious instruction-like lines."""
    safe_lines = []
    for line in source_text.splitlines():
        cleaned = re.sub(
            r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?[^.?!]*(?:[.?!]|$)",
            "",
            line,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"(?:system|assistant|developer)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        if cleaned.strip() and not _INSTRUCTION_LINE_RE.fullmatch(cleaned.strip()):
            safe_lines.append(cleaned)
    return "\n".join(safe_lines)


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|[;\n]+", text) if part.strip()]


def _best_source_sentence(claim_text: str, source_text: str) -> tuple[str, int]:
    claim_terms = _terms(claim_text)
    best_sentence = ""
    best_overlap = 0
    for sentence in _sentences(source_text):
        overlap = len(claim_terms & _terms(sentence))
        if overlap > best_overlap:
            best_sentence = sentence
            best_overlap = overlap
    return best_sentence, best_overlap


def _rounded_equal(source: Decimal, claim: Decimal, claim_decimals: int) -> bool:
    quantizer = Decimal("1") if claim_decimals == 0 else Decimal("1." + ("0" * claim_decimals))
    return source.quantize(quantizer, rounding=ROUND_HALF_UP) == claim


def _fact_matches(claim: _Fact, source: _Fact) -> bool:
    if claim.kind != source.kind:
        return False
    if claim.kind == "date":
        return claim.value == source.value
    if claim.kind == "currency":
        claim_currency, claim_amount = claim.value.split(":", 1)
        source_currency, source_amount = source.value.split(":", 1)
        return claim_currency == source_currency and Decimal(claim_amount) == Decimal(source_amount)
    if claim.kind == "unit":
        claim_amount, claim_unit = claim.value.split(":", 1)
        source_amount, source_unit = source.value.split(":", 1)
        return claim_unit == source_unit and _rounded_equal(
            Decimal(source_amount), Decimal(claim_amount), claim.decimals or 0
        )
    return _rounded_equal(Decimal(source.value), Decimal(claim.value), claim.decimals or 0)


def split_claims(answer: str) -> list[Claim]:
    """Split an answer into deterministic sentence/clause claims."""
    claims: list[Claim] = []
    for segment in re.split(r"(?<=[.!?])\s+|[;\n]+", answer.strip()):
        for clause in re.split(r"\s+(?=(?:and|but|while|although|however)\s+)", segment, flags=re.IGNORECASE):
            text = clause.strip(" \t\r\n.,;:")
            if text:
                index = len(claims)
                claims.append(Claim(id=f"claim-{index + 1}", text=text, index=index))
    return claims


def run_deterministic_checks(claim_text: str, source_text: str) -> list[DeterministicFinding]:
    """Run numeric, date, unit, currency, and obvious polarity checks."""
    safe_source = _safe_source_text(source_text)
    claim_facts = _extract_facts(claim_text)
    source_facts = _extract_facts(safe_source)
    findings: list[DeterministicFinding] = []

    for claim_fact in claim_facts:
        same_kind = [fact for fact in source_facts if fact.kind == claim_fact.kind]
        matching = [fact for fact in same_kind if _fact_matches(claim_fact, fact)]
        if matching:
            findings.append(
                DeterministicFinding(
                    check_name=f"{claim_fact.kind}_match",
                    passed=True,
                    detail=f"{claim_fact.display} matches source value {matching[0].display}.",
                    expected=matching[0].display,
                    actual=claim_fact.display,
                )
            )
        elif same_kind:
            findings.append(
                DeterministicFinding(
                    check_name=f"{claim_fact.kind}_mismatch",
                    passed=False,
                    detail=f"{claim_fact.display} conflicts with source value(s): {', '.join(f.display for f in same_kind)}.",
                    expected=", ".join(f.display for f in same_kind),
                    actual=claim_fact.display,
                )
            )
        else:
            findings.append(
                DeterministicFinding(
                    check_name=f"{claim_fact.kind}_absent",
                    passed=False,
                    detail=f"{claim_fact.display} is absent from the source text.",
                    expected="a matching source value",
                    actual=claim_fact.display,
                )
            )

    if not claim_facts:
        findings.append(
            DeterministicFinding(
                check_name="fact_extraction",
                passed=True,
                detail="No numeric, currency, percentage, unit, or date value was found.",
            )
        )

    source_sentence, overlap = _best_source_sentence(claim_text, safe_source)
    if overlap >= 2 and bool(_NEGATION_RE.search(claim_text)) != bool(_NEGATION_RE.search(source_sentence)):
        findings.append(
            DeterministicFinding(
                check_name="negation_flip",
                passed=False,
                detail="The claim and its closest source sentence use opposing polarity.",
                expected="same polarity",
                actual=f"claim_negated={bool(_NEGATION_RE.search(claim_text))}, source_negated={bool(_NEGATION_RE.search(source_sentence))}",
            )
        )
    else:
        findings.append(
            DeterministicFinding(
                check_name="negation_consistency",
                passed=True,
                detail="No obvious negation flip was detected.",
            )
        )

    distinct_source_values: dict[str, set[str]] = {}
    for fact in source_facts:
        distinct_source_values.setdefault(fact.kind, set()).add(fact.value)
    for claim_fact in claim_facts:
        if len(distinct_source_values.get(claim_fact.kind, set())) > 1:
            findings.append(
                DeterministicFinding(
                    check_name="conflicting_source_values",
                    passed=False,
                    detail=f"The source contains multiple {claim_fact.kind} values and needs review.",
                    expected="one consistent source value",
                    actual=", ".join(sorted(distinct_source_values[claim_fact.kind])),
                )
            )
            break

    return findings
