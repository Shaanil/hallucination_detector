"""Simple claim-level grounding checks for generated answers."""

import re

from semantic_retrieval import rank_chunks_semantic


def split_into_claims(answer: str) -> list[str]:
    """Split an answer into short claims using sentence punctuation."""
    return [
        claim.strip()
        for claim in re.split(r"(?<=[.!?])\s+", answer.strip())
        if claim.strip()
    ]


def numbers_in(text: str) -> set[str]:
    """Find numbers and simple years in text."""
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text))


def check_claims(
    answer: str,
    retrieved_context: str,
    threshold: float = 0.55,
    ranker=rank_chunks_semantic,
) -> list[dict]:
    """Label answer claims as supported, uncertain, or possible hallucinations.

    This is a helpful warning system, not a formal truth proof. The optional
    ranker argument makes the function easy to test without loading a model.
    """
    claims = split_into_claims(answer)
    context_chunks = [chunk.strip() for chunk in retrieved_context.split("\n\n") if chunk.strip()]
    context_numbers = numbers_in(retrieved_context)
    results = []

    for claim in claims:
        matches = ranker(claim, context_chunks, top_k=1)
        best_chunk = matches[0][0] if matches else ""
        similarity = matches[0][1] if matches else 0.0
        missing_numbers = sorted(numbers_in(claim) - context_numbers)

        if missing_numbers:
            status = "Possible hallucination"
            reason = f"Number(s) not found in retrieved context: {', '.join(missing_numbers)}"
        elif similarity >= threshold:
            status = "Supported"
            reason = "This claim is semantically close to a retrieved chunk."
        else:
            status = "Uncertain"
            reason = "No retrieved chunk was similar enough."

        results.append(
            {
                "claim": claim,
                "status": status,
                "similarity": round(similarity, 3),
                "reason": reason,
                "source": best_chunk,
            }
        )

    return results


def claim_hallucination_score(claim_results: list[dict]) -> float:
    """Calculate the percentage of claims needing review."""
    if not claim_results:
        return 0.0

    flagged = sum(result["status"] != "Supported" for result in claim_results)
    return round(flagged / len(claim_results) * 100, 1)
