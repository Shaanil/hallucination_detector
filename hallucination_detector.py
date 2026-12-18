"""Small, explainable hallucination detector.

This is a beginner-friendly baseline, not a full fact-checking system.
It measures how many meaningful words in a prediction are missing from the
source document. A real-world system would also need semantic similarity and
external fact checking.
"""

import re
from collections import Counter


# Common words do not tell us much about whether a prediction is grounded.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "have", "he", "her", "his", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "there", "they", "this", "to", "was",
    "were", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens from text."""
    return re.findall(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)?", text.lower())


def meaningful_tokens(text: str) -> list[str]:
    """Remove very short words and common stopwords for a clearer signal."""
    return [
        token
        for token in tokenize(text)
        if len(token) > 2 and token not in STOPWORDS
    ]


def analyze_prediction(document: str, prediction: str) -> dict:
    """Compare prediction words with words in the source document.

    Returns counts, a 0-100 hallucination score, and token lists for display.
    """
    document_words = set(meaningful_tokens(document))
    predicted_words = meaningful_tokens(prediction)

    supported = [word for word in predicted_words if word in document_words]
    unsupported = [word for word in predicted_words if word not in document_words]

    total = len(predicted_words)
    score = (len(unsupported) / total * 100) if total else 0.0

    return {
        "hallucination_score": round(score, 1),
        "total_meaningful_tokens": total,
        "supported_count": len(supported),
        "unsupported_count": len(unsupported),
        "supported_tokens": sorted(set(supported)),
        "unsupported_tokens": sorted(set(unsupported)),
        "token_counts": Counter(predicted_words),
    }


def score_label(score: float) -> str:
    """Give the score a friendly label for beginners."""
    if score <= 20:
        return "Low hallucination"
    if score <= 50:
        return "Medium hallucination"
    return "High hallucination"
