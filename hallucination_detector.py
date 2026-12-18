"""Small, explainable hallucination detector.

This is a beginner-friendly baseline, not a full fact-checking system.
It measures how many meaningful words in a prediction are missing from the
source document. A real-world system would also need semantic similarity and
external fact checking.
"""

import re
import math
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


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[str]:
    """Split a document into overlapping word chunks.

    Overlap helps keep information together when an important sentence is near
    the boundary between two chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")

    words = text.split()
    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if not chunk:
            break

        chunks.append(" ".join(chunk))

        if start + chunk_size >= len(words):
            break

    return chunks


def retrieve_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    """Return chunks with the most meaningful words in common with a query."""
    if top_k <= 0:
        return []

    query_words = set(meaningful_tokens(query))
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(meaningful_tokens(chunk))
        matching_words = query_words & chunk_words
        scored_chunks.append((len(matching_words), chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored_chunks[:top_k] if score > 0]


def retrieve_chunks_vector(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    """Retrieve chunks with simple TF-IDF vectors and cosine similarity.

    This is a small, local vector-search implementation. It is not a neural
    embedding model, but it shows the main idea without an API key or database.
    Rare words receive more weight than words repeated in many chunks.
    """
    if top_k <= 0 or not chunks:
        return []

    query_words = meaningful_tokens(query)
    if not query_words:
        return []

    chunk_words = [meaningful_tokens(chunk) for chunk in chunks]
    documents = [query_words] + chunk_words
    document_frequency = Counter(
        word
        for words in documents
        for word in set(words)
    )
    document_count = len(documents)

    def make_vector(words: list[str]) -> dict[str, float]:
        word_counts = Counter(words)
        vector = {}

        for word, count in word_counts.items():
            inverse_document_frequency = math.log(
                (1 + document_count) / (1 + document_frequency[word])
            ) + 1
            vector[word] = (count / len(words)) * inverse_document_frequency

        return vector

    query_vector = make_vector(query_words)
    query_length = math.sqrt(sum(value * value for value in query_vector.values()))
    scored_chunks = []

    for chunk, words in zip(chunks, chunk_words):
        if not words:
            continue

        chunk_vector = make_vector(words)
        chunk_length = math.sqrt(sum(value * value for value in chunk_vector.values()))
        dot_product = sum(
            query_vector.get(word, 0.0) * value
            for word, value in chunk_vector.items()
        )
        similarity = dot_product / (query_length * chunk_length)
        scored_chunks.append((similarity, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored_chunks[:top_k] if score > 0]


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


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if not chunk:
            break

        chunks.append(" ".join(chunk))

        if start + chunk_size >= len(words):
            break

    return chunks
