"""Semantic retrieval with Sentence Transformers."""

from functools import lru_cache


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Load and cache the embedding model after the first request."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def rank_chunks_semantic(
    query: str,
    chunks: list[str],
    top_k: int = 3,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[tuple[str, float]]:
    """Rank chunks by cosine similarity to a query embedding."""
    if not query.strip() or not chunks or top_k <= 0:
        return []

    model = load_embedding_model(model_name)
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    chunk_embeddings = model.encode(chunks, normalize_embeddings=True)
    scores = chunk_embeddings @ query_embedding

    ranked = sorted(
        zip(chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [(chunk, round(float(score), 4)) for chunk, score in ranked[:top_k]]


def retrieve_chunks_semantic(
    query: str,
    chunks: list[str],
    top_k: int = 3,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[str]:
    """Return the most semantically similar chunks."""
    return [
        chunk
        for chunk, score in rank_chunks_semantic(query, chunks, top_k, model_name)
        if score > 0
    ]
