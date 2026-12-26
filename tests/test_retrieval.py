from hallucination_detector.retrieval import (
    SQLiteEmbeddingStore,
    SemanticRetriever,
    chunk_source,
)


class FakeEmbeddingBackend:
    provider_name = "fake"
    model_name = "fake-v1"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if "python" in text.lower() else [0.0, 1.0] for text in texts]


def test_chunk_source_preserves_offsets():
    source = "First paragraph.\n\nSecond paragraph."
    chunks = chunk_source(source, max_chars=20, overlap_chars=4)
    assert chunks
    assert source[chunks[0].start_char:chunks[0].end_char].startswith("First")


def test_semantic_retriever_ranks_and_persists_chunks(tmp_path):
    backend = FakeEmbeddingBackend()
    store = SQLiteEmbeddingStore(tmp_path / "embeddings.sqlite3")
    retriever = SemanticRetriever(backend, store)

    hits = retriever.search("Python question", "Python is a language.\n\nParis is a city.")
    assert hits
    assert hits[0].score == 1.0
    first_call_count = backend.calls

    second_retriever = SemanticRetriever(backend, store)
    second_retriever.search("Python question", "Python is a language.\n\nParis is a city.")
    assert backend.calls == first_call_count + 1
    store.close()
