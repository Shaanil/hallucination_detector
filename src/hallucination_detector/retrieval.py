"""Optional semantic retrieval with a small persistent SQLite vector store."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class SourceChunk:
    index: int
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: SourceChunk
    score: float


class EmbeddingBackend(Protocol):
    provider_name: str
    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerBackend:
    """Lazy Sentence Transformers backend; importing it is optional."""

    provider_name = "sentence-transformers"

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Semantic retrieval requires the optional 'embeddings' dependencies"
            ) from error
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, vector)) for vector in vectors]


class SQLiteEmbeddingStore:
    """Persistent chunk embeddings for one-process or small deployments."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_chunks (
                source_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY (source_hash, model_name, chunk_index)
            )
            """
        )
        self._connection.commit()

    def get(self, source_hash: str, model_name: str) -> list[tuple[SourceChunk, list[float]]]:
        rows = self._connection.execute(
            "SELECT chunk_index, text, start_char, end_char, vector_json "
            "FROM embedding_chunks WHERE source_hash = ? AND model_name = ? ORDER BY chunk_index",
            (source_hash, model_name),
        ).fetchall()
        return [
            (
                SourceChunk(index=row[0], text=row[1], start_char=row[2], end_char=row[3]),
                json.loads(row[4]),
            )
            for row in rows
        ]

    def put(self, source_hash: str, model_name: str, records: list[tuple[SourceChunk, list[float]]]) -> None:
        self._connection.executemany(
            """
            INSERT OR REPLACE INTO embedding_chunks
            (source_hash, model_name, chunk_index, text, start_char, end_char, vector_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (source_hash, model_name, chunk.index, chunk.text, chunk.start_char, chunk.end_char, json.dumps(vector))
                for chunk, vector in records
            ],
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()


def _source_hash(source_text: str) -> str:
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def chunk_source(source_text: str, max_chars: int = 900, overlap_chars: int = 120) -> list[SourceChunk]:
    """Create paragraph-aware overlapping chunks with original offsets."""
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("max_chars must be positive and overlap_chars must be smaller than max_chars")

    paragraphs = [(match.start(), match.end(), match.group(0).strip()) for match in re.finditer(r"\S(?:.*?\S)?(?:\n\s*\n|$)", source_text, re.DOTALL)]
    if not paragraphs and source_text.strip():
        paragraphs = [(0, len(source_text), source_text.strip())]

    chunks: list[SourceChunk] = []
    current_text = ""
    current_start = 0
    current_end = 0
    for paragraph_start, paragraph_end, paragraph in paragraphs:
        candidate = f"{current_text}\n\n{paragraph}" if current_text else paragraph
        if current_text and len(candidate) > max_chars:
            chunks.append(SourceChunk(len(chunks), current_text, current_start, current_end))
            overlap = current_text[-overlap_chars:]
            current_text = f"{overlap}\n\n{paragraph}" if overlap else paragraph
            current_start = max(paragraph_start - len(overlap), 0)
        else:
            if not current_text:
                current_start = paragraph_start
            current_text = candidate
        current_end = paragraph_end

    if current_text:
        chunks.append(SourceChunk(len(chunks), current_text, current_start, current_end))
    return chunks


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


class SemanticRetriever:
    def __init__(self, backend: EmbeddingBackend, store: SQLiteEmbeddingStore | None = None) -> None:
        self.backend = backend
        self.store = store

    def _index(self, source_text: str) -> list[tuple[SourceChunk, list[float]]]:
        source_hash = _source_hash(source_text)
        if self.store:
            cached = self.store.get(source_hash, self.backend.model_name)
            if cached:
                return cached
        chunks = chunk_source(source_text)
        records = list(zip(chunks, self.backend.embed([chunk.text for chunk in chunks])))
        if self.store:
            self.store.put(source_hash, self.backend.model_name, records)
        return records

    def search(self, source_text: str, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not query.strip() or top_k <= 0:
            return []
        records = self._index(source_text)
        query_vector = self.backend.embed([query])[0]
        ranked = sorted(
            (RetrievedChunk(chunk, _cosine(query_vector, vector)) for chunk, vector in records),
            key=lambda item: item.score,
            reverse=True,
        )
        return ranked[:top_k]
