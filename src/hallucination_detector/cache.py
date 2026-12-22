"""SQLite cache for claim-level verification results."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .schemas import ClaimVerdict


class VerificationCache:
    """Small SQLite cache keyed by all inputs that affect a verdict."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._memory_connection = sqlite3.connect(":memory:") if self.path == ":memory:" else None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return self._memory_connection or sqlite3.connect(self.path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS verification_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_hash TEXT NOT NULL,
                    answer_hash TEXT NOT NULL,
                    claim_hash TEXT NOT NULL,
                    verifier_mode TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @staticmethod
    def _key(
        source_hash: str,
        answer_hash: str,
        claim_hash: str,
        verifier_mode: str,
        model_name: str,
        prompt_version: str,
    ) -> str:
        return json.dumps(
            [source_hash, answer_hash, claim_hash, verifier_mode, model_name, prompt_version],
            separators=(",", ":"),
        )

    def get(
        self,
        source_hash: str,
        answer_hash: str,
        claim_hash: str,
        verifier_mode: str,
        model_name: str,
        prompt_version: str,
    ) -> ClaimVerdict | None:
        cache_key = self._key(source_hash, answer_hash, claim_hash, verifier_mode, model_name, prompt_version)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload_json FROM verification_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            self._misses += 1
            return None
        self._hits += 1
        return ClaimVerdict.model_validate_json(row[0])

    def put(
        self,
        source_hash: str,
        answer_hash: str,
        claim_hash: str,
        verifier_mode: str,
        model_name: str,
        prompt_version: str,
        verdict: ClaimVerdict,
    ) -> None:
        cache_key = self._key(source_hash, answer_hash, claim_hash, verifier_mode, model_name, prompt_version)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO verification_cache
                (cache_key, source_hash, answer_hash, claim_hash, verifier_mode, model_name, prompt_version, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    source_hash,
                    answer_hash,
                    claim_hash,
                    verifier_mode,
                    model_name,
                    prompt_version,
                    verdict.model_dump_json(),
                ),
            )

    def stats(self) -> dict[str, int]:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM verification_cache").fetchone()
        return {"hits": self._hits, "misses": self._misses, "entries": int(row[0])}
