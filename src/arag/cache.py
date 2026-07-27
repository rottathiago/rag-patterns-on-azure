"""
A tiny on-disk cache for embeddings (and optionally chat responses).

Why bother?
    Embedding is deterministic: the same text with the same model always
    produces the same vector. Re-embedding an unchanged corpus on every
    `arag ingest` run is pure waste — money, latency, and rate-limit budget.

    Chat responses are *not* deterministic, so caching them is a different
    tradeoff: great for demos and evaluation reruns, wrong for production
    unless you understand the staleness you are accepting.

Design notes
    - Key = SHA-256 of (model, dimensions, text). Change the model and the
      cache misses automatically — no manual invalidation, no stale vectors
      silently mixed with fresh ones. That bug is nasty and hard to spot.
    - Stored as one JSON file per key under `.arag_cache/`. Boring on purpose:
      a learner can `cat` a cache entry and see exactly what is in it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any

from arag.config import REPO_ROOT, get_settings

CACHE_DIR = REPO_ROOT / ".arag_cache"


def _key(namespace: str, *parts: Any) -> str:
    raw = "\x1f".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{namespace}-{digest}"


def _path(key: str) -> Path:
    # Shard by the first two hex chars so one directory never holds 100k files.
    shard = key.split("-")[-1][:2]
    return CACHE_DIR / shard / f"{key}.json"


class EmbeddingCache:
    """Content-addressed vector cache."""

    def __init__(self, enabled: bool | None = None) -> None:
        settings = get_settings()
        self.enabled = settings.enable_embedding_cache if enabled is None else enabled
        self.model = settings.azure_openai_embedding_deployment
        self.dimensions = settings.embedding_dimensions
        self.hits = 0
        self.misses = 0

    def get(self, text: str) -> list[float] | None:
        if not self.enabled:
            return None
        path = _path(_key("emb", self.model, self.dimensions, text))
        if not path.exists():
            self.misses += 1
            return None
        try:
            self.hits += 1
            return json.loads(path.read_text())["embedding"]
        except (json.JSONDecodeError, KeyError, OSError):
            # A corrupt cache entry must never break the pipeline.
            self.misses += 1
            return None

    def set(self, text: str, embedding: list[float]) -> None:
        if not self.enabled:
            return
        path = _path(_key("emb", self.model, self.dimensions, text))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Caching is an optimisation, never a requirement: a full disk or a
        # read-only filesystem must not break ingestion.
        with contextlib.suppress(OSError):
            path.write_text(json.dumps({"model": self.model, "embedding": embedding}))

    def stats(self) -> str:
        total = self.hits + self.misses
        if total == 0:
            return "embedding cache: unused"
        return f"embedding cache: {self.hits}/{total} hits ({self.hits / total:.0%})"


def clear_cache() -> int:
    """Delete every cache entry. Returns how many files were removed."""
    if not CACHE_DIR.exists():
        return 0
    removed = 0
    for path in CACHE_DIR.rglob("*.json"):
        path.unlink()
        removed += 1
    return removed
