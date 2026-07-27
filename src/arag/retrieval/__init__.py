"""Retrieval strategies, from simplest to most adaptive.

    vector     — embed the question, find the nearest chunks. "Naive RAG".
    fulltext   — Postgres keyword search. No model call, unbeatable on exact terms.
    hybrid     — both of the above, fused with Reciprocal Rank Fusion.
    rewrite    — one LLM call expands the question into several queries first.

Every one of them returns `list[SearchResult]`, so they are interchangeable.
"""

from arag.retrieval.base import SearchResult, dedupe, format_context

__all__ = ["SearchResult", "dedupe", "format_context"]
