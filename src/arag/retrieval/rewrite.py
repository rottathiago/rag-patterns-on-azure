"""
Query rewriting — the cheapest meaningful upgrade over naive RAG.

The problem
-----------
Users do not write like documents. Someone asks:

    "can I send money abroad?"

while the policy manual says:

    "Outbound remittances are executed via correspondent banking channels..."

These mean the same thing but share not one significant word, and their
embeddings may be far enough apart that the right passage never reaches the
top-k. The retrieval failed, so the answer fails — no amount of a better LLM
fixes it, because the model never sees the passage.

The fix
-------
Insert one small LLM call *before* retrieval that rewrites the question into
several search queries, spanning both everyday and domain vocabulary:

    "can I send money abroad?"
      -> "international wire transfer fee"
      -> "outbound remittance charges"
      -> "cross-border funds transfer policy"

Search with all of them, then fuse the results. Now the corpus's own phrasing is
one of the queries, and the passage is found.

This technique also handles:
  - **Ambiguity** — one vague question becomes several specific ones.
  - **Multi-part questions** — "fees and limits for wires" splits into two
    queries, so the fixed top-k budget is not spent entirely on one half.
  - **Jargon in either direction** — expert users typing acronyms at a plain-
    English corpus have exactly the same problem in reverse.

The tradeoffs — teach these, do not hide them
---------------------------------------------
  - One extra LLM call: roughly +300ms and a fraction of a cent per question.
  - N embedding calls instead of one.
  - The rewriter can *drift*. Ask it to expand "overdraft fee" and it may
    produce "bank charges" — broader, and now you retrieve less relevant text.
    Mitigation: keep the original query in the set (we always do), and cap the
    number of rewrites.

This is the "middle ground" of the repo: fixed pipeline, but with one adaptive
step. Agentic RAG generalises this idea — instead of always rewriting exactly
once, the model decides how many times to search and with what.
"""

from __future__ import annotations

import json

from arag.azure_clients import chat
from arag.config import get_settings
from arag.retrieval import vector
from arag.retrieval.base import SearchResult
from arag.retrieval.hybrid import reciprocal_rank_fusion
from arag.telemetry import Usage, span

_REWRITE_SYSTEM = """You rewrite a user's question into search queries for a retrieval system over Northwind Financial's internal policy and product documents.

The documents are written in formal banking language. Users write in plain English. Your job is to bridge that gap.

Rules:
- Produce 3 short search queries, each on its own line.
- Query 1: the user's question restated concisely with the key nouns.
- Query 2: the same intent using formal financial-services terminology (for example: "send money abroad" -> "outbound remittance cross-border funds transfer").
- Query 3: a different angle — a related policy name, an exact product code or identifier if the user mentioned one, or the second half of a two-part question.
- Keywords and noun phrases, not sentences. No question marks.
- Never invent facts or answer the question.

Return ONLY a JSON object: {"queries": ["...", "...", "..."]}"""


def rewrite(question: str, *, max_queries: int = 3, usage: Usage | None = None) -> list[str]:
    """Expand one question into several search queries.

    The original question is always first in the returned list. If the rewriter
    misbehaves — bad JSON, empty output, an outage — we fall back to just the
    original. A degraded pipeline beats a broken one.
    """
    with span("retrieval.rewrite") as sp:
        queries = [question]
        try:
            result = chat(
                [
                    {"role": "system", "content": _REWRITE_SYSTEM},
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                max_tokens=200,
                usage=usage,
            )
            payload = _extract_json(result.content)
            for query in payload.get("queries", []):
                text = str(query).strip()
                if text and text.lower() != question.lower():
                    queries.append(text)
        except Exception as exc:  # noqa: BLE001
            sp.set_attribute("arag.rewrite_failed", str(exc))

        queries = queries[: max_queries + 1]
        sp.set_attribute("arag.query_count", len(queries))
        return queries


def _extract_json(text: str) -> dict:
    """Tolerate a model that wraps JSON in a markdown fence."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.removeprefix("json").strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def search(
    question: str,
    *,
    top_k: int | None = None,
    usage: Usage | None = None,
) -> tuple[list[SearchResult], list[str]]:
    """
    Multi-query retrieval: rewrite, search each query, fuse with RRF.

    Returns the fused results *and* the queries used, because showing the
    learner what the rewriter produced is half the lesson.
    """
    settings = get_settings()
    limit = top_k or settings.retrieval_top_k

    queries = rewrite(question, usage=usage)

    rankings: list[list[int]] = []
    by_id: dict[int, SearchResult] = {}

    for query in queries:
        # Deliberately no similarity threshold on the individual searches: a
        # rewritten query's absolute scores are not comparable to the original's,
        # and RRF only needs the ordering anyway.
        hits = vector.search(query, top_k=limit * 2, min_similarity=0.0, usage=usage)
        rankings.append([h.chunk_id for h in hits])
        for hit in hits:
            by_id.setdefault(hit.chunk_id, hit)

    fused = reciprocal_rank_fusion(rankings)

    results: list[SearchResult] = []
    for chunk_id, score in fused[:limit]:
        hit = by_id[chunk_id]
        results.append(
            SearchResult(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                heading=hit.heading,
                content=hit.content,
                score=score,
                score_kind="rrf",
                metadata={**hit.metadata, "best_cosine": hit.score},
            )
        )

    return results, queries
