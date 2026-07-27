"""
Vector (semantic) search — the retrieval half of "naive RAG".

How it works
------------
1. Embed the question into a vector.
2. Find the chunk vectors closest to it.
3. Return them.

"Closest" here means smallest **cosine distance**, which pgvector writes as the
`<=>` operator. Cosine distance compares the *direction* of two vectors and
ignores their magnitude, so a short sentence and a long paragraph about the same
topic still score as similar. It ranges 0 (identical direction) to 2 (opposite);
in practice, meaningful matches land under about 0.5.

We convert to a similarity (`1 - distance`) before returning, because "higher is
better" is much easier to reason about when you are reading debug output.

What this is genuinely good at
------------------------------
Paraphrase. "Can I get my money out of a CD early?" finds a passage titled
"Early Withdrawal Penalties" that never uses the words "get my money out".
Keyword search would miss that completely.

Where it fails — and these failures are the point of this repo
--------------------------------------------------------------
- **Exact identifiers.** Product codes, SKUs, error codes, ticket numbers. The
  embedding of "PLAT-RW-24" is not meaningfully close to the embedding of a
  paragraph that mentions it once, because the model never learned that string
  as a concept. Lexical search nails this instantly. See fulltext.py.
- **Vocabulary gaps.** If the corpus says "outbound remittance" and the user
  says "send money abroad", similarity may not be high enough to surface it.
  See rewrite.py.
- **Negation and numbers.** "accounts *without* a monthly fee" embeds almost
  identically to "accounts *with* a monthly fee".
- **It always returns something.** Ask about a topic absent from the corpus and
  you still get the top-k least-irrelevant passages, which the LLM will then
  dutifully weave into a confident, wrong answer. Guarding against this is why
  `min_similarity` exists below.
"""

from __future__ import annotations

from pgvector import Vector

from arag import db
from arag.azure_clients import embed_one
from arag.config import get_settings
from arag.retrieval.base import SearchResult
from arag.telemetry import Usage, span

# Cosine similarity below this is treated as "found nothing useful".
#
# Tuned for this corpus. In your own system, derive it from data: run your real
# questions, look at the similarity of hits you judge relevant versus
# irrelevant, and put the line between them. A threshold copied from a blog
# post is a guess.
DEFAULT_MIN_SIMILARITY = 0.22

_SEARCH_SQL = """
SELECT
    c.id            AS chunk_id,
    c.doc_id,
    c.heading,
    c.content,
    d.title,
    d.category,
    -- `<=>` is cosine DISTANCE, so smaller is better. Convert to similarity.
    1 - (c.embedding <=> %(query_vector)s) AS similarity
FROM chunks c
JOIN documents d ON d.doc_id = c.doc_id
-- Ordering by the same operator lets Postgres use a vector index when one
-- exists. Ordering by the derived `similarity` column would not.
ORDER BY c.embedding <=> %(query_vector)s
LIMIT %(limit)s
"""


def search(
    question: str,
    *,
    top_k: int | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    usage: Usage | None = None,
) -> list[SearchResult]:
    """Embed the question and return the nearest chunks above the threshold."""
    settings = get_settings()
    limit = top_k or settings.retrieval_top_k

    with span("retrieval.vector", **{"arag.top_k": limit}) as sp:
        query_vector = embed_one(question, usage=usage)
        # `Vector` tells psycopg to send this as the pgvector `vector` type. A
        # bare Python list would be sent as float8[], and `<=>` has no operator
        # for that — you would get "operator does not exist: vector <=> double
        # precision[]", which is a confusing error for a correct-looking query.
        rows = db.query(_SEARCH_SQL, {"query_vector": Vector(query_vector), "limit": limit})

        results = [
            SearchResult(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                heading=row["heading"],
                content=row["content"],
                score=float(row["similarity"]),
                score_kind="cosine",
                metadata={"title": row["title"], "category": row["category"]},
            )
            for row in rows
            if float(row["similarity"]) >= min_similarity
        ]

        sp.set_attribute("arag.results", len(results))
        sp.set_attribute("arag.results_before_threshold", len(rows))
        return results


def search_with_vector(
    query_vector: list[float],
    *,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> list[SearchResult]:
    """Same search when you already have the vector (used by multi-query rewrite)."""
    rows = db.query(_SEARCH_SQL, {"query_vector": Vector(query_vector), "limit": top_k})
    return [
        SearchResult(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            heading=row["heading"],
            content=row["content"],
            score=float(row["similarity"]),
            score_kind="cosine",
            metadata={"title": row["title"], "category": row["category"]},
        )
        for row in rows
        if float(row["similarity"]) >= min_similarity
    ]
