"""
Hybrid search: vector + keyword, fused with Reciprocal Rank Fusion.

The problem fusion solves
-------------------------
Vector search and keyword search each return a ranked list with scores, but the
scores live on completely different scales. Cosine similarity is roughly 0-1.
`ts_rank_cd` is an unbounded small float whose magnitude depends on document
length and term frequency. You cannot add them, average them, or compare them.

The tempting fix — normalise both to 0-1 and take a weighted sum — is fragile.
Normalisation depends on the range within *this* result set, so one outlier
rescales everything, and the "right" weight changes per query.

Reciprocal Rank Fusion (RRF)
----------------------------
RRF throws the scores away and keeps only the **rank**:

    score(document) = Σ  1 / (k + rank_in_that_list)
                    over each retrieval strategy that returned it

with k = 60 by convention (from the original 2009 paper). Properties worth
understanding:

  - **Scale-free.** Only order matters, so any two rankers can be combined —
    including a third or fourth later, with no re-tuning.
  - **Agreement wins.** A chunk ranked #2 by both gets 1/62 + 1/62 = 0.0323,
    beating a chunk ranked #1 by one and absent from the other (1/61 = 0.0164).
    That is exactly the behaviour we want: corroboration is evidence.
  - **k damps the top.** Without k, rank 1 (1.0) would be twice rank 2 (0.5),
    and a single ranker's top hit could never be outvoted. k = 60 flattens the
    curve so consensus across lists matters more than winning one list.

Doing it in one SQL statement
-----------------------------
We could fetch both lists into Python and merge them. Doing it in SQL is better:
one round trip instead of two, Postgres does the join and sort in C, and the
whole strategy stays reviewable as a single query. The only thing Python has to
supply is the query vector, because embedding requires a model call.
"""

from __future__ import annotations

from pgvector import Vector

from arag import db
from arag.azure_clients import embed_one
from arag.config import get_settings
from arag.retrieval.base import SearchResult
from arag.telemetry import Usage, span

#: The RRF constant. 60 is the standard value; raising it flattens the fusion
#: further (more weight on consensus), lowering it favours each list's top hits.
RRF_K = 60

#: How deep each individual list goes before fusion. Wider than the final top_k
#: on purpose: a chunk ranked #30 by vector and #4 by keyword should get a
#: chance to surface, and it cannot if we only ever look at each list's top 5.
CANDIDATE_DEPTH = 40

_HYBRID_SQL = f"""
WITH vector_ranked AS (
    -- Semantic half: what does this question *mean*?
    SELECT
        c.id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(query_vector)s) AS rank,
        1 - (c.embedding <=> %(query_vector)s) AS similarity
    FROM chunks c
    ORDER BY c.embedding <=> %(query_vector)s
    LIMIT {CANDIDATE_DEPTH}
),
text_ranked AS (
    -- Lexical half: which exact words did the user type?
    SELECT
        c.id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(c.content_tsv, websearch_to_tsquery('english', %(query)s)) DESC
        ) AS rank,
        ts_rank_cd(c.content_tsv, websearch_to_tsquery('english', %(query)s)) AS rank_score
    FROM chunks c
    WHERE c.content_tsv @@ websearch_to_tsquery('english', %(query)s)
    ORDER BY rank_score DESC
    LIMIT {CANDIDATE_DEPTH}
),
fused AS (
    -- FULL OUTER JOIN so a chunk found by only ONE strategy still competes.
    -- An INNER JOIN here would silently discard every exact-code match that
    -- vector search missed, which defeats the entire purpose of hybrid search.
    SELECT
        COALESCE(v.id, t.id) AS id,
        COALESCE(1.0 / ({RRF_K} + v.rank), 0.0)
      + COALESCE(1.0 / ({RRF_K} + t.rank), 0.0) AS rrf_score,
        v.rank       AS vector_rank,
        t.rank       AS text_rank,
        v.similarity AS vector_similarity
    FROM vector_ranked v
    FULL OUTER JOIN text_ranked t ON v.id = t.id
)
SELECT
    c.id AS chunk_id,
    c.doc_id,
    c.heading,
    c.content,
    d.title,
    d.category,
    f.rrf_score,
    f.vector_rank,
    f.text_rank,
    f.vector_similarity
FROM fused f
JOIN chunks c    ON c.id = f.id
JOIN documents d ON d.doc_id = c.doc_id
ORDER BY f.rrf_score DESC
LIMIT %(limit)s
"""


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """
    The pure-Python reference implementation of what the SQL above does.

    Kept because it is the clearest possible statement of the algorithm, it is
    what the unit tests exercise, and you will need it whenever you fuse rankers
    that do not live in the same database (for example a vector DB plus a
    third-party reranker).

    Args:
        rankings: one list of ids per strategy, best first.
        k: the damping constant.

    Returns:
        (id, score) pairs sorted best first.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def search(
    question: str,
    *,
    top_k: int | None = None,
    usage: Usage | None = None,
) -> list[SearchResult]:
    """Run both retrievers and fuse them. One embedding call, one SQL query."""
    settings = get_settings()
    limit = top_k or settings.retrieval_top_k

    with span("retrieval.hybrid", **{"arag.top_k": limit}) as sp:
        query_vector = embed_one(question, usage=usage)
        rows = db.query(
            _HYBRID_SQL,
            # `Vector` is required so psycopg sends the pgvector type rather
            # than a float8[], which the `<=>` operator does not accept.
            {"query_vector": Vector(query_vector), "query": question, "limit": limit},
        )
        sp.set_attribute("arag.results", len(rows))

        return [
            SearchResult(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                heading=row["heading"],
                content=row["content"],
                score=float(row["rrf_score"]),
                score_kind="rrf",
                metadata={
                    "title": row["title"],
                    "category": row["category"],
                    # Exposed so the CLI can show *why* a chunk ranked where it
                    # did. "found by keyword only, rank 1" is the moment hybrid
                    # search clicks for most learners.
                    "vector_rank": row["vector_rank"],
                    "text_rank": row["text_rank"],
                    "vector_similarity": (
                        float(row["vector_similarity"])
                        if row["vector_similarity"] is not None
                        else None
                    ),
                },
            )
            for row in rows
        ]
