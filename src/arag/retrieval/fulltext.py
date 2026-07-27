"""
Lexical (keyword) search using PostgreSQL's built-in full-text search.

This is the half of retrieval that people skip because it feels old-fashioned,
and then spend months trying to fix with better embeddings.

The mechanics
-------------
Postgres turns text into a `tsvector`: a sorted list of normalised words
("lexemes") with their positions. "Overdrafts were charged" becomes
`'charg':3 'overdraft':1`. Note the stemming — *overdrafts* to *overdraft*,
*charged* to *charg* — so a query for "overdraft charge" matches.

A query becomes a `tsquery`. We use `websearch_to_tsquery`, which accepts the
syntax users already know from search engines:

    overdraft fee            -> overdraft & fee
    "overdraft fee"          -> phrase match
    overdraft -courtesy      -> overdraft & !courtesy

That matters because the alternative, `to_tsquery`, throws a syntax error on
ordinary user input containing a stray quote or hyphen. Never put raw user text
into `to_tsquery`.

`ts_rank_cd` scores the match. The "cd" is *cover density*: it rewards
documents where the query terms appear close together, which is a decent proxy
for "actually about this" rather than "mentions these words in two unrelated
paragraphs".

Why keep it when we have embeddings
-----------------------------------
Lexical search is exact, cheap, and needs no model call. It is unbeatable at
precisely the things embeddings are worst at:

  - Identifiers: `PLAT-RW-24`, `MT103`, `ERR_5021`
  - Rare proper nouns the embedding model never saw in training
  - Legal and regulatory citations: "Regulation E"
  - Any term where the user must get an *exact* match, not a similar one

It is also the honest baseline. If keyword search already answers your users'
questions, you may not need a vector database at all.

A note on BM25
--------------
BM25 is the industry-standard lexical ranking function and is generally better
than `ts_rank_cd`. It is available in Postgres via the ParadeDB `pg_search`
extension — but that extension is **not** on Azure Database for PostgreSQL
Flexible Server's allow-list, so this repo uses the built-in ranker. If you are
self-hosting Postgres, `pg_search` is worth evaluating.
"""

from __future__ import annotations

from arag import db
from arag.config import get_settings
from arag.retrieval.base import SearchResult
from arag.telemetry import span

_SEARCH_SQL = """
SELECT
    c.id      AS chunk_id,
    c.doc_id,
    c.heading,
    c.content,
    d.title,
    d.category,
    ts_rank_cd(c.content_tsv, websearch_to_tsquery('english', %(query)s)) AS rank
FROM chunks c
JOIN documents d ON d.doc_id = c.doc_id
-- `@@` is the "matches" operator. Filtering here (rather than only ordering)
-- means the GIN index does the work and we never score non-matching rows.
WHERE c.content_tsv @@ websearch_to_tsquery('english', %(query)s)
ORDER BY rank DESC
LIMIT %(limit)s
"""


def search(question: str, *, top_k: int | None = None) -> list[SearchResult]:
    """Keyword search. No model call, so no token cost and ~1ms latency."""
    settings = get_settings()
    limit = top_k or settings.retrieval_top_k

    with span("retrieval.fulltext", **{"arag.top_k": limit}) as sp:
        rows = db.query(_SEARCH_SQL, {"query": question, "limit": limit})
        sp.set_attribute("arag.results", len(rows))

        return [
            SearchResult(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                heading=row["heading"],
                content=row["content"],
                score=float(row["rank"]),
                score_kind="ts_rank",
                metadata={"title": row["title"], "category": row["category"]},
            )
            for row in rows
        ]
