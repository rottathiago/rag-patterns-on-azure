"""
Pattern 03 — Hybrid RAG (vector + keyword, fused).

    question -> [vector search ‖ keyword search] -> RRF fusion -> answer

Two retrievers instead of one, combined by rank rather than by score. Costs one
embedding call and one SQL query — the keyword half is free, because Postgres
is already there and full-text search needs no model.

This is the pattern most production systems should default to. It keeps every
strength of vector search and adds exact matching on identifiers, codes, names
and regulatory citations, which is precisely where pure vector search quietly
falls over.

Run it:  python patterns/03_hybrid_rag.py
"""

from __future__ import annotations

from arag.answer import synthesize
from arag.retrieval import hybrid
from arag.telemetry import RunMetrics, Usage, timed


def run(question: str, *, top_k: int | None = None) -> RunMetrics:
    metrics = RunMetrics(pattern="hybrid", question=question)

    with timed(metrics):
        usage = Usage()

        # STEP 1 — Retrieve with both strategies and fuse, in one SQL statement.
        results = hybrid.search(question, top_k=top_k, usage=usage)

        # The per-strategy ranks are the interesting part when learning. A chunk
        # with `text_rank=1, vector_rank=None` was found ONLY by keyword search
        # — that is the exact-identifier case that pattern 01 misses entirely.
        for result in results:
            vector_rank = result.metadata.get("vector_rank")
            text_rank = result.metadata.get("text_rank")
            origin = (
                "both"
                if vector_rank and text_rank
                else ("vector only" if vector_rank else "keyword only")
            )
            metrics.trace_steps.append(
                f"{result.citation_label:<28} rrf={result.score:.4f}  "
                f"vector_rank={vector_rank or '-'}  keyword_rank={text_rank or '-'}  ({origin})"
            )

        # STEP 2 — Generate.
        answer = synthesize(question, results, usage=usage)

        metrics.answer = answer.text
        metrics.abstained = answer.abstained
        metrics.usage = usage
        metrics.retrieved_sources = [r.citation_label for r in results]
        metrics.retrieved_snippets = [
            {"id": r.citation_label, "text": r.content} for r in results
        ]

    return metrics


def main() -> None:
    from arag.display import run_and_print

    run_and_print(run, "03 — Hybrid RAG")


if __name__ == "__main__":
    main()
