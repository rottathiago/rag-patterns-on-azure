"""
Pattern 02 — Query Rewriting (multi-query RAG).

    question -> LLM rewrites into N queries -> N vector searches
             -> fuse with RRF -> answer

One extra model call before retrieval. That is the whole change from pattern 01,
and it fixes the single most common naive-RAG failure: the user and the corpus
using different words for the same thing.

Still a fixed pipeline — it always rewrites exactly once and always searches.
It cannot decide that a question needs no rewriting, or needs three rounds. But
it is roughly 90% of the benefit of "adaptive retrieval" for about 5% of the
complexity of an agent, which makes it the most under-used pattern of the four.

Run it:  python patterns/02_query_rewrite.py
"""

from __future__ import annotations

from arag.answer import synthesize
from arag.retrieval import rewrite
from arag.telemetry import RunMetrics, Usage, timed


def run(question: str, *, top_k: int | None = None) -> RunMetrics:
    metrics = RunMetrics(pattern="rewrite", question=question)

    with timed(metrics):
        usage = Usage()

        # STEP 1 — Rewrite, search each variant, fuse.
        # Fusion is Reciprocal Rank Fusion over the per-query rankings: a chunk
        # that several rewrites agree on outranks one that only a single query
        # found. See retrieval/hybrid.py for why RRF rather than score averaging.
        results, queries = rewrite.search(question, top_k=top_k, usage=usage)

        metrics.trace_steps.append(f"rewrote into {len(queries)} queries:")
        for query in queries:
            metrics.trace_steps.append(f'    "{query}"')
        metrics.trace_steps.append(f"fused -> {len(results)} chunk(s)")

        # STEP 2 — Generate, exactly as in pattern 01.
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

    run_and_print(run, "02 — Query Rewriting")


if __name__ == "__main__":
    main()
