"""
Pattern 01 — Naive RAG.

    question -> embed -> top-k vector search -> stuff into prompt -> answer

This is the pattern in every RAG tutorial, and it is the right place to start.
It is three lines of logic, has one embedding call and one generation call, and
answers a surprising share of real questions correctly.

Run it:  python patterns/01_naive_rag.py
"""

from __future__ import annotations

from arag.answer import synthesize
from arag.retrieval import vector
from arag.telemetry import RunMetrics, Usage, timed


def run(question: str, *, top_k: int | None = None) -> RunMetrics:
    """The entire pattern. Note that it contains no decisions."""
    metrics = RunMetrics(pattern="naive", question=question)

    with timed(metrics):
        usage = Usage()

        # STEP 1 — Retrieve.
        # The same call for every question. No inspection of what was asked, no
        # branching, no second attempt. That rigidity is the defining property
        # of the pattern: it is why naive RAG is fast and cheap, and it is why
        # it fails on anything needing more than a single lookup.
        results = vector.search(question, top_k=top_k, usage=usage)
        metrics.trace_steps.append(
            f"vector search -> {len(results)} chunk(s) above the similarity threshold"
        )

        # STEP 2 — Generate.
        # Everything retrieved goes into the prompt. The model is instructed to
        # answer only from it, and to abstain if it cannot.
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

    run_and_print(run, "01 — Naive RAG")


if __name__ == "__main__":
    main()
