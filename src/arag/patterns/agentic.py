"""
Pattern 04 — Agentic RAG (ReAct tool loop).

    question -> [reason -> call tools -> observe]* -> answer

The retrieval strategy is no longer in the code. It is chosen at run time by the
model, one step at a time, from the tools we made available.

Compare this file against patterns/naive.py. The pattern modules are almost the
same length; the difference is entirely in what `run` delegates to. Naive RAG
decides *at design time* that every question gets one vector search. Agentic RAG
decides *per question*, and can revise that decision after seeing a result.

The implementation of the loop is in `arag/agent.py`, and the tools are in
`arag/tools/`. Read those two next — the loop is about 60 lines and there is no
framework involved.

Run it:  python patterns/04_agentic_rag.py
"""

from __future__ import annotations

from arag.agent import run_agent
from arag.telemetry import RunMetrics, Usage, timed


def run(
    question: str, *, top_k: int | None = None, max_iterations: int | None = None
) -> RunMetrics:
    # `top_k` is accepted for interface compatibility with the other patterns
    # and deliberately ignored: how much to retrieve is one of the decisions we
    # handed to the agent.
    del top_k

    metrics = RunMetrics(pattern="agentic", question=question)

    with timed(metrics):
        usage = Usage()
        result = run_agent(question, max_iterations=max_iterations, usage=usage)

        metrics.answer = result.answer
        metrics.abstained = result.abstained
        metrics.usage = usage
        metrics.retrieved_sources = [s.citation_label for s in result.sources]
        metrics.retrieved_snippets = [
            {"id": s.citation_label, "text": s.content} for s in result.sources
        ]
        # Tool observations are the agentic pattern's OTHER grounding source —
        # a structured lookup that returns rows a vector search never sees.
        # An LLM judge that only inspects retrieved_snippets will otherwise
        # score tool-sourced facts as fabrications (see judge._judge_input).
        metrics.tool_observations = [
            {
                "tool": call.name,
                "arguments": call.arguments,
                "output": call.output,
                "ok": call.ok,
            }
            for call in result.tool_calls
        ]
        # The trace is the teaching payload: which tools, in what order, with
        # what arguments, and what came back.
        metrics.trace_steps = result.trace_lines()

        if result.hit_iteration_limit:
            metrics.trace_steps.append("stopped: hit the iteration limit")

    return metrics


def main() -> None:
    from arag.display import run_and_print

    run_and_print(run, "04 — Agentic RAG")


if __name__ == "__main__":
    main()
