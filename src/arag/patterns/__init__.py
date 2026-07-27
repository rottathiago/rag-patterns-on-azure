"""The four core retrieval patterns, plus the managed Azure AI Search comparison.

Every pattern exposes the same `run(question) -> RunMetrics` signature. That
uniformity is what makes `arag compare` a fair test: same corpus, same models,
same prompt for answer synthesis, same output type. The only variable is how the
context was retrieved.
"""

from __future__ import annotations

from collections.abc import Callable

from arag.patterns import agentic, ai_search, hybrid, naive, rewriting
from arag.telemetry import RunMetrics

PatternFn = Callable[..., RunMetrics]

#: Ordered simplest -> most capable, which is also the order you should try them
#: in when building a real system.
PATTERNS: dict[str, PatternFn] = {
    "naive": naive.run,
    "rewrite": rewriting.run,
    "hybrid": hybrid.run,
    "agentic": agentic.run,
    "ai_search": ai_search.run,
}

DESCRIPTIONS: dict[str, str] = {
    "naive": "01 Naive RAG — one vector search, fixed pipeline",
    "rewrite": "02 Query Rewriting — LLM expands the query, then searches",
    "hybrid": "03 Hybrid RAG — vector + keyword fused with RRF",
    "agentic": "04 Agentic RAG — ReAct loop, the model picks its own tools",
    "ai_search": "05 Azure AI Search — managed agentic retrieval (optional)",
}

#: `arag compare` runs these by default; AI Search is opt-in because it needs a
#: provisioned service.
CORE_PATTERNS = ["naive", "rewrite", "hybrid", "agentic"]

__all__ = ["PATTERNS", "DESCRIPTIONS", "CORE_PATTERNS", "PatternFn"]
