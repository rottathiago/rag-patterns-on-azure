"""
Pattern 05 — Managed agentic retrieval with Azure AI Search knowledge bases.

Everything in pattern 04 — query planning, running several searches, ranking,
merging, citing — is machinery we wrote and now have to operate. Azure AI Search
offers the same capability as a service: you register a *knowledge base* over
your index, send it the conversation, and it returns merged, reranked, cited
results having done the subquery fan-out internally.

Managed vs hand-rolled — an honest comparison
---------------------------------------------
                        DIY ReAct (pattern 04)      AI Search knowledge base
  Query planning        your prompt                 built in
  Subquery fan-out      sequential tool calls       parallel, server-side
  Ranking               RRF you wrote               semantic ranker (L2 model)
  Citations             your prompt enforces        returned as structured refs
  Non-search tools      any tool you like           retrieval only
  Portability           any vector store            Azure AI Search
  Cost model            your tokens                 query + semantic ranker units
  Debuggability         you see every step          activity log from the service

The deciding question is usually **"does answering require anything other than
search?"** Pattern 04's agent can call a rates table and a calculator; a
knowledge base retrieves passages. For our Q4 and Q5 — which need SQL and
arithmetic — the DIY agent is the right tool. For pure document Q&A at scale,
the managed service is less code and better ranking.

The mature production answer is frequently **both**: a knowledge base as one
*tool* inside your agent loop, so you get the managed retrieval quality and keep
the ability to call other systems.

Status note
-----------
Knowledge bases are GA on the `2026-04-01` API for extractive retrieval;
answer synthesis and the `messages` interface are still preview at
`2026-05-01-preview`. This module targets the GA surface and degrades cleanly
when the service is not configured — that is the point of the guard below, and
it is how every optional integration in a shared repo should behave.

Run it:  python patterns/05_ai_search_agentic.py
"""

from __future__ import annotations

from arag.answer import synthesize
from arag.config import get_settings
from arag.retrieval.base import SearchResult
from arag.telemetry import RunMetrics, Usage, timed

SETUP_HINT = """Azure AI Search is not configured, so this pattern is skipped.

This module is optional — patterns 01-04 are the core of the repo and need only
Azure OpenAI and PostgreSQL.

To enable it:
  1. Create an Azure AI Search service (Basic tier or higher for managed identity).
  2. Create an index over the same chunks, plus a knowledge source and a
     knowledge base over it.
  3. Grant yourself 'Search Index Data Reader' and 'Search Service Contributor'.
  4. Set in .env:
       AZURE_SEARCH_ENDPOINT=https://<service>.search.windows.net
       AZURE_SEARCH_KNOWLEDGE_BASE=northwind-kb
  5. Install the extra:  uv sync --extra search

See docs/07-agentic-rag-deep-dive.md for the full walkthrough."""


class AISearchUnavailableError(RuntimeError):
    """Raised when the optional service or package is missing."""


def _retrieve(question: str) -> list[SearchResult]:
    """Call the knowledge base and normalise its response to our SearchResult."""
    settings = get_settings()

    try:
        from azure.identity import DefaultAzureCredential
        from azure.search.documents.knowledgebases import KnowledgeBaseRetrievalClient
        from azure.search.documents.knowledgebases.models import (
            KnowledgeBaseRetrievalRequest,
            KnowledgeRetrievalSemanticIntent,
        )
    except ImportError as exc:
        raise AISearchUnavailableError(
            "The azure-search-documents package is not installed.\n"
            "Install the optional extra:  uv sync --extra search"
        ) from exc

    # Same DefaultAzureCredential as everywhere else in this repo — one identity
    # story across Azure OpenAI, PostgreSQL and AI Search.
    client = KnowledgeBaseRetrievalClient(
        endpoint=settings.azure_search_endpoint,
        knowledge_base_name=settings.azure_search_knowledge_base,
        credential=DefaultAzureCredential(),
    )

    # An "intent" is what you want to find out. The service decomposes it into
    # subqueries itself — that decomposition is the work pattern 02 does with an
    # explicit rewrite call and pattern 04 does with successive tool calls.
    request = KnowledgeBaseRetrievalRequest(
        intents=[KnowledgeRetrievalSemanticIntent(search=question)]
    )

    response = client.retrieve(request)

    results: list[SearchResult] = []
    for index, item in enumerate(getattr(response, "response", []) or []):
        for part in getattr(item, "content", []) or []:
            text = getattr(part, "text", None)
            if not text:
                continue
            results.append(
                SearchResult(
                    chunk_id=index,
                    doc_id=getattr(part, "ref_id", None) or f"kb-{index}",
                    heading=None,
                    content=text,
                    score=0.0,
                    score_kind="semantic_ranker",
                    metadata={"title": settings.azure_search_knowledge_base},
                )
            )
    return results


def run(question: str, *, top_k: int | None = None) -> RunMetrics:
    del top_k
    metrics = RunMetrics(pattern="ai_search", question=question)
    settings = get_settings()

    if not settings.ai_search_configured:
        metrics.error = "skipped"
        metrics.answer = SETUP_HINT
        metrics.trace_steps.append("AZURE_SEARCH_ENDPOINT not set — skipping")
        return metrics

    with timed(metrics):
        usage = Usage()
        try:
            results = _retrieve(question)
        except AISearchUnavailableError as exc:
            metrics.error = "skipped"
            metrics.answer = str(exc)
            return metrics
        except Exception as exc:  # noqa: BLE001
            metrics.error = str(exc)
            metrics.answer = f"Azure AI Search retrieval failed: {exc}"
            return metrics

        metrics.trace_steps.append(
            f"knowledge base '{settings.azure_search_knowledge_base}' "
            f"-> {len(results)} passage(s) (planning and ranking done server-side)"
        )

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

    run_and_print(run, "05 — Azure AI Search (managed)")


if __name__ == "__main__":
    main()
