"""
Observability: tracing and cost accounting.

Why this matters more in AI systems than in normal software
-----------------------------------------------------------
A normal function either returns the right answer or throws. An LLM pipeline
can return a *plausible* wrong answer, cost 40x what you expected, and take 12
seconds — all while reporting HTTP 200. You cannot debug what you cannot see.

So we record three things on every run:

  1. **A trace** — a tree of spans: the agent run, each model call, each tool
     execution, each retrieval. This is how you answer "why did it say that?"
  2. **Tokens** — input, output, and embedding, per call.
  3. **Cost** — tokens x price. Making this visible turns "agentic RAG is more
     expensive" from a vague warning into a number on your screen.

We follow the OpenTelemetry **GenAI semantic conventions** for span and
attribute names (`gen_ai.operation.name`, `gen_ai.request.model`, ...). Using
the standard names — rather than inventing `my_llm_call` — means Application
Insights, Foundry tracing, and third-party tools can all render your traces
without custom configuration.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Span

from arag.config import get_settings

_INITIALISED = False
_TRACER: trace.Tracer | None = None

# ── GenAI semantic convention attribute names ──────────────────────────────
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_RESPONSE_FINISH_REASON = "gen_ai.response.finish_reasons"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"


def setup_tracing(force_console: bool = False) -> None:
    """
    Configure tracing once per process.

    If APPLICATIONINSIGHTS_CONNECTION_STRING is set *and* the optional
    `azure-monitor-opentelemetry` package is installed, spans go to Application
    Insights (where the "Agents" experience renders them as a call tree).

    Otherwise we fall back to a console exporter. That fallback is deliberate:
    a learner with no Azure Monitor resource should still *see* the agent think.
    """
    global _INITIALISED, _TRACER
    if _INITIALISED:
        return

    settings = get_settings()
    provider = TracerProvider()

    exported_to_azure = False
    if settings.tracing_to_azure_monitor and not force_console:
        try:
            from azure.monitor.opentelemetry import configure_azure_monitor

            configure_azure_monitor(
                connection_string=settings.applicationinsights_connection_string
            )
            exported_to_azure = True
        except ImportError:
            # Optional dependency. Degrade, don't crash.
            pass

    if not exported_to_azure:
        # `ARAG_TRACE_CONSOLE=1` turns on verbose span dumps. Off by default
        # because raw span JSON drowns out the teaching output.
        import os

        if os.getenv("ARAG_TRACE_CONSOLE") == "1":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)

    _TRACER = trace.get_tracer("arag")
    _INITIALISED = True


def tracer() -> trace.Tracer:
    if _TRACER is None:
        setup_tracing()
    assert _TRACER is not None
    return _TRACER


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Small wrapper so call sites stay readable."""
    with tracer().start_as_current_span(name) as sp:
        for key, value in attributes.items():
            if value is not None:
                sp.set_attribute(key, value)
        yield sp


# ═══════════════════════════════════════════════════════════════════════════
#  Token and cost accounting
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Usage:
    """Token counters for one run. Additive, so you can sum a whole pipeline."""

    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0

    def add_chat(self, raw_usage: Any) -> None:
        """Absorb usage from either the Responses or Chat Completions API."""
        self.llm_calls += 1
        if raw_usage is None:
            return
        self.input_tokens += (
            getattr(raw_usage, "input_tokens", None)
            or getattr(raw_usage, "prompt_tokens", 0)
            or 0
        )
        self.output_tokens += (
            getattr(raw_usage, "output_tokens", None)
            or getattr(raw_usage, "completion_tokens", 0)
            or 0
        )

        # Cached input tokens are billed at a discount; reasoning tokens are
        # billed as output even though you never see them.
        details = getattr(raw_usage, "input_tokens_details", None) or getattr(
            raw_usage, "prompt_tokens_details", None
        )
        if details is not None:
            self.cached_input_tokens += getattr(details, "cached_tokens", 0) or 0
        out_details = getattr(raw_usage, "output_tokens_details", None) or getattr(
            raw_usage, "completion_tokens_details", None
        )
        if out_details is not None:
            self.reasoning_tokens += getattr(out_details, "reasoning_tokens", 0) or 0

    def add_embedding(self, raw_usage: Any) -> None:
        self.embedding_calls += 1
        if raw_usage is None:
            return
        self.embedding_tokens += getattr(raw_usage, "prompt_tokens", 0) or 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            embedding_tokens=self.embedding_tokens + other.embedding_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            llm_calls=self.llm_calls + other.llm_calls,
            embedding_calls=self.embedding_calls + other.embedding_calls,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embedding_tokens

    def estimated_cost_usd(self) -> float:
        """
        Rough cost. Prices come from config so you can set your real rates.

        Deliberately shown in the CLI: the whole point of the naive-vs-agentic
        comparison is that the agent may be 3-5x the cost for the *same*
        question. That is a real engineering tradeoff, not a footnote.
        """
        s = get_settings()
        return (
            self.input_tokens / 1_000_000 * s.cost_per_1m_input_tokens
            + self.output_tokens / 1_000_000 * s.cost_per_1m_output_tokens
            + self.embedding_tokens / 1_000_000 * s.cost_per_1m_embedding_tokens
        )

    def summary(self) -> str:
        return (
            f"{self.llm_calls} LLM call(s), {self.embedding_calls} embedding call(s) | "
            f"in {self.input_tokens:,} / out {self.output_tokens:,} / "
            f"embed {self.embedding_tokens:,} tokens | "
            f"~${self.estimated_cost_usd():.5f}"
        )


@dataclass
class RunMetrics:
    """Everything one question-answering run produced, for side-by-side display."""

    pattern: str
    question: str
    answer: str = ""
    usage: Usage = field(default_factory=Usage)
    latency_seconds: float = 0.0
    retrieved_sources: list[str] = field(default_factory=list)
    # Retrieved passage contents, kept alongside the citation labels so the
    # LLM judge can actually see the evidence a pattern grounded its answer on
    # instead of only counting sources. Each entry: {"id": str, "text": str}.
    retrieved_snippets: list[dict[str, str]] = field(default_factory=list)
    # Structured tool observations for tool-using patterns (agentic, ai_search
    # when it exposes tool traces). Each entry: {"tool": str, "arguments": dict,
    # "output": str, "ok": bool}. Judges must treat these as grounding evidence
    # on par with retrieved_snippets — otherwise tool-sourced facts look like
    # fabrications to any judge that only inspects vector-retrieved chunks.
    tool_observations: list[dict[str, Any]] = field(default_factory=list)
    trace_steps: list[str] = field(default_factory=list)
    abstained: bool = False
    error: str | None = None


@contextmanager
def timed(metrics: RunMetrics) -> Iterator[RunMetrics]:
    start = time.perf_counter()
    try:
        yield metrics
    finally:
        metrics.latency_seconds = time.perf_counter() - start
