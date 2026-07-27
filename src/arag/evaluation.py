"""
Evaluation: measuring whether a retrieval pattern actually works.

Why you cannot skip this
------------------------
Every RAG demo looks good, because the demo questions were chosen after the
system was built. The only way to know whether a change helped is to fix a set
of questions, run them before and after, and compare scores. Without that, you
are tuning by vibes, and "it feels better" is not a release criterion.

Two layers of measurement, deliberately
---------------------------------------
**Layer 1 — deterministic checks.** Does the answer contain the required
figures? Did it abstain when it should have? These are free, instant, fully
reproducible, and they catch the failures that matter most in a bank: a wrong
number, or a confident answer about something not in the corpus.

**Layer 2 — LLM-as-judge**, via the `azure-ai-evaluation` SDK:

    Groundedness  — is every claim supported by the retrieved context?
                    This is the hallucination detector, and it is the single
                    most important RAG metric.
    Relevance     — does the answer address the question that was asked?
    Retrieval     — were the retrieved chunks relevant and well ordered?
                    Note this scores RETRIEVAL, not generation, so it isolates
                    which half of your pipeline is at fault.
    Completeness  — how much of the reference answer did we cover?

Layer 2 is optional. It costs money, it is slower, and its scores are noisy at
the margins — a 3.8 versus a 4.0 is not a meaningful difference on six
questions. Treat judge scores as a trend across many questions, and
deterministic checks as pass/fail gates.

Run:  arag eval
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arag.config import REPO_ROOT, get_settings
from arag.display import console
from arag.patterns import PATTERNS
from arag.questions import QUESTIONS, TeachingQuestion
from arag.telemetry import RunMetrics


@dataclass
class QuestionScore:
    question_id: str
    pattern: str
    answer: str
    # Layer 1
    contains_required: bool
    missing: list[str] = field(default_factory=list)
    abstention_correct: bool = True
    passed: bool = False
    # Cost
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    # Layer 2 (optional)
    judge: dict[str, Any] = field(default_factory=dict)


def score_deterministic(question: TeachingQuestion, metrics: RunMetrics) -> QuestionScore:
    """The cheap, reproducible half of evaluation."""
    missing = [s for s in question.must_contain if s not in metrics.answer]
    contains_required = not missing

    if question.expect_abstention:
        # For an out-of-corpus question, abstaining IS the correct answer.
        # Scoring it as a failure — as naive keyword-overlap metrics do — would
        # reward exactly the hallucination we are trying to eliminate.
        abstention_correct = metrics.abstained
        passed = metrics.abstained
    else:
        abstention_correct = not metrics.abstained
        passed = contains_required and not metrics.abstained

    return QuestionScore(
        question_id=question.id,
        pattern=metrics.pattern,
        answer=metrics.answer,
        contains_required=contains_required,
        missing=missing,
        abstention_correct=abstention_correct,
        passed=passed,
        latency_seconds=metrics.latency_seconds,
        input_tokens=metrics.usage.input_tokens,
        output_tokens=metrics.usage.output_tokens,
        cost_usd=metrics.usage.estimated_cost_usd(),
        llm_calls=metrics.usage.llm_calls,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Layer 2 — azure-ai-evaluation
# ═══════════════════════════════════════════════════════════════════════════


def _build_evaluators() -> dict[str, Any] | None:
    """Construct the built-in RAG evaluators, or return None if unavailable."""
    settings = get_settings()
    try:
        from azure.ai.evaluation import (
            GroundednessEvaluator,
            RelevanceEvaluator,
        )
    except ImportError:
        return None

    if not settings.azure_openai_endpoint:
        return None

    # The evaluators need a model to act as judge. Using the same deployment
    # that generated the answers is convenient but biased — a model is a soft
    # touch on its own output. For anything you will act on, judge with a
    # different (ideally stronger) model.
    model_config: dict[str, Any] = {
        "azure_endpoint": settings.azure_openai_endpoint,
        "azure_deployment": settings.azure_openai_chat_deployment,
        "api_version": "2024-10-21",
    }
    if settings.azure_openai_api_key:
        model_config["api_key"] = settings.azure_openai_api_key

    try:
        return {
            "groundedness": GroundednessEvaluator(model_config=model_config),
            "relevance": RelevanceEvaluator(model_config=model_config),
        }
    except Exception:  # noqa: BLE001
        return None


def score_with_judge(
    evaluators: dict[str, Any],
    question: TeachingQuestion,
    metrics: RunMetrics,
    context: str,
) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for name, evaluator in evaluators.items():
        try:
            if name == "groundedness":
                result = evaluator(query=question.text, response=metrics.answer, context=context)
            else:
                result = evaluator(query=question.text, response=metrics.answer)
            scores[name] = {k: v for k, v in result.items() if isinstance(v, (int, float, str))}
        except Exception as exc:  # noqa: BLE001
            scores[name] = {"error": str(exc)[:200]}
    return scores


# ═══════════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════════


def run_evaluation(
    patterns: list[str],
    *,
    output_dir: str = "eval/results",
    use_judge: bool = True,
) -> list[QuestionScore]:
    unknown = [p for p in patterns if p not in PATTERNS]
    if unknown:
        raise ValueError(f"Unknown pattern(s): {', '.join(unknown)}")

    evaluators = _build_evaluators() if use_judge else None
    if use_judge and evaluators is None:
        console.print(
            "[yellow]azure-ai-evaluation not available — running deterministic "
            "checks only. Install with: uv sync --extra eval[/yellow]"
        )

    scores: list[QuestionScore] = []

    for pattern in patterns:
        console.print(f"\n[bold magenta]evaluating {pattern}[/bold magenta]")
        for question in QUESTIONS:
            try:
                metrics = PATTERNS[pattern](question.text)
            except Exception as exc:  # noqa: BLE001
                metrics = RunMetrics(pattern=pattern, question=question.text)
                metrics.answer = f"error: {exc}"
                metrics.error = str(exc)

            score = score_deterministic(question, metrics)

            if evaluators:
                # Groundedness needs the context the answer was built from.
                context = "\n".join(metrics.retrieved_sources) or metrics.answer
                score.judge = score_with_judge(evaluators, question, metrics, context)

            scores.append(score)
            mark = "[green]PASS[/green]" if score.passed else "[red]FAIL[/red]"
            console.print(
                f"  {question.id} {mark}  {score.latency_seconds:5.2f}s  "
                f"${score.cost_usd:.5f}"
                + (f"  missing: {', '.join(score.missing)}" if score.missing else "")
            )

    _write_results(scores, patterns, output_dir)
    _print_summary(scores, patterns)
    return scores


def _write_results(scores: list[QuestionScore], patterns: list[str], output_dir: str) -> None:
    directory = REPO_ROOT / output_dir
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    jsonl = directory / f"scores-{stamp}.jsonl"
    with jsonl.open("w") as handle:
        for score in scores:
            handle.write(json.dumps(asdict(score)) + "\n")

    markdown = directory / f"report-{stamp}.md"
    markdown.write_text(_render_markdown(scores, patterns))
    console.print(f"\n[dim]wrote {jsonl.name} and {markdown.name} to {directory}[/dim]")


def _render_markdown(scores: list[QuestionScore], patterns: list[str]) -> str:
    by_key = {(s.pattern, s.question_id): s for s in scores}
    question_ids = [q.id for q in QUESTIONS]

    lines = [
        "# RAG pattern evaluation",
        "",
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')}",
        "",
        "## Correctness",
        "",
        "| Question | " + " | ".join(patterns) + " | Designed expectation |",
        "| --- | " + " | ".join("---" for _ in patterns) + " | --- |",
    ]

    for question in QUESTIONS:
        cells = []
        for pattern in patterns:
            score = by_key.get((pattern, question.id))
            if score is None:
                cells.append("-")
            elif score.passed:
                cells.append("✅")
            elif score.missing:
                cells.append(f"❌ missing {', '.join(score.missing)}")
            elif question.expect_abstention:
                cells.append("❌ hallucinated")
            else:
                cells.append("❌")
        lines.append(
            f"| **{question.id}** {question.text[:60]} | "
            + " | ".join(cells)
            + f" | `{question.expected_winner}` |"
        )

    lines += [
        "",
        "## Cost and latency",
        "",
        "| Pattern | Pass rate | LLM calls | Tokens in | Tokens out | Avg latency | Total cost |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pattern in patterns:
        subset = [s for s in scores if s.pattern == pattern]
        if not subset:
            continue
        passed = sum(1 for s in subset if s.passed)
        lines.append(
            f"| `{pattern}` | {passed}/{len(subset)} "
            f"| {sum(s.llm_calls for s in subset)} "
            f"| {sum(s.input_tokens for s in subset):,} "
            f"| {sum(s.output_tokens for s in subset):,} "
            f"| {statistics.mean(s.latency_seconds for s in subset):.2f}s "
            f"| ${sum(s.cost_usd for s in subset):.5f} |"
        )

    judged = [s for s in scores if s.judge]
    if judged:
        metric_names = sorted({m for s in judged for m in s.judge})
        lines += ["", "## LLM-as-judge scores (1-5, higher is better)", ""]
        lines.append("| Pattern | " + " | ".join(metric_names) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in metric_names) + " |")
        for pattern in patterns:
            subset = [s for s in judged if s.pattern == pattern]
            if not subset:
                continue
            cells = []
            for metric in metric_names:
                values = [
                    v
                    for s in subset
                    for k, v in s.judge.get(metric, {}).items()
                    if isinstance(v, (int, float)) and not k.endswith("_reason")
                ]
                cells.append(f"{statistics.mean(values):.2f}" if values else "-")
            lines.append(f"| `{pattern}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## How to read this",
        "",
        "- A pattern passing every question is **not** the goal. The goal is finding the",
        "  *simplest* pattern that passes the questions your users actually ask.",
        "- Compare the cost column against the correctness column. If `naive` passes the",
        "  same questions as `agentic` at a fifth of the cost and a tenth of the latency,",
        "  ship `naive`.",
        "- Q6 rewards abstention. A pattern that 'answers' it is hallucinating, which is",
        "  worse than failing loudly.",
        "",
        f"_{len(question_ids)} questions x {len(patterns)} patterns._",
    ]
    return "\n".join(lines)


def _print_summary(scores: list[QuestionScore], patterns: list[str]) -> None:
    from rich.table import Table

    table = Table(title="Evaluation summary")
    table.add_column("Pattern", style="bold")
    table.add_column("Passed", justify="right")
    table.add_column("Avg latency", justify="right")
    table.add_column("Total cost", justify="right")

    for pattern in patterns:
        subset = [s for s in scores if s.pattern == pattern]
        if not subset:
            continue
        passed = sum(1 for s in subset if s.passed)
        table.add_row(
            pattern,
            f"{passed}/{len(subset)}",
            f"{statistics.mean(s.latency_seconds for s in subset):.2f}s",
            f"${sum(s.cost_usd for s in subset):.5f}",
        )

    console.print()
    console.print(table)


def write_dataset(path: Path | None = None) -> Path:
    """Emit the evaluation dataset as JSONL, the format Azure evaluators expect."""
    path = path or REPO_ROOT / "eval" / "dataset.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for question in QUESTIONS:
            handle.write(
                json.dumps(
                    {
                        "id": question.id,
                        "query": question.text,
                        "ground_truth": question.ground_truth,
                        "must_contain": list(question.must_contain),
                        "expect_abstention": question.expect_abstention,
                        "expected_winner": question.expected_winner,
                        "lesson": question.lesson,
                    }
                )
                + "\n"
            )
    return path
