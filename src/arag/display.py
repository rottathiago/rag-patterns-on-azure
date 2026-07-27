"""Rich-based console output.

Kept separate from the patterns so the pattern modules stay about retrieval and
nothing else. When you read `patterns/naive.py` you should see the algorithm,
not fifty lines of table formatting.
"""

from __future__ import annotations

from collections.abc import Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from arag.telemetry import RunMetrics

console = Console()


def print_header(title: str) -> None:
    console.print()
    console.rule(f"[bold cyan]{title}")


def print_run(metrics: RunMetrics, *, show_trace: bool = True) -> None:
    """Render one pattern run: what it did, what it answered, what it cost."""
    console.print()
    console.print(f"[bold]❓ {metrics.question}[/bold]")

    if show_trace and metrics.trace_steps:
        console.print()
        console.print("[dim]── retrieval trace ──[/dim]")
        for step in metrics.trace_steps:
            console.print(f"[dim]  {step}[/dim]")

    console.print()
    if metrics.error == "skipped":
        console.print(Panel(metrics.answer, border_style="yellow", title="skipped"))
        return
    if metrics.error:
        console.print(Panel(metrics.answer, border_style="red", title="error"))
        return

    border = "yellow" if metrics.abstained else "green"
    title = "abstained (correctly, if the corpus lacks this)" if metrics.abstained else "answer"
    console.print(Panel(Text(metrics.answer), border_style=border, title=title))

    console.print(
        f"[dim]{metrics.usage.summary()} | {metrics.latency_seconds:.2f}s"
        + (
            f" | sources: {', '.join(metrics.retrieved_sources[:5])}"
            if metrics.retrieved_sources
            else ""
        )
        + "[/dim]"
    )


def comparison_table(runs: dict[str, list[RunMetrics]]) -> Table:
    """One row per question, one column group per pattern."""
    table = Table(title="Pattern comparison", show_lines=True)
    table.add_column("Q", style="bold", no_wrap=True)
    table.add_column("Question", max_width=34)
    for pattern in runs:
        table.add_column(pattern, max_width=22)
    return table


def print_cost_table(runs: dict[str, list[RunMetrics]]) -> None:
    """Aggregate latency and cost per pattern — the tradeoff, in numbers."""
    table = Table(title="Cost and latency (totals across all questions)")
    table.add_column("Pattern", style="bold")
    table.add_column("LLM calls", justify="right")
    table.add_column("Tokens in", justify="right")
    table.add_column("Tokens out", justify="right")
    table.add_column("Est. cost", justify="right")
    table.add_column("Total time", justify="right")
    table.add_column("Avg / question", justify="right")

    for pattern, metrics_list in runs.items():
        live = [m for m in metrics_list if m.error != "skipped"]
        if not live:
            table.add_row(pattern, "-", "-", "-", "-", "skipped", "-")
            continue
        calls = sum(m.usage.llm_calls for m in live)
        tokens_in = sum(m.usage.input_tokens for m in live)
        tokens_out = sum(m.usage.output_tokens for m in live)
        cost = sum(m.usage.estimated_cost_usd() for m in live)
        seconds = sum(m.latency_seconds for m in live)
        table.add_row(
            pattern,
            str(calls),
            f"{tokens_in:,}",
            f"{tokens_out:,}",
            f"${cost:.5f}",
            f"{seconds:.1f}s",
            f"{seconds / len(live):.2f}s",
        )

    console.print()
    console.print(table)


def run_and_print(run_fn: Callable[..., RunMetrics], title: str) -> None:
    """Entry point shared by the `patterns/*.py` scripts.

    Runs the teaching questions, or a question given on the command line.
    """
    import sys

    from arag.questions import QUESTIONS

    print_header(title)

    if len(sys.argv) > 1:
        print_run(run_fn(" ".join(sys.argv[1:])))
        return

    for question in QUESTIONS:
        metrics = run_fn(question.text)
        print_run(metrics)
        console.print(f"[dim italic]  lesson: {question.lesson}[/dim italic]")
