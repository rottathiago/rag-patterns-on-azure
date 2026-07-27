"""
The `arag` command-line interface.

    arag doctor      check the environment before anything else
    arag init-db     create the schema
    arag ingest      chunk, embed and load the corpus
    arag ask         ask one question with one pattern
    arag compare     run every pattern over the teaching questions
    arag eval        score the patterns with azure-ai-evaluation
"""

from __future__ import annotations

import typer
from rich.table import Table

from arag import db
from arag.config import ConfigError, describe_environment, get_settings
from arag.display import console, print_cost_table, print_header, print_run
from arag.patterns import CORE_PATTERNS, DESCRIPTIONS, PATTERNS
from arag.questions import QUESTIONS, get_question
from arag.telemetry import setup_tracing

app = typer.Typer(
    add_completion=False,
    help="Naive RAG vs Agentic RAG on Azure — a teaching repository.",
    no_args_is_help=True,
)


def _fatal(message: str) -> None:
    console.print(f"[red]{message}[/red]")
    raise typer.Exit(code=1)


@app.callback()
def _root() -> None:
    setup_tracing()


# ═══════════════════════════════════════════════════════════════════════════


@app.command()
def doctor() -> None:
    """Check configuration and connectivity. Run this first when stuck."""
    print_header("Environment")

    table = Table(show_header=False)
    table.add_column("setting", style="bold")
    table.add_column("value")
    for key, value in describe_environment().items():
        if key == "az_cli_logged_in":
            continue
        table.add_row(key, str(value))
    console.print(table)

    console.print()
    settings = get_settings()

    # Postgres
    try:
        counts = db.stats()
        console.print("[green]✓[/green] PostgreSQL reachable")
        console.print(f"  rows: {counts}")
        if counts.get("chunks", 0) == 0:
            console.print("  [yellow]no chunks indexed — run `arag ingest`[/yellow]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]✗[/red] PostgreSQL: {exc}")

    # Azure OpenAI
    try:
        settings.require_openai()
        from arag.azure_clients import embed_one

        vector = embed_one("connectivity check")
        console.print(
            f"[green]✓[/green] Azure OpenAI embeddings "
            f"({settings.azure_openai_embedding_deployment}, {len(vector)} dims)"
        )
        if len(vector) != settings.embedding_dimensions:
            console.print(
                f"  [yellow]EMBEDDING_DIMENSIONS is {settings.embedding_dimensions} "
                f"but the model returned {len(vector)}[/yellow]"
            )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]✗[/red] Azure OpenAI: {exc}")

    try:
        from arag.azure_clients import chat

        chat([{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=5)
        console.print(
            f"[green]✓[/green] Azure OpenAI chat ({settings.azure_openai_chat_deployment})"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]✗[/red] Azure OpenAI chat: {exc}")


@app.command("init-db")
def init_db(
    drop: bool = typer.Option(False, "--drop", help="Delete all tables first. Destructive."),
) -> None:
    """Create the extension, tables and indexes."""
    try:
        if drop:
            console.print("[yellow]dropping all tables...[/yellow]")
            db.drop_all()
        db.init_schema()
    except (ConfigError, db.DatabaseError) as exc:
        _fatal(str(exc))

    console.print("[green]✓[/green] schema ready")
    console.print(f"  {db.stats()}")


@app.command()
def ingest(
    force: bool = typer.Option(False, "--force", help="Re-embed even if unchanged."),
) -> None:
    """Chunk, embed and load the Northwind Financial corpus."""
    from arag.azure_clients import cache_stats
    from arag.ingest import ingest_all

    try:
        report = ingest_all(force=force)
    except (ConfigError, db.DatabaseError) as exc:
        _fatal(str(exc))

    console.print(
        f"[green]✓[/green] {report.documents_processed} document(s) ingested, "
        f"{report.documents_skipped} unchanged, {report.chunks_written} chunk(s) written"
    )
    console.print(
        f"  structured: {report.products} products, {report.rates} rates, "
        f"{report.fees} fees, {report.transactions} transactions"
    )
    console.print(f"  {report.usage.summary()}")
    console.print(f"  {cache_stats()}")
    for message in report.messages:
        console.print(f"  [yellow]{message}[/yellow]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question, or a teaching question id (Q1..Q6)."),
    pattern: str = typer.Option(
        "agentic", "--pattern", "-p", help=f"One of: {', '.join(PATTERNS)}"
    ),
    top_k: int = typer.Option(None, "--top-k", help="Override how many chunks to retrieve."),
) -> None:
    """Ask a single question with a single pattern."""
    if pattern not in PATTERNS:
        _fatal(f"Unknown pattern {pattern!r}. Choose from: {', '.join(PATTERNS)}")

    teaching = get_question(question)
    text = teaching.text if teaching else question

    print_header(DESCRIPTIONS[pattern])
    try:
        metrics = PATTERNS[pattern](text, top_k=top_k)
    except (ConfigError, db.DatabaseError) as exc:
        _fatal(str(exc))

    print_run(metrics)
    if teaching:
        console.print(f"\n[dim italic]lesson: {teaching.lesson}[/dim italic]")


@app.command()
def compare(
    question: str = typer.Argument(
        None, help="A question or teaching id. Omit to run all six teaching questions."
    ),
    patterns: str = typer.Option(
        ",".join(CORE_PATTERNS), "--patterns", help="Comma-separated pattern names."
    ),
    trace: bool = typer.Option(False, "--trace", help="Show each pattern's retrieval trace."),
) -> None:
    """Run several patterns over the same question(s) and compare them."""
    selected = [p.strip() for p in patterns.split(",") if p.strip()]
    unknown = [p for p in selected if p not in PATTERNS]
    if unknown:
        _fatal(f"Unknown pattern(s): {', '.join(unknown)}")

    if question:
        teaching = get_question(question)
        question_list = [teaching] if teaching else None
        texts = [teaching.text] if teaching else [question]
    else:
        question_list = QUESTIONS
        texts = [q.text for q in QUESTIONS]

    runs: dict[str, list] = {p: [] for p in selected}

    for index, text in enumerate(texts):
        teaching = question_list[index] if question_list else None
        print_header(f"{teaching.id + ' — ' if teaching else ''}{text}")
        if teaching:
            console.print(f"[dim italic]{teaching.lesson}[/dim italic]")

        for pattern in selected:
            console.print(f"\n[bold magenta]▶ {DESCRIPTIONS[pattern]}[/bold magenta]")
            try:
                metrics = PATTERNS[pattern](text)
            except Exception as exc:  # noqa: BLE001
                from arag.telemetry import RunMetrics

                metrics = RunMetrics(pattern=pattern, question=text)
                metrics.error = str(exc)
                metrics.answer = f"failed: {exc}"
            runs[pattern].append(metrics)
            print_run(metrics, show_trace=trace)

        if teaching:
            _print_verdict(teaching, {p: runs[p][-1] for p in selected})

    print_cost_table(runs)


def _print_verdict(teaching, results: dict) -> None:
    """Check each pattern's answer against the question's expectations."""
    table = Table(
        title=f"{teaching.id} verdict — simplest sufficient pattern: {teaching.expected_winner}"
    )
    table.add_column("Pattern")
    table.add_column("Outcome")
    table.add_column("Time", justify="right")
    table.add_column("Cost", justify="right")

    for pattern, metrics in results.items():
        if metrics.error and metrics.error != "skipped":
            outcome = "[red]error[/red]"
        elif teaching.expect_abstention:
            outcome = (
                "[green]abstained (correct)[/green]"
                if metrics.abstained
                else "[red]answered anyway — likely hallucinated[/red]"
            )
        else:
            missing = [s for s in teaching.must_contain if s not in metrics.answer]
            if metrics.abstained:
                outcome = "[red]abstained — retrieval failed[/red]"
            elif missing:
                outcome = f"[red]missing: {', '.join(missing)}[/red]"
            else:
                outcome = "[green]correct[/green]"

        table.add_row(
            pattern,
            outcome,
            f"{metrics.latency_seconds:.1f}s",
            f"${metrics.usage.estimated_cost_usd():.5f}",
        )

    console.print()
    console.print(table)


@app.command()
def questions() -> None:
    """List the teaching questions and what each one demonstrates."""
    print_header("Teaching questions")
    for q in QUESTIONS:
        console.print(f"\n[bold]{q.id}[/bold]  {q.text}")
        console.print(f"  [cyan]simplest sufficient pattern:[/cyan] {q.expected_winner}")
        console.print(f"  [dim]{q.lesson}[/dim]")


@app.command("eval")
def run_eval(
    patterns: str = typer.Option(",".join(CORE_PATTERNS), "--patterns"),
    output: str = typer.Option("eval/results", "--output", help="Where to write results."),
) -> None:
    """Score every pattern with the azure-ai-evaluation RAG evaluators."""
    from arag.evaluation import run_evaluation

    run_evaluation([p.strip() for p in patterns.split(",") if p.strip()], output_dir=output)


@app.command("clear-cache")
def clear_cache_cmd() -> None:
    """Delete the embedding cache."""
    from arag.cache import clear_cache

    console.print(f"[green]✓[/green] removed {clear_cache()} cache entries")


if __name__ == "__main__":
    app()
