from __future__ import annotations

import json

from arag import judge
from arag.azure_clients import ChatResult
from arag.telemetry import RunMetrics, Usage


def _metrics(pattern: str, answer: str, *, cost_tokens: int, latency: float) -> RunMetrics:
    return RunMetrics(
        pattern=pattern,
        question="What is the fee?",
        answer=answer,
        usage=Usage(input_tokens=cost_tokens, output_tokens=10, llm_calls=1),
        latency_seconds=latency,
    )


def _response(payload: dict) -> ChatResult:
    return ChatResult(
        content=json.dumps(payload),
        tool_calls=[],
        output_items=[],
        status="completed",
        usage=Usage(input_tokens=100, output_tokens=50, llm_calls=1),
    )


def test_judge_selects_cheapest_fully_correct_pattern(monkeypatch) -> None:
    results = {
        "naive": _metrics("naive", "The fee is $35.", cost_tokens=100, latency=1.0),
        "agentic": _metrics("agentic", "The fee is $35.", cost_tokens=500, latency=5.0),
    }
    monkeypatch.setattr(
        judge,
        "chat",
        lambda *args, **kwargs: _response(
            {
                "confidence": 0.98,
                "rationale": "Both are correct; naive is cheaper and faster.",
                "patterns": [
                    {
                        "pattern": "naive",
                        "outcome": "correct",
                        "quality_score": 5,
                        "efficiency_score": 5,
                        "reason": "Correct with the lowest measured cost.",
                    },
                    {
                        "pattern": "agentic",
                        "outcome": "correct",
                        "quality_score": 5,
                        "efficiency_score": 1,
                        "reason": "Correct but unnecessarily expensive.",
                    },
                ],
            }
        ),
    )

    verdict = judge.judge_comparison(
        "What is the fee?",
        results,
        reference_answer="The fee is $35.",
    )

    assert verdict.winner == "naive"
    assert verdict.confidence == 0.98
    assert verdict.patterns[0].eligible


def test_judge_returns_no_winner_when_nothing_is_sufficient(monkeypatch) -> None:
    results = {"naive": _metrics("naive", "I do not know.", cost_tokens=100, latency=1.0)}
    monkeypatch.setattr(
        judge,
        "chat",
        lambda *args, **kwargs: _response(
            {
                "confidence": 0.9,
                "rationale": "The answer does not address the question.",
                "patterns": [
                    {
                        "pattern": "naive",
                        "outcome": "incorrect",
                        "quality_score": 1,
                        "efficiency_score": 5,
                        "reason": "No answer was provided.",
                    }
                ],
            }
        ),
    )

    verdict = judge.judge_comparison("What is the fee?", results)
    assert verdict.winner is None


def test_judge_prompt_contains_observed_efficiency_metrics(monkeypatch) -> None:
    results = {"naive": _metrics("naive", "The fee is $35.", cost_tokens=100, latency=1.25)}
    captured: dict = {}

    def fake_chat(messages, **kwargs):
        captured["payload"] = json.loads(messages[1]["content"])
        return _response(
            {
                "confidence": 1,
                "rationale": "Only correct candidate.",
                "patterns": [
                    {
                        "pattern": "naive",
                        "outcome": "correct",
                        "quality_score": 5,
                        "efficiency_score": 5,
                        "reason": "Correct.",
                    }
                ],
            }
        )

    monkeypatch.setattr(judge, "chat", fake_chat)
    judge.judge_comparison("What is the fee?", results, reference_answer="The fee is $35.")

    candidate = captured["payload"]["candidates"][0]
    assert candidate["latency_seconds"] == 1.25
    assert candidate["estimated_cost_usd"] > 0
    assert captured["payload"]["reference_answer"] == "The fee is $35."
