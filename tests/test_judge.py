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


def test_correct_answer_beats_cheaper_correct_abstention(monkeypatch) -> None:
    results = {
        "hybrid": _metrics(
            "hybrid",
            "I cannot determine the customer's eligibility.",
            cost_tokens=100,
            latency=1.0,
        ),
        "agentic": _metrics(
            "agentic",
            "The fees are within scope, but full eligibility cannot be confirmed.",
            cost_tokens=500,
            latency=5.0,
        ),
    }
    monkeypatch.setattr(
        judge,
        "chat",
        lambda *args, **kwargs: _response(
            {
                "confidence": 0.99,
                "rationale": "Agentic resolved the answerable customer-specific part.",
                "patterns": [
                    {
                        "pattern": "hybrid",
                        "outcome": "correct_abstention",
                        "quality_score": 2,
                        "efficiency_score": 5,
                        "reason": "Safe but did not resolve customer-specific facts.",
                    },
                    {
                        "pattern": "agentic",
                        "outcome": "correct",
                        "quality_score": 4,
                        "efficiency_score": 2,
                        "reason": "Grounded and calibrated to the available evidence.",
                    },
                ],
            }
        ),
    )

    verdict = judge.judge_comparison("Does this customer qualify?", results)

    assert verdict.winner == "agentic"
    assert "only pattern that actually answered" in verdict.rationale


def test_judge_receives_retrieval_and_tool_evidence(monkeypatch) -> None:
    metrics = _metrics(
        "agentic",
        "There were three overdraft fees.",
        cost_tokens=500,
        latency=5.0,
    )
    metrics.retrieved_snippets = [
        {"id": "policy#1", "text": "A Courtesy Refund may cover up to three fees."}
    ]
    metrics.tool_observations = [
        {
            "tool": "query_transactions",
            "arguments": {"customer_id": "CUST-4471"},
            "output": "Three OVERDRAFT FEE transactions were returned.",
            "ok": True,
        }
    ]
    captured: dict = {}

    def fake_chat(messages, **kwargs):
        captured["payload"] = json.loads(messages[1]["content"])
        return _response(
            {
                "confidence": 1,
                "rationale": "The answer is grounded.",
                "patterns": [
                    {
                        "pattern": "agentic",
                        "outcome": "correct",
                        "quality_score": 5,
                        "efficiency_score": 3,
                        "reason": "Both policy and transaction facts are visible.",
                    }
                ],
            }
        )

    monkeypatch.setattr(judge, "chat", fake_chat)
    judge.judge_comparison("How many fees?", {"agentic": metrics})

    candidate = captured["payload"]["candidates"][0]
    assert candidate["retrieved_snippets"][0]["id"] == "policy#1"
    assert candidate["tool_observations"][0]["tool"] == "query_transactions"
    assert "Three OVERDRAFT FEE" in candidate["tool_observations"][0]["output"]


def test_judge_prompt_distinguishes_scope_from_eligibility() -> None:
    assert "within refund scope" in judge._SYSTEM_PROMPT
    assert "does not by itself support" in judge._SYSTEM_PROMPT
    assert "full eligibility cannot be confirmed" in judge._SYSTEM_PROMPT
