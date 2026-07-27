"""LLM-as-judge selection for side-by-side pattern comparisons."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from arag.azure_clients import chat
from arag.telemetry import RunMetrics, Usage

PatternOutcome = Literal[
    "correct",
    "correct_abstention",
    "partial",
    "incorrect",
    "error",
]

_SYSTEM_PROMPT = """You are an impartial evaluator selecting the best retrieval pattern for one question.

Judge only the observed answers and metrics supplied below. Do not assume that an agentic pattern is better, and do not infer a preferred pattern from its name.

Decision procedure:
1. Correctness is a hard gate. Check every part of the question against the reference answer when one is provided. A response that omits a requested part, invents a fact, or abstains despite sufficient evidence is not fully correct.
2. For an out-of-scope question, a clear abstention is correct and a fabricated answer is incorrect.
3. Patterns classified as "correct" or "correct_abstention" are eligible for the efficiency comparison.
4. Score efficiency using the measured cost, latency, and call counts. Do not reward verbosity, extra tools, or architectural complexity.
5. Keep the rationale internally consistent with the individual pattern outcomes.

Return JSON only, with this exact shape:
{
  "confidence": <number from 0 to 1>,
  "rationale": "<concise overall assessment of correctness and sufficiency>",
  "patterns": [
    {
      "pattern": "<pattern name>",
      "outcome": "correct|correct_abstention|partial|incorrect|error",
      "quality_score": <integer 1-5>,
      "efficiency_score": <integer 1-5>,
      "reason": "<concise evidence-based reason>"
    }
  ]
}"""


class JudgeError(RuntimeError):
    """The judge returned an unusable verdict."""


@dataclass(frozen=True)
class PatternJudgment:
    pattern: str
    outcome: PatternOutcome
    quality_score: int
    efficiency_score: int
    reason: str

    @property
    def eligible(self) -> bool:
        return self.outcome in {"correct", "correct_abstention"}


@dataclass
class ComparisonVerdict:
    question: str
    winner: str | None
    confidence: float
    rationale: str
    patterns: list[PatternJudgment] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        text = text.removeprefix("json").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Judge returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeError("Judge response must be a JSON object.")
    return payload


def _judge_input(
    question: str,
    results: dict[str, RunMetrics],
    *,
    reference_answer: str = "",
    expect_abstention: bool = False,
) -> str:
    candidates = []
    for pattern, metrics in results.items():
        candidates.append(
            {
                "pattern": pattern,
                "answer": metrics.answer,
                "reported_abstention": metrics.abstained,
                "error": metrics.error,
                "latency_seconds": round(metrics.latency_seconds, 4),
                "estimated_cost_usd": round(metrics.usage.estimated_cost_usd(), 8),
                "llm_calls": metrics.usage.llm_calls,
                "embedding_calls": metrics.usage.embedding_calls,
                "retrieved_source_count": len(metrics.retrieved_sources),
            }
        )
    return json.dumps(
        {
            "question": question,
            "reference_answer": reference_answer or None,
            "expected_behavior": "abstain" if expect_abstention else "answer",
            "candidates": candidates,
        },
        ensure_ascii=True,
    )


def judge_comparison(
    question: str,
    results: dict[str, RunMetrics],
    *,
    reference_answer: str = "",
    expect_abstention: bool = False,
) -> ComparisonVerdict:
    """Judge actual answers, then choose the cheapest fully sufficient pattern."""
    if not results:
        raise JudgeError("Cannot judge an empty comparison.")

    usage = Usage()
    try:
        response = chat(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _judge_input(
                        question,
                        results,
                        reference_answer=reference_answer,
                        expect_abstention=expect_abstention,
                    ),
                },
            ],
            max_output_tokens=2000,
            usage=usage,
        )
    except Exception as exc:  # noqa: BLE001 - normalize provider failures for the CLI
        raise JudgeError(f"Judge request failed: {exc}") from exc
    payload = _extract_json(response.content)

    raw_patterns = payload.get("patterns")
    if not isinstance(raw_patterns, list):
        raise JudgeError("Judge response is missing the patterns list.")

    valid_outcomes = {"correct", "correct_abstention", "partial", "incorrect", "error"}
    judgments: list[PatternJudgment] = []
    seen: set[str] = set()
    for item in raw_patterns:
        if not isinstance(item, dict):
            raise JudgeError("Each pattern judgment must be an object.")
        pattern = str(item.get("pattern", ""))
        outcome = str(item.get("outcome", ""))
        if pattern not in results or pattern in seen:
            raise JudgeError(f"Judge returned invalid or duplicate pattern {pattern!r}.")
        if outcome not in valid_outcomes:
            raise JudgeError(f"Judge returned invalid outcome {outcome!r}.")
        quality = int(item.get("quality_score", 0))
        efficiency = int(item.get("efficiency_score", 0))
        if not 1 <= quality <= 5 or not 1 <= efficiency <= 5:
            raise JudgeError("Judge scores must be integers from 1 to 5.")
        judgments.append(
            PatternJudgment(
                pattern=pattern,
                outcome=outcome,  # type: ignore[arg-type]
                quality_score=quality,
                efficiency_score=efficiency,
                reason=str(item.get("reason", "")).strip(),
            )
        )
        seen.add(pattern)

    if seen != set(results):
        missing = ", ".join(sorted(set(results) - seen))
        raise JudgeError(f"Judge omitted pattern(s): {missing}.")

    by_pattern = {judgment.pattern: judgment for judgment in judgments}
    eligible = [pattern for pattern, judgment in by_pattern.items() if judgment.eligible]
    complexity_rank = {
        "naive": 0,
        "rewrite": 1,
        "hybrid": 1,
        "agentic": 2,
        "ai_search": 2,
    }
    winner = (
        min(
            eligible,
            key=lambda pattern: (
                results[pattern].usage.estimated_cost_usd(),
                results[pattern].latency_seconds,
                results[pattern].usage.llm_calls,
                complexity_rank.get(pattern, 99),
            ),
        )
        if eligible
        else None
    )

    confidence = float(payload.get("confidence", 0))
    if not 0 <= confidence <= 1:
        raise JudgeError("Judge confidence must be between 0 and 1.")

    judge_rationale = str(payload.get("rationale", "")).strip()
    if winner is None:
        rationale = f"No pattern was judged fully sufficient. {judge_rationale}".strip()
    else:
        metrics = results[winner]
        rationale = (
            f"The LLM judge found {winner} fully sufficient; among eligible patterns it had "
            f"the lowest measured cost (${metrics.usage.estimated_cost_usd():.5f}), with "
            f"{metrics.latency_seconds:.1f}s latency and {metrics.usage.llm_calls} LLM call(s). "
            f"{by_pattern[winner].reason}"
        )

    return ComparisonVerdict(
        question=question,
        winner=winner,
        confidence=confidence,
        rationale=rationale,
        patterns=judgments,
        usage=usage,
    )
