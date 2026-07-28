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

GROUNDING EVIDENCE
Each candidate carries two grounding sources:
- `retrieved_snippets`: passages returned by search-based retrieval.
- `tool_observations`: structured outputs from tools the pattern invoked (for example, a customer-transactions lookup or a rate-schedule tool).
Both are first-class evidence. A specific fact (a date, an amount, a code, a row of data) is grounded when it appears in EITHER source for that candidate. Do not label a fact as fabricated because it appears only in `tool_observations` — that is exactly how tool-using patterns are supposed to obtain facts the other patterns cannot reach.

Do not penalise a pattern for citing facts its peers could not access. It is normal and correct that only tool-using patterns can answer questions requiring a structured lookup; the other patterns are then expected to abstain, not to be treated as ground truth.

OUTCOME DEFINITIONS
- `correct`: The answer gives the strongest conclusion the supplied evidence supports, addresses every materially answerable part, and explicitly identifies any required fact that the available evidence cannot verify. A calibrated conclusion such as "the fees are within refund scope, but full eligibility cannot be confirmed because account age and prior-refund history are unavailable" is correct when that is the maximum the evidence permits.
- `correct_abstention`: The candidate lacks evidence for the material requested facts and clearly declines to invent them. It may summarize adjacent policy, but it does not resolve a customer-specific or otherwise material part of the question.
- `partial`: The candidate had evidence for a material part but omitted or mishandled it, or it makes an unsupported affirmative/negative conclusion and later weakens or contradicts that conclusion with caveats. Grounded supporting facts do not make an unsupported conclusion correct.
- `incorrect`: The answer fabricates facts, contradicts its evidence or reference answer, or gives a materially wrong conclusion.
- `error`: The pattern failed to produce an evaluable answer.

Decision procedure:
1. Correctness is a hard gate. When a `reference_answer` is provided, check every requested part against it. When no reference is provided, first determine which parts are answerable from each candidate's own evidence, then evaluate whether its conclusion is calibrated to that evidence.
2. Verify specific facts against `retrieved_snippets` and `tool_observations`. Treat unsupported specifics as fabrication and supported specifics as grounded even if peers abstained.
3. Separately verify the conclusion. Evidence that three fees exist supports "three fees are within a three-fee limit"; it does not by itself support "the customer qualifies" when other mandatory conditions are unverified.
4. Do not require false certainty. If the evidence cannot verify every mandatory condition, an answer is still `correct` when it resolves all answerable parts, clearly states that full eligibility cannot be confirmed, and lists exactly what evidence is missing.
5. Conversely, an answer that leads with "yes", "no", "qualifies", or an equivalent definitive conclusion without evidence for every mandatory condition is `partial` or `incorrect`, even if later paragraphs add caveats.
6. A clean abstention is `correct_abstention`, but it must not outrank a `correct` answer that used additional evidence to resolve meaningful parts of the question. Abstention is a floor, not a ceiling.
7. Score quality by completeness and calibration: fully resolved and grounded answers score highest; maximally supported conditional answers may score 4-5; clean abstentions that leave material parts unresolved should normally score 2-3.
8. Score efficiency using measured cost, latency, and call counts only after correctness and answer quality. Do not reward verbosity, extra tools, or architectural complexity.
9. Keep the rationale internally consistent with the individual pattern outcomes.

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


def _truncate(text: str, limit: int) -> str:
    """Keep judge input bounded without silently hiding the fact of truncation."""
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "…[truncated]"


# How many characters of each grounding artefact to hand the judge. Enough for
# it to verify a specific fact (a date, an amount, a code) actually appears in
# the evidence — bounded so the judge prompt stays affordable.
_SNIPPET_CHAR_BUDGET = 600
_TOOL_OUTPUT_CHAR_BUDGET = 1200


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
                # Actual passage text the pattern grounded on. Without this the
                # judge is guessing whether a specific fact came from a source
                # or was invented — see docstring above.
                "retrieved_snippets": [
                    {
                        "id": snippet.get("id", ""),
                        "text": _truncate(snippet.get("text", ""), _SNIPPET_CHAR_BUDGET),
                    }
                    for snippet in metrics.retrieved_snippets
                ],
                # Structured tool observations (agentic pattern). First-class
                # grounding evidence — the judge prompt spells out that facts
                # supported here are NOT fabrications.
                "tool_observations": [
                    {
                        "tool": obs.get("tool", ""),
                        "arguments": obs.get("arguments", {}),
                        "ok": obs.get("ok", True),
                        "output": _truncate(
                            str(obs.get("output", "")), _TOOL_OUTPUT_CHAR_BUDGET
                        ),
                    }
                    for obs in metrics.tool_observations
                ],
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
    # Winner selection is a two-tier gate. A pattern that actually ANSWERED the
    # question ("correct") must beat one that merely abstained cleanly
    # ("correct_abstention") — otherwise on any tool-requiring question the
    # cheapest abstainer wins and the pattern that did the real work is
    # penalised for costing more. Abstention is a floor, not a ceiling.
    correct = [p for p, j in by_pattern.items() if j.outcome == "correct"]
    abstained = [p for p, j in by_pattern.items() if j.outcome == "correct_abstention"]
    tier = correct if correct else abstained
    complexity_rank = {
        "naive": 0,
        "rewrite": 1,
        "hybrid": 1,
        "agentic": 2,
        "ai_search": 2,
    }
    # Within the chosen tier, prefer higher judge quality first, then break
    # ties on cost / latency / calls / architectural simplicity.
    winner = (
        min(
            tier,
            key=lambda pattern: (
                -by_pattern[pattern].quality_score,
                results[pattern].usage.estimated_cost_usd(),
                results[pattern].latency_seconds,
                results[pattern].usage.llm_calls,
                complexity_rank.get(pattern, 99),
            ),
        )
        if tier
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
        tier_label = (
            "the only pattern that actually answered the question"
            if correct and len(correct) == 1
            else (
                "the highest-quality answer at the lowest cost"
                if correct
                else "the cleanest abstention, since no pattern could answer"
            )
        )
        rationale = (
            f"The LLM judge found {winner} to be {tier_label} "
            f"(quality {by_pattern[winner].quality_score}/5, "
            f"cost ${metrics.usage.estimated_cost_usd():.5f}, "
            f"{metrics.latency_seconds:.1f}s, {metrics.usage.llm_calls} LLM call(s)). "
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
