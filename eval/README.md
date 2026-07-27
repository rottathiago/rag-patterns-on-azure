# Evaluation

*How to tell whether a change to your RAG system actually helped.*

Every RAG demo looks good, because the demo questions were chosen after the system was built. The only way to know whether a change is an improvement is to fix a set of questions, run them before and after, and compare. Without that, you are tuning by anecdote, and "it feels better" is not a release criterion.

```bash
arag eval                              # all four core patterns
arag eval --patterns naive,hybrid      # just two
```

Results are written to `eval/results/` as a timestamped `.jsonl` (every score, machine-readable) and a `.md` report (the comparison tables).

## Two layers, on purpose

### Layer 1 — deterministic checks

Does the answer contain the required figures? Did it abstain when it should have?

These are free, instant, and fully reproducible. They also catch the failures that matter most in a regulated domain: **a wrong number**, or **a confident answer about something not in the corpus**. Use these as pass/fail gates in CI.

Implemented in `score_deterministic()` in [`src/arag/evaluation.py`](../src/arag/evaluation.py).

### Layer 2 — LLM-as-judge

Via the [`azure-ai-evaluation`](https://learn.microsoft.com/azure/ai-foundry/how-to/develop/evaluate-sdk) SDK:

| Evaluator | Question it answers | Why it matters |
| --- | --- | --- |
| **Groundedness** | Is every claim supported by the retrieved context? | The hallucination detector. The single most important RAG metric. |
| **Relevance** | Does the answer address what was asked? | Catches fluent, on-topic, useless answers. |
| **Retrieval** | Were the retrieved chunks relevant and well ordered? | Scores *retrieval*, not generation — isolates which half is at fault. |
| **Completeness** | How much of the reference answer did we cover? | Needs ground truth; catches partial answers. |

Enable with `uv sync --extra eval`. Without the package installed, `arag eval` runs layer 1 only and says so.

Judge scores are **noisy at the margins**. A 3.8 versus a 4.0 across six questions is not a meaningful difference. Treat them as a trend across many questions; treat layer 1 as the gate.

> ⚠️ **The judge in this repo defaults to the same deployment that generated the answers.** That is convenient for a teaching repo and biased in practice — a model is a soft touch on its own output. For anything you will act on, judge with a different, ideally stronger, model.

## The dataset

`dataset.jsonl` is generated from `src/arag/questions.py`, so the questions, ground truth and lessons never drift apart. Regenerate it with:

```python
from arag.evaluation import write_dataset
write_dataset()
```

Each row:

```json
{
  "id": "Q4",
  "query": "If I put $25,000 into a CD, am I better off locking it up for five years or just doing 12 months?...",
  "ground_truth": "The 12-month CD (CD-12) currently pays 4.60% APY; the 60-month CD (CD-60) pays 4.15% APY...",
  "must_contain": ["4.60", "4.15"],
  "expect_abstention": false,
  "expected_winner": "agentic",
  "lesson": "Three steps that no fixed pipeline can perform: ..."
}
```

## How to read the report

- **A pattern passing every question is not the goal.** The goal is finding the *simplest* pattern that passes the questions your users actually ask. Compare the correctness column against the cost column.
- **Q6 rewards abstention.** A pattern that "answers" it is hallucinating, which is worse than failing loudly. Naive keyword-overlap metrics would score that as a success — ours deliberately does not.
- **`expected_winner` is an authored teaching hypothesis**, not the measured verdict. `arag compare` independently judges the actual answers, cost, latency, and LLM calls.

## Building your own question set

Six questions is enough to teach; it is not enough to ship. For a real system:

1. **Start from real user questions.** Pull them from logs, support tickets, or a pilot. Invented questions test the system you imagined, not the one people use.
2. **Aim for 50–200.** Enough that a single flaky judgement does not move the aggregate.
3. **Deliberately include failure cases** — out-of-scope questions, ambiguous ones, ones needing multiple sources, ones with exact identifiers. A set of only easy questions will tell you everything is fine.
4. **Write ground truth by hand**, with a domain expert. This is the expensive part and there is no shortcut.
5. **Version it alongside the code**, and run it in CI as a regression gate.

## Extending

- Add `RetrievalEvaluator` and `ResponseCompletenessEvaluator` in `_build_evaluators()`.
- Add per-question latency budgets and fail the run when p95 regresses.
- Track **tool-selection accuracy** for the agent: did it pick the right tool for the job, regardless of whether the final answer was right? A correct answer reached by luck is not a working system.

---

← Back to [the main README](../README.md) · See also [docs/06-production-checklist.md](../docs/06-production-checklist.md)
