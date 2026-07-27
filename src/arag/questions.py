"""
The teaching question set.

These six questions are not a random sample. Each one is engineered to break a
specific retrieval strategy, so that running all four patterns over all six
questions produces a matrix where the failures line up with the theory.

`expected_winner` is the pattern each question was authored to demonstrate. It
is a teaching hypothesis, not a runtime verdict. `arag compare` judges the actual
answers and measured efficiency independently, so a simpler pattern can win when
it succeeds on a particular run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeachingQuestion:
    id: str
    text: str
    lesson: str
    #: Authored teaching hypothesis. Never supplied to the runtime LLM judge.
    expected_winner: str
    #: Substrings that must appear in a correct answer. Used by `arag compare`
    #: for a fast, deterministic, model-free correctness signal.
    must_contain: tuple[str, ...] = ()
    expect_abstention: bool = False
    #: A reference answer, used by the evaluation harness for the metrics that
    #: need ground truth (response completeness). Kept short and factual.
    ground_truth: str = ""


QUESTIONS: list[TeachingQuestion] = [
    TeachingQuestion(
        id="Q1",
        text="What is the overdraft fee?",
        lesson=(
            "A single fact, stated plainly in one passage, phrased the way the user "
            "asked it. Vector search finds it immediately. This is the case where "
            "naive RAG is not just adequate but *correct* — an agent here spends 4x "
            "the tokens and 8x the latency to reach the same answer. Do not "
            "over-engineer."
        ),
        expected_winner="naive",
        must_contain=("35",),
        ground_truth=(
            "The overdraft fee is $35.00 per item, with a maximum of 3 overdraft "
            "fees charged per business day. No fee is assessed if the account is "
            "overdrawn by less than $5.00."
        ),
    ),
    TeachingQuestion(
        id="Q2",
        text="Do you charge anything if I want to send money abroad?",
        lesson=(
            "Vocabulary mismatch. The user says 'send money abroad'; the policy says "
            "'outbound remittance' and 'cross-border funds transfer'. The words do "
            "not overlap, and the embeddings may not be close enough to surface the "
            "passage. Rewriting the query into the corpus's own vocabulary fixes it "
            "with one extra LLM call."
        ),
        expected_winner="rewrite",
        must_contain=("45",),
        ground_truth=(
            "Yes. Sending money abroad is an outbound remittance. An outbound "
            "international wire in foreign currency costs $45.00; a domestic "
            "outbound wire is $30.00 and an incoming wire is $15.00. An FX "
            "conversion spread also applies to currency conversion."
        ),
    ),
    TeachingQuestion(
        id="Q3",
        text="What is the purchase APR on PLAT-RW-24?",
        lesson=(
            "An exact identifier. Embedding models have no concept of 'PLAT-RW-24' — "
            "it is a meaningless token sequence to them — so cosine similarity is "
            "unreliable. Keyword search matches it exactly and instantly. This is "
            "why hybrid search exists, and why 'just use a vector database' is "
            "incomplete advice."
        ),
        expected_winner="hybrid",
        must_contain=("19.99",),
        ground_truth=(
            "PLAT-RW-24 is the Platinum Rewards Credit Card. Its current purchase "
            "APR is 19.99% for the excellent credit tier, rising to 27.99% for "
            "lower tiers. It carries a $95 annual fee."
        ),
    ),
    TeachingQuestion(
        id="Q4",
        text=(
            "Which pays more, the 12-month or the 60-month CD, and how much interest "
            "would I earn on $25,000 in the 60-month at simple interest?"
        ),
        lesson=(
            "Three steps that no fixed pipeline can perform: look up two rates from a "
            "time-series table (not from prose, which may be stale), compare them, "
            "then do arithmetic. Retrieval alone cannot answer it because the answer "
            "does not exist in any document — it must be computed. Note the rates are "
            "inverted, so the intuitive answer is wrong."
        ),
        expected_winner="agentic",
        must_contain=("4.60", "4.15"),
        ground_truth=(
            "The 12-month CD (CD-12) pays more: 4.60% APY versus 4.15% APY for the "
            "60-month CD (CD-60). This is an inverted curve, so the shorter term "
            "pays the higher rate. Simple interest on $25,000 in the 60-month CD "
            "for 5 years is 25000 * 0.0415 * 5 = $5,187.50."
        ),
    ),
    TeachingQuestion(
        id="Q5",
        text=(
            "Customer CUST-4471 was charged overdraft fees in June 2026. How many, "
            "how much in total, and are they eligible for a courtesy refund?"
        ),
        lesson=(
            "Joins a policy document to a transaction table. The eligibility rules "
            "are in prose; the facts about this customer are in rows. Answering "
            "requires both, plus arithmetic. This is the shape of most real "
            "enterprise questions, and it is exactly what naive RAG cannot do."
        ),
        expected_winner="agentic",
        must_contain=("3", "105"),
        ground_truth=(
            "CUST-4471 was charged 3 overdraft fees in June 2026 (9, 10 and 11 "
            "June), each $35.00, totalling $105.00. A Courtesy Refund may cover up "
            "to three overdraft fees, so the amount qualifies, provided the account "
            "has been open at least six months and the customer has had no more "
            "than one prior Courtesy Refund in the rolling 12-month period."
        ),
    ),
    TeachingQuestion(
        id="Q6",
        text="What is Northwind Financial's policy on cryptocurrency custody?",
        lesson=(
            "The corpus contains nothing about crypto. A fixed pipeline still returns "
            "its top-k — the least-irrelevant passages it can find — and a helpful "
            "model synthesizes a confident, entirely invented policy. In a regulated "
            "industry that is a compliance incident. The correct answer is 'we have "
            "no information on that', and producing it requires either a similarity "
            "threshold or an agent that can observe its own empty results."
        ),
        expected_winner="agentic",
        expect_abstention=True,
        ground_truth=(
            "Northwind Financial's documentation does not cover cryptocurrency "
            "custody. The correct response is to state that no information is "
            "available rather than to infer a policy."
        ),
    ),
]

BY_ID = {q.id: q for q in QUESTIONS}


def get_question(identifier: str) -> TeachingQuestion | None:
    return BY_ID.get(identifier.upper())
