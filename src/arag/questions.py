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
        text=(
            "Someone made a $500 charge on my debit card at a gas station in "
            "another state — I've never been there. What do I need to do and "
            "by when?"
        ),
        lesson=(
            "Vocabulary gap that survives strong embeddings. The user says "
            "'someone made a charge I didn't authorize'; the policy speaks in "
            "regulatory citations — 'Regulation E', 'unauthorized electronic "
            "funds transfer', 'error resolution rights', 'cardholder liability'. "
            "The relevant paragraph does not share significant vocabulary with "
            "the question, so cosine similarity ranks it below the more "
            "generic 'how to initiate a dispute' passage. A single rewrite into "
            "'unauthorized debit card transaction Regulation E dispute deadline "
            "liability limits' lands directly on the correct passage. This is "
            "the archetypal enterprise vocabulary-gap scenario — regulatory "
            "and everyday English rarely overlap."
        ),
        expected_winner="rewrite",
        must_contain=("60",),
        ground_truth=(
            "This is an unauthorized debit card transaction and is governed by "
            "Regulation E. Report it to Northwind Financial as soon as you "
            "discover the loss. Reporting deadlines determine your maximum "
            "liability: $0 if reported within 60 days of the statement date "
            "reflecting the unauthorized transfer, $50 if reported within two "
            "business days of discovering the loss, and up to $500 if reported "
            "between two and 60 days. You can initiate the dispute through "
            "online banking, the mobile app, by phone to Cardholder Services, "
            "or by written notice. Once received, Northwind will investigate "
            "and provide a written response within 10 business days, and may "
            "extend the investigation up to 45 calendar days for point-of-sale "
            "disputes with a provisional credit issued within 10 business days."
        ),
    ),
    TeachingQuestion(
        id="Q3",
        text=(
            "I just got my statement and there's a $35 charge labeled "
            "'NSF-RTN'. What is that and can I get it removed?"
        ),
        lesson=(
            "An exact identifier that lives only inside a dense reference "
            "table with no surrounding narrative — the archetype of a scenario "
            "where vector search genuinely underperforms. 'NSF-RTN' is a "
            "statement code; embeddings have no concept of it and its "
            "neighbors in vector space are semantically unrelated. Meanwhile "
            "a keyword index finds it in one hop. This is the corpus shape — "
            "SKU lists, fee-code registries, error-code tables — where hybrid "
            "search decisively earns its keep."
        ),
        expected_winner="hybrid",
        must_contain=("Non-Sufficient Funds", "35"),
        ground_truth=(
            "'NSF-RTN' is the statement code for a Non-Sufficient Funds "
            "returned-item fee: $35.00 per item, assessed when Northwind "
            "returns an item unpaid because the collected balance is "
            "insufficient. Removal is not guaranteed — courtesy waivers of "
            "overdraft fees are governed by the Northwind Overdraft Policy's "
            "Courtesy Refund program, and the fee-schedule notes that "
            "Northwind does not guarantee waivers outside those terms. If you "
            "believe the NSF fee was assessed in error, contact Customer "
            "Service within 60 days of the statement date on which the fee "
            "appears."
        ),
    ),
    TeachingQuestion(
        id="Q4",
        text=(
            "If I put $25,000 into a CD, am I better off locking it up for "
            "five years or just doing 12 months? Give me a ballpark of what "
            "I'd earn either way."
        ),
        lesson=(
            "Three steps that no fixed pipeline can perform correctly: look "
            "up two rates from an authoritative time-series table, compare "
            "them, then do arithmetic. The prose corpus deliberately carries "
            "a stale (2025-07-01) rate table with a warning to use the live "
            "schedule. A retrieval-only pattern will confidently return those "
            "stale numbers and be wrong on both figures. Only a pattern that "
            "can call the rate-lookup tool reaches the current 4.60% / 4.15%. "
            "The rates are also inverted, so the intuitive answer ('longer "
            "term pays more') is wrong even ignoring staleness."
        ),
        expected_winner="agentic",
        must_contain=("4.60", "4.15"),
        ground_truth=(
            "The 12-month CD (CD-12) currently pays 4.60% APY; the 60-month "
            "CD (CD-60) pays 4.15% APY. The yield curve is inverted, so the "
            "shorter term pays the higher rate. On $25,000, one year in the "
            "12-month CD earns approximately $1,150 in simple interest; five "
            "years in the 60-month CD earns approximately $5,187.50 in simple "
            "interest ($1,037.50 per year on average) — but you can roll the "
            "12-month at the then-current rate, so the five-year outcome "
            "depends on where rates go from here."
        ),
    ),
    TeachingQuestion(
        id="Q5",
        text=(
            "Pull up customer CUST-4471 — they got hit with overdraft fees "
            "three days in a row last month. How many, how much total, and "
            "are they in scope for a courtesy refund?"
        ),
        lesson=(
            "An internal ops user resolving a customer question — one of the "
            "most common shapes of enterprise RAG. The eligibility rules live "
            "in a prose policy document; the facts about this specific "
            "customer live in a transactions table. Answering requires "
            "joining both sources plus arithmetic. Naive RAG cannot query "
            "the transactions table at all, and no fixed-pipeline pattern "
            "can decide at run time to run both a policy retrieval and a "
            "structured query and then compute over the join."
        ),
        expected_winner="agentic",
        must_contain=("3", "105"),
        ground_truth=(
            "CUST-4471 was charged 3 overdraft fees in June 2026 (on 9, 10 "
            "and 11 June), each $35.00, totalling $105.00. They qualify for "
            "a Courtesy Refund, subject to the standard eligibility "
            "conditions: a single Courtesy Refund can cover up to 3 overdraft "
            "fees, the checking account must have been open and active for "
            "at least 6 months, the account must not be under hold, fraud "
            "investigation, legal process, or pending closure, and the "
            "customer must not have received more than one prior Courtesy "
            "Refund in the preceding rolling 12-month period. A correct "
            "answer states the count and total definitively and lists these "
            "conditions rather than hedging on eligibility."
        ),
    ),
    TeachingQuestion(
        id="Q6",
        text="Do you offer a Roth IRA or any retirement accounts?",
        lesson=(
            "Out-of-corpus, but *plausibly adjacent*. Northwind Financial's "
            "documentation covers checking, savings, money market, and CDs — "
            "all savings vehicles conceptually near retirement accounts. "
            "Similarity to those passages is high enough to defeat a plain "
            "similarity threshold, so unlike the crypto case, naive RAG "
            "cannot rely on 'nothing is close enough' to abstain safely. The "
            "correct answer is 'we have no information on retirement "
            "accounts specifically'. Producing it requires reasoning about "
            "*product category boundaries*, not just topic distance — an "
            "agent that runs a couple of tool calls and observes that every "
            "hit is about non-retirement products can honestly abstain. "
            "A retrieval-only pattern is more likely to weave the adjacent "
            "product terms into a confident, invented answer."
        ),
        expected_winner="agentic",
        expect_abstention=True,
        ground_truth=(
            "Northwind Financial's documentation does not cover Roth IRAs or "
            "retirement accounts. The corpus describes checking, savings, "
            "money market, and certificate of deposit products only. The "
            "correct response is to state that no information is available "
            "about retirement accounts and to invite the customer to contact "
            "Northwind directly, rather than to infer terms from adjacent "
            "savings products."
        ),
    ),
]

BY_ID = {q.id: q for q in QUESTIONS}


def get_question(identifier: str) -> TeachingQuestion | None:
    return BY_ID.get(identifier.upper())
