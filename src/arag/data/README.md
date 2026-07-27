---
doc_id: corpus-readme
title: Northwind Financial Synthetic Corpus — Design Notes for Learners
category: meta
effective_date: 2026-01-01
version: "2026.1"
---

# Northwind Financial Synthetic Corpus — Design Notes

This corpus is **entirely fictional**. Every document, product code, rate, fee, and transaction was authored specifically to create well-understood retrieval failure modes that the four RAG pattern labs (Naive RAG, Query Rewriting, Hybrid Search, Agentic RAG) must overcome.

---

## How Each Document Creates Its Teaching Moment

| Document | Failure Mode It Exposes | What Fixes It |
|---|---|---|
| `payments-and-transfers.md` | **Vocabulary mismatch** — the document uses only technical jargon (`outbound remittance`, `SWIFT/MT103`, `correspondent banking`, `FX conversion spread`) and deliberately avoids everyday phrases like "send money abroad" or "international transfer". A naive cosine-similarity search on a user question phrased in plain English will score this document poorly. | Query rewriting / HyDE expands the user query into domain-appropriate terminology before embedding. |
| `card-disputes.md` | **Vocabulary gap that survives strong embeddings** — the document speaks exclusively in regulatory citations (`Regulation E`, `unauthorized electronic funds transfer`, `error resolution rights`, `provisional credit`) while a real user asks "someone charged my card and I didn't authorize it". Q2 exploits this: the passage with the reporting deadlines and liability tiers does not share significant vocabulary with the user's phrasing, so cosine similarity ranks it below the generic dispute-channel passage. | Query rewriting into `unauthorized debit card Regulation E dispute deadline liability limits` lands directly on the correct paragraph. |
| `credit-cards.md` | **Lexical exact-match test** — product codes `PLAT-RW-24`, `CASH-EV-24`, and `SEC-BD-24` embed poorly as opaque tokens and are unlikely to cluster near semantic neighbours. Dense-vector search alone may miss the correct document when a query contains a product code verbatim. | Hybrid search (BM25 + dense) preserves lexical recall for exact-match tokens. |
| `fee-schedule.md` (§10 Statement Code Reference) | **Exact identifiers in a dense reference table** — the statement codes (`NSF-RTN`, `OD-ITEM`, `WIRE-INT-OUT`, …) live only inside a fee-code registry with no surrounding narrative prose. Vector embeddings of a raw code have no useful neighbours; keyword search finds it in one hop. This is Q3's scenario and the archetypal shape of a corpus where hybrid decisively earns its keep. | Hybrid search (BM25 + dense) with `websearch_to_tsquery`. |
| `fee-schedule.md` | **Single-fact lookup** — the overdraft fee ($35 per item, max 3 per day) is an easily verifiable atomic fact. This is Q1's "easy baseline" and any retrieval strategy should pass it. | Naive RAG is sufficient; used to confirm the pipeline works end-to-end. |
| `overdraft-policy.md` | **Multi-hop policy reasoning** — Q5 requires combining: (a) the $35 fee, (b) the $5 de-minimis threshold, and (c) the Courtesy Refund eligibility rules (account age ≥6 months, ≤1 prior refund in 12 months, up to 3 fees refunded). No single sentence answers the question. | Agentic RAG issues multiple targeted sub-queries and synthesizes the answer. |
| `structured.json` — rates table | **Temporal staleness** — the rates table contains four effective dates per product (2025-07-01, 2025-10-01, 2026-01-01, 2026-04-01). Any query that does not filter to the latest date will return stale data. | SQL-capable tool call with `WHERE effective_date = MAX(effective_date)` per product. |
| *(absent from corpus)* | **Plausible-adjacent abstention test** — the corpus covers deposit, credit-card and lending products but has nothing about retirement accounts (Roth IRA, Traditional IRA, 401(k)). Q6 asks about a Roth IRA. Because savings, MMA and CD passages are conceptually near retirement, similarity thresholds alone do not trigger — the naive pattern still retrieves plausible-looking chunks. The correct behaviour is to reason about product-category boundaries and decline. | Agentic loop that observes empty tool results and abstains; a similarity threshold plus explicit abstain instruction is not sufficient here. |

---

## Teaching Questions Mapped to Corpus

| Q# | Question | Primary Data Source | Key Challenge |
|---|---|---|---|
| Q1 | What is the overdraft fee? | `fee-schedule.md` | Baseline retrieval; no tricks |
| Q2 | Someone made a $500 charge on my debit card at a gas station in another state — what do I do and by when? | `card-disputes.md` | Vocabulary gap between plain-English fraud reports and `Regulation E` / `unauthorized electronic funds transfer` |
| Q3 | There's a $35 charge labeled `NSF-RTN` on my statement — what is that? | `fee-schedule.md` §10 Statement Code Reference | Exact identifier only appearing inside a dense fee-code registry — vector search has no useful neighbours |
| Q4 | Should I lock $25k in a 5-year CD or do 12 months? Ballpark the earnings. | `deposit-accounts.md` + `structured.json` rates | Inverted yield curve; requires latest-rate filter and arithmetic |
| Q5 | Pull up CUST-4471 — three overdrafts last month, are they in scope for a courtesy refund? | `overdraft-policy.md` + `structured.json` transactions | Multi-hop policy + customer data join |
| Q6 | Do you offer a Roth IRA or any retirement accounts? | *(nothing)* | Plausible-adjacent abstention — retirement is conceptually close to savings/CD, so similarity thresholds alone do not trigger |

---

## Inverted Yield Curve (Q4 Design)

The 12-month CD (4.60% APY) currently pays **more** than the 60-month CD (4.15% APY). This is intentionally counter-intuitive. On a $25,000 deposit at 4.15% for 60 months, compound interest yields approximately **$5,645** — less than five annual rollovers at today's 12-month rate would generate *if* rates held. The deliberate inversion forces learners to query the structured data correctly and present a nuanced answer.

---

## Consistency Guarantee

Every dollar amount stated in the markdown documents is replicated exactly in `structured.json`. The 45 demo transactions for `CUST-4471` were validated programmatically for arithmetic consistency across the full April–June 2026 sequence, including the three June overdraft fees and the May outbound remittance fee.
