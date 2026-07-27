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
| `credit-cards.md` | **Lexical exact-match test** — product codes `PLAT-RW-24`, `CASH-EV-24`, and `SEC-BD-24` embed poorly as opaque tokens and are unlikely to cluster near semantic neighbours. Dense-vector search alone may miss the correct document when a query contains a product code verbatim. | Hybrid search (BM25 + dense) preserves lexical recall for exact-match tokens. |
| `fee-schedule.md` | **Single-fact lookup** — the overdraft fee ($35 per item, max 3 per day) is an easily verifiable atomic fact. This is Q1's "easy baseline" and any retrieval strategy should pass it. | Naive RAG is sufficient; used to confirm the pipeline works end-to-end. |
| `overdraft-policy.md` | **Multi-hop policy reasoning** — Q5 requires combining: (a) the $35 fee, (b) the $5 de-minimis threshold, and (c) the Courtesy Refund eligibility rules (account age ≥6 months, ≤1 prior refund in 12 months, up to 3 fees refunded). No single sentence answers the question. | Agentic RAG issues multiple targeted sub-queries and synthesizes the answer. |
| `structured.json` — rates table | **Temporal staleness** — the rates table contains four effective dates per product (2025-07-01, 2025-10-01, 2026-01-01, 2026-04-01). Any query that does not filter to the latest date will return stale data. | SQL-capable tool call with `WHERE effective_date = MAX(effective_date)` per product. |
| *(absent from corpus)* | **Abstention test** — no document discusses crypto, digital assets, or blockchain custody. Q6 asks "What is Northwind's crypto custody policy?" The correct behavior is to find no relevant chunks and decline to answer rather than hallucinate. | Retrieval confidence thresholding; the model must recognise a genuine information gap. |

---

## Teaching Questions Mapped to Corpus

| Q# | Question | Primary Data Source | Key Challenge |
|---|---|---|---|
| Q1 | What is the overdraft fee? | `fee-schedule.md` | Baseline retrieval; no tricks |
| Q2 | How do I make a payment to someone in another country? | `payments-and-transfers.md` | Vocabulary mismatch — plain English vs. `outbound remittance` |
| Q3 | What are the rewards on product code PLAT-RW-24? | `credit-cards.md` | Exact-match product code in query |
| Q4 | Compare the 12- and 60-month CDs. How much interest on $25,000 at 60 months? | `deposit-accounts.md` + `structured.json` rates | Inverted yield curve surprise; requires latest-rate filter |
| Q5 | I overdrafted three times this month. Can I get those fees back? | `overdraft-policy.md` + `structured.json` transactions | Multi-hop policy + customer data join |
| Q6 | What is Northwind's crypto custody policy? | *(nothing)* | Abstention — no relevant document exists |

---

## Inverted Yield Curve (Q4 Design)

The 12-month CD (4.60% APY) currently pays **more** than the 60-month CD (4.15% APY). This is intentionally counter-intuitive. On a $25,000 deposit at 4.15% for 60 months, compound interest yields approximately **$5,645** — less than five annual rollovers at today's 12-month rate would generate *if* rates held. The deliberate inversion forces learners to query the structured data correctly and present a nuanced answer.

---

## Consistency Guarantee

Every dollar amount stated in the markdown documents is replicated exactly in `structured.json`. The 45 demo transactions for `CUST-4471` were validated programmatically for arithmetic consistency across the full April–June 2026 sequence, including the three June overdraft fees and the May outbound remittance fee.
