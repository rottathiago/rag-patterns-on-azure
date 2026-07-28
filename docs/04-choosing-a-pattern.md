# Choosing a Pattern

_The decision in prose: not just which pattern to pick but why, what each one cannot do, and how to migrate as your requirements grow._

---

## The decision framework

The README flowchart gives you the fast path. This document goes deeper — what each pattern actually does inside, where it fails and why, and the anti-patterns that are easy to fall into. Read the flowchart for the answer; read this document to understand it well enough to defend it to a customer.

The overriding principle: **use the simplest thing that answers your users' questions, measure before you upgrade, and stop upgrading when measurement says you do not need to.**

---

## Pattern 01 — Naive RAG

**How it works.** Embed the question, run one vector search, filter on a similarity threshold, stuff the results into a prompt, generate an answer. The entire logic is five lines in `patterns/naive.py`. There are no decisions, no branches, no second attempts.

**What it is good at.** Any question that is answered by a single prose passage phrased in vocabulary similar to the question. Q1 ("what is the overdraft fee?") is the canonical example: one fact, one passage, the user's words match the document's words closely enough. Naive RAG answers it correctly, and an agent answering the same question costs 4–6× more and takes 5–8× longer to reach the same answer. That is real waste.

**What it fails at.** Everything in this repo's Q2–Q6:
- Questions where user vocabulary diverges from document vocabulary (Q2 — a plain-English fraud report vs. the corpus's `Regulation E` / `unauthorized electronic funds transfer` jargon).
- Questions containing exact identifiers that embed poorly (Q3 — the `NSF-RTN` statement code appearing only inside a dense fee-code registry).
- Questions requiring more than one retrieval step or arithmetic (Q4, Q5).
- Out-of-corpus questions where the topic is plausibly adjacent to what the corpus does cover (Q6 — retirement accounts vs. savings/CD).

**Cost and latency.** 1 embedding call + 1 chat call. Latency typically 0.5–1.5s. Cheapest pattern by a significant margin.

**Use this when:**
- Prototyping or building an initial spike.
- Questions are factual lookups phrased in plain English.
- Documents are well-structured prose without complex identifiers.
- You need a baseline to measure against.

**Do not use this when:**
- Users phrase questions differently from how documents are written.
- The corpus contains product codes, regulation names, or other exact identifiers.
- Questions ever require data from more than one passage.
- Abstention on out-of-corpus questions is a compliance requirement.

---

## Pattern 02 — Query Rewriting

**How it works.** Before retrieval, a small LLM call expands the original question into three search queries: the original restated with key nouns, a version using formal financial-services vocabulary, and a third that covers a different angle (product code, policy name, or the second half of a compound question). All three queries are searched independently; results are fused with RRF. The original question is always included, so if the rewriter misbehaves, the pipeline degrades to naive RAG rather than breaking.

**What it is good at.** Vocabulary gaps — the core failure mode of naive RAG on enterprise corpora, and one that persists even with strong general-purpose embeddings when the corpus is written in regulatory or legal register. If the corpus speaks in `Regulation E` and `unauthorized electronic funds transfer` and the user says "someone made a charge I didn't authorize", the rewriter produces `unauthorized debit card Regulation E dispute deadline liability limits` as one of its queries and that query lands exactly where the relevant passage is. Q2 is fixed with this one extra call.

Compound questions also improve: a question asking about "fees and limits for wire transfers" naturally splits into two targeted queries, so the fixed top-k budget is not monopolised by one half.

**What it fails at.** Exact identifiers embedded in dense reference tables. If the question contains `NSF-RTN` (Q3's statement code), the rewriter may include it verbatim in the expanded queries, but the problem is in the embedding step — the raw code has no useful neighbours in vector space, and no amount of expansion around it changes that. Q3 remains a failure.

The rewriter can also drift: "overdraft fee" expanded to "bank service charges" is broader, not better, and can surface less relevant content. `rewrite.py` mitigates this by always keeping the original query and capping expansions at three.

**Cost and latency.** 2 LLM calls (rewrite + synthesis) + 3–4 embedding calls. Typically 1.5–3s. Roughly 2× the cost of naive RAG per question.

**Use this when:**
- Users phrase things in everyday language, and documents are written in professional or regulatory language.
- Vocabulary gaps are the demonstrated failure mode of naive RAG on your corpus.
- A moderate latency and cost increase is acceptable.

**Do not use this when:**
- The corpus contains many exact identifiers (→ use hybrid).
- Questions are already phrased closely to document language.
- Even the modest extra latency matters (e.g., real-time applications).

---

## Pattern 03 — Hybrid RAG

**How it works.** One embedding call. One SQL query that runs two CTEs simultaneously — a vector search (`ORDER BY embedding <=>`) and a full-text search (`WHERE content_tsv @@ websearch_to_tsquery`) — then fuses them with RRF in a `FULL OUTER JOIN`. The `FULL OUTER JOIN` is load-bearing: if it were an `INNER JOIN`, every chunk found only by keyword search would be silently discarded, defeating the entire purpose.

The RRF formula is `1 / (60 + rank)`, summed across all lists that contain the chunk. A chunk ranked 2nd by both vector and keyword scores higher than a chunk ranked 1st by only one. This rewards corroboration.

**What it is good at.** Everything naive RAG handles, plus exact identifiers that live in reference tables. `NSF-RTN` is a meaningless token sequence to an embedding model, but `websearch_to_tsquery` finds it instantly. Hybrid is the production default for any corpus containing product codes, SKUs, error codes, regulation names, statement codes, or any term the user must spell correctly.

**What it fails at.** Multi-step questions and questions requiring computation or data from relational tables. Like naive RAG, it runs one retrieval and produces one synthesis. Q4 and Q5 both require actions hybrid cannot take.

**Cost and latency.** 1 embedding call + 1 chat call + 1 (slightly more expensive) SQL query. Typically 0.8–2s. Marginally more expensive than naive RAG.

**Use this when:**
- The corpus contains any exact identifiers at all.
- You are shipping to production and need a reliable baseline.
- You want the benefits of query rewriting's vocabulary bridging without the extra LLM call (hybrid's lexical side partially covers this for terms the model learned to normalise).

**Do not use this when:**
- Questions require more than retrieval (computation, multi-hop reasoning, structured data lookups) — consider agentic RAG.
- The corpus is pure prose with no identifiers and vocabulary is already well-aligned — naive RAG may suffice.

---

## Pattern 04 — Agentic RAG

**How it works.** A `while` loop around a chat call. On each iteration, the model either calls one or more tools or produces a final answer. The loop continues until the model answers, hits the iteration cap (default: 6), or detects that it is repeating calls that cannot produce new information. On the final permitted iteration, tool schemas are withheld, forcing a conclusion.

The tools available are: `search_policies` (hybrid search over documents), `get_product`, `query_rates`, `query_fees`, `query_transactions`, `compare_products`, and `calculate`. Each is a named question with typed parameters — there is no `run_sql` tool, by design.

**What it is good at.** Multi-hop questions, mixed-source questions (prose + structured data + arithmetic), and plausible-adjacent out-of-corpus questions. The model decides at run time whether to search for policy text, look up a rate in the rates table, query a customer's transactions, and calculate a total. No fixed pipeline can do all three in one shot. The agent also produces honest abstention for Q6: after a couple of tool calls that return only adjacent-but-not-matching products (savings, CD, MMA — not retirement), it concludes the corpus does not cover the topic and says so. A retrieval-only pattern with a similarity threshold cannot make that call, because the adjacent passages score highly enough to defeat the threshold.

**What it fails at.** It is worse than naive RAG for single-fact lookups in terms of cost and latency. It is non-deterministic — same question, slightly different tool sequence on different runs. It introduces new failure modes (see `docs/07-agentic-rag-deep-dive.md`).

**Cost and latency.** 2–7 chat calls plus tool overhead. Typically 3–10s. 3–6× the cost of naive RAG for the same question.

**Use this when:**
- The question genuinely requires multiple dependent information lookups.
- The question involves structured and unstructured data together.
- The question requires arithmetic on retrieved values.
- Abstention on out-of-corpus questions is a hard requirement.

**Do not use this when:**
- The question is a single-fact lookup already served by naive or hybrid RAG.
- Latency matters (sub-second is impossible with a ReAct loop).
- Budget is tightly constrained.
- You can route those questions to a cheaper pattern instead (see Routing below).

---

## Pattern 05 — Azure AI Search knowledge bases

**How it works.** A single call to `KnowledgeBaseRetrievalClient.retrieve()`. Azure AI Search decomposes the intent into sub-queries, fans them out in parallel across the index, applies its semantic ranker (a neural L2 re-ranking model), and returns cited passages. The query planning, fan-out, and ranking all happen server-side.

**What it is good at.** Pure document Q&A at scale. Better ranking quality than `ts_rank_cd` for ambiguous queries. Less operational complexity than running and tuning your own agent loop.

**What it fails at.** It cannot call a calculator or a rates table. Q4 and Q5 — which require SQL and arithmetic — are out of scope for a retrieval-only service. It is also Azure-only and tied to the `azure-search-documents` package.

**Use this when:**
- Questions are document-only (no structured data, no computation needed).
- You want managed semantic ranking without operating your own re-ranking model.
- The knowledge base is your primary tool inside a larger agent (the "hybrid deployment" approach — see below).

---

## How these patterns map to Azure AI Foundry IQ

Foundry IQ is Azure AI Foundry's managed knowledge / retrieval layer for the Agent Service. It is not a separate pattern — it is a managed implementation of most of what patterns 01–03 (and parts of 04–05) do by hand. The value of studying the patterns in this repo is that you can see what Foundry IQ is doing on your behalf, decide when the managed version is enough, and know exactly what to reach for when it is not.

| Pattern | What this repo does | Foundry IQ equivalent | Gap |
|---|---|---|---|
| **01 Naive RAG** | Embed → vector search → stuff prompt | Attach a knowledge source; Foundry IQ handles embedding, retrieval, and grounding | None — Foundry IQ is a strict superset for this case |
| **02 Query Rewriting** | LLM rewrites the question into 3 variants; RRF-fuses results | Built-in query rewriting / query planning as part of retrieval | None for typical use; the repo version is transparent and tunable |
| **03 Hybrid RAG** | BM25 + vector + RRF in one SQL query | Hybrid (keyword + vector) search with semantic reranking when backed by AI Search | None — Foundry IQ is the managed production form of this pattern |
| **04 Agentic RAG** | Custom ReAct loop with typed tools (`query_rates`, `query_transactions`, `calculate`, …) | Foundry IQ does **agentic retrieval** (LLM-driven query planning + parallel subqueries + merged ranking), but only against knowledge sources | Partial — Foundry IQ cannot call your rates table, transactions API, or a calculator. Structured-data and computation tools remain your responsibility, typically as Agent Service tools around the knowledge base. |
| **05 AI Search knowledge bases** | Direct `KnowledgeBaseRetrievalClient.retrieve()` call | This is essentially the retrieval API Foundry IQ is built on | None — Pattern 05 is the lower-level primitive |

**Practical takeaway.** For patterns 01–03, Foundry IQ is what you would run in production; the code in this repo teaches what it is doing under the hood so you can reason about failure modes, tune ingestion, and know when a managed knob (chunking strategy, reranker, freshness) is the right lever. For pattern 04, Foundry IQ handles the retrieval half of the agent but not the structured-data / computation half — you still need the tool layer this repo demonstrates. For pattern 05, you are already using the primitive Foundry IQ wraps.

**When to prefer Foundry IQ over hand-rolled patterns 01–03:**
- You want managed ingestion, incremental refresh, and access control on knowledge sources.
- You do not need to observe or modify the retrieval pipeline internals.
- You are already committed to the Foundry Agent Service.

**When to keep hand-rolled retrieval:**
- You need to run outside Azure, or the store is Postgres/pgvector (as in this repo).
- You need to observe or override individual stages (chunker, rewriter, fuser, reranker) for debugging or evaluation.
- Your retrieval mixes sources Foundry IQ does not natively index (e.g., transactional SQL joined with prose).

---

## Comparison table

| | Naive | Rewriting | Hybrid | Agentic | AI Search |
|---|:---:|:---:|:---:|:---:|:---:|
| **LLM calls** | 1 | 2 | 1 | 2–7 | 1 |
| **DB round trips** | 1 | 3–4 | 1 | 1 per SQL tool | 0 |
| **Typical latency** | ~1s | ~2s | ~1s | 3–10s | 1–4s |
| **Relative cost** | 1× | ~2× | ~1.1× | 3–6× | varies |
| **Adaptive?** | No | Barely | No | Yes | Yes (server) |
| **Debuggable?** | High | High | High | Medium | Low |
| **Best for** | Single prose lookups | Vocab gap | Any corpus with IDs | Multi-hop + math | Pure doc Q&A at scale |

---

## Anti-patterns

These are the most common mistakes on real projects. Each one is either illustrated by a teaching question in this repo or represented by a missing safeguard.

**1. Embedding structured data instead of querying it.**
The rates table has four effective dates per product. Embedding it and hoping similarity search finds "the current rate" reliably will quote stale numbers confidently. Structured data belongs in a table and is queried with SQL. This is why the `query_rates` tool uses `DISTINCT ON (rate_type, credit_tier) ... ORDER BY effective_date DESC` — the filtering is in the query, not in a prompt.

**2. Adding an ANN index to a small table.**
HNSW and IVFFlat trade recall for speed. For a 500-row corpus, exact search is faster, more accurate, and simpler. The comment in `schema.sql` explains this. "Add an ANN index" is the most cargo-culted step in RAG.

**3. A free-form `run_sql` tool.**
`run_sql("SELECT * FROM customers WHERE ...")` lets the model compose arbitrary queries. This is convenient and is how you end up with data exfiltration, `DROP TABLE`, or cross-customer data leaks. The agent in this repo provides named tools (`query_transactions`, `query_rates`) with typed parameters. The model chooses which question to ask; it cannot compose a new one.

**4. Agentic RAG for single-fact lookups.**
Q1 ("what is the overdraft fee?") is answered correctly and cheaply by naive RAG. Running an agent on it costs 4–6× more and takes 5–8× longer to reach the same answer. The overhead is a real cost, not a footnote.

**5. No abstention path — and no reasoning about *category boundaries*.**
Without a similarity threshold and an explicit abstention instruction, the model answers every question, even out-of-corpus ones. In a regulated context this is worse than failing loudly — a hallucinated policy is a compliance incident. Q6 demonstrates this: the topic (a Roth IRA) is conceptually close enough to savings and CD passages that the similarity threshold does not trip, so a pattern that relies on the threshold alone still weaves the adjacent product terms into a confident, invented policy.

**6. No evaluation set.**
Without a fixed question set and a baseline score, every change is tuned by intuition. You cannot tell whether a new chunk size helped or hurt. `arag eval` exists to make this concrete — but only if you run it before and after every change.

**7. Tuning chunk size by intuition.**
Chunk size is a genuine retrieval quality parameter. Larger chunks help when context is needed to interpret a fact; smaller chunks help when a single sentence is the answer and you do not want it buried in paragraphs. The correct tuning process: change the value, re-ingest, re-run the evaluation set, compare groundedness and recall scores. `config.py` makes the values easy to change; the defaults (350 / 60) are a reasonable starting point.

**8. Using the same model as generator and judge.**
`evaluation.py` notes this explicitly: "Using the same deployment that generated the answers is convenient but biased — a model is a soft touch on its own output." For any evaluation score you will act on, use a different (ideally stronger) model as judge.

---

## Routing — the mature production answer

Real production systems rarely pick a single pattern for all questions. The economically sound approach is to classify each question and route it to the cheapest pattern that can answer it correctly.

```mermaid
flowchart TD
    Q[Incoming question] --> CLS{Question classifier}

    CLS -->|"Simple lookup:<br/>single fact,<br/>vocabulary clean"| N["Pattern 01<br/>Naive RAG<br/>~$0.0001"]
    CLS -->|"Vocabulary gap:<br/>jargon or paraphrase"| R["Pattern 02<br/>Query Rewriting<br/>~$0.0002"]
    CLS -->|"Contains ID or code,<br/>or production default"| H["Pattern 03<br/>Hybrid RAG<br/>~$0.00011"]
    CLS -->|"Multi-hop, computation,<br/>mixed sources"| A["Pattern 04<br/>Agentic RAG<br/>~$0.0005-0.001"]

    N --> ANS[Answer]
    R --> ANS
    H --> ANS
    A --> ANS
```

**Classification approaches, with their tradeoffs:**

| Approach | Latency added | Accuracy | Best for |
|---|---|---|---|
| **Heuristic keyword rules** | ~0ms | Moderate — misses paraphrase | Bootstrapping; when cost is paramount |
| **Small classifier model** | ~10ms | Good — trained on labelled examples | Stable question taxonomies with labelled data |
| **Cheap LLM call (e.g., gpt-4.1-nano)** | ~200ms | High — handles paraphrase | When routing logic is complex or evolving |

The "cheap LLM as router" approach means you pay a fraction of a cent to classify and then route 80% of questions to a naive or hybrid pipeline, reserving agentic cost only for the 20% that genuinely require it. The economics are significant at scale.

---

## Migration path

### From naive → hybrid

1. Identify questions that contain exact identifiers or product codes.
2. Run `arag eval --patterns naive,hybrid` and compare the scores.
3. If hybrid scores higher on those questions without degrading others, switch.
4. No re-ingestion needed — hybrid uses the same chunks and the same index.

### From hybrid → query rewriting (for vocabulary gaps)

1. Identify questions where hybrid retrieval returns zero or low-relevance results despite the answer being in the corpus.
2. Inspect the rewritten queries that `arag ask Q2 --pattern rewrite` produces. Are they hitting the right vocabulary?
3. If rewriting improves F1 on your evaluation set, add it.
4. Note: hybrid + rewriting is Pattern 02's retrieval plus hybrid's lexical advantage — you can combine them by replacing `vector.search` inside `rewrite.py` with `hybrid.search` if your identifiers also appear in vocabulary-gap questions.

### From hybrid → agentic (for multi-hop and structured data)

1. Identify the specific question types that require structured data (rates, fees, transactions) or multi-step reasoning.
2. Implement and test the relevant tool functions — start with the most-needed tool, not all of them.
3. Add routing so that simple questions still go to hybrid and only multi-hop questions go to the agent.
4. Run the full evaluation set. Verify that the agent does not regress on questions the hybrid already answered correctly.

**The measurement gate:** do not advance to the next pattern until you have scores showing the current pattern is demonstrably insufficient for a real user need. "It would be better" is not sufficient evidence. "It fails on 30% of the questions our users actually ask" is.

---

## Patterns not in this repo

These patterns solve real problems but are deliberately omitted to keep the learning surface focused. When you encounter the problem each one solves, come back here.

**Reranking (cross-encoder / semantic ranker).** A cross-encoder scores each (question, passage) pair jointly rather than independently, producing higher-precision ranking than cosine similarity or RRF alone. Azure AI Search's semantic ranker does this server-side; you can use a Hugging Face cross-encoder locally. Add it when recall is adequate but precision is low — you're retrieving the right passages but not ranking them highly enough.

**GraphRAG.** Builds a knowledge graph from the corpus and answers multi-hop questions by traversing entity relationships. Solves the problem of answers that require connecting information across documents that are not lexically related. Substantially more expensive to build and query. Worthwhile when your questions involve entity relationships that prose search consistently misses.

**Contextual retrieval.** For each chunk, a cheap LLM call generates a one-sentence summary of the chunk in the context of the full document, which is prepended to the embedded text. Similar intent to heading-prepending (which this repo does) but more powerful. Add it when heading structure is absent or unhelpful.

**Late chunking.** Embed the full document and then segment the embeddings rather than embedding segments. Preserves cross-sentence context in each chunk's vector. Useful when chunks with good answers have poor embeddings because they rely on context established earlier in the document.

**HyDE (Hypothetical Document Embeddings).** Generate a hypothetical answer to the question, embed it, and use that embedding as the query vector. The hypothetical answer is in the vocabulary the document would use, so it lands near relevant documents even when the question does not. A creative alternative to query rewriting that costs similarly.

**Corrective RAG / self-RAG.** The model grades its own retrieved passages and requests additional retrieval if quality is insufficient. Iterative retrieval without full agentic overhead. Useful when you want adaptive retrieval without tool calling.

**Multi-agent retrieval.** Separate specialised agents for different data sources or document types, orchestrated by a coordinator. Worth the overhead only when the domain is too large for one context window and the data sources are genuinely heterogeneous.

---

**Next:** [05 — Azure Setup](05-azure-setup.md)
