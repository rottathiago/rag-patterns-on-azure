# RAG Patterns on Azure

> Four RAG patterns, one corpus, one set of models. Built so you can *see* where each one breaks.
>
> Azure OpenAI · PostgreSQL + pgvector · Entra ID · OpenTelemetry

Most RAG tutorials show you one pattern and imply it is *the* pattern. This repository shows you four, running over the same fintech knowledge base with the same models and the same answer prompt, so the only variable is **how the context was retrieved**. Then it hands you six questions that are each engineered to break a specific one.

The goal is not to convince you that agents are best. It is to give you the judgement to pick the **simplest thing that works**, and the evidence to defend that choice.

---

## Table of contents

- [What RAG actually is](#what-rag-actually-is)
- [Why compare multiple RAG patterns](#why-compare-multiple-rag-patterns)
- [The four patterns](#the-four-patterns)
- [Which one should you use?](#which-one-should-you-use)
- [Reference architecture](#reference-architecture)
- [Quickstart](#quickstart)
- [End-to-end Azure guide](docs/08-end-to-end-azure-testing.md)
- [The six teaching questions](#the-six-teaching-questions)
- [Repository layout](#repository-layout)
- [Production notes](#production-notes)
- [Documentation](#documentation)
- [Further reading](#further-reading)

---

## What RAG actually is

**Retrieval-Augmented Generation** means: before asking a language model a question, go and fetch the relevant information, and put it in the prompt.

It is an open-book exam. The model is the student; retrieval hands it the right pages. This matters because it makes answers **grounded** (traceable to a source), **current** (update the documents, not the model), and **private** (your data never needs to be trained into anything).

Three steps:

| Step | What happens | Where it goes wrong |
| --- | --- | --- |
| **Index** | Documents are split into chunks and stored so they can be searched | Chunks too big/small; structure discarded |
| **Retrieve** | Find the chunks relevant to this question | **This is where almost all RAG failures live** |
| **Generate** | The model answers using those chunks | Hallucination when retrieval returned junk |

Note the middle row. A state-of-the-art model with bad retrieval gives bad answers, and no amount of prompt engineering fixes a passage that was never retrieved. **Retrieval is the engineering problem.** Everything in this repo is about that step.

New to any of these terms? **[docs/01-concepts.md](docs/01-concepts.md)** builds them up from zero: chunking, embeddings, top-k, and what "grounded" actually means.

---

## Why compare multiple RAG patterns

Naive RAG — embed the question, take the top 5 nearest chunks, stuff them in the prompt — is often good enough. On many of the questions in this repo it produces a correct, grounded answer. The interesting engineering question is not *"does naive RAG work?"* but *"on **which** questions does a simpler pattern hold up, and on which does a more sophisticated one earn its complexity?"*

That is what the six teaching questions and `arag compare` are for: to surface, on your own corpus, the scenarios where the choice of retrieval strategy actually changes the outcome. Below are five scenarios that tend to separate the patterns. None of them are guaranteed failures for naive RAG. All of them are worth comparing before you commit to a production design.

### 1. Semantic similarity is not always precision

Vector search compares meaning. That is a superpower for paraphrase and a liability for precision. "Accounts **without** a monthly fee" and "accounts **with** a monthly fee" embed almost identically. Negation, comparison, and quantity are often invisible to a similarity score, so patterns that add lexical or structured signals can pull ahead on this class of question.

### 2. Exact identifiers are hard on embeddings

Ask about product code `PLAT-RW-24`. To an embedding model that string is largely meaningless noise, it never learned it as a concept, so the vector points nowhere particularly useful. Meanwhile a keyword index finds it instantly and exactly.

Every enterprise corpus is full of these: SKUs, error codes, ticket numbers, regulation names, internal acronyms. **This alone is why "just use a vector database" is incomplete advice** — and why hybrid retrieval is worth comparing against pure vector on any corpus that contains identifiers.

### 3. Multi-step questions need more than one retrieval

"Compare the 12-month and 60-month CD, then compute the interest on $25,000" needs two lookups, a comparison, and arithmetic. A fixed pipeline gets exactly one retrieval and no arithmetic. It can still stitch together a plausible-looking answer, but this is exactly the shape of question where an agentic pattern that can call tools iteratively tends to earn its extra LLM calls.

### 4. Not everything belongs in a vector database

| Your data | The right tool | What happens if you embed it |
| --- | --- | --- |
| Prose, policies, docs | Vector search | ✅ correct |
| Rates, prices, inventory | SQL | Model may quote a stale row from last year |
| Exact codes and IDs | Keyword / BM25 | Easily missed |
| Entity relationships | Graph traversal | Multi-hop links lost |
| Anything computed | A calculator | Confident, wrong arithmetic |

Embedding a rates table and hoping is one of the most common, and most damaging, mistakes in production RAG, because when it goes wrong the failure is silent and plausible. Comparing patterns that can route to the right tool — vs. a pattern that only knows vector search — is the fastest way to see this on your own data.

### 5. Vector search always returns something

This is the one that matters most in regulated settings. Vector search **always** returns its top-k, relevance be damned. Ask about a topic your corpus has never heard of and you get the five least-irrelevant passages, which a helpful model can then weave into a fluent, confident answer with no basis in the sources.

In a bank, that is a compliance incident waiting to happen. `Q6` in this repo exists entirely to let you compare, side-by-side, how each pattern handles a question its corpus cannot actually answer.

---

## The four patterns

| # | Pattern | Retrieval strategy | LLM calls | Adaptive? |
| --- | --- | --- | --- | --- |
| **01** | [Naive RAG](src/arag/patterns/naive.py) | One vector search | 1 | No |
| **02** | [Query Rewriting](src/arag/patterns/rewriting.py) | LLM expands into N queries, fuse | 2 | Barely |
| **03** | [Hybrid RAG](src/arag/patterns/hybrid.py) | Vector **+** keyword, fused with RRF | 1 | No |
| **04** | [Agentic RAG](src/arag/patterns/agentic.py) | Model picks its own tools, iteratively | 2–7 | **Yes** |
| **05** | [Azure AI Search](src/arag/patterns/ai_search.py) | Managed agentic retrieval *(optional)* | 1 | Yes, server-side |

### The one idea that separates 01–03 from 04

In patterns 01–03 **you** decide the retrieval strategy, at design time, and every question gets the same treatment.

In pattern 04 **the model** decides, at run time, one step at a time, and can change its mind after seeing a result.

That is the entire distinction. Everything else such as the tools, the loop, the guardrails, is plumbing around that one shift in who holds the decision.

```
Naive RAG                          Agentic RAG
──────────                         ───────────
question                           question
   │                                  │
   ▼                                  ▼
[ vector search ]  ← always      ┌─► [ reason: what do I need? ]
   │                             │       │
   ▼                             │       ▼
[ generate ]                     │   [ act: call a tool ]
   │                             │       │
   ▼                             │       ▼
answer                           └── [ observe: is that enough? ]
                                         │ yes
                                         ▼
                                     answer
```

---

## Which one should you use?

```mermaid
flowchart TD
    A([New RAG project]) --> B{What kind of data<br/>answers your questions?}

    B -->|Structured only:<br/>tables, rates, inventory| SQL["Don't build RAG.<br/>Build a query interface.<br/>Add an LLM for NL→SQL if needed"]
    B -->|Unstructured prose| C{Do questions contain exact<br/>identifiers? SKUs, codes,<br/>error numbers, regulation names}
    B -->|Both prose AND structured| AG1{Does one question need<br/>facts from both at once?}

    C -->|No| D{Prototyping,<br/>or shipping?}
    C -->|Yes| H["**03 Hybrid RAG**<br/>vector + keyword + RRF<br/>_the production default_"]

    D -->|Prototype / spike| N["**01 Naive RAG**<br/>fastest to build<br/>often good enough"]
    D -->|Shipping to users| E{Do users phrase things<br/>differently from your docs?}

    E -->|Yes — jargon gap,<br/>vague questions| QR["**02 Query Rewriting**<br/>+1 LLM call, big recall win"]
    E -->|No — vocabulary matches| H

    AG1 -->|Yes| AG2{Does answering ever require<br/>computation, multiple<br/>dependent lookups, or<br/>calling another system?}
    AG1 -->|No — always one or<br/>the other, never both| H

    AG2 -->|Yes| AGENT["**04 Agentic RAG**<br/>ReAct loop with tools"]
    AG2 -->|No| H

    H --> M{Measure against a<br/>fixed question set.<br/>Is quality sufficient?}
    QR --> M
    N --> M
    M -->|Yes| SHIP([Ship it. Stop here.])
    M -->|No — retrieval is<br/>missing things| RR["Add reranking,<br/>tune chunking,<br/>fix the corpus"]
    M -->|No — questions need<br/>reasoning or tools| AGENT

    AGENT --> BUDGET{Is 3-6x cost and<br/>5-10x latency acceptable<br/>for these questions?}
    BUDGET -->|Yes| ROUTE
    BUDGET -->|No| ROUTE["**Route by question type.**<br/>Cheap pipeline for simple<br/>questions, agent only for<br/>the ones that need it"]

    ROUTE --> SHIP

    style SHIP fill:#1f6f43,color:#fff
    style SQL fill:#7a3b1e,color:#fff
    style AGENT fill:#1e4f7a,color:#fff
    style H fill:#1e4f7a,color:#fff
    style ROUTE fill:#5a4a1e,color:#fff
```

### The three rules this flowchart encodes

1. **Start simpler than you think you need.** The upgrade path is cheap; the cost of an over-engineered agent answering "what is the overdraft fee?" is permanent.

2. **Measure before you upgrade.** Every arrow out of "Is quality sufficient?" requires evidence. `arag eval` gives you that evidence. Without a fixed question set you are tuning by anecdote.

3. **Routing beats a single choice.** Real production systems rarely pick one pattern. They classify the question and send the 80% that are simple lookups down a cheap path, reserving the agent for the 20% that genuinely need it. That gets you agent-quality answers at close to naive-RAG economics.

### Cost of being wrong, in both directions

| | Too simple | Too complex |
| --- | --- | --- |
| **Symptom** | Confident wrong answers, missed retrievals | 8-second waits, 5x the bill |
| **Who notices** | Users, eventually, badly | Finance, immediately |
| **How to detect** | Groundedness scores, user reports | Latency p95, cost per query |
| **Severity** | High — silent and plausible | Moderate — visible and fixable |

Under-engineering fails quietly, which is why it is the more dangerous error. But over-engineering is real, and "we used an agent" is not a defence when a keyword search would have done.

The same decision in prose, with the tradeoffs spelled out per pattern: **[docs/04-choosing-a-pattern.md](docs/04-choosing-a-pattern.md)**.

---

## Reference architecture

```mermaid
flowchart LR
    subgraph Client["Your application"]
        CLI["arag CLI / notebook /<br/>your API"]
    end

    subgraph Identity["Microsoft Entra ID"]
        MI["Managed Identity<br/>or developer identity"]
    end

    subgraph AzureAI["Azure OpenAI in Azure AI Foundry"]
        EMB["text-embedding-3-small<br/>_vectors_"]
        CHAT["gpt-5.4-mini<br/>_reasoning + synthesis_"]
        CF["Content filters<br/>_prompt shields_"]
    end

    subgraph PG["Azure Database for PostgreSQL<br/>Flexible Server"]
        VEC[("chunks<br/>vector(1536) + tsvector")]
        REL[("products · rates<br/>fees · transactions")]
    end

    subgraph Obs["Azure Monitor"]
        AI["Application Insights<br/>_OTel GenAI spans_"]
    end

    OPT["Azure AI Search<br/>_knowledge base_<br/>(optional)"]

    CLI -->|"DefaultAzureCredential"| MI
    MI -.->|"token: ai.azure.com"| AzureAI
    MI -.->|"token: ossrdbms-aad"| PG

    CLI -->|"embed query"| EMB
    CLI -->|"cosine <=> · ts_rank_cd · RRF"| VEC
    CLI -->|"parameterised SQL"| REL
    CLI -->|"chat + tool calls"| CHAT
    CHAT --- CF
    CLI -.->|"spans, tokens, cost"| AI
    CLI -.->|"managed retrieval"| OPT

    style Identity fill:#2d2d5a,color:#fff
    style AzureAI fill:#1e4f7a,color:#fff
    style PG fill:#1f6f43,color:#fff
    style Obs fill:#5a4a1e,color:#fff
```

**Local development** swaps exactly one box: Azure Database for PostgreSQL becomes the `pgvector/pgvector:pg17` Docker container. Same engine, same extension, same SQL, one environment variable. Azure OpenAI is still Azure OpenAI — there is no local model fallback, because pretending your laptop model behaves like the production one teaches the wrong lessons.

Full component and sequence diagrams: **[docs/02-reference-architecture.md](docs/02-reference-architecture.md)** and **[docs/03-sequence-diagrams.md](docs/03-sequence-diagrams.md)**.

---

## Quickstart

### Prerequisites

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Docker (for local PostgreSQL)
- A Microsoft Foundry resource with a **chat** and an **embedding** deployment
- Azure CLI, logged in: `az login`

For an automated Azure setup, use [`infra/README.md`](infra/README.md). It deploys the Foundry project, models, PostgreSQL, monitoring, identity, networking rules, and RBAC into one resource group.

For the complete tested workflow—from authentication and deployment preview through custom questions and teardown—follow **[End-to-End Azure Deployment and Testing](docs/08-end-to-end-azure-testing.md)**.

### Running the project after provisioning

```bash
git clone <this repo> && cd rag-patterns-on-azure
uv sync --all-extras

cp .env.example .env
# edit .env: set AZURE_OPENAI_ENDPOINT and your deployment names

make setup          # starts Postgres, creates the schema, ingests the corpus
uv run arag doctor  # verifies every connection before you debug anything else
```

### See the difference

```bash
# The whole point of the repo: all four patterns, all six questions
uv run arag compare

# One question, one pattern — watch the agent think
uv run arag ask Q4 --pattern agentic
uv run arag ask Q4 --pattern naive     # ...and see how naive RAG handles the same question

# Score everything, write a report
uv run arag eval
```

### Or run a pattern directly

```bash
python patterns/01_naive_rag.py
python patterns/04_agentic_rag.py "How many overdraft fees did CUST-4471 pay in June?"
```

---

## The six teaching questions

The corpus is **Northwind Financial**, a fictional US bank: eight policy documents plus four relational tables. Every number in the prose matches the tables exactly. It is synthetic, and it is engineered.

| | Question | Naive | Rewrite | Hybrid | Agentic | The lesson |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **Q1** | What is the overdraft fee? | ✅ | ✅ | ✅ | ✅ | **Don't over-engineer.** One fact, one passage. The agent costs 4x more to reach the same answer. |
| **Q2** | Someone made a $500 charge on my debit card I didn't authorize — what do I do and by when? | ❌ | ✅ | ✅ | ✅ | **Vocabulary gap that survives strong embeddings.** Docs speak in *Regulation E* and *unauthorized electronic funds transfer*; users don't. Rewriting bridges it. |
| **Q3** | There's a $35 charge labeled `NSF-RTN` on my statement — what is that? | ❌ | ❌ | ✅ | ✅ | **Exact identifiers in a dense reference table.** The code only appears in a fee-code registry with no surrounding prose — the archetype hybrid was built for. |
| **Q4** | Should I lock $25k in a 5-year CD or do 12 months? Ballpark the earnings. | ❌ | ❌ | ❌ | ✅ | **Multi-hop + SQL + math.** Two current rates from the rates table, comparison, arithmetic. Naive quotes the stale printed table. |
| **Q5** | Pull up CUST-4471 — three overdrafts last month, are they in scope for a courtesy refund? | ❌ | ❌ | ❌ | ✅ | **Prose ⋈ rows + arithmetic.** Policy in a document, facts in a table. The shape of most enterprise questions. |
| **Q6** | Do you offer a Roth IRA or any retirement accounts? | ⚠️ | ⚠️ | ⚠️ | ✅ | **Plausible-adjacent out-of-corpus.** Similarity to checking/savings/CD passages is high enough to defeat a naive threshold. Only reasoning about product-category boundaries saves you. |

⚠️ = produces a confident, fabricated answer. That is worse than failing.

Two deliberate wrinkles worth noticing when you run it:

- **Q4 has an inverted yield curve.** The 12-month CD pays 4.60% and the 60-month pays 4.15%, so the intuitive answer ("longer term pays more") is wrong. A model reasoning from training data instead of the tables gets it backwards — which is exactly the behaviour we want to catch.
- **The rates table is a time series** with four effective dates. Any query that forgets to filter to the current date can quote a rate from 2025 and look entirely plausible doing it.

```bash
uv run arag questions   # see all six with full explanations
```

---

## Repository layout

```
├── README.md                     ← you are here
├── docs/
│   ├── 01-concepts.md            RAG from zero: chunks, embeddings, top-k, grounding
│   ├── 02-reference-architecture.md   component diagrams, Azure + local
│   ├── 03-sequence-diagrams.md   how each pattern executes, step by step
│   ├── 04-choosing-a-pattern.md  the decision flow in prose, with tradeoffs
│   ├── 05-azure-setup.md         provisioning, RBAC, pgvector on Azure
│   ├── 06-production-checklist.md what to harden before you ship
│   └── 07-agentic-rag-deep-dive.md ReAct anatomy, failure modes, DIY vs managed
│
├── src/arag/                     the shared library
│   ├── config.py                 validated settings, actionable errors
│   ├── azure_clients.py          Entra auth, retries, content filters, cost
│   ├── db.py                     psycopg3 pool, pgvector, local ⇄ Azure
│   ├── schema.sql                tables, indexes, and why there is no HNSW index
│   ├── ingest.py                 chunking, embedding, idempotent load
│   ├── retrieval/                vector · fulltext · hybrid · rewrite
│   ├── answer.py                 grounded synthesis, citations, abstention
│   ├── tools/                    the agent's toolset + the safety boundary
│   ├── agent.py                  the ReAct loop (~60 lines, no framework)
│   ├── patterns/                 the five patterns
│   ├── evaluation.py             deterministic checks + azure-ai-evaluation
│   └── data/                     the Northwind Financial corpus
│
├── patterns/                     runnable entry points: python patterns/01_*.py
├── notebooks/walkthrough.ipynb   the whole story, end to end
└── tests/                        pytest — no Azure calls required
```

**Reading order if you are new to this:** [`docs/01-concepts.md`](docs/01-concepts.md) → `src/arag/patterns/naive.py` → `src/arag/retrieval/vector.py` → `src/arag/retrieval/hybrid.py` → `src/arag/agent.py` → `src/arag/tools/definitions.py`.

Every module is written to be read top-to-bottom, with the *why* in the comments rather than the *what*.

---

## Production notes

This repo is a teaching tool, but it is built the way a production system should be. The following are implemented, not just discussed:

| Concern | How | Where |
| --- | --- | --- |
| **No secrets** | `DefaultAzureCredential` everywhere — `az login` locally, managed identity in Azure, zero code change | `azure_clients.py`, `db.py` |
| **Rate limits** | Honours `retry-after-ms`; jittered backoff to avoid thundering herd | `azure_clients.py` |
| **Content filters** | HTTP 400 `content_filter` *and* `finish_reason == "content_filter"` both handled | `azure_clients.py` |
| **SQL injection** | Server-side parameter binding only. **No free-form SQL tool exists** — the model picks from named queries | `tools/definitions.py` |
| **Code injection** | The calculator is an AST walk with an allow-list. `eval()` on model output is an RCE chain | `tools/calculator.py` |
| **Prompt injection** | Retrieved text is fenced and declared as data, never instructions | `answer.py`, `agent.py` |
| **Runaway agents** | Iteration cap, per-tool timeout, duplicate-call detection, forced conclusion on the last turn | `agent.py` |
| **Hallucination** | Similarity threshold before the model is called + explicit abstention protocol | `answer.py` |
| **Traceability** | Every claim carries a `[S1]` citation resolvable to a chunk | `answer.py` |
| **Observability** | OTel spans using **GenAI semantic conventions** → Application Insights, console fallback | `telemetry.py` |
| **Cost visibility** | Tokens and USD printed per query, per pattern | `telemetry.py` |
| **Idempotent ingest** | Content-hashed documents and cached embeddings — re-running is free | `ingest.py`, `cache.py` |

Full checklist, including what this repo deliberately leaves out: **[docs/06-production-checklist.md](docs/06-production-checklist.md)**.

---

## Documentation

The `docs/` folder carries the long-form material that would drown this README. Roughly in reading order:

| Doc | Read it when you want to |
| --- | --- |
| **[01-concepts.md](docs/01-concepts.md)** | Understand RAG from zero — chunks, embeddings, top-k, grounding |
| **[02-reference-architecture.md](docs/02-reference-architecture.md)** | See the components and how they wire up, on Azure and locally |
| **[03-sequence-diagrams.md](docs/03-sequence-diagrams.md)** | Trace how each pattern executes, call by call |
| **[04-choosing-a-pattern.md](docs/04-choosing-a-pattern.md)** | Pick a pattern with the tradeoffs argued in prose |
| **[05-azure-setup.md](docs/05-azure-setup.md)** | Provision Azure OpenAI, RBAC and pgvector |
| **[06-production-checklist.md](docs/06-production-checklist.md)** | Harden this before shipping it |
| **[07-agentic-rag-deep-dive.md](docs/07-agentic-rag-deep-dive.md)** | Go deeper on ReAct, tool schemas, failure modes, DIY vs managed |
| **[08-end-to-end-azure-testing.md](docs/08-end-to-end-azure-testing.md)** | Deploy the full Azure environment and test every pattern end to end |

---

## Further reading

- [Azure OpenAI documentation](https://learn.microsoft.com/azure/ai-foundry/openai/)
- [pgvector](https://github.com/pgvector/pgvector)
- [Azure AI Search agentic retrieval](https://learn.microsoft.com/azure/search/agentic-retrieval-overview)
- [Azure AI Evaluation SDK](https://learn.microsoft.com/azure/ai-foundry/how-to/develop/evaluate-sdk)

---

## License

MIT. The Northwind Financial corpus is entirely fictional, so every product, rate, policy and transaction is synthetic and bears no relationship to any real institution.
