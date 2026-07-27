# Sequence Diagrams

_One sequence diagram per pattern, followed by a prose walkthrough using actual function names and file paths. The most important diagram is [Pattern 04 Agentic RAG](#pattern-04-agentic-rag)._

---

## Pattern 01 — Naive RAG

```mermaid
sequenceDiagram
    participant U as CLI / caller
    participant V as retrieval/vector.py
    participant OAI as Azure OpenAI
    participant PG as PostgreSQL

    U->>OAI: embed(question)
    OAI-->>U: query_vector[1536]

    U->>PG: SELECT ... ORDER BY embedding <=> query_vector LIMIT 5
    PG-->>U: rows (chunk_id, content, similarity)

    note over U: filter: similarity >= 0.22<br/>if nothing passes → return NO_RESULTS_ANSWER

    U->>OAI: chat(system + SOURCES + question, temperature=0)
    OAI-->>U: answer text (with [S1] citations or INSUFFICIENT_CONTEXT)
```

**Walkthrough.** `patterns/naive.py` calls `vector.search(question)`, which calls `azure_clients.embed_one()` to get the 1,536-dimension query vector, then issues the SQL in `retrieval/vector.py` using pgvector's `<=>` cosine-distance operator. Rows below the `DEFAULT_MIN_SIMILARITY` of 0.22 are filtered out in Python. If nothing survives, `answer.synthesize()` in `answer.py` returns `NO_RESULTS_ANSWER` without calling the model at all. Otherwise it constructs a prompt from `SYSTEM_PROMPT` + numbered `SOURCES` block + `QUESTION:` and calls `azure_clients.chat()` at temperature 0.0.

---

## Pattern 02 — Query Rewriting

```mermaid
sequenceDiagram
    participant U as CLI / caller
    participant RW as retrieval/rewrite.py
    participant V as retrieval/vector.py
    participant OAI as Azure OpenAI
    participant PG as PostgreSQL

    U->>OAI: responses.create(rewrite prompt, max_output_tokens=500)
    OAI-->>U: JSON {"queries": ["q1", "q2", "q3"]}

    note over U: original question always included<br/>fall back to original on parse failure

    loop for each query (original + rewrites)
        U->>OAI: embed(query_i)
        OAI-->>U: vector_i
        U->>PG: vector search with vector_i, LIMIT 10, no threshold
        PG-->>U: ranked list of chunk ids
    end

    note over U: Reciprocal Rank Fusion<br/>score = Σ 1 / (60 + rank_in_list_i)<br/>top-5 fused results

    U->>OAI: chat(system + SOURCES + question, temperature=0)
    OAI-->>U: grounded answer
```

**Walkthrough.** `retrieval/rewrite.py:rewrite()` makes a single chat call using `_REWRITE_SYSTEM` as the system prompt. The model returns JSON with three queries. The original question is always prepended to the list, and `_extract_json()` gracefully handles a model that wraps its JSON in a markdown code fence. Each query is searched independently by `vector.search()` with `min_similarity=0.0` — absolute similarity scores are not comparable across differently phrased queries, so the threshold is bypassed. The ranked chunk IDs from all searches feed into `reciprocal_rank_fusion()` (imported from `hybrid.py`), which uses rank only, not score magnitude. The top-k fused results go to `answer.synthesize()`.

The extra round trip is roughly 300ms and a fraction of a cent per question. This is the smallest meaningful upgrade over naive RAG for vocabulary-gap questions.

---

## Pattern 03 — Hybrid RAG

```mermaid
sequenceDiagram
    participant U as CLI / caller
    participant H as retrieval/hybrid.py
    participant OAI as Azure OpenAI
    participant PG as PostgreSQL

    U->>OAI: embed(question)
    OAI-->>U: query_vector[1536]

    U->>PG: hybrid SQL (two CTEs + FULL OUTER JOIN + RRF, LIMIT 40 each side)
    note over PG: CTE 1: ORDER BY embedding <=> query_vector<br/>CTE 2: WHERE content_tsv @@ websearch_to_tsquery<br/>FULL OUTER JOIN on chunk id<br/>RRF: 1/(60+v_rank) + 1/(60+t_rank)
    PG-->>U: top-5 chunks by rrf_score

    U->>OAI: chat(system + SOURCES + question, temperature=0)
    OAI-->>U: grounded answer
```

**Walkthrough.** `retrieval/hybrid.py:search()` makes one embedding call and one SQL call. The SQL in `_HYBRID_SQL` runs two CTEs: `vector_ranked` orders by `<=>` and `text_ranked` filters on `content_tsv @@ websearch_to_tsquery('english', ...)` and orders by `ts_rank_cd`. Both CTEs fetch the top 40 candidates (`CANDIDATE_DEPTH = 40`). The `fused` CTE joins them with a `FULL OUTER JOIN` — critical, because an `INNER JOIN` would silently discard every chunk that keyword search found but vector search missed. RRF scoring uses `RRF_K = 60`. The entire retrieval is one database round trip.

The `text_rank` and `vector_rank` columns are returned to the caller and are shown in the CLI trace so learners can see whether each chunk was found by one ranker, the other, or both — the moment hybrid search becomes intuitive.

---

## Pattern 04 — Agentic RAG

This is the most important diagram in the repository. It shows a realistic multi-step trace for Q5, phrased as an ops-user resolving a customer question: "Pull up CUST-4471 — they got hit with overdraft fees three days in a row last month. How many, how much total, and are they in scope for a courtesy refund?"

```mermaid
sequenceDiagram
    participant U as CLI / caller
    participant A as agent.py:run_agent
    participant OAI as Azure OpenAI
    participant T as tools/__init__.py:dispatch
    participant DB as PostgreSQL

    U->>A: run_agent(question)
    A->>OAI: chat([system, user], tools=REGISTRY.schemas())
    note over OAI: Iteration 1: reason<br/>→ need overdraft policy AND customer transactions

    OAI-->>A: tool_calls: [search_policies("courtesy refund eligibility overdraft"),<br/>query_transactions("CUST-4471", "2026-06-01", "2026-06-30", "fee")]

    A->>A: append assistant message with tool_calls to messages
    note over A: REQUIRED: assistant msg must precede tool msgs<br/>omitting it causes API 400

    A->>T: dispatch("search_policies", {query: "courtesy refund eligibility overdraft"})
    T->>DB: hybrid.search(query, top_k=4)
    DB-->>T: 4 passages from overdraft-policy.md
    T-->>A: formatted passages

    A->>T: dispatch("query_transactions", {customer_id: ..., start_date: ..., end_date: ..., category: "fee"})
    T->>DB: SELECT ... WHERE customer_id = 'CUST-4471' AND posted_date BETWEEN ...
    DB-->>T: 3 fee rows for June 2026
    T-->>A: "3 transaction(s) for CUST-4471 … TOTAL $105.00"

    A->>OAI: chat(messages + 2 tool results, tools=REGISTRY.schemas())
    note over OAI: Iteration 2: observe<br/>→ policy says up to 3 fees eligible<br/>→ need to confirm total = 3 × $35

    OAI-->>A: tool_calls: [calculate("35 * 3")]

    A->>T: dispatch("calculate", {expression: "35 * 3"})
    T-->>A: "35 * 3 = 105"

    A->>OAI: chat(messages + calculate result, tools=REGISTRY.schemas())
    note over OAI: Iteration 3: synthesise<br/>→ have policy + transactions + total<br/>→ produce final answer

    OAI-->>A: content: "CUST-4471 was charged 3 overdraft fees in June 2026…"
    A-->>U: AgentResult(answer, steps, usage, sources)
```

**Walkthrough.** `agent.py:run_agent()` initialises the message list with the system prompt from `SYSTEM_PROMPT` and the user question. On each iteration it calls `azure_clients.chat()` with the current message history and the tool schemas from `tools.REGISTRY.schemas()`. The `strict: True` flag on every schema means the model cannot hallucinate parameter names.

When `reply.wants_tools` is `True`, the loop appends `reply.message.model_dump(exclude_none=True)` to the message list *before* the tool result messages. This ordering is a hard API requirement: every `tool` role message must follow the `assistant` message that requested it.

Each tool call passes through `tools.dispatch()`, which enforces a 20-second timeout (configurable via `AGENT_TOOL_TIMEOUT_SECONDS`), checks for unexpected arguments, and converts any exception into text the model can read and recover from. Errors are never re-raised; they become tool output.

Duplicate-call detection uses a `seen_calls: set[str]` keyed by `f"{name}:{json.dumps(arguments, sort_keys=True)}"`. If the model attempts to call the same tool with the same arguments a second time, it receives an explicit message telling it to try different arguments or answer with what it has. These tools are deterministic — repeating a call adds no information.

On the last permitted iteration (`AGENT_MAX_ITERATIONS = 6`), the loop withholds the tool schemas entirely. The model then has no choice but to produce a final answer from whatever it has gathered, which is far better than an empty termination.

---

## Pattern 05 — Azure AI Search

```mermaid
sequenceDiagram
    participant U as CLI / caller
    participant P as patterns/ai_search.py
    participant SRCH as Azure AI Search
    participant OAI as Azure OpenAI

    U->>P: run(question)
    note over P: check AZURE_SEARCH_ENDPOINT set

    P->>SRCH: KnowledgeBaseRetrievalClient.retrieve(<br/>  intents=[KnowledgeRetrievalSemanticIntent(search=question)]<br/>)
    note over SRCH: Server-side:<br/>query decomposition into sub-queries<br/>parallel fan-out over index<br/>semantic ranker (L2 model) re-ranks<br/>returns cited passages

    SRCH-->>P: response.response[...].content[...].text

    P->>OAI: synthesize(question, results)
    OAI-->>U: grounded answer
```

**Walkthrough.** `patterns/ai_search.py:_retrieve()` creates a `KnowledgeBaseRetrievalClient` using `DefaultAzureCredential`. The `KnowledgeBaseRetrievalRequest` carries an `intents` list with a single `KnowledgeRetrievalSemanticIntent`. Azure AI Search decomposes that intent into sub-queries internally (the server-side equivalent of patterns 02 and 04's explicit planning), fans out over the index in parallel, and applies a semantic ranker — an L2 cross-encoder model that re-scores passages for relevance. The results are normalised to `SearchResult` objects and passed to the shared `answer.synthesize()` function, so the generation step is identical to every other pattern.

The `retrieve()` API is GA at version `2026-04-01`. The knowledge-base name is configured in `.env` as `AZURE_SEARCH_KNOWLEDGE_BASE=northwind-kb`.

---

## Pattern comparison

| | Naive RAG | Query Rewriting | Hybrid RAG | Agentic RAG | Azure AI Search |
|---|:---:|:---:|:---:|:---:|:---:|
| **LLM calls** | 1 | 2 | 1 | 2–7 | 1 |
| **Embedding calls** | 1 | N (3–4) | 1 | 1 per `search_policies` call | 0 (server-side) |
| **DB round trips** | 1 | N | 1 | 1 per SQL tool | 0 (managed) |
| **External service calls** | 1+1 | 2+N | 1+1 | 2–7 + tools | 1+1 |
| **Typical latency** | 0.5–1.5s | 1.5–3s | 0.8–2s | 3–10s | 1–4s |
| **Relative cost** | 1× | ~2× | ~1.1× | 3–6× | varies |
| **Adaptive?** | No | Barely | No | Yes | Yes (server-side) |

Latency figures are rough estimates for this corpus on Azure in the same region. They will vary with model version, quota tier, and corpus size. Measure against your own baseline — the `arag eval` command gives you the real numbers.

---

**Next:** [04 — Choosing a Pattern](04-choosing-a-pattern.md)
