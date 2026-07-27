# RAG Concepts from Zero

_Everything you need to understand retrieval-augmented generation before touching the code — explained with concrete examples from this repo's Northwind Financial corpus._

---

## What a retrieval system is actually doing

A language model knows what was in its training data. It does not know your internal policy documents, the rates you published last quarter, or the transaction your customer made yesterday. Retrieval-augmented generation (RAG) fixes this by fetching the relevant information and handing it to the model along with the question — an open-book exam rather than a closed one.

Three things must go right for RAG to work:

1. **Index** — your documents are processed and stored in a form that supports search.
2. **Retrieve** — when a question arrives, you find the passages most relevant to it.
3. **Generate** — you hand those passages to the model and ask it to answer from them.

The README table puts it well: almost all RAG failures live in step 2. A state-of-the-art model given wrong context gives wrong answers, and no amount of prompt engineering fixes a passage that was never retrieved in the first place.

---

## What an embedding actually is

An **embedding** is a list of floating-point numbers — a point in a high-dimensional space — that represents the *meaning* of a piece of text.

A concrete intuition: imagine you could plot every sentence in the English language on a 2D map, grouping sentences with similar meaning together. "The overdraft fee is $35" and "A $35 charge applies per overdraft item" would land very close to each other. "The purchase APR on the Platinum card is 19.99%" would land far away. An embedding model does the same thing, but in 1,536 dimensions instead of 2 (that is the size produced by `text-embedding-3-small`, this repo's default — see `EMBEDDING_DIMENSIONS=1536` in `.env.example`).

Training teaches the model to place semantically similar text near each other in that space. The geometry is what enables search: to find passages relevant to a question, embed the question, then look for passage embeddings nearby.

### Cosine distance and the `<=>` operator

Two vectors can be compared in several ways. The one used universally for embeddings is **cosine distance** — it measures the angle between two vectors rather than the straight-line distance between their endpoints.

Why angle and not distance? Because embedding magnitude carries no useful signal. A two-sentence chunk and a ten-sentence chunk about the same topic will have vectors pointing in roughly the same direction but at very different magnitudes. Cosine distance ignores that difference; Euclidean distance would be dominated by it.

Cosine distance ranges from 0 (identical direction) to 2 (perfectly opposite). In practice, passages that genuinely address the same topic score below about 0.5 in this corpus. The repo converts distance to **cosine similarity** (`1 - distance`) so that "higher is better", which is easier to reason about.

In PostgreSQL with pgvector, the `<=>` operator computes cosine distance:

```sql
-- Smaller is better: closest chunks to the query vector
ORDER BY c.embedding <=> %(query_vector)s
```

The retrieval code in `src/arag/retrieval/vector.py` then converts to similarity:

```sql
1 - (c.embedding <=> %(query_vector)s) AS similarity
```

The default minimum similarity threshold in `vector.py` is **0.22**. Below that the result is treated as "found nothing useful" and discarded before the model is called. Without this gate, every question gets an answer — because vector search always returns its top-k regardless of whether any of them are relevant — and questions about topics the corpus has never heard of get confident, fabricated responses. Q6 in this repo (a plausible-adjacent out-of-corpus question about retirement accounts) exists partly to demonstrate that failure mode — and also to show that the threshold alone is not enough when the out-of-corpus topic is conceptually near products the corpus does cover.

---

## Chunking: why we split, and how

A language model's context window is finite. Even if it were infinite, longer contexts empirically lead to worse quality — models lose track of information buried in the middle of a very long prompt. So instead of inserting an entire policy manual, we split documents into **chunks** and retrieve only the few that matter.

### The size tradeoff

**Too small** (e.g., 50 tokens per chunk):
Each chunk is precisely about one thing, which makes similarity search accurate — but a chunk that says only "this charge is $35 per item" contains no information about *which* charge. The model gets the number without the context needed to use it correctly.

**Too large** (e.g., 2,000 tokens per chunk):
The chunk contains ample context, but its embedding becomes an average of many topics, matching everything vaguely and nothing well. A chunk covering five different fee types will not score highest for any specific one.

This repo uses **350 tokens with 60 tokens of overlap** (configured in `config.py` as `chunk_size_tokens` and `chunk_overlap_tokens`). The overlap exists because a fact that happens to straddle a cut point — say, the first sentence of a paragraph that ends at a chunk boundary — would otherwise appear in neither chunk as a complete unit.

### Splitting on structure first

`ingest.py` splits documents on **markdown headings** before applying the token-based window. This respects the structure authors already imposed: a section titled "Overdraft Fees" is already a coherent unit, and splitting within it is better than cutting across heading boundaries arbitrarily.

After splitting on headings, the heading text is **prepended to every chunk it contains**:

```python
# From src/arag/ingest.py, Chunk.text_to_embed:
prefix = self.heading or ""
return f"{prefix}\n\n{self.content}".strip() if prefix else self.content
```

Without this, a chunk under "Overdraft Fees" that says only "this charge is $35 per item" embeds with no indication of what "this charge" refers to. Prepending the heading injects the topic signal directly into the vector. It is a cheap, high-leverage technique and one of the most commonly overlooked.

The qualified heading also anchors the chunk in the broader document: a section called "Eligibility" under several different documents becomes "Courtesy Refund Policy — Eligibility", which is far more useful as both a search target and a citation.

### Index-time and query-time flows

```mermaid
flowchart TD
    subgraph "Index time (arag ingest)"
        D[Markdown documents] --> P[Parse YAML front matter]
        P --> S[Split on headings]
        S --> C[Chunk: 350 tokens / 60 overlap]
        C --> E[Embed: heading + content]
        E --> DB[(PostgreSQL)]
        J[structured.json] --> DB
    end

    subgraph "Query time"
        Q[Question] --> QE[Embed question]
        QE --> VS[Vector search: <=>]
        VS --> T[Apply similarity threshold 0.22]
        T --> G[Generate grounded answer]
        G --> A[Answer with citations]
    end
```

---

## Top-k retrieval and why k is a tradeoff

The parameter `retrieval_top_k` (default: **5**, set in `config.py`) controls how many chunks go into the prompt.

Increasing k:
- Raises the chance of capturing the relevant passage if it was not in the first few results.
- Grows the prompt (more token cost, more latency, and a well-documented "lost in the middle" degradation where the model attends less to passages in the centre of a long context).

Decreasing k:
- Keeps the prompt tight and cheap.
- Risks missing a relevant passage that ranked 6th or 7th.

In practice, k=5 is a reasonable default for a corpus this size. For a much larger or more heterogeneous corpus, k might go up to 10–20, but the quality benefit should always be measured rather than assumed.

---

## Grounding, citations, and abstention

**Grounding** means every factual claim in the answer is traceable to a specific retrieved passage. It is not a stylistic concern — it is the practical mechanism for catching hallucination. If the model makes a claim without a citation, that claim is unverifiable and suspicious.

In `answer.py`, the synthesis prompt instructs the model to mark every factual claim with a numbered source reference (`[S1]`, `[S2]`, etc.), quote figures exactly as written in the source, and refuse to use outside knowledge. The `Answer` dataclass tracks which source indices were actually cited, and `is_grounded` returns `False` if a non-abstaining answer contains no citations at all.

**Abstention** is the other half of the same concern. Vector search always returns k results. Ask about a topic absent from the corpus — say, retirement accounts in a bank whose docs only cover checking, savings and CDs — and you still get five passages about *adjacent* banking topics that happen to have the lowest cosine distance to your query. A helpful model will then synthesise a confident, fluent, entirely invented answer from them.

The repo defends against this in two layers:

1. **Before the model**: if no result exceeds the similarity threshold of 0.22, `synthesize()` returns a canned "nothing found" answer without ever calling the model.
2. **In the prompt**: the model is explicitly told that `INSUFFICIENT_CONTEXT:` followed by a one-sentence explanation is a correct and required response when sources do not cover the question.

The `ABSTAIN_MARKER = "INSUFFICIENT_CONTEXT"` constant in `answer.py` is what both the synthesiser and the agent loop check to classify a response as an abstention.

---

## The vocabulary gap

Embeddings work by comparing meaning. They fail when the user's vocabulary and the corpus's vocabulary are so different that their embeddings do not end up near each other — even if they refer to the same thing.

The clearest example in this corpus is Q2: a user asks "someone made a $500 charge on my debit card at a gas station in another state — I've never been there. What do I need to do and by when?" The relevant policy (`card-disputes.md`) speaks exclusively in regulatory register — "Regulation E", "unauthorized electronic funds transfer", "cardholder liability", "error resolution rights", "provisional credit". The everyday phrase and the formal phrase mean the same thing but share no significant words, and their embeddings can be far enough apart that the passage carrying the reporting deadlines and liability tiers ranks below the more generic "how to initiate a dispute" section.

The fix in Pattern 02 (query rewriting) is to run one small LLM call before retrieval that expands the original question into several versions spanning everyday and domain vocabulary:

```
"someone made a charge on my card I didn't authorize"
  -> "unauthorized debit card transaction dispute deadline"
  -> "Regulation E unauthorized electronic funds transfer liability limits"
  -> "cardholder error resolution rights provisional credit"
```

Searching all three and fusing the results with RRF dramatically improves recall for vocabulary-gap questions. The implementation is in `src/arag/retrieval/rewrite.py`.

---

## Glossary

| Term | Definition |
|---|---|
| **Embedding** | A list of floats representing the meaning of a piece of text. Similar text produces vectors with a small cosine distance between them. |
| **Chunk** | A passage of text extracted from a document, sized to balance semantic coherence (enough context) against embedding precision (not too much averaging). |
| **Top-k** | The number of nearest chunks returned by a single retrieval call. Higher k improves recall at the cost of prompt size and model quality. |
| **Cosine distance** | The angle between two vectors, ranging 0–2. Measures directional similarity regardless of magnitude. pgvector's `<=>` operator. |
| **ANN** | Approximate nearest neighbour — a class of index algorithms (HNSW, IVFFlat) that trade a small recall loss for much faster search. Not used in this repo because the corpus is small enough for exact search. |
| **HNSW** | Hierarchical Navigable Small World — an ANN index type. Better recall and query latency than IVFFlat; slower to build, higher memory. The default choice for production. |
| **IVFFlat** | Inverted File with Flat Quantisation — another ANN index type. Cheaper to build and lighter on memory than HNSW; lower recall. `lists ≈ rows/1000` is the tuning rule. Must be built on a populated table. |
| **BM25** | Best Match 25 — the standard lexical ranking function. Available on self-hosted Postgres via the ParadeDB `pg_search` extension, but not on Azure Flexible Server; this repo uses `ts_rank_cd` instead. |
| **tsvector** | PostgreSQL's built-in text search type. Stores a sorted list of normalised lexemes with position information; supports the `@@` "matches" operator and `ts_rank_cd` scoring. |
| **RRF** | Reciprocal Rank Fusion — a score-free method for combining ranked lists from multiple retrievers. Only rank matters, not score magnitude, making it robust across differently-scaled systems. |
| **ReAct** | Reason + Act — the agent loop pattern: reason about what information is needed, call a tool to get it, observe the result, repeat. Implemented in `src/arag/agent.py`. |
| **Tool calling** | The mechanism by which an LLM requests a function call. The model outputs a structured request; your code decides whether to honour it and executes it. The model never executes anything directly. |
| **Grounding** | The property of an answer where every factual claim is traceable to a retrieved source and cited accordingly. |
| **Hallucination** | A model producing a confident, plausible-sounding claim that is not supported by its sources — or that is simply false. Grounding and abstention are the main defences. |
| **Abstention** | The agent or synthesiser declining to answer because no adequate information was found, rather than fabricating one. Implemented via the `INSUFFICIENT_CONTEXT` marker in `answer.py`. |
| **Reranking** | A second-pass scoring step, typically using a cross-encoder model, that re-orders an initial retrieval list for higher precision. Not implemented in this repo (see `docs/04-choosing-a-pattern.md` for when to add it). |
| **Context window** | The maximum number of tokens an LLM can process in a single call. RAG is partly a strategy for keeping relevant information within this limit. |

---

**Next:** [02 — Reference Architecture](02-reference-architecture.md)
