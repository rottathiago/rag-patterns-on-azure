# Reference Architecture

_Component diagrams and deployment guidance for the Azure production and local development topologies this repo supports._

---

## Azure production architecture

```mermaid
flowchart LR
    subgraph Identity["Microsoft Entra ID"]
        MI["Managed Identity<br/>(or developer identity<br/>via az login)"]
    end

    subgraph AppLayer["Application / compute"]
        CLI["arag CLI<br/>notebook / API"]
    end

    subgraph AzureAI["Azure OpenAI — Azure AI Foundry"]
        EMB["text-embedding-3-small<br/>1536 dims"]
        CHAT["gpt-4.1-mini<br/>chat + tool calls"]
        CF["Content filters<br/>prompt shields"]
    end

    subgraph PG["Azure Database for PostgreSQL Flexible Server"]
        EXT["extension: vector 0.8.2"]
        VEC[("chunks<br/>vector + tsvector")]
        REL[("products · rates<br/>fees · transactions")]
    end

    subgraph Monitor["Azure Monitor"]
        AI["Application Insights<br/>GenAI OTel spans"]
    end

    KV["Azure Key Vault<br/>(no secrets in code)"]
    SRCH["Azure AI Search<br/>knowledge base<br/>(optional — pattern 05)"]

    CLI -->|"DefaultAzureCredential"| MI
    MI -.->|"token scope:<br/>ai.azure.com/.default"| AzureAI
    MI -.->|"token scope:<br/>ossrdbms-aad<br/>.database.windows.net"| PG
    MI -.->|"token"| SRCH

    CLI -->|"embed query"| EMB
    CLI -->|"cosine <=> / ts_rank_cd / RRF"| VEC
    CLI -->|"parameterised SQL"| REL
    CLI -->|"chat + strict tool calls"| CHAT
    CHAT --- CF
    CLI -.->|"OTel spans"| AI

    CLI -.->|"no secrets stored"| KV

    style Identity fill:#2d2d5a,color:#fff
    style AzureAI fill:#1e4f7a,color:#fff
    style PG fill:#1f6f43,color:#fff
    style Monitor fill:#5a4a1e,color:#fff
```

### What each arrow means

| Arrow | Mechanism |
|---|---|
| `DefaultAzureCredential → MI` | `azure-identity` inspects the execution environment (az login, managed identity, workload identity) and returns the right credential. Zero code change between local and Azure. |
| `token: ai.azure.com/.default` | Azure OpenAI on the v1 API surface uses this Entra scope. The `get_bearer_token_provider` function in `azure_clients.py` refreshes the token transparently before it expires. |
| `token: ossrdbms-aad` | PostgreSQL on Azure accepts an Entra access token as the password. Fetched by `_entra_password()` in `db.py` using the `ossrdbms-aad.database.windows.net/.default` scope. |
| `cosine <=> / ts_rank_cd / RRF` | Both the vector and full-text sides of the hybrid query run in a single SQL statement with two CTEs and a FULL OUTER JOIN — one round trip. |
| `parameterised SQL` | All structured queries use psycopg3 server-side parameter binding. There is no free-form SQL tool available to the model. |
| `OTel spans` | `telemetry.py` emits spans using the OpenTelemetry GenAI semantic conventions (`gen_ai.*`). With `APPLICATIONINSIGHTS_CONNECTION_STRING` set, they go to Application Insights; otherwise they go to the console. |

---

## Local development architecture

```mermaid
flowchart LR
    subgraph Dev["Developer machine"]
        CLI["arag CLI / notebook"]
        AZ["az login<br/>(developer identity)"]
    end

    subgraph Docker["Docker (localhost:5432)"]
        PG["pgvector/pgvector:pg17<br/>Same engine, same extension,<br/>same SQL as Azure"]
    end

    subgraph AzureAI["Azure OpenAI (remote)"]
        EMB["text-embedding-3-small"]
        CHAT["gpt-4.1-mini"]
    end

    CONSOLE["Console span exporter<br/>(no Application Insights needed)"]

    CLI -->|"password auth<br/>PG_PASSWORD=arag_local_dev_only"| PG
    CLI -->|"DefaultAzureCredential<br/>resolves az login"| AzureAI
    CLI -.->|"OTEL_TRACE_CONSOLE=1"| CONSOLE
    AZ -.->|"credential"| CLI

    style Docker fill:#1f6f43,color:#fff
    style AzureAI fill:#1e4f7a,color:#fff
```

**The only thing that changes** between local and Azure is the PostgreSQL box. The `.env` switch is `PG_TARGET=local` (Docker, password) vs `PG_TARGET=azure` (Azure Flexible Server, Entra token). `db.py` encapsulates this entirely: callers see a `ConnectionPool` either way.

Azure OpenAI is **always** the real service. There is no local model fallback. Using a different model locally than in production teaches incorrect intuitions about latency, token cost, and behaviour.

---

## Data and indexing pipeline

```mermaid
flowchart TD
    MD["src/arag/data/documents/*.md<br/>8 markdown files with YAML front matter"]
    JSON["src/arag/data/structured.json<br/>products · rates · fees · transactions"]

    MD --> PARSE["parse_document()<br/>ingest.py: extract YAML metadata + body"]
    PARSE --> SPLIT["split_sections()<br/>split on markdown headings"]
    SPLIT --> CHUNK["chunk_text()<br/>350 tokens / 60 overlap<br/>snapped to sentence boundaries"]
    CHUNK --> PREFIX["Chunk.text_to_embed<br/>prepend heading to content"]
    PREFIX --> EMBED["embed() — azure_clients.py<br/>batches of 64, cached by SHA-256"]
    EMBED --> UPSERT["INSERT INTO chunks<br/>tsvector GENERATED ALWAYS AS ..."]

    JSON --> LOAD["ingest_structured()<br/>DELETE + INSERT for products/rates/fees/txns"]
    LOAD --> REL[("products · rates · fees · transactions")]

    UPSERT --> VEC[("chunks.embedding vector(1536)<br/>chunks.content_tsv tsvector")]
```

The embedding cache (`cache.py`) stores each vector in `.arag_cache/` keyed by SHA-256 of `(model, dimensions, text)`. Re-running `arag ingest` on an unchanged corpus costs zero API calls. The cache invalidates automatically when you change the model or dimension, because the key changes.

The `tsvector` column `content_tsv` is `GENERATED ALWAYS AS ... STORED` in `schema.sql`: PostgreSQL maintains it whenever `heading` or `content` changes. It is impossible for the search index to drift out of sync with the text. The heading is weighted 'A' (higher importance in `ts_rank_cd` scoring) and body text is weighted 'B'.

---

## Azure resources

| Resource | Purpose | Recommended tier | RBAC role required |
|---|---|---|---|
| **Azure OpenAI** (in AI Foundry) | Chat completions (`gpt-4.1-mini`) and embeddings (`text-embedding-3-small`) | Standard S0 for pay-as-you-go; PTU for predictable latency at scale | **Cognitive Services OpenAI User** on the resource |
| **Azure Database for PostgreSQL Flexible Server** | pgvector storage, full-text search, relational tables | General Purpose — at least 2 vCores for connection throughput; at least 64 GB storage for larger corpora | **PostgreSQL Flexible Server Authentication User** (Entra) + database-level role |
| **Application Insights** | OTel GenAI spans, Agents (Preview) view, cost and latency dashboards | Classic or workspace-based | **Monitoring Metrics Publisher** on the workspace |
| **Azure Key Vault** | Secrets management — no secrets are actually in this repo, but document that this is where you'd put the connection string if you were not using Entra | Standard | **Key Vault Secrets User** |
| **Azure AI Search** (optional) | Managed knowledge base for pattern 05 — agentic retrieval server-side | **Basic or higher** (required for managed identity) | **Search Index Data Reader** + **Search Service Contributor** |
| **Azure Virtual Network / Private Endpoints** | Isolate PostgreSQL and AI Search from the public internet | Included | Network Contributor (for VNet integration) |

---

## Networking and isolation

**Private endpoints** eliminate the public internet exposure for PostgreSQL and Azure AI Search. Once a private endpoint is created, disable public network access on both resources.

For compute that runs in Azure (App Service, AKS, Container Apps), use **VNet integration** so outbound connections to PostgreSQL route over the private address space. The connection string does not change — only the network path.

**SSL/TLS**: always set `PG_SSLMODE=require` for Azure PostgreSQL. The local Docker container defaults to `prefer` (acceptable for local dev; never for production).

**Firewall rules**: during initial setup you may need a temporary "allow my IP" rule on PostgreSQL to run `arag init-db` and `arag ingest`. Remove this rule once private endpoints are in place.

---

## Scaling notes

### When to add an ANN index

`schema.sql` deliberately has no vector index. The comment explains why: for a corpus of a few hundred chunks, exact search is both faster and perfectly accurate. Approximate indexes (HNSW, IVFFlat) trade recall for speed; below roughly 10,000–50,000 rows you are paying the recall cost to save milliseconds.

When your corpus grows:

```sql
-- HNSW: better recall and latency, slower build (~minutes for 1M rows), more memory.
-- Default choice once you need an index.
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);

-- IVFFlat: cheaper to build, lower memory. lists ≈ rows/1000.
-- Must be built on populated data.
CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

For very large corpora (above ~1M rows) or high embedding dimensions, Azure's `pg_diskann` extension (`pg_diskann` v0.6.4+) has better memory economics than HNSW. It is available on Azure Flexible Server but not in the local Docker image.

### Connection pool sizing

`db.py` uses `min_size=1, max_size=5`. For a single-user teaching tool this is fine. In production:

- PostgreSQL Flexible Server limits connections per vCore; the default `max_connections` is typically 100–200.
- Each application instance has its own pool. At 5 instances × pool size 5 you use 25 connections.
- PgBouncer at the `transaction` pooling mode lets many application connections share far fewer server connections. Azure has a preview-stage managed PgBouncer integration.

### Azure OpenAI: PTU vs pay-as-you-go

Pay-as-you-go (PAYG) is the right choice for development and for workloads with spiky or unpredictable volume. Provisioned Throughput Units (PTU) give you a reserved tokens-per-minute capacity with lower latency variance — worth the economics for production workloads with predictable sustained load.

The retry loop in `azure_clients.py` honours `retry-after-ms` to avoid thundering-herd behaviour when you exceed PAYG quota. Under PTU you still need the retry loop for transient 5xx errors.

---

## Swapping the storage back end

### Azure AI Search instead of PostgreSQL

Azure AI Search stores documents, handles chunking (optionally), and provides its own semantic ranker. The trade-off:

| | PostgreSQL + pgvector | Azure AI Search |
|---|---|---|
| Structured queries | Full SQL — the rates and transactions tables are a first-class feature | No relational capability |
| Full-text ranking | `ts_rank_cd` — good, not BM25 | Semantic ranker (L2 model) — better ranking quality |
| Knowledge bases | Roll your own agent loop (pattern 04) | Managed agentic retrieval (pattern 05) |
| Operational model | You manage schema, indexes, upgrades | Fully managed |
| Cost | Postgres + compute | Per-query + semantic ranker units |

The repository is designed to make this swap visible rather than hide it. Pattern 05 (`ai_search.py`) shows that the client changes but the synthesis step (`synthesize()`) does not.

### Cosmos DB (NoSQL or MongoDB API) instead of PostgreSQL

Cosmos DB for NoSQL supports vector search via DiskANN. You would lose the relational tables and with them the ability to join structured data in the same query — which means Q4 and Q5 would require separate service calls. For pure document Q&A it is viable; for mixed prose + structured data, PostgreSQL's combination of `pgvector` + full SQL is the better fit.

---

**Next:** [03 — Sequence Diagrams](03-sequence-diagrams.md)
