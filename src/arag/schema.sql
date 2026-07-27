-- ═══════════════════════════════════════════════════════════════════════════
--  Northwind Financial — schema
--
--  Runs unchanged on the local pgvector Docker image and on Azure Database for
--  PostgreSQL Flexible Server.
--
--  `{{EMBEDDING_DIMENSIONS}}` is substituted by src/arag/db.py from your
--  configured embedding model, because a pgvector column must declare its
--  dimension up front and the two must agree.
-- ═══════════════════════════════════════════════════════════════════════════

-- The extension is named `vector`, not `pgvector`. On Azure you must first
-- allow-list it in the `azure.extensions` server parameter, otherwise this
-- statement fails with a permissions error. See docs/05-azure-setup.md.
CREATE EXTENSION IF NOT EXISTS vector;


-- ── Unstructured side: documents and their chunks ──────────────────────────

CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    category        text NOT NULL,
    effective_date  date,
    version         text,
    source_path     text NOT NULL,
    -- Hash of the raw file. Ingestion compares this to decide whether a
    -- document actually changed, so re-running `arag ingest` is cheap and safe.
    content_hash    text NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id              bigserial PRIMARY KEY,
    doc_id          text NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index     int  NOT NULL,
    heading         text,
    content         text NOT NULL,
    token_count     int  NOT NULL,

    -- The semantic half of retrieval.
    embedding       vector({{EMBEDDING_DIMENSIONS}}) NOT NULL,

    -- The lexical half. A GENERATED column means Postgres maintains it for us:
    -- there is no way for the search index to drift out of sync with the text.
    --
    -- `setweight` lets ts_rank_cd score a match in a heading ('A') higher than
    -- a match in body text ('B') — a cheap, very effective relevance signal.
    content_tsv     tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
                        setweight(to_tsvector('english', content), 'B')
                    ) STORED,

    UNIQUE (doc_id, chunk_index)
);

-- GIN is the right index for full-text search: it maps each lexeme to the rows
-- containing it, which is exactly the lookup `@@` performs.
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (content_tsv);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

-- NOTE ON VECTOR INDEXES — this is a teaching point, please read.
--
-- There is deliberately NO index on `embedding` here.
--
-- pgvector performs an exact scan by default, which for a corpus of this size
-- (a few hundred chunks) is both faster and perfectly accurate. Approximate
-- indexes (HNSW, IVFFlat) trade recall for speed; below roughly 10k-50k rows
-- you are paying that recall cost to save microseconds.
--
-- When your corpus grows, add ONE of:
--
--   -- HNSW: best recall/latency, slower to build, more memory. Default choice.
--   CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
--
--   -- IVFFlat: much cheaper to build and lighter on memory, lower recall.
--   -- `lists` should be about rows/1000. Must be built on populated data.
--   CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
--
-- Beyond ~1M rows, or with very high dimensions, Azure's `pg_diskann`
-- extension has better memory economics than HNSW.
--
-- Measure first. "Add an ANN index" is the most commonly cargo-culted step in
-- RAG, and on a small corpus it makes results worse for no benefit.


-- ── Structured side: what the agent's SQL tools query ──────────────────────
--
-- This is the half that vector search handles badly. "What is the current
-- 60-month CD rate?" is a filtered lookup over a time series, not a similarity
-- problem. Embedding a rates table and hoping for the best is how RAG systems
-- end up confidently quoting last year's numbers.

CREATE TABLE IF NOT EXISTS products (
    product_code        text PRIMARY KEY,
    name                text NOT NULL,
    category            text NOT NULL,
    description         text,
    annual_fee          numeric(10, 2),
    min_opening_deposit numeric(12, 2),
    min_balance         numeric(12, 2),
    term_months         int,
    is_active           boolean NOT NULL DEFAULT true
);

CREATE TABLE IF NOT EXISTS rates (
    id             bigserial PRIMARY KEY,
    product_code   text NOT NULL REFERENCES products(product_code) ON DELETE CASCADE,
    term_months    int,
    apr            numeric(6, 3) NOT NULL,
    rate_type      text NOT NULL,          -- apy | purchase_apr | fixed_apr ...
    effective_date date NOT NULL,
    credit_tier    text,                   -- excellent | good | fair | NULL
    UNIQUE (product_code, rate_type, effective_date, credit_tier)
);

CREATE INDEX IF NOT EXISTS rates_lookup_idx
    ON rates (product_code, effective_date DESC);

CREATE TABLE IF NOT EXISTS fees (
    id               bigserial PRIMARY KEY,
    product_code     text REFERENCES products(product_code) ON DELETE CASCADE,
    fee_type         text NOT NULL,
    amount           numeric(10, 2) NOT NULL,
    unit             text NOT NULL,        -- per_item | per_month | percent ...
    waiver_condition text,
    UNIQUE (product_code, fee_type)
);

CREATE INDEX IF NOT EXISTS fees_type_idx ON fees (fee_type);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id text PRIMARY KEY,
    customer_id    text NOT NULL,
    account_id     text NOT NULL,
    posted_date    date NOT NULL,
    description    text NOT NULL,
    category       text NOT NULL,          -- fee | deposit | purchase | ach ...
    amount         numeric(12, 2) NOT NULL,
    balance_after  numeric(12, 2)
);

CREATE INDEX IF NOT EXISTS transactions_customer_idx
    ON transactions (customer_id, posted_date DESC);
CREATE INDEX IF NOT EXISTS transactions_category_idx
    ON transactions (category, posted_date DESC);
