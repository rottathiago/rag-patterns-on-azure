# Production Checklist

_Actionable checklists for hardening this repo's patterns before shipping. Each item states whether the repo implements it, partially implements it, or deliberately omits it._

---

## How to read this document

Each item has a status:
- ✅ **Implemented** — the behaviour is in the repo, at the cited location.
- ⚠️ **Partial** — the concept is present but not fully production-hardened.
- ❌ **Omitted** — deliberately excluded from a teaching tool; the item describes what you would add.

---

## Identity and secrets

- [ ] **No API keys in source code or environment files.**
  Entra ID (`DefaultAzureCredential`) is the default everywhere. Locally it resolves to `az login`; in Azure it resolves to a managed identity with zero code change.
  **Status: ✅ Implemented** — `azure_clients.py`, `db.py`. `AZURE_OPENAI_API_KEY` is an optional escape hatch for environments where Entra is blocked, and it is commented out in `.env.example`.

- [ ] **Managed identity on compute; no service principal secrets.**
  Any compute running in Azure (App Service, AKS, Container Apps) should have a user-assigned managed identity, not a client secret.
  **Status: ❌ Omitted** — this is an infrastructure concern. Assign the identity and set the two RBAC roles (`Cognitive Services OpenAI User`, `PostgreSQL Flexible Server Authentication User`).

- [ ] **Least-privilege RBAC: only the roles actually needed.**
  Neither Owner nor Contributor on the OpenAI resource is necessary. `Cognitive Services OpenAI User` is sufficient.
  **Status: ✅ Implemented** — documented in `docs/05-azure-setup.md`. No key-reading role is assigned.

- [ ] **Key Vault for any remaining secrets (e.g., Application Insights connection string).**
  Even one plaintext secret in a config file is a finding. Use Key Vault references or environment variables injected by the deployment platform.
  **Status: ❌ Omitted** — the repo accepts the connection string as an environment variable. In production, store it in Key Vault and reference it from App Service configuration.

- [ ] **Rotation policy for any long-lived credentials.**
  If you do use an API key as a fallback, put it on a 90-day rotation.
  **Status: ❌ Omitted** — not applicable when Entra is the sole auth mechanism.

---

## Data and privacy

- [ ] **PII not in the corpus or not retrievable.**
  The Northwind corpus is synthetic. In a real deployment, confirm that PII (names, account numbers, SSNs) is either absent from the text corpus or that retrieval is gated by the caller's entitlements.
  **Status: ⚠️ Partial** — the corpus is synthetic and contains no real PII. There is no multi-tenancy or per-user entitlement filtering in this repo.

- [ ] **Right to deletion: corpus update process removes data end-to-end.**
  A `DELETE FROM documents WHERE doc_id = ?` cascades to chunks by foreign key. Re-embedding other chunks is not needed.
  **Status: ✅ Implemented** — `schema.sql` uses `ON DELETE CASCADE`. The `arag init-db --drop` command removes all data. A per-document delete is straightforward via `db.execute`.

- [ ] **Corpus provenance tracked.**
  `documents.source_path` and `content_hash` record where each document came from and what it contained at ingest time.
  **Status: ✅ Implemented** — `schema.sql`, `ingest.py:parse_document()`.

- [ ] **Data retention policy on Application Insights.**
  OTel spans can contain question text, answer text, and retrieved passages. Default Application Insights retention is 90 days. Adjust for your compliance requirements.
  **Status: ❌ Omitted** — configure retention in the Azure portal per your policy.

- [ ] **Review what goes into span attributes.**
  The current spans record question text and answer summaries. In a high-compliance context, consider hashing or omitting user input from telemetry.
  **Status: ⚠️ Partial** — `telemetry.py` records `arag.doc_id` and counts but not raw text. `agent.py:run_span` records iteration and tool-call counts, not question content. Review carefully before enabling Application Insights in a regulated context.

---

## Retrieval quality

- [ ] **Fixed evaluation set covering the failure modes you care about.**
  Without a fixed set, every change is tuned by anecdote. The six teaching questions are a starting point; a real system needs questions from actual user traffic.
  **Status: ✅ Implemented** — `src/arag/questions.py`, `src/arag/evaluation.py`, `arag eval`.

- [ ] **Groundedness score as a release gate.**
  A change that degrades average groundedness below a threshold should not ship.
  **Status: ⚠️ Partial** — `evaluation.py` runs `GroundednessEvaluator` and `RelevanceEvaluator` from `azure-ai-evaluation` and writes results to `eval/results/`. There is no automated CI gate; that is left to the team.

- [ ] **Chunking reviewed against real questions, not just defaults.**
  The 350/60 token defaults are a reasonable starting point. Validate against your corpus: are cited passages ever too short to stand alone? Are embeddings averaging too many topics?
  **Status: ⚠️ Partial** — defaults are set in `config.py` and documented in `ingest.py`. The values are easy to change and re-ingest; the evaluation harness measures the effect.

- [ ] **Similarity threshold calibrated to your corpus.**
  `DEFAULT_MIN_SIMILARITY = 0.22` in `retrieval/vector.py` was tuned for the Northwind corpus. Derive your threshold from data: plot similarity scores for relevant vs irrelevant results and put the cut point between them.
  **Status: ⚠️ Partial** — the default is set with a comment explaining the calibration process.

- [ ] **Corpus freshness: re-ingest on document updates.**
  Ingest is idempotent (content-hashed, so unchanged documents are skipped). A document update must trigger a re-ingest for retrieval to reflect the new content.
  **Status: ✅ Implemented** — `ingest.py:ingest_documents()` uses SHA-256 hashing. Trigger `arag ingest` as part of your document publishing pipeline.

---

## Safety

- [ ] **Content filter handling: HTTP 400 `content_filter` and `finish_reason == "content_filter"` both handled.**
  Both are normal operating conditions, not crashes.
  **Status: ✅ Implemented** — `azure_clients.py` raises `ContentFilterError` for both cases. The caller decides how to surface this to the user.

- [ ] **Prompt injection mitigation: retrieved text is fenced and declared as data.**
  The `SOURCES` block in `answer.py:SYSTEM_PROMPT` explicitly states that its contents are data, not instructions. The agent's system prompt in `agent.py` repeats this for tool results.
  **Status: ✅ Implemented** — `answer.py:SYSTEM_PROMPT`, `agent.py:SYSTEM_PROMPT`. Note this is a mitigation, not a guarantee.

- [ ] **No free-form SQL or code execution tools.**
  A `run_sql` or `exec_python` tool is a direct path to data exfiltration and code injection.
  **Status: ✅ Implemented** — there is no such tool. All database access is via named parameterised queries in `tools/definitions.py`.

- [ ] **Calculator uses an AST walk, not `eval`.**
  `eval()` on model output is an RCE chain (see `docs/07-agentic-rag-deep-dive.md`).
  **Status: ✅ Implemented** — `tools/calculator.py:safe_eval()` uses `ast.parse` + a node visitor that only handles numeric literals and arithmetic operators.

- [ ] **Output validation: check for expected citation markers before returning to user.**
  An answer with no `[S*]` citations is a signal to flag for human review.
  **Status: ✅ Implemented** — `answer.py:Answer.is_grounded` returns `False` if a non-abstaining answer contains no citations. `evaluation.py` uses this in the deterministic check.

- [ ] **Jailbreak monitoring: regular sampling of flagged requests.**
  Content filters catch many jailbreak attempts, but not all. Maintain a log of content-filter events and sample them periodically.
  **Status: ❌ Omitted** — `ContentFilterError` is raised and caught in the patterns but not logged to a monitoring store.

---

## Reliability

- [ ] **Retries with jitter that honour `retry-after-ms`.**
  Blind exponential backoff ignores the server's own advice and causes thundering-herd problems.
  **Status: ✅ Implemented** — `azure_clients.py:_retry_after_seconds()` reads `retry-after-ms` and `x-ratelimit-reset-requests` headers. Jitter is applied to all fallback delays.

- [ ] **Per-tool timeout in the agent loop.**
  A tool that hangs blocks the whole loop and burns the iteration budget.
  **Status: ✅ Implemented** — `tools/__init__.py:dispatch()` uses a `ThreadPoolExecutor` with `future.result(timeout=agent_tool_timeout_seconds)`. Default: 20s.

- [ ] **Agent iteration cap.**
  "Keep going until done" is not a termination condition. The cap is a hard stop.
  **Status: ✅ Implemented** — `agent.py:run_agent()`, `AGENT_MAX_ITERATIONS=6` in `.env.example` and `config.py`.

- [ ] **Forced conclusion on final iteration.**
  When the last iteration is reached, tool schemas are withheld, forcing the model to answer from what it has.
  **Status: ✅ Implemented** — `agent.py`, `is_last = iteration == max_iterations`, `offer_tools = None if is_last else ...`.

- [ ] **Graceful degradation: service unavailable returns a non-500 response.**
  If Azure OpenAI is down, the application should return a meaningful degraded response rather than propagating a raw exception.
  **Status: ⚠️ Partial** — `ContentFilterError` and `AzureAuthError` are custom exceptions that surface actionable messages. Unhandled `APIConnectionError` after max retries raises `RuntimeError`. A production layer would catch this and return a user-facing degraded response.

- [ ] **Quota planning and PTU for predictable workloads.**
  PAYG quota is per-region per-subscription and shared across deployments. Size it for peak × 1.5 with PTU as an escape valve.
  **Status: ❌ Omitted** — this is an operational concern outside the scope of a teaching repo.

---

## Cost

- [ ] **Token budget enforcement: `max_tokens` set where appropriate.**
  `azure_clients.chat()` accepts `max_tokens`. The rewriter uses `max_tokens=200`; synthesis does not cap output (full answers may be long). Set a cap appropriate to your use case.
  **Status: ⚠️ Partial** — `rewrite.py` sets `max_tokens=200`. `answer.py` and `agent.py` do not cap output tokens, which is appropriate for the teaching use case but should be reviewed for production.

- [ ] **Embedding cache to avoid re-embedding unchanged text.**
  Deterministic: same text + same model + same dimensions = same vector, always.
  **Status: ✅ Implemented** — `cache.py:EmbeddingCache` keyed by SHA-256 of `(model, dimensions, text)`. Cache auto-invalidates when the model or dimensions change. Enabled by default (`ENABLE_EMBEDDING_CACHE=true`).

- [ ] **Cost per query surfaced to operators.**
  "Agentic RAG is more expensive" should be a number, not a warning.
  **Status: ✅ Implemented** — `telemetry.py:Usage.estimated_cost_usd()` and `Usage.summary()`. Printed by the CLI after every `arag ask` and `arag compare` run.

- [ ] **Model right-sizing: use the smallest model that passes the evaluation set.**
  `gpt-4.1-mini` is the default. For simple synthesis, `gpt-4.1-nano` may be sufficient and is cheaper. For the rewriter, a small model is usually adequate.
  **Status: ⚠️ Partial** — all patterns use the same configured chat deployment. A production system would route by question complexity (see `docs/04-choosing-a-pattern.md`).

- [ ] **Routing: send simple questions to the cheap pipeline.**
  See `docs/04-choosing-a-pattern.md` for the routing diagram.
  **Status: ❌ Omitted** — all patterns are available; the routing decision is left to the operator. `arag compare` shows the cost difference explicitly so the tradeoff is visible.

---

## Observability

- [ ] **OTel spans using GenAI semantic conventions.**
  Standard attribute names mean Azure Monitor, third-party tools, and custom dashboards can all render the traces without custom configuration.
  **Status: ✅ Implemented** — `telemetry.py` uses `gen_ai.system`, `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.tool.name`. Exported to Application Insights if configured, console otherwise.

- [ ] **Structured logging for every question: pattern, latency, token counts, cost, abstention flag.**
  `RunMetrics` captures all of these per run.
  **Status: ✅ Implemented** — `telemetry.py:RunMetrics`. Written by the CLI and available to the evaluation harness.

- [ ] **Feedback capture: thumbs up/down or correction from end users.**
  Ground truth from real users is the highest-quality signal for improving retrieval.
  **Status: ❌ Omitted** — there is no web UI or feedback loop. Add a feedback endpoint that writes to Application Insights custom events.

- [ ] **Drift monitoring: retrieval quality over time as the corpus changes.**
  Adding documents can inadvertently degrade retrieval for existing questions. Run the evaluation set on a schedule (weekly or per corpus update).
  **Status: ❌ Omitted** — `arag eval` produces timestamped JSONL results in `eval/results/`, which can be trended manually. Automated drift alerting requires a scheduled job.

---

## Testing and CI

- [ ] **Unit tests for pure logic: chunking, RRF, calculator, tool argument parsing.**
  These tests run without any Azure or database calls.
  **Status: ✅ Implemented** — `tests/` directory, run with `uv run pytest`. The `Makefile` has `make test`.

- [ ] **Evaluation in CI: run the eval set on pull requests that touch retrieval or prompts.**
  A PR that changes the synthesis prompt should show whether groundedness improved or degraded.
  **Status: ❌ Omitted** — no CI is included in this repo. Add a GitHub Actions workflow that runs `arag eval` and compares against a stored baseline.

- [ ] **Regression gates on key questions.**
  Q6 (abstention) and Q3 (exact identifier) are the most fragile. Gate on them explicitly.
  **Status: ⚠️ Partial** — `evaluation.py:score_deterministic()` checks `must_contain` and `expect_abstention` for every question. The gate is the test; CI is not.

---

## Operations

- [ ] **Corpus update process: documented, tested, and gated on evaluation.**
  A new policy document can silently break existing retrieval by introducing content that scores higher than the previously top-ranked passage for certain queries.
  **Status: ⚠️ Partial** — `arag ingest` is idempotent and safe to re-run. There is no automated pre/post-ingest evaluation gate.

- [ ] **Model version pinning and upgrade testing.**
  Model versions are pinned in Azure by deployment name. A model version upgrade on an existing deployment can change behaviour. Test on a staging deployment first.
  **Status: ⚠️ Partial** — deployment names are configurable in `.env`. Version management is an operational concern.

- [ ] **Runbook for "retrieval quality degraded" alert.**
  On-call engineers need a documented playbook: how to identify which questions degraded, how to check whether a corpus change or a quota event is responsible, and how to roll back.
  **Status: ❌ Omitted** — out of scope for a teaching repo.

---

## What this repo deliberately leaves out

| Omission | How to add it |
|---|---|
| **Bicep / azd IaC** | Write `main.bicep` or `azure.yaml` using the resource parameters documented in `docs/05-azure-setup.md`. |
| **GitHub Actions CI** | Add `.github/workflows/eval.yml` that runs `uv run pytest` and optionally `uv run arag eval`, and posts results as a PR comment. |
| **Reranking** | Add a cross-encoder reranking step between retrieval and synthesis. For Azure AI Search, the semantic ranker does this. For PostgreSQL, integrate a Hugging Face cross-encoder or call a custom scoring endpoint. |
| **Web UI** | Wrap the pattern runner in a FastAPI endpoint and add a React or Streamlit front end. The `RunMetrics` dataclass serialises cleanly to JSON. |
| **Authentication / multi-tenancy** | Add a middleware layer that maps user identity to allowed document categories and filters retrieval results accordingly. |
| **Streaming responses** | Replace `chat()` with `client.chat.completions.create(stream=True)` and yield token-by-token. The synthesis prompt and grounding logic are unchanged; only the delivery mechanism differs. |
| **Conversation memory** | Prepend recent conversation turns to the system prompt or use a sliding-window summary. The agent's message list pattern generalises naturally. |

---

**Next:** [07 — Agentic RAG Deep Dive](07-agentic-rag-deep-dive.md)
