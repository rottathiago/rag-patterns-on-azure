# End-to-End Azure Deployment and Testing

This guide takes a new user from an empty Azure environment to running all four RAG patterns against Microsoft Foundry and Azure Database for PostgreSQL.

The deployment creates one resource group, `rg-<environment-name>`. PostgreSQL can use a different Azure region when a subscription has a regional offer restriction, but it remains in the same resource group and is removed with the rest of the environment.

---

## 1. Prerequisites

You need:

- An Azure subscription.
- **Owner**, or equivalent resource-creation permissions plus **Role Based Access Control Administrator**, on the subscription.
- Azure CLI (`az`).
- Azure Developer CLI (`azd`).
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).
- `curl`.
- The PostgreSQL command-line client, `psql`.

Install `psql` on macOS:

```bash
brew install libpq
```

The provisioning hook automatically detects Homebrew's unlinked `psql` installation under `/opt/homebrew/opt/libpq/bin`.

On Ubuntu or Debian:

```bash
sudo apt-get update
sudo apt-get install -y postgresql-client
```

Check the tools:

```bash
az version
azd version
uv --version
```

If `azd` reports that it is outdated on macOS:

```bash
brew update
brew upgrade azd
```

---

## 2. Sign in

Azure CLI and Azure Developer CLI maintain separate authentication sessions. Sign in to both:

```bash
az login
azd auth login
```

If `azd` reports `AADSTS700082` or an expired refresh token:

```bash
azd auth logout
azd auth login
```

Confirm the selected Azure CLI subscription:

```bash
az account show --query '{subscription:name,id:id,user:user.name}' -o table
```

---

## 3. Create an azd environment

From the repository root:

```bash
azd env new arag-dev
```

Set the Foundry region:

```bash
azd env set AZURE_LOCATION eastus2
```

Store the public IPv4 address that should be allowed through the Foundry and PostgreSQL firewalls:

```bash
azd env set DEPLOYER_IP_ADDRESS "$(curl -fsS https://api.ipify.org)"
```

Store the signed-in user's tenant-specific principal name. Guest accounts commonly contain `#EXT#`; use the value returned by Azure rather than typing an email address manually:

```bash
azd env set AZURE_PRINCIPAL_NAME \
  "$(az ad signed-in-user show --query userPrincipalName -o tsv)"
```

The preprovision hook obtains the corresponding object ID automatically.

---

## 4. Preview the deployment

```bash
azd provision --preview
```

The preview should include:

- Resource group `rg-arag-dev`.
- Microsoft Foundry resource.
- Foundry project.
- `gpt-5.4-mini` deployment.
- `text-embedding-3-small` deployment.
- PostgreSQL Flexible Server.
- Log Analytics.
- Application Insights.
- A user-assigned managed identity.
- Optional Azure AI Search only when `DEPLOY_AI_SEARCH=true`.

The preview creates no Azure resources.

---

## 5. Provision Azure

```bash
azd provision
```

Provisioning is idempotent. If part of the deployment succeeds and a later resource fails, correct the reported problem and run the same command again. Existing resources are reused.

### PostgreSQL is restricted in the Foundry region

Some subscriptions cannot create PostgreSQL Flexible Server in every region. An error such as this is a regional offer restriction:

```text
LocationIsOfferRestricted: Subscriptions are restricted from provisioning in location 'eastus2'.
```

Keep Foundry in East US 2 and move only PostgreSQL:

```bash
azd env set POSTGRES_LOCATION centralus
azd provision
```

If Central US is also restricted, try `westus3` or request access using the quota link in the Azure error.

### Infrastructure succeeded but `psql` was missing

Install `psql`, then rerun only the postprovision hook:

```bash
azd hooks run postprovision
```

The hook:

1. Enables the `vector` extension.
2. Registers the application managed identity as an Entra PostgreSQL principal.
3. Grants database and default table/sequence permissions.
4. Writes the generated Azure settings to `.env`.

You do not need to redeploy the infrastructure.

---

## 6. Initialize and ingest the sample data

```bash
uv sync --all-extras
uv run arag init-db
uv run arag ingest
```

Both commands are safe to rerun. Ingestion uses content hashes and an embedding cache to avoid unnecessary work.

---

## 7. Run the health check

```bash
uv run arag doctor
```

A healthy environment reports:

```text
✓ PostgreSQL reachable
✓ Azure OpenAI embeddings (text-embedding-3-small, 1536 dims)
✓ Azure OpenAI chat (gpt-5.4-mini)
```

The chat client uses:

```python
client = OpenAI(
    base_url="https://<foundry-resource>.services.ai.azure.com/openai/v1/",
    api_key=token_provider,
)

response = client.responses.create(
    model="gpt-5.4-mini",
    input="...",
)
```

Authentication uses `DefaultAzureCredential` and the `https://ai.azure.com/.default` scope. No API keys are required.

It is normal for the doctor output to say that AI Search is not configured unless you explicitly deployed it.

---

## 8. Test each retrieval pattern

### Naive vector retrieval

```bash
uv run arag ask Q1 --pattern naive
```

Question: *What is the overdraft fee?*

This is a simple fact that vector retrieval should find directly.

### Query rewriting

```bash
uv run arag ask Q2 --pattern rewrite
```

Question: *Someone made a $500 charge on my debit card at a gas station in another state — I've never been there. What do I need to do and by when?*

This tests the vocabulary gap between plain-English fraud reports and the formal regulatory language (`Regulation E`, `unauthorized electronic funds transfer`) used in the policy document.

### Hybrid vector and keyword retrieval

```bash
uv run arag ask Q3 --pattern hybrid
```

Question: *I just got my statement and there's a $35 charge labeled 'NSF-RTN'. What is that and can I get it removed?*

This tests exact identifier matching for a statement code that lives only inside a dense fee-code registry — precisely the scenario where keyword retrieval is more reliable than embeddings.

### Agentic multi-step retrieval

```bash
uv run arag ask Q4 --pattern agentic
```

This compares two current CD rates (looked up from the rates table, not the stale printed schedule) and calls the calculator to ballpark the earnings.

```bash
uv run arag ask Q5 --pattern agentic
```

This combines policy documents, customer transactions, and arithmetic.

```bash
uv run arag ask Q6 --pattern agentic
```

This tests correct abstention on a plausible-adjacent out-of-corpus question — retirement accounts are conceptually close to the savings/CD products the corpus does describe, so a similarity threshold alone is not enough.

---

## 9. Ask custom questions

The `ask` command accepts either `Q1` through `Q6` or a quoted custom question:

```bash
uv run arag ask \
  "What fees apply when a customer sends money internationally?" \
  --pattern agentic
```

```bash
uv run arag ask \
  "Compare the available certificate of deposit products." \
  --pattern agentic
```

```bash
uv run arag ask \
  "Does Northwind offer an account without a monthly maintenance fee?" \
  --pattern hybrid
```

```bash
uv run arag ask \
  "How much did customer CUST-4471 pay in overdraft fees in June 2026?" \
  --pattern agentic
```

You can override retrieval depth:

```bash
uv run arag ask Q3 --pattern hybrid --top-k 8
```

Available patterns are:

```text
naive
rewrite
hybrid
agentic
ai_search
```

`ai_search` requires the optional Search deployment and its index/knowledge-base configuration.

---

## 10. Compare and evaluate all patterns

Run all teaching questions across the implemented patterns:

```bash
uv run arag compare
```

By default, each question adds one LLM-as-judge call. The judge receives the final answer plus the retrieved passages and structured tool observations that grounded it, then classifies the result as correct, partial, incorrect, or a correct abstention. A maximally supported answer that resolves the available evidence and explicitly identifies unverified conditions is correct; an unsupported affirmative conclusion followed by caveats is partial. Winner selection prefers correct answers over correct abstentions, then uses quality, cost, latency, LLM calls, and architectural simplicity as tie-breakers. The pre-authored teaching pattern is not supplied to the judge, so it cannot bias the verdict.

To run only the raw patterns and cost table without judge calls:

```bash
uv run arag compare --no-judge
```

Generate the evaluation report:

```bash
uv run arag eval
```

The CLI prints latency, model and embedding token usage, estimated cost, retrieved sources, tool calls, and whether the answer was grounded or correctly abstained.

---

## Troubleshooting

| Symptom | Resolution |
|---|---|
| `AADSTS700082` | Run `azd auth logout && azd auth login`. The `az` and `azd` sessions are separate. |
| Prompt for `deployerIpAddress` | Run `azd env set DEPLOYER_IP_ADDRESS "$(curl -fsS https://api.ipify.org)"`. |
| Prompt for `principalName` | Set it from `az ad signed-in-user show --query userPrincipalName -o tsv`. |
| PostgreSQL `LocationIsOfferRestricted` | Run `azd env set POSTGRES_LOCATION centralus`, then rerun `azd provision`. |
| `psql is required` after Azure resources succeeded | Install `libpq`/`postgresql-client`, then run `azd hooks run postprovision`. |
| Services stop responding after changing networks or enabling a VPN | Refresh `DEPLOYER_IP_ADDRESS`, then run `azd provision` to update the firewall rules. |
| Embedding dimension mismatch | Use `1536` for `text-embedding-3-small` or `3072` for `text-embedding-3-large`; rebuild with `uv run arag init-db --drop` and re-ingest when changing models. |
| `ai_search` is not configured | Expected unless `DEPLOY_AI_SEARCH=true` and the Search index/knowledge base have been configured. |

---

## Remove the Azure environment

```bash
azd down --purge
```

This removes the resource group and purges the soft-deleted Foundry resource. Deleting only the resource group removes the active resources and scoped role assignments, but the Foundry resource name can remain reserved by Azure's soft-delete tombstone for up to 48 hours.
