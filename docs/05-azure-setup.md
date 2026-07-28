# Azure Setup

_Practical provisioning guide with copy-pasteable `az` CLI commands. Covers Azure OpenAI, PostgreSQL with pgvector, Entra passwordless auth, Application Insights, and a troubleshooting table._

> **Recommended automated path:** follow [End-to-End Azure Deployment and Testing](08-end-to-end-azure-testing.md). It creates a Foundry resource and project, model deployments, Entra-only PostgreSQL, monitoring, managed identity, least-privilege RBAC, and IP-restricted firewalls in one resource group. The commands below remain useful for understanding or troubleshooting individual resources, but they are not equivalent to the secured Foundry deployment.

---

## Prerequisites

```bash
# Azure CLI, logged in
az login
az account set --subscription <subscription-id>

# Python 3.11+ and uv
python --version      # must be 3.11+
uv --version          # https://docs.astral.sh/uv/

# Docker (for local PostgreSQL)
docker --version

# Clone and install
git clone <repo> && cd rag-patterns-on-azure
uv sync --all-extras
cp .env.example .env
```

---

## Azure OpenAI and AI Foundry

### Create the resource

```bash
RESOURCE_GROUP=rg-rag-patterns-on-azure
LOCATION=eastus
AOAI_NAME=aoai-rag-patterns-on-azure

az group create --name $RESOURCE_GROUP --location $LOCATION

az cognitiveservices account create \
  --name $AOAI_NAME \
  --resource-group $RESOURCE_GROUP \
  --kind OpenAI \
  --sku S0 \
  --location $LOCATION \
  --yes
```

### Deploy the models

```bash
# Chat model
az cognitiveservices account deployment create \
  --name $AOAI_NAME \
  --resource-group $RESOURCE_GROUP \
  --deployment-name gpt-5.4-mini \
  --model-name gpt-5.4-mini \
  --model-version "2026-03-17" \
  --model-format OpenAI \
  --sku-capacity 10 \
  --sku-name GlobalStandard

# Embedding model
az cognitiveservices account deployment create \
  --name $AOAI_NAME \
  --resource-group $RESOURCE_GROUP \
  --deployment-name text-embedding-3-small \
  --model-name text-embedding-3-small \
  --model-version "1" \
  --model-format OpenAI \
  --sku-capacity 10 \
  --sku-name GlobalStandard
```

Then fetch the endpoint and put it in `.env`:

```bash
az cognitiveservices account show \
  --name $AOAI_NAME \
  --resource-group $RESOURCE_GROUP \
  --query properties.endpoint \
  -o tsv
# e.g. https://aoai-rag-patterns-on-azure.openai.azure.com

# In .env:
# AZURE_OPENAI_ENDPOINT=https://aoai-rag-patterns-on-azure.openai.azure.com
# AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5.4-mini
# AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

### RBAC: assign OpenAI User role

This is the only role needed. It allows the holder to call the inference endpoints but not to read keys, change model deployments, or access billing.

```bash
# Your own developer identity
SUBSCRIPTION_ID=$(az account show --query id -o tsv)
USER_OBJECT_ID=$(az ad signed-in-user show --query id -o tsv)
AOAI_RESOURCE_ID=$(az cognitiveservices account show \
  --name $AOAI_NAME \
  --resource-group $RESOURCE_GROUP \
  --query id -o tsv)

az role assignment create \
  --role "Cognitive Services OpenAI User" \
  --assignee $USER_OBJECT_ID \
  --scope $AOAI_RESOURCE_ID

# A managed identity (for production compute)
MI_OBJECT_ID=$(az identity show \
  --name my-app-identity \
  --resource-group $RESOURCE_GROUP \
  --query principalId -o tsv)

az role assignment create \
  --role "Cognitive Services OpenAI User" \
  --assignee-object-id $MI_OBJECT_ID \
  --assignee-principal-type ServicePrincipal \
  --scope $AOAI_RESOURCE_ID
```

**Why role assignment beats keys.** An API key is a static secret that can be leaked, shared, forgotten in a repository, or used by anyone who finds it. Entra role assignment means the credential is the identity itself — it expires, it is scoped to exactly this resource, and it is auditable. There is nothing to rotate and nothing to accidentally commit.

### The v1 API surface

This repo uses the stock `OpenAI` client (not `AzureOpenAI`) pointed at the v1 API path:

```python
# from config.py:
@property
def openai_base_url(self) -> str:
    return f"{self.azure_openai_endpoint}/openai/v1/"
```

The Entra scope for this surface is `https://ai.azure.com/.default`. The result is that no `api_version` parameter is needed anywhere in the code, and the client is identical to how you would use api.openai.com.

#### Legacy compatibility path

If you need to use the older `AzureOpenAI` client — for example, in an existing codebase that already depends on it — it still works but requires an explicit `api_version`:

```python
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default"  # different scope
)
client = AzureOpenAI(
    azure_endpoint="https://your-resource.openai.azure.com",
    azure_ad_token_provider=token_provider,
    api_version="2024-10-21",
)
```

Note the different Entra scope (`cognitiveservices.azure.com` rather than `ai.azure.com`). This repo uses the v1 path throughout; the legacy path is a valid compatibility choice for existing projects.

---

## Azure Database for PostgreSQL Flexible Server

### Create the server

```bash
PG_SERVER=pg-rag-patterns-on-azure
PG_ADMIN_USER=pgadmin

az postgres flexible-server create \
  --name $PG_SERVER \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --sku-name Standard_D2s_v3 \
  --tier GeneralPurpose \
  --storage-size 32 \
  --version 17 \
  --admin-user $PG_ADMIN_USER \
  --admin-password "$(openssl rand -base64 32)" \
  --public-access None
```

`--public-access None` disables the public endpoint. Add a firewall rule only for your client IP to run the initial setup, then remove it and configure a private endpoint for production.

### Enable the `vector` extension

The extension is named `vector` (not `pgvector`). It must be allow-listed in the `azure.extensions` server parameter before you can run `CREATE EXTENSION`:

```bash
az postgres flexible-server parameter set \
  --name azure.extensions \
  --value vector \
  --server-name $PG_SERVER \
  --resource-group $RESOURCE_GROUP
```

This change takes effect immediately for new connections. No server restart needed.

You can also enable `pg_diskann` at the same time if you anticipate a large corpus:

```bash
az postgres flexible-server parameter set \
  --name azure.extensions \
  --value "vector,pg_diskann" \
  --server-name $PG_SERVER \
  --resource-group $RESOURCE_GROUP
```

### Firewall rule (temporary, for initial setup)

```bash
MY_IP=$(curl -s ifconfig.me)

az postgres flexible-server firewall-rule create \
  --name AllowMyIP \
  --server-name $PG_SERVER \
  --resource-group $RESOURCE_GROUP \
  --start-ip-address $MY_IP \
  --end-ip-address $MY_IP
```

### SSL

Always use `PG_SSLMODE=require` for Azure PostgreSQL. The local Docker container defaults to `prefer`; never set `prefer` or `disable` in production.

---

## Entra (passwordless) auth to PostgreSQL

### Why it matters

With password auth, you have a secret in `.env` or in a Key Vault reference that you must rotate, protect, and audit. With Entra auth, the credential is the identity — it expires automatically and is revoked when the identity is removed.

### Set up the Entra admin

```bash
ENTRA_ADMIN_UPN="me@contoso.com"

az postgres flexible-server ad-admin create \
  --server-name $PG_SERVER \
  --resource-group $RESOURCE_GROUP \
  --display-name "$ENTRA_ADMIN_UPN" \
  --object-id $(az ad user show --id $ENTRA_ADMIN_UPN --query id -o tsv)
```

### Create a database role for your user

Connect to PostgreSQL as the Entra admin (using a short-lived token as the password):

```bash
PG_HOST="$PG_SERVER.postgres.database.azure.com"
TOKEN=$(az account get-access-token \
  --resource "https://ossrdbms-aad.database.windows.net" \
  --query accessToken -o tsv)

psql "host=$PG_HOST port=5432 dbname=northwind user=$ENTRA_ADMIN_UPN \
      sslmode=require password=$TOKEN" \
  -c "SELECT * FROM pgaadauth_create_principal('me@contoso.com', false, false);"
```

For a managed identity, replace the UPN with the identity's display name. Then grant it the necessary table privileges:

```sql
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public
  TO "me@contoso.com";
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public
  TO "me@contoso.com";
```

### Token-as-password pattern

The token is short-lived (typically 1 hour). The approach in `db.py` is to fetch a fresh token when creating the pool:

```python
# db.py
POSTGRES_ENTRA_SCOPE = "https://ossrdbms-aad.database.windows.net/.default"

def _entra_password() -> str:
    return DefaultAzureCredential().get_token(POSTGRES_ENTRA_SCOPE).token
```

The token is passed as the password in the connection string and used for all connections in the pool. Because the pool is long-lived, the token may expire before the pool is recreated. For production systems with long-running pools, use `azure-postgresql-auth[psycopg3]` which provides `EntraConnection` — a psycopg3 connection class that transparently refreshes the token:

```python
from azure_postgresql_auth.psycopg import EntraConnection

pool = ConnectionPool(
    conninfo="host=... dbname=northwind user=me@contoso.com sslmode=require",
    connection_class=EntraConnection,
    configure=_configure_connection,
    min_size=1,
    max_size=5,
)
```

### `.env` for Azure PostgreSQL

```bash
PG_TARGET=azure
PG_HOST=pg-rag-patterns-on-azure.postgres.database.azure.com
PG_PORT=5432
PG_DATABASE=northwind
PG_USER=me@contoso.com      # or managed identity display name
PG_PASSWORD=                # leave EMPTY
PG_SSLMODE=require
```

---

## Local Docker alternative

For local development, the `pgvector/pgvector:pg17` container is the simplest path. It uses the same PostgreSQL version and the same `vector` extension as Azure:

```bash
docker compose up -d
# .env settings:
# PG_TARGET=local
# PG_HOST=localhost
# PG_PASSWORD=arag_local_dev_only
# PG_SSLMODE=prefer
```

**When to use Docker vs Azure:** Use Docker when you want to iterate rapidly on schema changes, when you do not have an Azure subscription yet, or when you want to avoid cloud costs during development. Use Azure when you are testing the Entra auth path, validating the production configuration, or when you need to share a database across team members. The SQL is identical — switching is one `.env` change.

---

## Application Insights

```bash
APPINSIGHTS_NAME=ai-rag-patterns-on-azure

az monitor app-insights component create \
  --app $APPINSIGHTS_NAME \
  --location $LOCATION \
  --resource-group $RESOURCE_GROUP \
  --kind web

# Get the connection string
az monitor app-insights component show \
  --app $APPINSIGHTS_NAME \
  --resource-group $RESOURCE_GROUP \
  --query connectionString -o tsv
```

Put the connection string in `.env`:

```bash
APPLICATIONINSIGHTS_CONNECTION_STRING=InstrumentationKey=...;IngestionEndpoint=...
```

Install the optional dependency:

```bash
uv sync --extra monitor
```

With this set, `telemetry.py` calls `configure_azure_monitor(connection_string=...)` and all spans flow to Application Insights. The **Agents (Preview)** view in the portal renders the agent loop as a call tree, showing each tool call and its result. Without the connection string, traces fall back to the console (set `ARAG_TRACE_CONSOLE=1` to enable verbose span output).

---

## Azure AI Search (optional — pattern 05 only)

```bash
SEARCH_NAME=srch-rag-patterns-on-azure

az search service create \
  --name $SEARCH_NAME \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --sku Basic        # Basic or higher required for managed identity

# Grant roles
az role assignment create \
  --role "Search Index Data Reader" \
  --assignee $USER_OBJECT_ID \
  --scope $(az search service show --name $SEARCH_NAME \
              --resource-group $RESOURCE_GROUP --query id -o tsv)

az role assignment create \
  --role "Search Service Contributor" \
  --assignee $USER_OBJECT_ID \
  --scope $(az search service show --name $SEARCH_NAME \
              --resource-group $RESOURCE_GROUP --query id -o tsv)
```

Creating the index and knowledge base is covered in `docs/07-agentic-rag-deep-dive.md`. The required package:

```bash
uv sync --extra search
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| **HTTP 401 from Azure OpenAI** | Role not yet assigned or token for wrong scope | Verify `az role assignment list --scope <resource-id>`. Check that `AZURE_AI_SCOPE = "https://ai.azure.com/.default"` is used (v1 path). Role assignments take up to 5 minutes to propagate. |
| **HTTP 403 from Azure OpenAI** | Role exists but wrong scope or wrong principal | Confirm the role is **Cognitive Services OpenAI User** (not Cognitive Services User). Confirm the principal is the right identity. |
| **`DefaultAzureCredential` fails: "CredentialUnavailableError"** | Not logged in locally, or managed identity not assigned | Locally: run `az login`. In Azure: assign the managed identity to the compute resource. `arag doctor` surfaces this with an actionable error. |
| **`CREATE EXTENSION vector` fails with "permission denied"** | Extension not in `azure.extensions` allow-list | Run `az postgres flexible-server parameter set --name azure.extensions --value vector ...` and reconnect. |
| **Dimension mismatch on `chunks.embedding`** | Changed `EMBEDDING_DIMENSIONS` or embedding model against an existing database | Either reset `EMBEDDING_DIMENSIONS` to match the existing column, or run `arag init-db --drop && arag ingest`. `db.py` catches this on startup with an actionable error message. |
| **HTTP 429 (rate limit) from Azure OpenAI** | Tokens-per-minute quota exceeded | `azure_clients.py` honours `retry-after-ms` and retries with jitter. If persistent: increase quota in the Azure portal, or switch to PTU. |
| **PostgreSQL connection refused** | Docker container not running, or wrong host/port | Run `docker compose up -d` for local. For Azure: check the firewall rule. `arag doctor` runs a `SELECT 1` on startup. |
| **PostgreSQL SSL error** | `PG_SSLMODE=prefer` with a server that requires SSL | Set `PG_SSLMODE=require` for Azure. |
| **Empty retrieval results after ingest** | Ingest ran but no chunks were indexed, or similarity threshold too high | Run `arag doctor` to check row counts. If `chunks=0`, run `arag ingest`. If chunks exist but retrieval is empty, lower `DEFAULT_MIN_SIMILARITY` in `retrieval/vector.py` experimentally and re-evaluate. |
| **Entra token expired mid-session (Azure PostgreSQL)** | Token is short-lived (~1 hour); long-lived pools reuse it | Use `azure-postgresql-auth[psycopg3]`'s `EntraConnection` which refreshes the token transparently (`uv sync --extra azure-db`). |
| **`arag ingest` re-embeds everything on second run** | `ENABLE_EMBEDDING_CACHE=false`, or cache directory missing | Ensure `ENABLE_EMBEDDING_CACHE=true` in `.env`. The cache lives in `.arag_cache/` in the repo root. |
| **Agent never abstracts; hallucinates on Q6** | Similarity threshold too low, or abstention instruction removed from system prompt. Note that Q6 (a plausible-adjacent out-of-corpus question) will still trip a similarity threshold alone — the passages retrieved from savings/CD chunks score above 0.22 — so an agent loop that observes empty tool results and reasons about product-category boundaries is the reliable fix. | Check `DEFAULT_MIN_SIMILARITY` in `retrieval/vector.py`. Ensure `answer.py:SYSTEM_PROMPT` and `agent.py:SYSTEM_PROMPT` both contain the `INSUFFICIENT_CONTEXT` instruction. |

---

**Next:** [06 — Production Checklist](06-production-checklist.md)
