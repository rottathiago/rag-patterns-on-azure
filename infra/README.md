# Infrastructure

One-shot Azure deployment for `agentic-retrieval`. The subscription-scoped entry point creates one resource group named `rg-<environment-name>` and deploys every billable resource into it.

For the complete deployment, troubleshooting, validation, pattern-testing, and teardown walkthrough, see **[End-to-End Azure Deployment and Testing](../docs/08-end-to-end-azure-testing.md)**.

## What gets deployed

| Resource | Purpose |
|---|---|
| **Azure AI Foundry account** (`kind=AIServices`, `allowProjectManagement=true`) | Hosts the model deployments and Foundry project. Entra-only; data-plane access restricted to the deployer IPv4 address. |
| **Azure AI Foundry project** (child of the account) | Logical workspace surfaced by the Foundry SDK (`azure-ai-projects`) and the Foundry portal. |
| Chat + embedding deployments (on the account) | `gpt-5.4-mini` + `text-embedding-3-small` by default. `text-embedding-3-large` is also supported. |
| PostgreSQL Flexible Server v17 | Entra-only authentication, TLS 1.2 minimum, exact deployer-IP firewall rule, and `vector` allow-listed. |
| Log Analytics + Application Insights | OpenTelemetry sink for `telemetry.py` |
| User-assigned Managed Identity | For future production compute; pre-granted Foundry and database access. |
| Azure AI Search *(optional)* | Entra-only and restricted to the deployer IPv4 address. Set `DEPLOY_AI_SEARCH=true` for pattern 05. |

RBAC assignments and PostgreSQL bootstrap (`pgaadauth_create_principal_with_oid`, `CREATE EXTENSION vector`, and managed-identity grants) run automatically.

## Security posture

- API keys and PostgreSQL passwords are disabled.
- Foundry, PostgreSQL, and optional AI Search accept data-plane traffic only from `DEPLOYER_IP_ADDRESS`.
- Set `DEPLOYER_IP_ADDRESS` before the first preview. Refresh it whenever a VPN, proxy, network, or corporate egress address changes.
- The template does **not** claim to provide private networking. A private-endpoint deployment also requires a VNet, private DNS, and an execution environment inside that network; disabling public access without those resources would make the deployment unusable.
- The deployer needs **Owner** or **Role Based Access Control Administrator** plus resource-creation permissions because the template creates role assignments.

## Quickstart

```bash
# Prereqs: az, azd, psql, curl, uv
az login
azd auth login

azd env new arag-dev
azd env set AZURE_LOCATION eastus2
azd env set DEPLOYER_IP_ADDRESS "$(curl -fsS https://api.ipify.org)"
azd env set AZURE_PRINCIPAL_NAME \
  "$(az ad signed-in-user show --query userPrincipalName -o tsv)"

azd provision --preview
azd provision
```

On success `azd` writes a `.env` at the repo root with the correct endpoint, PG host, and App Insights connection string. Then:

```bash
uv sync --all-extras
arag init-db
arag ingest
```

## Configuration

Set these in the azd environment (`azd env set KEY VALUE`) before `azd provision`:

| Key | Default | Notes |
|---|---|---|
| `AZURE_LOCATION` | prompted | Must support the selected models and have quota. |
| `POSTGRES_LOCATION` | same as `AZURE_LOCATION` | Override when PostgreSQL is offer-restricted in the Foundry region. Resources remain in the same resource group. |
| `CHAT_MODEL` | `gpt-5.4-mini` | Currently the supported chat-model choice. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Also accepts `text-embedding-3-large`; dimensions are written to `.env` automatically. |
| `DEPLOY_AI_SEARCH` | `false` | Adds an Azure AI Search Basic tier for pattern 05 |
| `DEPLOYER_IP_ADDRESS` | required | Exact IPv4 address allowed by the service firewalls. |

## Tearing it down

```bash
azd down --purge
```

This removes the resource group and purges the soft-deleted Foundry account so its globally unique name can be reused. Deleting only the resource group removes its active resources and role assignments, but Microsoft Cognitive Services retains a soft-deleted tombstone for up to 48 hours. Subscription deployment-history records are metadata and are not contained in the resource group.

## Deploying without azd

```bash
az deployment sub create \
  --location eastus2 \
  --template-file infra/main.bicep \
  --parameters \
      environmentName=arag-dev \
      location=eastus2 \
      principalName=me@contoso.com \
      principalId=$(az ad signed-in-user show --query id -o tsv) \
      deployerIpAddress=$(curl -fsS https://api.ipify.org)
```

Plain ARM deployment does not run the `azd` hooks. Use `azd provision` for the complete setup, or export the deployment outputs and run `infra/scripts/postprovision.sh` manually.

### PostgreSQL is restricted in the selected region

If deployment fails with `LocationIsOfferRestricted`, keep the Foundry region and move only PostgreSQL:

```bash
azd env set POSTGRES_LOCATION centralus
azd provision
```

If `centralus` is also restricted, try `westus3` or request access through the quota link in the Azure error. Azure resource groups can contain resources from multiple regions, so `azd down --purge` still removes the whole environment.

## Why is there a shell hook?

Two operations can't be expressed in Bicep and must run inside PostgreSQL itself:

1. `CREATE EXTENSION vector;` — extension activation is per-database, not per-server.
2. `pgaadauth_create_principal_with_oid(...)` — securely maps the managed identity object ID to a PostgreSQL role.

Both are idempotent and safe to re-run.
