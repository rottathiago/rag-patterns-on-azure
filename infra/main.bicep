// ============================================================================
// rag-patterns-on-azure — infrastructure entry point
// Scope: subscription (creates the resource group, then deploys resources).
// Deploy with:
//   azd provision
// or:
//   az deployment sub create -l eastus -f infra/main.bicep \
//     -p environmentName=arag-dev location=eastus2 \
//        principalName=<upn> deployerIpAddress=<ipv4>
// ============================================================================
targetScope = 'subscription'

@minLength(1)
@maxLength(64)
@description('Name used to derive resource names and tags. Lowercase, letters/digits/hyphens.')
param environmentName string

@minLength(1)
@description('Primary Azure region for all resources.')
param location string

@minLength(1)
@description('Azure region for PostgreSQL. It may differ from the Foundry region when the subscription has a regional PostgreSQL offer restriction.')
param postgresLocation string = location

@description('Object ID of the human user who should get RBAC + Postgres Entra admin. Defaults to the deployer.')
param principalId string = ''

@description('User principal name (UPN, e.g. me@contoso.com) of the deployer — used as the Postgres Entra admin display name.')
param principalName string

@minLength(7)
@description('Public IPv4 address allowed through the data-plane firewalls. Set DEPLOYER_IP_ADDRESS in the azd environment before previewing.')
param deployerIpAddress string

@description('Postgres flexible server SKU.')
param postgresSku string = 'Standard_D2s_v3'

@description('Postgres storage in GB.')
param postgresStorageGB int = 32

@description('Chat model to deploy. Pick one — the version is looked up automatically.')
@allowed([
  'gpt-5.4-mini'
])
param chatModel string = 'gpt-5.4-mini'

@description('Chat model TPM capacity (thousands of tokens/min).')
@minValue(1)
@maxValue(2000)
param chatModelCapacity int = 10

@description('Embedding model to deploy.')
@allowed([
  'text-embedding-3-small'
  'text-embedding-3-large'
])
param embeddingModel string = 'text-embedding-3-small'

@description('Embedding model TPM capacity.')
@minValue(1)
@maxValue(2000)
param embeddingModelCapacity int = 10

@description('Optional: also deploy Azure AI Search (needed by pattern 05).')
param deployAiSearch bool = false

var tags = {
  'azd-env-name': environmentName
  project: 'rag-patterns-on-azure'
}

var abbrs = {
  rg: 'rg'
  foundry: 'aif'
  project: 'proj'
  pg: 'pg'
  law: 'log'
  ai: 'appi'
  mi: 'id'
  search: 'srch'
}

var resourceToken = toLower(uniqueString(subscription().id, environmentName, location))
var postgresResourceToken = toLower(uniqueString(subscription().id, environmentName, postgresLocation))

resource rg 'Microsoft.Resources/resourceGroups@2024-03-01' = {
  name: '${abbrs.rg}-${environmentName}'
  location: location
  tags: tags
}

var effectivePrincipalId = principalId == '' ? deployer().objectId : principalId

module monitoring 'modules/monitoring.bicep' = {
  name: 'monitoring'
  scope: rg
  params: {
    logAnalyticsName: '${abbrs.law}-${resourceToken}'
    appInsightsName: '${abbrs.ai}-${resourceToken}'
    location: location
    tags: tags
  }
}

module identity 'modules/identity.bicep' = {
  name: 'identity'
  scope: rg
  params: {
    name: '${abbrs.mi}-${resourceToken}'
    location: location
    tags: tags
  }
}

module foundry 'modules/foundry.bicep' = {
  name: 'foundry'
  scope: rg
  params: {
    name: '${abbrs.foundry}-${resourceToken}'
    projectName: '${abbrs.project}-${resourceToken}'
    location: location
    tags: tags
    deployerIpAddress: deployerIpAddress
    chatModel: chatModel
    chatModelCapacity: chatModelCapacity
    embeddingModel: embeddingModel
    embeddingModelCapacity: embeddingModelCapacity
  }
}

module postgres 'modules/postgres.bicep' = {
  name: 'postgres'
  scope: rg
  params: {
    name: '${abbrs.pg}-${postgresResourceToken}'
    location: postgresLocation
    tags: tags
    skuName: postgresSku
    storageGB: postgresStorageGB
    entraAdminObjectId: effectivePrincipalId
    entraAdminPrincipalName: principalName
    deployerIpAddress: deployerIpAddress
  }
}

module rbac 'modules/rbac.bicep' = {
  name: 'rbac'
  scope: rg
  params: {
    foundryAccountName: foundry.outputs.accountName
    userPrincipalId: effectivePrincipalId
    managedIdentityPrincipalId: identity.outputs.principalId
    projectPrincipalId: foundry.outputs.projectPrincipalId
  }
}

module search 'modules/search.bicep' = if (deployAiSearch) {
  name: 'search'
  scope: rg
  params: {
    name: '${abbrs.search}-${resourceToken}'
    location: location
    tags: tags
    userPrincipalId: effectivePrincipalId
    managedIdentityPrincipalId: identity.outputs.principalId
    deployerIpAddress: deployerIpAddress
  }
}

// ----------------------------------------------------------------------------
// Outputs — these become environment variables for `azd` and the app's .env
// ----------------------------------------------------------------------------
output AZURE_RESOURCE_GROUP string = rg.name
output AZURE_LOCATION string = location
output AZURE_POSTGRES_LOCATION string = postgresLocation

output AZURE_OPENAI_ENDPOINT string = foundry.outputs.endpoint
output AZURE_OPENAI_CHAT_DEPLOYMENT string = chatModel
output AZURE_OPENAI_EMBEDDING_DEPLOYMENT string = embeddingModel
output EMBEDDING_DIMENSIONS int = foundry.outputs.embeddingDimensions
output AZURE_AI_FOUNDRY_PROJECT_ENDPOINT string = foundry.outputs.projectEndpoint
output AZURE_AI_FOUNDRY_PROJECT_NAME string = foundry.outputs.projectName

output PG_TARGET string = 'azure'
output PG_HOST string = postgres.outputs.fqdn
output PG_PORT string = '5432'
output PG_DATABASE string = postgres.outputs.databaseName
output PG_USER string = principalName
output PG_SSLMODE string = 'require'

output APPLICATIONINSIGHTS_CONNECTION_STRING string = monitoring.outputs.appInsightsConnectionString

output AZURE_CLIENT_ID string = identity.outputs.clientId
output AZURE_MANAGED_IDENTITY_NAME string = identity.outputs.name
output AZURE_MANAGED_IDENTITY_PRINCIPAL_ID string = identity.outputs.principalId

output AZURE_SEARCH_ENDPOINT string = deployAiSearch ? search!.outputs.endpoint : ''
