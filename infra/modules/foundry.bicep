// Azure AI Foundry account (kind=AIServices, allowProjectManagement=true)
// + a Foundry project + one chat deployment + one embedding deployment.
// Model → version mapping is centralized here so main.bicep can offer a
// clean @allowed picker without users having to remember version strings.
param name string
param projectName string
param projectDisplayName string = 'rag-patterns-on-azure'
param projectDescription string = 'RAG patterns on Azure — chat + embedding models for the rag-patterns-on-azure sample.'
param location string
param tags object
param deployerIpAddress string

param chatModel string
param chatModelCapacity int

param embeddingModel string
param embeddingModelCapacity int

// Curated version pins. Update here when new model versions ship.
var chatModelVersions = {
  'gpt-5.4-mini': '2026-03-17'
}

var embeddingModelVersions = {
  'text-embedding-3-small': '1'
  'text-embedding-3-large': '1'
}

// Native dimension count per embedding model. Written to .env so
// `arag init-db` sizes the chunks.embedding column correctly.
var embeddingDimensions = {
  'text-embedding-3-small': 1536
  'text-embedding-3-large': 3072
}

// The Foundry resource. kind='AIServices' + allowProjectManagement=true is
// what turns a plain Cognitive Services account into a Foundry account that
// can host projects. disableLocalAuth=true enforces Entra auth.
resource foundry 'Microsoft.CognitiveServices/accounts@2026-05-01' = {
  name: name
  location: location
  tags: tags
  kind: 'AIServices'
  sku: {
    name: 'S0'
  }
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    customSubDomainName: name
    publicNetworkAccess: 'Enabled'
    disableLocalAuth: true
    allowProjectManagement: true
    networkAcls: {
      bypass: 'None'
      defaultAction: 'Deny'
      ipRules: [
        {
          value: deployerIpAddress
        }
      ]
      virtualNetworkRules: []
    }
    storedCompletionsDisabled: true
  }
}

// Foundry project — child of the account. Model deployments still live on
// the account (not the project); the project is the logical workspace that
// the Foundry SDK / portal groups things under.
resource project 'Microsoft.CognitiveServices/accounts/projects@2026-05-01' = {
  parent: foundry
  name: projectName
  location: location
  tags: tags
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    displayName: projectDisplayName
    description: projectDescription
  }
}

resource chat 'Microsoft.CognitiveServices/accounts/deployments@2026-05-01' = {
  parent: foundry
  name: chatModel
  sku: {
    name: 'GlobalStandard'
    capacity: chatModelCapacity
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: chatModel
      version: chatModelVersions[chatModel]
    }
  }
  dependsOn: [
    project
  ]
}

resource embedding 'Microsoft.CognitiveServices/accounts/deployments@2026-05-01' = {
  parent: foundry
  name: embeddingModel
  sku: {
    name: 'GlobalStandard'
    capacity: embeddingModelCapacity
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: embeddingModel
      version: embeddingModelVersions[embeddingModel]
    }
  }
  // Serialize deployments — parallel create against the same account fails.
  dependsOn: [
    chat
  ]
}

output accountName string = foundry.name
output accountId string = foundry.id
// The Responses API is exposed on the Foundry resource endpoint.
output endpoint string = 'https://${foundry.name}.services.ai.azure.com'
output projectName string = project.name
output projectId string = project.id
output projectEndpoint string = project.properties.endpoints['AI Foundry API']
output projectPrincipalId string = project.identity.principalId
output embeddingDimensions int = embeddingDimensions[embeddingModel]
