param name string
param location string
param tags object

resource mi 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: name
  location: location
  tags: tags
}

output name string = mi.name
output principalId string = mi.properties.principalId
output clientId string = mi.properties.clientId
output resourceId string = mi.id
