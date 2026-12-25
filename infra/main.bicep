// Forecast Exception Triage on Azure Container Apps.
//
// Creates: Log Analytics, a container registry, a user-assigned managed identity, an Azure Files share for the
// planner decision log, a Container Apps environment and the app itself. Optionally creates an Azure OpenAI
// resource with one model deployment and lets the app call it with its managed identity (no keys anywhere).
//
// Deploy (see docs/deploy-azure.md):
//   az deployment group create -g <group> -f infra/main.bicep -p infra/main.bicepparam

targetScope = 'resourceGroup'

@description('Short name used in every resource name. Lowercase letters and numbers.')
@minLength(3)
@maxLength(12)
param appName string = 'fctriage'

param location string = resourceGroup().location

@description('Image to run: the placeholder, an image in this registry, or a public one such as ghcr.io/avi0790/forecast-exception-triage:<sha>.')
param image string = 'mcr.microsoft.com/k8se/quickstart:latest'

@description('Which AI provider the dashboard selects first: anthropic, foundry, azure-openai or databricks.')
@allowed(['anthropic', 'foundry', 'azure-openai', 'databricks'])
param aiProvider string = 'azure-openai'

@description('Create an Azure OpenAI resource and model deployment that the app reaches with its managed identity.')
param deployAzureOpenAI bool = true

@description('Model to deploy in Azure OpenAI. Check which models and versions your region offers.')
param openAIModelName string = 'gpt-4.1-mini'
param openAIModelVersion string = '2025-04-14'
@description('Deployment capacity in thousands of tokens per minute.')
param openAICapacity int = 30

@description('Name of an existing Microsoft Foundry resource with Claude deployed, if you use the foundry provider.')
param foundryResourceName string = ''

@secure()
@description('Optional. Only needed for the anthropic provider. Stored as a Container Apps secret.')
param anthropicApiKey string = ''

@description('Mount an Azure Files share so the planner decision log survives restarts. Needs a Container Apps environment that supports storage; new subscriptions often get an Express environment, which does not.')
param persistDecisions bool = false

@description('0 lets the app scale to zero when idle (cheapest). 1 keeps it warm.')
@minValue(0)
@maxValue(1)
param minReplicas int = 0

param tags object = { app: 'forecast-exception-triage' }

var suffix = uniqueString(resourceGroup().id, appName)
var acrPullRole = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var openAIUserRole = '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd' // Cognitive Services OpenAI User
var openAIDeploymentName = 'triage'

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${appName}-logs-${suffix}'
  location: location
  tags: tags
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${appName}-id'
  location: location
  tags: tags
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: '${appName}acr${suffix}'
  location: location
  tags: tags
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: registry
  name: guid(registry.id, identity.id, acrPullRole)
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRole)
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = if (persistDecisions) {
  name: take('${appName}${suffix}', 24)
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
  }
}

resource fileService 'Microsoft.Storage/storageAccounts/fileServices@2023-05-01' = if (persistDecisions) {
  parent: storage
  name: 'default'
}

resource share 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = if (persistDecisions) {
  parent: fileService
  name: 'decisions'
  properties: { shareQuota: 1 }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource envStorage 'Microsoft.App/managedEnvironments/storages@2024-03-01' = if (persistDecisions) {
  parent: env
  name: 'decisions'
  properties: {
    azureFile: {
      accountName: storage!.name
      accountKey: storage!.listKeys().keys[0].value
      shareName: 'decisions'
      accessMode: 'ReadWrite'
    }
  }
}

resource openAI 'Microsoft.CognitiveServices/accounts@2024-10-01' = if (deployAzureOpenAI) {
  name: '${appName}-aoai-${suffix}'
  location: location
  tags: tags
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${appName}-aoai-${suffix}'
    disableLocalAuth: true // Entra ID only: the app signs in with its managed identity
    publicNetworkAccess: 'Enabled'
  }
}

resource openAIDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = if (deployAzureOpenAI) {
  parent: openAI
  name: openAIDeploymentName
  sku: {
    name: 'GlobalStandard'
    capacity: openAICapacity
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: openAIModelName
      version: openAIModelVersion
    }
  }
}

resource openAIUser 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (deployAzureOpenAI) {
  scope: openAI
  name: guid(resourceId('Microsoft.CognitiveServices/accounts', '${appName}-aoai-${suffix}'), identity.id, openAIUserRole)
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', openAIUserRole)
  }
}

var baseEnv = [
  { name: 'TRIAGE_PROVIDER', value: aiProvider }
  // DefaultAzureCredential picks the user-assigned identity by its client id.
  { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
]
var openAIEnv = deployAzureOpenAI
  ? [
      { name: 'AZURE_OPENAI_ENDPOINT', value: 'https://${appName}-aoai-${suffix}.openai.azure.com' }
      { name: 'TRIAGE_MODEL', value: openAIDeploymentName }
    ]
  : []
var decisionsEnv = persistDecisions ? [{ name: 'TRIAGE_DECISIONS_DIR', value: '/data' }] : []
var foundryEnv = empty(foundryResourceName) ? [] : [{ name: 'ANTHROPIC_FOUNDRY_RESOURCE', value: foundryResourceName }]
var anthropicEnv = empty(anthropicApiKey) ? [] : [{ name: 'ANTHROPIC_API_KEY', secretRef: 'anthropic-api-key' }]
var secrets = empty(anthropicApiKey) ? [] : [{ name: 'anthropic-api-key', value: anthropicApiKey }]
// The first deployment can run Microsoft's placeholder image, which listens on port 80. Every real image is
// the Streamlit app on 8501, whether it comes from this registry or a public one such as ghcr.io.
var isPlaceholder = startsWith(image, 'mcr.microsoft.com/k8se/quickstart')

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  tags: union(tags, { 'azd-service-name': 'web' })
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: isPlaceholder ? 80 : 8501
        transport: 'auto'
        allowInsecure: false
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: identity.id
        }
      ]
      secrets: secrets
    }
    template: {
      containers: [
        {
          name: 'web'
          image: image
          resources: { cpu: json('1.0'), memory: '2Gi' }
          env: concat(baseEnv, decisionsEnv, openAIEnv, foundryEnv, anthropicEnv)
          volumeMounts: persistDecisions ? [{ volumeName: 'decisions', mountPath: '/data' }] : []
          probes: !isPlaceholder
            ? [
                {
                  type: 'Liveness'
                  httpGet: { path: '/_stcore/health', port: 8501 }
                  periodSeconds: 30
                }
                {
                  type: 'Readiness'
                  httpGet: { path: '/_stcore/health', port: 8501 }
                  periodSeconds: 10
                }
              ]
            : []
        }
      ]
      volumes: persistDecisions
        ? [
            {
              name: 'decisions'
              storageType: 'AzureFile'
              storageName: 'decisions'
            }
          ]
        : []
      // One replica at most: the decision log is a CSV file, and one writer keeps it consistent. One replica
      // also keeps each browser's Streamlit websocket on the same instance without sticky sessions, which
      // Express environments do not offer.
      scale: { minReplicas: minReplicas, maxReplicas: 1 }
    }
  }
  dependsOn: [acrPull, envStorage]
}

output appUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output registryLoginServer string = registry.properties.loginServer
output registryName string = registry.name
output identityClientId string = identity.properties.clientId
output azureOpenAIEndpoint string = deployAzureOpenAI ? 'https://${appName}-aoai-${suffix}.openai.azure.com' : ''
