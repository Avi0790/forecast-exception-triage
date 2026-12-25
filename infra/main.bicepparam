using './main.bicep'

param appName = 'fctriage'
param aiProvider = 'azure-openai'
param deployAzureOpenAI = true
param openAIModelName = 'gpt-4.1-mini'
param openAIModelVersion = '2025-04-14'
param minReplicas = 0
