# Deploy to Azure

The dashboard runs as one container in Azure Container Apps. `infra/main.bicep` creates everything, and
`.github/workflows/deploy-azure.yml` builds and rolls out each new version. Nothing secret is stored in
GitHub, and with the default settings nothing secret is stored anywhere: the app reaches Azure OpenAI with its
managed identity.

```mermaid
flowchart LR
  gh[GitHub Actions] -- OIDC sign-in --> arm[Azure Resource Manager]
  gh -- az acr build --> acr[(Container Registry)]
  subgraph rg[Resource group]
    app[Container App: Streamlit] -- pull with managed identity --> acr
    app -- Entra token, no key --> aoai[Azure OpenAI deployment]
    app -- decision log --> files[(Azure Files share)]
    app -- logs --> law[(Log Analytics)]
  end
  user[Planner's browser] -- HTTPS --> app
```

## What the template creates

| Resource | Why |
| --- | --- |
| User-assigned managed identity | Pulls the image and calls Azure OpenAI without keys |
| Container Registry (Basic) | Holds the images CI builds. Admin user is off |
| Azure OpenAI account and one model deployment (optional) | Local (key) auth is turned off. The identity gets the Cognitive Services OpenAI User role |
| Storage account and file share (when `persistDecisions = true`) | Keeps `planner_decisions.csv` across restarts, mounted at `/data`. Off by default: Express environments, which new subscriptions often get, cannot mount Azure Files |
| Log Analytics workspace | Container logs |
| Container Apps environment and app | HTTPS ingress, health probes on `/_stcore/health`, scales to zero when idle |

The app runs at most one replica, because the decision log is a CSV file and one writer keeps it consistent.
One replica also keeps each browser's Streamlit websocket on the same instance.

## One-time setup

1. Sign in and create a resource group:

   ```sh
   az login
   az group create -n rg-forecast-triage -l eastus2
   ```

2. Let GitHub Actions deploy with OpenID Connect (no client secret). Create an app registration, a federated
   credential for this repository's `production` environment, and give it Contributor and User Access
   Administrator on the resource group (the second one is needed to create the role assignments):

   ```sh
   APP_ID=$(az ad app create --display-name gh-forecast-triage --query appId -o tsv)
   az ad sp create --id "$APP_ID"
   az ad app federated-credential create --id "$APP_ID" --parameters '{
     "name": "github-production",
     "issuer": "https://token.actions.githubusercontent.com",
     "subject": "repo:Avi0790/forecast-exception-triage:environment:production",
     "audiences": ["api://AzureADTokenExchange"]
   }'
   RG_ID=$(az group show -n rg-forecast-triage --query id -o tsv)
   az role assignment create --assignee "$APP_ID" --role Contributor --scope "$RG_ID"
   az role assignment create --assignee "$APP_ID" --role "User Access Administrator" --scope "$RG_ID"
   ```

3. In the GitHub repository, add the variables `AZURE_CLIENT_ID` (the app id), `AZURE_TENANT_ID`,
   `AZURE_SUBSCRIPTION_ID` and `AZURE_RESOURCE_GROUP`. The deploy workflow stays off until `AZURE_CLIENT_ID`
   is set.

4. Run the **deploy-azure** workflow (or push to `main`). It applies the template, builds the image in the
   registry, rolls it out through the template, and checks the health endpoint. The app URL is in the
   deployment outputs.

## On an Azure for Students subscription

This is how the live demo is deployed. Student subscriptions have three limits, and the template handles each:

- **Allowed regions only.** Check with `az policy assignment list` and pass a region your subscription allows
  (the demo uses `northcentralus`).
- **No ACR Tasks,** so `az acr build` is refused. The `publish-image` workflow builds the image in GitHub Actions
  and pushes it to `ghcr.io/avi0790/forecast-exception-triage`, a public package the app pulls directly.
- **Express Container Apps environment,** which cannot mount Azure Files or use sticky sessions. Leave
  `persistDecisions` off (the default). The decision log then resets when the app restarts.

```sh
az group create -n rg-forecast-triage -l northcentralus
az deployment group create -g rg-forecast-triage -f infra/main.bicep -p infra/main.bicepparam \
  -p deployAzureOpenAI=false aiProvider=anthropic \
  image=ghcr.io/avi0790/forecast-exception-triage:<commit sha>
```

## Choosing the model

| Setting in `infra/main.bicepparam` | Result |
| --- | --- |
| `deployAzureOpenAI = true` (default) | Creates the Azure OpenAI deployment named `triage` and points the app at it |
| `openAIModelName`, `openAIModelVersion` | Pick a model your region offers. Check with `az cognitiveservices model list -l <region>` |
| `foundryResourceName` | Use Claude deployed in Microsoft Foundry. Grant the app's identity the Azure AI User role on that resource |
| `anthropicApiKey` | Use the Anthropic API. Stored as a Container Apps secret, never in the image |

Whatever the model, its answers go through the same checks: every number it cites is compared with the
computed metrics, and every flagged SKU must be explained exactly once.

## Deploy by hand

```sh
az deployment group create -g rg-forecast-triage -f infra/main.bicep -p infra/main.bicepparam
REG=$(az deployment group show -g rg-forecast-triage -n main --query properties.outputs.registryName.value -o tsv)
az acr build -r "$REG" -t triage:v1 .
az deployment group create -g rg-forecast-triage -f infra/main.bicep -p infra/main.bicepparam \
  -p image="$(az acr show -n "$REG" --query loginServer -o tsv)/triage:v1"
```

## Cost

With scale to zero and the Basic registry, an idle deployment costs a few dollars a month (registry and
storage). Model calls are billed by the Azure OpenAI deployment. Remove everything with
`az group delete -n rg-forecast-triage`.
