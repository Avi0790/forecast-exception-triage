"""Where the diagnosis model runs. Every provider gets the same system text, prompt and JSON schema, and
returns the same pydantic object, so the validation in triage.py checks every provider's work the same way.

Providers and their settings (environment variables):

  anthropic      Claude through the Anthropic API.
                 ANTHROPIC_API_KEY, or an `ant auth login` profile. Model: a Claude model id.
  foundry        Claude on Microsoft Foundry (Azure).
                 ANTHROPIC_FOUNDRY_RESOURCE, plus ANTHROPIC_FOUNDRY_API_KEY or Microsoft Entra ID
                 (azure-identity: a managed identity in Azure, `az login` on a laptop). Model: a Claude model id.
  azure-openai   A model deployed in Azure OpenAI.
                 AZURE_OPENAI_ENDPOINT, plus AZURE_OPENAI_API_KEY or Entra ID. Model: the deployment name.
                 AZURE_OPENAI_API_VERSION is optional.
  databricks     A Databricks Model Serving endpoint (for example a Foundation Model API endpoint).
                 DATABRICKS_HOST and DATABRICKS_TOKEN, or the app's own identity inside Databricks Apps.
                 Model: the serving endpoint name.

Optional SDKs (openai, azure-identity, databricks-sdk) are imported only when their provider is used.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Optional, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

PROVIDERS = ("anthropic", "foundry", "azure-openai", "databricks")
LABELS = {
    "anthropic": "Anthropic API",
    "foundry": "Claude on Microsoft Foundry",
    "azure-openai": "Azure OpenAI",
    "databricks": "Databricks Model Serving",
}
AZURE_OPENAI_API_VERSION = "2024-10-21"  # first GA version with structured outputs
ENTRA_SCOPES = {"foundry": "https://ai.azure.com/.default", "azure-openai": "https://cognitiveservices.azure.com/.default"}
TIMEOUT_SECONDS = 300
MAX_TOKENS = 16000


class ProviderError(RuntimeError):
    """A provider is not set up, or its answer could not be used. The message says what to fix."""


def configured(env: Optional[dict] = None) -> list[str]:
    """Providers that have the settings they need. The Anthropic API is always offered (it can use a typed key)."""
    env = os.environ if env is None else env
    found = ["anthropic"]
    if env.get("ANTHROPIC_FOUNDRY_RESOURCE") or env.get("ANTHROPIC_FOUNDRY_BASE_URL"):
        found.append("foundry")
    if env.get("AZURE_OPENAI_ENDPOINT"):
        found.append("azure-openai")
    if env.get("DATABRICKS_HOST") or env.get("DATABRICKS_APP_NAME"):
        found.append("databricks")
    return found


def default_provider(env: Optional[dict] = None) -> str:
    env = os.environ if env is None else env
    chosen = env.get("TRIAGE_PROVIDER", "anthropic")
    if chosen not in PROVIDERS:
        raise ProviderError(f"TRIAGE_PROVIDER must be one of {', '.join(PROVIDERS)}, not {chosen!r}.")
    return chosen


def _entra_token_provider(scope: str) -> Callable[[], str]:
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ProviderError("Keyless Azure sign-in needs the azure-identity package: pip install azure-identity") from err
    return get_bearer_token_provider(DefaultAzureCredential(), scope)


def _run_record(started: float, model: str, provider: str, input_tokens: int, output_tokens: int,
                prices: dict[str, tuple[float, float]]) -> dict:
    pin, pout = prices.get(model, (None, None))
    return {
        "seconds": round(time.time() - started, 1),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # Only priced when the model's public per-token price is known. Azure and Databricks bill per deployment.
        "cost_usd": round((input_tokens * pin + output_tokens * pout) / 1e6, 4) if pin is not None else None,
        "source": "api",
        "provider": provider,
        "measured_at": time.strftime("%Y-%m-%d %H:%M"),
    }


# ---------------------------------------------------------------- Claude (Anthropic API or Foundry)
def _claude_client(provider: str, api_key: Optional[str]):
    import anthropic

    if provider == "anthropic":
        # A typed key is used for this call only. Otherwise the SDK reads ANTHROPIC_API_KEY or `ant auth login`.
        return anthropic.Anthropic(api_key=api_key, timeout=TIMEOUT_SECONDS) if api_key else anthropic.Anthropic(timeout=TIMEOUT_SECONDS)
    key = api_key or os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")
    resource = os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE")
    base_url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
    if not (resource or base_url):
        raise ProviderError("Set ANTHROPIC_FOUNDRY_RESOURCE to your Microsoft Foundry resource name.")
    where = {"base_url": base_url} if base_url else {"resource": resource}
    if key:
        return anthropic.AnthropicFoundry(api_key=key, timeout=TIMEOUT_SECONDS, **where)
    return anthropic.AnthropicFoundry(azure_ad_token_provider=_entra_token_provider(ENTRA_SCOPES["foundry"]),
                                      timeout=TIMEOUT_SECONDS, **where)


def _ask_claude(provider, system, prompt, schema, model, api_key, prices):
    client = _claude_client(provider, api_key)
    started = time.time()
    response = client.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
    )
    if response.stop_reason == "refusal":
        raise ProviderError("The model declined the request.")
    if response.parsed_output is None:
        raise ProviderError(f"The answer did not match the schema (stop reason: {response.stop_reason}).")
    u = response.usage
    return response.parsed_output, _run_record(started, model, provider, u.input_tokens, u.output_tokens, prices)


# ---------------------------------------------------------------- OpenAI-compatible (Azure OpenAI, Databricks)
def _openai_client(provider: str, api_key: Optional[str]):
    if provider == "azure-openai":
        try:
            from openai import AzureOpenAI
        except ImportError as err:
            raise ProviderError("Azure OpenAI needs the openai package: pip install openai") from err
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise ProviderError("Set AZURE_OPENAI_ENDPOINT, for example https://my-resource.openai.azure.com")
        version = os.environ.get("AZURE_OPENAI_API_VERSION", AZURE_OPENAI_API_VERSION)
        key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        if key:
            return AzureOpenAI(azure_endpoint=endpoint, api_key=key, api_version=version, timeout=TIMEOUT_SECONDS)
        return AzureOpenAI(azure_endpoint=endpoint, api_version=version, timeout=TIMEOUT_SECONDS,
                           azure_ad_token_provider=_entra_token_provider(ENTRA_SCOPES["azure-openai"]))
    try:
        from databricks.sdk import WorkspaceClient
        from openai import OpenAI
    except ImportError as err:
        raise ProviderError("Databricks needs the databricks-sdk and openai packages: "
                            "pip install databricks-sdk openai") from err
    # Model Serving speaks the OpenAI chat API under /serving-endpoints. Inside Databricks Apps the SDK signs in
    # as the app's service principal; elsewhere it reads DATABRICKS_HOST and DATABRICKS_TOKEN or a CLI profile.
    workspace = WorkspaceClient()
    auth = workspace.config.authenticate().get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise ProviderError("Could not get a Databricks token. Set DATABRICKS_HOST and DATABRICKS_TOKEN.")
    return OpenAI(base_url=workspace.config.host.rstrip("/") + "/serving-endpoints",
                  api_key=auth.removeprefix("Bearer "), timeout=TIMEOUT_SECONDS)


def _ask_openai_compatible(provider, system, prompt, schema, model, api_key, prices):
    client = _openai_client(provider, api_key)
    started = time.time()
    completion = client.chat.completions.parse(
        model=model,  # Azure: the deployment name. Databricks: the serving endpoint name.
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        response_format=schema,
        max_completion_tokens=MAX_TOKENS,
    )
    message = completion.choices[0].message
    if getattr(message, "refusal", None):
        raise ProviderError("The model declined the request.")
    if message.parsed is None:
        raise ProviderError(f"The answer did not match the schema (finish reason: {completion.choices[0].finish_reason}).")
    u = completion.usage
    return message.parsed, _run_record(started, model, provider, u.prompt_tokens if u else 0,
                                       u.completion_tokens if u else 0, prices)


def ask(provider: str, *, system: str, prompt: str, schema: type[T], model: str,
        api_key: Optional[str] = None, prices: Optional[dict] = None) -> tuple[T, dict]:
    """Sends one structured request and returns (parsed answer, run record with time and tokens)."""
    if provider not in PROVIDERS:
        raise ProviderError(f"Unknown provider {provider!r}. Choose one of {', '.join(PROVIDERS)}.")
    if not model:
        raise ProviderError("Choose a model (for Azure OpenAI the deployment name, for Databricks the endpoint name).")
    handler = _ask_claude if provider in ("anthropic", "foundry") else _ask_openai_compatible
    return handler(provider, system, prompt, schema, model, api_key, prices or {})
