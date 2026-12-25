"""Providers: settings detection, client setup, and a full parse through each SDK with the network mocked."""
import json
from types import SimpleNamespace

import httpx2
import pytest

import providers as pv
import triage as t

FINDING = {
    "sku": "SH-0806-GR",
    "issue_type": "stockout",
    "headline": "Stockouts hid demand",
    "evidence": "On hand was zero in 3 weeks.",
    "cited_numbers": [{"metric": "stockout_weeks", "value": 3}],
    "recommended_action": "Keep the baseline and fix supply.",
    "suggested_forecast_change_pct": None,
    "confidence": "high",
}
ANSWER = {"findings": [FINDING], "sop_summary": "One SKU needs supply action."}


def test_configured_providers_follow_the_environment():
    assert pv.configured({}) == ["anthropic"]
    env = {"ANTHROPIC_FOUNDRY_RESOURCE": "r", "AZURE_OPENAI_ENDPOINT": "https://x", "DATABRICKS_HOST": "https://d"}
    assert pv.configured(env) == ["anthropic", "foundry", "azure-openai", "databricks"]
    assert pv.configured({"DATABRICKS_APP_NAME": "triage"}) == ["anthropic", "databricks"]


def test_default_provider_rejects_unknown_names():
    assert pv.default_provider({}) == "anthropic"
    assert pv.default_provider({"TRIAGE_PROVIDER": "azure-openai"}) == "azure-openai"
    with pytest.raises(pv.ProviderError, match="must be one of"):
        pv.default_provider({"TRIAGE_PROVIDER": "openai"})


def test_missing_settings_explain_what_to_set(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
    with pytest.raises(pv.ProviderError, match="AZURE_OPENAI_ENDPOINT"):
        pv.ask("azure-openai", system="s", prompt="p", schema=t.TriageResult, model="dep")
    with pytest.raises(pv.ProviderError, match="ANTHROPIC_FOUNDRY_RESOURCE"):
        pv.ask("foundry", system="s", prompt="p", schema=t.TriageResult, model="claude-opus-5-5")
    with pytest.raises(pv.ProviderError, match="Choose a model"):
        pv.ask("azure-openai", system="s", prompt="p", schema=t.TriageResult, model="")


def test_foundry_client_targets_the_resource_and_can_go_keyless(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "contoso-ai")
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    keyed = pv._claude_client("foundry", "typed-key")
    assert str(keyed.base_url) == "https://contoso-ai.services.ai.azure.com/anthropic/"
    scopes = []
    monkeypatch.setattr(pv, "_entra_token_provider", lambda scope: scopes.append(scope) or (lambda: "token"))
    pv._claude_client("foundry", None)
    assert scopes == ["https://ai.azure.com/.default"]


def test_azure_openai_uses_entra_when_there_is_no_key(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://contoso.openai.azure.com")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    scopes = []
    monkeypatch.setattr(pv, "_entra_token_provider", lambda scope: scopes.append(scope) or (lambda: "token"))
    client = pv._openai_client("azure-openai", None)
    assert str(client.base_url) == "https://contoso.openai.azure.com/openai/"
    assert scopes == ["https://cognitiveservices.azure.com/.default"]


def _mock_http(handler):
    return httpx2.Client(transport=httpx2.MockTransport(handler))


def test_azure_openai_round_trip_sends_a_strict_schema_and_parses_the_answer(monkeypatch):
    """The real openai SDK, with only the HTTP layer replaced: proves the schema is accepted in strict mode."""
    from openai import AzureOpenAI

    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(ANSWER), "refusal": None}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
        })

    client = AzureOpenAI(azure_endpoint="https://contoso.openai.azure.com", api_key="k",
                         api_version=pv.AZURE_OPENAI_API_VERSION, http_client=_mock_http(handler))
    monkeypatch.setattr(pv, "_openai_client", lambda provider, key: client)
    result, run = t.ask_model("prompt text", "triage-gpt", "azure-openai")

    assert result.findings[0].sku == "SH-0806-GR"
    assert "/openai/deployments/triage-gpt/chat/completions" in seen["url"]
    fmt = seen["body"]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert seen["body"]["messages"][0] == {"role": "system", "content": t.SYSTEM}
    assert run["provider"] == "azure-openai" and run["input_tokens"] == 1200
    assert run["cost_usd"] is None, "Azure bills per deployment, so no per-token price is guessed"


def test_anthropic_round_trip_parses_and_prices_the_run(monkeypatch):
    import anthropic

    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "claude-haiku-5-5"
        return httpx2.Response(200, json={
            "id": "m1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": json.dumps(ANSWER)}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000},
        })

    client = anthropic.Anthropic(api_key="k", http_client=_mock_http(handler))
    monkeypatch.setattr(pv, "_claude_client", lambda provider, key: client)
    result, run = t.ask_claude("prompt text", "claude-haiku-5-5")
    assert result.sop_summary.startswith("One SKU")
    assert run["cost_usd"] == pytest.approx(0.10 + 0.05)


def test_refusals_and_unparseable_answers_become_clear_errors(monkeypatch):
    def fake(parsed, refusal=None, finish="stop"):
        message = SimpleNamespace(parsed=parsed, refusal=refusal)
        completion = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=lambda **_: completion)))

    monkeypatch.setattr(pv, "_openai_client", lambda provider, key: fake(None, refusal="no"))
    with pytest.raises(SystemExit, match="declined"):
        t.ask_model("p", "dep", "databricks")
    monkeypatch.setattr(pv, "_openai_client", lambda provider, key: fake(None, finish="length"))
    with pytest.raises(SystemExit, match="did not match the schema.*length"):
        t.ask_model("p", "dep", "databricks")


def test_saved_answers_are_kept_per_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "OUT", tmp_path)
    result = t.TriageResult.model_validate(ANSWER)
    t.save_cache("gpt/4.1 mini", "fp", result, {}, "azure-openai")
    assert (tmp_path / "ai_findings_azure-openai_gpt-4.1-mini.json").exists()
    assert t.load_cache("gpt/4.1 mini", "fp", "azure-openai")[0] == result
    with pytest.raises(SystemExit, match="No saved answer"):
        t.load_cache("gpt/4.1 mini", "fp")


def test_databricks_client_points_at_serving_endpoints(monkeypatch):
    """The SDK's own sign-in (token, OAuth or app identity) supplies the bearer token. Network is not touched."""
    import databricks.sdk

    class FakeWorkspace:
        config = SimpleNamespace(host="https://adb-123.azuredatabricks.net/",
                                 authenticate=lambda: {"Authorization": "Bearer oauth-token"})

    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", FakeWorkspace)
    client = pv._openai_client("databricks", None)
    assert str(client.base_url) == "https://adb-123.azuredatabricks.net/serving-endpoints/"
    assert client.api_key == "oauth-token"
