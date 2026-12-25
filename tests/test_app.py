"""Dashboard smoke tests with Streamlit's AppTest (no browser, no API calls)."""
import shutil
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import triage as t  # noqa: E402


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    for f in (ROOT / "output").glob("ai_findings_*.json"):
        shutil.copy(f, tmp_path)
    monkeypatch.setattr(t, "OUT", tmp_path)
    return tmp_path


def app(page: int) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.query_params["page"] = str(page)
    return at.run()


@pytest.mark.parametrize("page", [0, 1, 2, 4])
def test_pages_render(out_dir, page):
    at = app(page)
    assert not at.exception


def test_load_demo_then_save_planner_decision(out_dir):
    at = app(3)
    at.button[1].click().run()  # Load saved demo
    assert not at.exception
    assert any("Saved demo" in m.value for m in at.markdown)
    at.radio(key="d_SH-0806-GR").set_value("Reject")
    at.text_input(key="n_SH-0806-GR").set_value("Supply already fixed")
    next(b for b in at.button if b.label == "Save decision" and "SH-0806-GR" in str(b.form_id)).click().run()
    log = (out_dir / "planner_decisions.csv").read_text()
    assert "SH-0806-GR" in log and "Reject" in log and "Supply already fixed" in log


def test_live_run_marks_results_live(out_dir, monkeypatch):
    saved, _ = t.load_cache("claude-opus-5-5", t.prompt_fingerprint(
        t.build_prompt(*(lambda m, r, k, w: (m[m.flagged], r))(*t.run_pipeline())), "claude-opus-5-5"))
    run = {"seconds": 41.0, "input_tokens": 5000, "output_tokens": 3000, "cost_usd": 0.08, "source": "api"}
    monkeypatch.setattr(t, "ask_claude", lambda prompt, model, api_key=None: (saved, run))
    at = app(3)
    at.button[0].click().run()  # Run AI analysis
    assert not at.exception
    assert any("Live run" in m.value for m in at.markdown)


def test_failed_live_run_shows_error_and_no_key_is_saved(out_dir, monkeypatch):
    def boom(prompt, model, api_key=None):
        raise RuntimeError("bad key")
    monkeypatch.setattr(t, "ask_claude", boom)
    at = app(3)
    at.text_input[0].set_value("sk-test-not-real")
    at.button[0].click().run()
    assert any("live run failed" in e.value for e in at.error)
    assert not any("sk-test-not-real" in p.read_text() for p in out_dir.iterdir() if p.is_file())


def test_azure_openai_provider_runs_through_ask_model_and_shows_no_guessed_cost(out_dir, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://contoso.openai.azure.com")
    monkeypatch.setenv("TRIAGE_PROVIDER", "azure-openai")
    monkeypatch.setenv("TRIAGE_MODEL", "triage")
    saved, _ = t.load_cache("claude-opus-5-5", t.prompt_fingerprint(
        t.build_prompt(*(lambda m, r, k, w: (m[m.flagged], r))(*t.run_pipeline())), "claude-opus-5-5"))
    calls = []
    run = {"seconds": 12.0, "input_tokens": 5000, "output_tokens": 3000, "cost_usd": None, "source": "api",
           "provider": "azure-openai"}

    def fake(prompt, model, provider, api_key=None):
        calls.append((model, provider))
        return saved, run

    monkeypatch.setattr(t, "ask_model", fake)
    at = app(3)
    assert at.selectbox[0].value == "azure-openai"
    at.button[0].click().run()
    assert not at.exception
    assert calls == [("triage", "azure-openai")]
    live = [m.value for m in at.markdown if "Live run" in m.value]
    assert live and "$" not in live[0]
    assert (out_dir / "ai_findings_azure-openai_triage.json").exists()
