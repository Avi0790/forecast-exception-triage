"""Edge-case tests: run with `pytest`."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import triage as t  # noqa: E402


def frame(rows):
    cols = ["week_ending", "sku", "forecast_units", "actual_units", "on_hand_units", "promo_flag"]
    df = pd.DataFrame(rows, columns=cols)
    df["description"], df["category"] = "Test item", "Test"
    return df


def weeks(n=13):
    return [d.date().isoformat() for d in pd.date_range(end="2026-12-12", periods=n, freq="W-SAT")]


def test_zero_actuals_give_nan_not_error():
    df = frame([(w, "A", 10, 0, 5, 0) for w in weeks()])
    m, _ = t.compute_metrics(df)
    assert pd.isna(m.loc[0, "wape_pct"]) and pd.isna(m.loc[0, "bias_pct"])
    flagged = t.flag_exceptions(m)
    assert flagged.loc[0, "flagged"] and "zero sales" in flagged.loc[0, "flag_reasons"]


def test_perfect_forecast_has_zero_tracking_signal():
    df = frame([(w, "A", 10, 10, 30, 0) for w in weeks()])
    m, _ = t.compute_metrics(df)
    assert m.loc[0, "tracking_signal"] == 0 and m.loc[0, "wape_pct"] == 0


def test_adjusted_wape_ignores_stockout_and_promo_weeks():
    rows = [(w, "A", 10, 10, 30, 0) for w in weeks(11)]
    rows += [("2026-12-05", "A", 10, 0, 0, 0), ("2026-12-12", "A", 10, 30, 30, 1)]
    m, _ = t.compute_metrics(frame(rows))
    assert m.loc[0, "wape_pct"] > 20 and m.loc[0, "adj_wape_pct"] == 0


def test_duplicate_sku_week_is_rejected():
    df = frame([(w, "A", 10, 10, 30, 0) for w in weeks()] + [(weeks()[0], "A", 1, 1, 1, 0)])
    with pytest.raises(t.DataError, match="repeat"):
        t.check_input(df, None)


def test_blank_values_are_rejected():
    df = frame([(w, "A", 10, None, 30, 0) for w in weeks()])
    with pytest.raises(t.DataError, match="Blank"):
        t.check_input(df, None)


def test_numbers_in_text_skip_sku_ids_and_dates():
    text = "SH-0806-GR was out from 2026-10-24 for 5 weeks, losing $23,650 (45.6%)."
    assert t.numbers_in_text(text, ["SH-0806-GR"]) == [5.0, 23650.0, 45.6]


def test_validation_catches_bad_numbers_duplicates_and_missing():
    df = frame([(w, "A", 10, 20, 30, 0) for w in weeks()] + [(w, "B", 10, 20, 30, 0) for w in weeks()])
    m, review = t.compute_metrics(df)
    flagged = t.flag_exceptions(m)
    f = t.Finding(sku="A", issue_type="under_forecast", headline="A sold 99% more", evidence="x",
                  cited_numbers=[t.CitedNumber(metric="wape_pct", value=12.0)], recommended_action="y",
                  suggested_forecast_change_pct=None, confidence="high")
    checks = t.validate(t.TriageResult(findings=[f, f], sop_summary=""), flagged, review, None)
    assert not checks["cited"].match.any()
    assert not checks["in_text"].found_in_data.any()
    assert checks["duplicate_skus"] == ["A"] and checks["missing_skus"] == ["B"]
    assert checks["diagnosis"] is None  # no answer key needed for real data


def test_cache_is_rejected_when_data_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "OUT", tmp_path)
    result = t.TriageResult(findings=[], sop_summary="")
    t.save_cache("m", t.prompt_fingerprint("prompt v1", "m"), result, {})
    t.load_cache("m", t.prompt_fingerprint("prompt v1", "m"))
    with pytest.raises(SystemExit, match="different data"):
        t.load_cache("m", t.prompt_fingerprint("prompt v2", "m"))


def test_uploaded_data_without_prices_or_answer_key():
    df = frame([(w, "A", 10, 30, 30, 0) for w in weeks()])
    m, review, key, warnings = t.run_pipeline_frames(df)
    assert key is None and any("sku_master" in w for w in warnings)
    assert m.loc[0, "flagged"] and m.loc[0, "priority"] == "Unpriced"


@pytest.mark.parametrize("content, msg", [
    (b"", "is empty"),
    (b"\n\n", "is empty"),
    (b"week_ending,sku,description,category,forecast_units,actual_units,on_hand_units,promo_flag\n", "no data rows"),
])
def test_empty_upload_gives_plain_message(content, msg):
    import io
    with pytest.raises(t.DataError, match=msg):
        t.read_csv_upload(io.BytesIO(content), "sales file")


def test_bad_values_and_bad_price_file_are_rejected():
    df = frame([(w, "A", 10, 10, 5, 0) for w in weeks()])
    bad = df.astype({"actual_units": object})
    bad.loc[0, "actual_units"] = "ten"
    with pytest.raises(t.DataError, match="Non-numeric"):
        t.check_input(bad, None)
    with pytest.raises(t.DataError, match="missing columns"):
        t.check_input(df, pd.DataFrame({"sku": ["A"], "price": [1]}))


def test_planner_decisions_are_kept_per_dataset(tmp_path):
    a = frame([(w, "A", 10, 10, 5, 0) for w in weeks()])
    b = a.assign(actual_units=12)
    id_a, id_b = t.dataset_id(a), t.dataset_id(b)
    assert id_a != id_b
    assert t.dataset_id(a.sample(frac=1, random_state=1)) == id_a  # row order doesn't matter
    log_path = tmp_path / "decisions.csv"
    t.append_decision(log_path, {"timestamp": "2026-12-18 09:00", "dataset_id": id_a, "sku": "A", "decision": "Reject"})
    log = t.read_decisions(log_path)
    assert t.last_decision(log, "A", id_a).decision == "Reject"
    assert t.last_decision(log, "A", id_b) is None  # same SKU, different upload: no carry-over


def test_old_decision_log_without_dataset_id_is_ignored(tmp_path):
    log_path = tmp_path / "decisions.csv"
    log_path.write_text("timestamp,sku,decision\n2026-12-17 10:00,A,Approve\n")
    t.append_decision(log_path, {"timestamp": "2026-12-18 09:00", "dataset_id": "abc", "sku": "A", "decision": "Modify"})
    log = t.read_decisions(log_path)
    assert len(log) == 2 and t.last_decision(log, "A", "abc").decision == "Modify"
    assert t.last_decision(log, "A", "zzz") is None
