"""Forecast Exception Triage: score SKU forecasts, flag exceptions, size them in dollars,
have Claude explain each one for the demand planner, then check Claude's work.

Steps
  1. Check the input data (columns, missing values, duplicate SKU-weeks, negatives).
  2. Python computes accuracy per SKU for the review window: WAPE, bias and tracking signal,
     plus "adjusted" WAPE and bias that leave out stockout and promo weeks, so a planner can
     separate baseline forecast quality from supply and promo effects.
  3. Simple, documented rules flag the SKUs a planner should look at.
  4. Simulated unit cost and price turn each miss into dollars: lost or at-risk margin,
     excess inventory, carrying cost and markdown risk. Exceptions are ranked by dollars.
  5. Claude reads each flagged SKU's weekly history and returns a diagnosis, the evidence and a
     recommended action as structured JSON.
  6. Validation: every number Claude cites, and every number in its text, is checked against the
     computed values; coverage and duplicates are checked; diagnoses are scored against the
     answer key when one exists.
  7. Outputs: an HTML report, an Excel workbook whose formulas recompute the metrics, and data
     for the Streamlit dashboard (app.py).

Run
  python triage.py                       # full run, calls Claude through the API
  python triage.py --model claude-haiku-5-5
  python triage.py --use-cached          # reuse the last Claude answer for this exact data
  python triage.py --no-ai               # metrics, flags and dollars only
  python triage.py --export-prompt DIR   # write the exact prompt, system text and schema
  python triage.py --import-findings FILE --model ID   # store an answer produced elsewhere
  python triage.py --provider azure-openai --model DEPLOYMENT   # see providers.py for each provider's settings
  python triage.py --out /Volumes/main/planning/triage           # write outputs somewhere else
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

import providers

ROOT = Path(__file__).parent
DATA = ROOT / "data"
# Reports, saved answers and the decision log. Containers and Databricks jobs point this at mounted storage.
OUT = Path(os.environ.get("TRIAGE_OUTPUT_DIR") or ROOT / "output")

REVIEW_WEEKS = 13
MODEL = "claude-opus-5-5"
# USD per million tokens (input, output), from Anthropic's published price list
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}

# Exception rules (documented business rules, easy for a planner to change)
WAPE_LIMIT = 0.25          # more than 25% weighted error
BIAS_LIMIT = 0.15          # forecast more than 15% above or below actual in total
TRACKING_LIMIT = 6.0       # running error consistently one direction...
TRACKING_MIN_BIAS = 0.05   # ...and big enough to matter (ignore tiny persistent drift)

# Dollar assumptions (simulated, see README)
HOLDING_RATE = 0.25        # annual carrying cost as a share of unit cost
MARKDOWN_RATE = 0.20       # share of excess inventory value lost to markdowns
PRIORITY_TIERS = [(20000, "Critical"), (5000, "High"), (1000, "Medium"), (0, "Low")]

REQUIRED_COLUMNS = ["week_ending", "sku", "description", "category", "forecast_units",
                    "actual_units", "on_hand_units", "promo_flag"]
UNIT_COLUMNS = ["forecast_units", "actual_units", "on_hand_units"]

IssueType = Literal[
    "over_forecast", "under_forecast", "promo_missed", "stockout", "new_item_volatility",
    "noise_no_action", "other",
]
MetricName = Literal[
    "wape_pct", "bias_pct", "tracking_signal", "adj_wape_pct", "adj_bias_pct", "clean_weeks",
    "stockout_weeks", "promo_weeks", "total_forecast_units", "total_actual_units", "weeks_of_history",
    "est_lost_units", "lost_or_at_risk_margin_usd", "excess_inventory_usd", "carrying_cost_usd",
    "markdown_risk_usd", "exposure_usd",
]
PROMPT_METRICS = list(MetricName.__args__)


class CitedNumber(BaseModel):
    metric: MetricName
    value: float


class Finding(BaseModel):
    sku: str
    issue_type: IssueType
    headline: str
    evidence: str
    cited_numbers: list[CitedNumber]
    recommended_action: str
    suggested_forecast_change_pct: Optional[float]
    confidence: Literal["high", "medium", "low"]


class TriageResult(BaseModel):
    findings: list[Finding]
    sop_summary: str


class DataError(ValueError):
    """The input data can't be scored safely."""


# ---------------------------------------------------------------- 1. load and check
def load_data(data_dir: Path = DATA):
    df = pd.read_csv(data_dir / "sales_forecast.csv")
    master_path = data_dir / "sku_master.csv"
    master = pd.read_csv(master_path) if master_path.exists() else None
    key_path = data_dir / "answer_key.csv"
    answer_key = pd.read_csv(key_path) if key_path.exists() else None  # optional: real data has none
    return df, master, answer_key


MASTER_COLUMNS = ["sku", "unit_price_usd", "unit_cost_usd"]


def read_csv_upload(file, label: str = "file") -> pd.DataFrame:
    """Read an uploaded CSV, turning parser errors into a plain DataError message."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise DataError(f"The {label} is empty. Upload a CSV with a header row and at least one data row.") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        raise DataError(f"The {label} could not be read as a CSV ({type(err).__name__}). "
                        "Save it as comma-separated UTF-8 and try again.") from None
    if df.empty:
        raise DataError(f"The {label} has a header row but no data rows.")
    return df


def dataset_id(df: pd.DataFrame, master: Optional[pd.DataFrame] = None) -> str:
    """Short content hash of the input data, so saved decisions stay tied to the dataset they were made on."""
    h = hashlib.sha256()
    for frame in (df, master):
        if frame is not None:
            canon = frame.reindex(sorted(frame.columns), axis=1)
            canon = canon.sort_values(list(canon.columns)).reset_index(drop=True)
            h.update(canon.to_csv(index=False).encode())
        h.update(b"|")
    return h.hexdigest()[:12]


DECISION_COLUMNS = ["timestamp", "dataset_id", "sku", "model", "ai_issue", "ai_change_pct", "decision",
                    "final_change_pct", "notes", "data_fingerprint"]


def read_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    log = pd.read_csv(path, dtype={"dataset_id": str})
    return log.reindex(columns=DECISION_COLUMNS)  # older logs without dataset_id get a blank one


def append_decision(path: Path, row: dict) -> None:
    log = read_decisions(path)
    log = pd.concat([log, pd.DataFrame([row]).reindex(columns=DECISION_COLUMNS)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False)


def last_decision(log: pd.DataFrame, sku: str, data_id: str) -> Optional[pd.Series]:
    """Latest decision for this SKU on this exact dataset; decisions from other datasets are ignored."""
    hits = log[(log.sku == sku) & (log.dataset_id == data_id)]
    return None if hits.empty else hits.iloc[-1]


def check_input(df: pd.DataFrame, master: Optional[pd.DataFrame]) -> list[str]:
    """Raise DataError on problems that would make the numbers wrong; return softer warnings."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataError(f"Missing columns: {', '.join(missing_cols)}")
    if df.empty:
        raise DataError("The file has no data rows.")
    blanks = df[REQUIRED_COLUMNS].isna().sum()
    if blanks.any():
        raise DataError("Blank values in: " + ", ".join(f"{c} ({n})" for c, n in blanks.items() if n))
    bad_num = [c for c in UNIT_COLUMNS + ["promo_flag"] if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    if bad_num:
        raise DataError("Non-numeric values in: " + ", ".join(bad_num))
    dupes = df.duplicated(["sku", "week_ending"], keep=False)
    if dupes.any():
        examples = df.loc[dupes, ["sku", "week_ending"]].drop_duplicates().head(3).values.tolist()
        raise DataError(f"{int(dupes.sum())} rows repeat a SKU-week, e.g. {examples}")
    negative = (df[UNIT_COLUMNS] < 0).any(axis=1)
    if negative.any():
        raise DataError(f"{int(negative.sum())} rows have negative units")
    # The report groups by these labels. Conflicts would split one SKU into
    # multiple rows and reuse the same clean-week totals on each row.
    labels = df.groupby("sku")[["description", "category"]].nunique()
    if (labels > 1).any().any():
        raise DataError("Use one description and category per SKU across the weekly file.")
    warnings = []
    if master is not None:
        missing_m = [c for c in MASTER_COLUMNS if c not in master.columns]
        if missing_m:
            raise DataError(f"Price and cost file is missing columns: {', '.join(missing_m)}")
    if master is None:
        warnings.append("No sku_master.csv: dollar exposure is skipped.")
    else:
        if master.sku.isna().any() or master.sku.astype(str).str.strip().eq("").any():
            raise DataError("The price and cost file contains a blank SKU.")
        if master.sku.duplicated().any():
            raise DataError("The price and cost file has duplicate SKUs. Supply one row per SKU.")
        for field in ("unit_price_usd", "unit_cost_usd"):
            values = master[field]
            if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
                    or values.isna().any() or not np.isfinite(values).all() or (values < 0).any()):
                raise DataError(f"{field} must contain finite, nonnegative numbers.")
        if (master.unit_price_usd < master.unit_cost_usd).any():
            raise DataError("Below-cost sales require a separate margin model. Omit the price file for unit-only analysis.")
        no_cost = sorted(str(sku) for sku in set(df.sku) - set(master.sku))
        if no_cost:
            warnings.append(f"No price or cost for {len(no_cost)} SKU(s): {', '.join(no_cost[:5])}")
    return warnings


# ---------------------------------------------------------------- 2. metrics
def _safe_pct(num, den):
    return np.where(den > 0, 100 * num / np.where(den > 0, den, 1), np.nan)


def compute_metrics(df: pd.DataFrame, master: Optional[pd.DataFrame] = None):
    weeks = sorted(df.week_ending.unique())
    review = df[df.week_ending.isin(weeks[-REVIEW_WEEKS:])].copy()
    review["error"] = review.actual_units - review.forecast_units
    review["abs_error"] = review.error.abs()
    # Stockout week: nothing on the shelf in a week we expected to sell (ignores pre-launch weeks)
    review["stockout"] = ((review.on_hand_units == 0) & (review.forecast_units > 0)).astype(int)
    not_live = (review.forecast_units == 0) & (review.actual_units == 0)
    # "Clean" weeks show baseline forecast quality: no stockout, no promo, item on sale
    review["clean"] = ((review.stockout == 0) & (review.promo_flag == 0) & ~not_live).astype(int)
    review["lost_units"] = np.where(review.stockout == 1, (review.forecast_units - review.actual_units).clip(lower=0), 0)

    clean = review[review.clean == 1]
    history = df[df.actual_units > 0].groupby("sku").week_ending.nunique().rename("weeks_of_history")
    m = review.groupby(["sku", "description", "category"]).agg(
        total_forecast_units=("forecast_units", "sum"),
        total_actual_units=("actual_units", "sum"),
        sum_abs_error=("abs_error", "sum"),
        sum_error=("error", "sum"),
        mad=("abs_error", "mean"),
        stockout_weeks=("stockout", "sum"),
        promo_weeks=("promo_flag", "sum"),
        clean_weeks=("clean", "sum"),
        est_lost_units=("lost_units", "sum"),
    ).reset_index()
    c = clean.groupby("sku").agg(clean_f=("forecast_units", "sum"), clean_a=("actual_units", "sum"),
                                 clean_abs=("abs_error", "sum"))
    m = m.merge(history, on="sku", how="left").merge(c, on="sku", how="left")
    m[["clean_f", "clean_a", "clean_abs"]] = m[["clean_f", "clean_a", "clean_abs"]].fillna(0)
    m["weeks_of_history"] = m.weeks_of_history.fillna(0).astype(int)

    # Zero actuals -> WAPE and bias are undefined (NaN), not infinite
    m["wape_pct"] = _safe_pct(m.sum_abs_error, m.total_actual_units)
    m["bias_pct"] = _safe_pct(m.total_forecast_units - m.total_actual_units, m.total_actual_units)  # + = too high
    m["adj_wape_pct"] = _safe_pct(m.clean_abs, m.clean_a)
    m["adj_bias_pct"] = _safe_pct(m.clean_f - m.clean_a, m.clean_a)
    # Perfect forecast -> MAD is 0 -> tracking signal 0
    m["tracking_signal"] = np.where(m.mad > 0, m.sum_error / m.mad.where(m.mad > 0, 1), 0.0)
    m = m.round({"wape_pct": 1, "bias_pct": 1, "adj_wape_pct": 1, "adj_bias_pct": 1, "tracking_signal": 1})
    return add_dollars(m, master), review


def add_dollars(m: pd.DataFrame, master: Optional[pd.DataFrame]) -> pd.DataFrame:
    m = m.copy()
    if master is None:
        for col in ["lost_or_at_risk_margin_usd", "excess_inventory_usd", "carrying_cost_usd",
                    "markdown_risk_usd", "exposure_usd"]:
            m[col] = np.nan
        return m
    fields = MASTER_COLUMNS + (["lead_time_weeks"] if "lead_time_weeks" in master else [])
    m = m.merge(master[fields], on="sku", how="left", validate="one_to_one")
    margin = m.unit_price_usd - m.unit_cost_usd
    over_units = (m.clean_f - m.clean_a).clip(lower=0)    # baseline built too much
    under_units = (m.clean_a - m.clean_f).clip(lower=0)   # baseline too low: next weeks at risk
    m["lost_or_at_risk_margin_usd"] = ((m.est_lost_units + under_units) * margin).round(0)
    m["excess_inventory_usd"] = (over_units * m.unit_cost_usd).round(0)
    m["carrying_cost_usd"] = (m.excess_inventory_usd * HOLDING_RATE * REVIEW_WEEKS / 52).round(0)
    m["markdown_risk_usd"] = (m.excess_inventory_usd * MARKDOWN_RATE).round(0)
    m["exposure_usd"] = m.lost_or_at_risk_margin_usd + m.carrying_cost_usd + m.markdown_risk_usd
    return m


def priority(exposure) -> str:
    if pd.isna(exposure):
        return "Unpriced"
    return next(label for floor, label in PRIORITY_TIERS if exposure >= floor)


# ---------------------------------------------------------------- 3. flags
def flag_exceptions(m: pd.DataFrame) -> pd.DataFrame:
    reasons = []
    for _, r in m.iterrows():
        why = []
        if pd.notna(r.wape_pct) and r.wape_pct > WAPE_LIMIT * 100:
            why.append(f"WAPE {r.wape_pct:.0f}%")
        if pd.notna(r.bias_pct) and abs(r.bias_pct) > BIAS_LIMIT * 100:
            why.append(f"bias {r.bias_pct:+.0f}%")
        if (abs(r.tracking_signal) > TRACKING_LIMIT and pd.notna(r.bias_pct)
                and abs(r.bias_pct) > TRACKING_MIN_BIAS * 100):
            why.append(f"tracking signal {r.tracking_signal:+.1f}")
        if pd.isna(r.wape_pct) and r.total_forecast_units > 0:
            why.append("forecast with zero sales")
        reasons.append(", ".join(why))
    m = m.copy()
    m["flag_reasons"] = reasons
    m["flagged"] = m.flag_reasons != ""
    m["priority"] = [priority(x) if f else "" for x, f in zip(m.exposure_usd, m.flagged)]
    return m.sort_values(["flagged", "exposure_usd"], ascending=False).reset_index(drop=True)


def run_pipeline(data_dir: Path = DATA):
    df, master, answer_key = load_data(data_dir)
    return run_pipeline_frames(df, master, answer_key)


def run_pipeline_frames(df: pd.DataFrame, master: Optional[pd.DataFrame] = None,
                        answer_key: Optional[pd.DataFrame] = None):
    """Same as run_pipeline, for data already in memory (for example an uploaded CSV)."""
    warnings = check_input(df, master)
    m, review = compute_metrics(df, master)
    m = flag_exceptions(m)
    return m, review, answer_key, warnings


# ---------------------------------------------------------------- 4. Claude
SYSTEM = """You are a demand planning analyst at a consumer products company that sells resin
outdoor storage, patio furniture, garden and tool storage products through big-box retailers.
You review forecast exceptions and write short, practical notes a demand planner can act on.

Rules:
- Diagnose each flagged SKU with exactly one issue_type. Look at the weekly pattern, not just totals:
  zero on-hand weeks mean lost sales (a supply problem), not lower demand; promo_flag weeks that spike
  mean the promo was missing from the forecast; a short sales history means a new item.
- adj_wape_pct and adj_bias_pct leave out stockout and promo weeks. When they are small but the raw
  WAPE is large, the baseline forecast is fine and the miss came from supply or promo.
- The flag rules are deliberately sensitive. If a SKU's miss is small and within normal noise, say so:
  use noise_no_action and do not invent a problem.
- The dollar figures are simulated estimates. Mention exposure_usd when it helps the planner prioritize.
- Only use numbers that appear in the metrics you were given. Write them as given (dollars like $12,340,
  percentages like 45.6%). Put every number you mention into cited_numbers, with the metric name and value.
- recommended_action is one or two sentences a planner can do this week.
- suggested_forecast_change_pct is the change to the go-forward baseline forecast, or null if the
  baseline should not change (for example a one-off promo or a stockout).
- sop_summary is three sentences or fewer for the monthly S&OP meeting."""


def _metric_value(r, c):
    v = r[c]
    if pd.isna(v):
        return None
    return float(v) if (c.endswith("_pct") or c == "tracking_signal") else int(round(float(v)))


def build_prompt(flagged: pd.DataFrame, review: pd.DataFrame) -> str:
    parts = [f"Flagged SKUs for the last {REVIEW_WEEKS} weeks, highest dollar exposure first. "
             "Metrics, then weekly detail.\n"]
    for _, r in flagged.iterrows():
        metrics = {c: _metric_value(r, c) for c in PROMPT_METRICS}
        weekly = review[review.sku == r.sku][
            ["week_ending", "forecast_units", "actual_units", "on_hand_units", "promo_flag"]
        ]
        parts.append(
            f"<sku id=\"{r.sku}\" description=\"{r.description}\" category=\"{r.category}\">\n"
            f"flag_reasons: {r.flag_reasons}\nmetrics: {json.dumps(metrics)}\n"
            f"weekly:\n{weekly.to_csv(index=False)}</sku>\n"
        )
    return "\n".join(parts)


def prompt_fingerprint(prompt: str, model: str) -> str:
    """Changes whenever the data, rules, instructions or schema change: old cached answers no longer apply."""
    blob = json.dumps([model, SYSTEM, prompt, TriageResult.model_json_schema()], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def ask_claude(prompt: str, model: str, api_key: Optional[str] = None) -> tuple[TriageResult, dict]:
    """Claude through the Anthropic API. Kept as its own function because the dashboard and tests use it."""
    return ask_model(prompt, model, "anthropic", api_key)


def ask_model(prompt: str, model: str, provider: str = "anthropic",
              api_key: Optional[str] = None) -> tuple[TriageResult, dict]:
    """Any provider in providers.py. The answer goes through the same validation whichever one ran it."""
    try:
        return providers.ask(provider, system=SYSTEM, prompt=prompt, schema=TriageResult, model=model,
                             api_key=api_key, prices=PRICES)
    except providers.ProviderError as err:
        raise SystemExit(str(err))


def cache_path(model: str, provider: str = "anthropic") -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return OUT / (f"ai_findings_{name}.json" if provider == "anthropic" else f"ai_findings_{provider}_{name}.json")


def save_cache(model: str, fingerprint: str, result: TriageResult, run: dict, provider: str = "anthropic") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path(model, provider).write_text(json.dumps(
        {"model": model, "provider": provider, "fingerprint": fingerprint, "run": run, "result": result.model_dump()},
        indent=2))


def load_cache(model: str, fingerprint: str, provider: str = "anthropic") -> tuple[TriageResult, dict]:
    path = cache_path(model, provider)
    if not path.exists():
        raise SystemExit(f"No saved answer for {model}. Run without --use-cached first.")
    saved = json.loads(path.read_text())
    if saved.get("fingerprint") != fingerprint:
        raise SystemExit(f"The saved answer for {model} was made for different data or instructions. "
                         "Run without --use-cached to get a fresh one.")
    return TriageResult.model_validate(saved["result"]), saved.get("run") or {}


# ---------------------------------------------------------------- 5. validation
NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _close(n: float, a: float) -> bool:
    return abs(n - a) <= max(0.6, 0.01 * abs(a))


def numbers_in_text(text: str, skus: list[str]) -> list[float]:
    for s in skus:
        text = text.replace(s, " ")
    text = DATE.sub(" ", text)
    out = []
    for tok in NUMBER.findall(text):
        out.append(float(tok.replace("$", "").replace(",", "").replace("%", "")))
    return out


def validate(result: TriageResult, flagged: pd.DataFrame, review: pd.DataFrame,
             answer_key: Optional[pd.DataFrame]) -> dict:
    lookup = flagged.set_index("sku")
    all_skus = list(flagged.sku) + list(review.sku.unique())

    cited = []
    for f in result.findings:
        for c in f.cited_numbers:
            truth = lookup.loc[f.sku, c.metric] if f.sku in lookup.index else None
            truth = None if truth is None or pd.isna(truth) else float(truth)
            cited.append((f.sku, c.metric, c.value, truth, truth is not None and _close(c.value, truth)))
    cited = pd.DataFrame(cited, columns=["sku", "metric", "claude_value", "computed_value", "match"])

    # Numbers written in the text, including any Claude forgot to list in cited_numbers
    in_text = []
    for f in result.findings:
        allowed = []
        if f.sku in lookup.index:
            allowed += [float(lookup.loc[f.sku, c]) for c in PROMPT_METRICS if pd.notna(lookup.loc[f.sku, c])]
        wk = review[review.sku == f.sku]
        allowed += wk[UNIT_COLUMNS].to_numpy().ravel().astype(float).tolist()
        if f.suggested_forecast_change_pct is not None:
            allowed.append(abs(f.suggested_forecast_change_pct))
        text = " ".join([f.headline, f.evidence, f.recommended_action])
        for n in numbers_in_text(text, all_skus):
            ok = any(_close(abs(n), abs(a)) for a in allowed) or (float(n).is_integer() and 0 <= n <= REVIEW_WEEKS)
            in_text.append((f.sku, n, ok))
    in_text = pd.DataFrame(in_text, columns=["sku", "number", "found_in_data"])

    seen = pd.Series([f.sku for f in result.findings])
    duplicates = sorted(seen[seen.duplicated()].unique())
    covered = set(seen)
    out = {
        "cited": cited,
        "in_text": in_text,
        "missing_skus": sorted(set(flagged.sku) - covered),
        "extra_skus": sorted(covered - set(flagged.sku)),
        "duplicate_skus": duplicates,
        "diagnosis": None,
    }
    if answer_key is not None:
        key = dict(zip(answer_key.sku, answer_key.planted_issue))
        diag = pd.DataFrame([{"sku": f.sku, "claude_issue": f.issue_type,
                              "planted_issue": key.get(f.sku, "noise_no_action")} for f in result.findings])
        diag["correct"] = diag.claude_issue == diag.planted_issue
        out["diagnosis"] = diag
        out["planted_total"] = len(key)
        out["planted_flagged"] = len(set(key) & set(flagged.sku))
    return out


def summarize_checks(checks: dict, n_flagged: int) -> dict:
    s = {
        "cited_ok": int(checks["cited"].match.sum()), "cited_total": len(checks["cited"]),
        "text_ok": int(checks["in_text"].found_in_data.sum()), "text_total": len(checks["in_text"]),
        "explained": n_flagged - len(checks["missing_skus"]), "flagged": n_flagged,
        "missing": checks["missing_skus"], "extra": checks["extra_skus"], "duplicates": checks["duplicate_skus"],
    }
    if checks["diagnosis"] is not None:
        s["diag_ok"] = int(checks["diagnosis"].correct.sum())
        s["diag_total"] = len(checks["diagnosis"])
    return s


# ---------------------------------------------------------------- 6. outputs
def write_excel(m: pd.DataFrame, review: pd.DataFrame, path: Path) -> None:
    """Workbook whose formulas recompute raw and adjusted WAPE and bias from the raw weeks.

    Built in memory and written in one go: storage such as Databricks volumes does not allow the seeks a
    zip writer makes."""
    import io

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as xw:
        weekly = review[["sku", "week_ending", "forecast_units", "actual_units", "on_hand_units",
                         "promo_flag", "clean"]].rename(columns={"clean": "clean_week"})
        weekly.to_excel(xw, sheet_name="weekly", index=False)
        cols = ["sku", "description", "total_forecast_units", "total_actual_units", "wape_pct", "bias_pct",
                "adj_wape_pct", "tracking_signal", "flag_reasons", "priority", "lost_or_at_risk_margin_usd",
                "excess_inventory_usd", "carrying_cost_usd", "markdown_risk_usd", "exposure_usd"]
        m[cols].to_excel(xw, sheet_name="metrics", index=False)
        ws = xw.sheets["metrics"]
        n = len(weekly) + 1
        s, f, a, cl = (f"weekly!$A$2:$A${n}", f"weekly!$C$2:$C${n}", f"weekly!$D$2:$D${n}", f"weekly!$G$2:$G${n}")
        ws["P1"], ws["Q1"], ws["R1"], ws["S1"] = "excel_wape_pct", "excel_bias_pct", "excel_adj_wape_pct", "python_matches_excel"
        for i in range(2, len(m) + 2):
            k = f"$A{i}"
            ws[f"P{i}"] = f"=ROUND(100*SUMPRODUCT(({s}={k})*ABS({a}-{f}))/SUMIF({s},{k},{a}),1)"
            ws[f"Q{i}"] = f"=ROUND(100*(SUMIF({s},{k},{f})-SUMIF({s},{k},{a}))/SUMIF({s},{k},{a}),1)"
            ws[f"R{i}"] = f"=ROUND(100*SUMPRODUCT(({s}={k})*({cl}=1)*ABS({a}-{f}))/SUMPRODUCT(({s}={k})*({cl}=1)*{a}),1)"
            ws[f"S{i}"] = f"=AND(ABS(E{i}-P{i})<0.11,ABS(F{i}-Q{i})<0.11,ABS(G{i}-R{i})<0.11)"
        widths = (12, 34, 10, 10, 9, 9, 10, 9, 34, 9, 14, 14, 12, 12, 12, 12, 12, 14, 18)
        for idx, w in enumerate(widths):
            ws.column_dimensions[chr(65 + idx)].width = w
    path.write_bytes(buffer.getvalue())


def sparkline(values_f, values_a, w=220, h=44) -> str:
    vals = list(values_f) + list(values_a)
    hi = max(vals) or 1
    def pts(vs):
        step = w / (len(vs) - 1)
        return " ".join(f"{i*step:.1f},{h - 4 - (v/hi)*(h-8):.1f}" for i, v in enumerate(vs))
    return (f'<svg width="{w}" height="{h}" role="img" aria-label="forecast vs actual">'
            f'<polyline fill="none" stroke="#9aa3ad" stroke-width="2" stroke-dasharray="4 3" points="{pts(values_f)}"/>'
            f'<polyline fill="none" stroke="#1b365d" stroke-width="2" points="{pts(values_a)}"/></svg>')


def _pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1f}%"


def _usd(x):
    return "n/a" if pd.isna(x) else f"${x:,.0f}"


def write_html(m, review, result, checks, model, path: Optional[Path] = None) -> str:
    e = html.escape
    flagged = m[m.flagged]
    tot_a, tot_f = m.total_actual_units.sum(), m.total_forecast_units.sum()
    portfolio_wape = 100 * review.abs_error.sum() / review.actual_units.sum()
    portfolio_bias = 100 * (tot_f - tot_a) / tot_a
    tiles = [("SKUs reviewed", f"{len(m)}"), ("Portfolio WAPE", f"{portfolio_wape:.1f}%"),
             ("Portfolio bias", f"{portfolio_bias:+.1f}%"), ("Exceptions flagged", f"{len(flagged)}"),
             ("Simulated $ exposure", _usd(flagged.exposure_usd.sum()))]
    s = summarize_checks(checks, len(flagged)) if checks else None
    if s:
        tiles.append(("AI numbers verified", f"{s['cited_ok'] + s['text_ok']}/{s['cited_total'] + s['text_total']}"))
        if "diag_ok" in s:
            tiles.append(("Diagnoses vs answer key", f"{s['diag_ok']}/{s['diag_total']}"))
    tiles_html = "".join(f'<div class="tile"><div class="v">{e(v)}</div><div class="l">{e(l)}</div></div>' for l, v in tiles)

    findings = {f.sku: f for f in result.findings} if result else {}
    diag = checks["diagnosis"].drop_duplicates("sku").set_index("sku") if checks and checks["diagnosis"] is not None else None
    cards = []
    for _, r in flagged.iterrows():
        wk = review[review.sku == r.sku]
        f = findings.get(r.sku)
        body = '<p class="muted">AI commentary not run.</p>'
        if f:
            ok = ""
            if diag is not None and r.sku in diag.index:
                d = diag.loc[r.sku]
                ok = ('<span class="ok">matches answer key</span>' if d.correct
                      else f'<span class="bad">answer key: {e(d.planted_issue)}</span>')
            chg = ("no baseline change" if f.suggested_forecast_change_pct is None
                   else f"baseline {f.suggested_forecast_change_pct:+.0f}%")
            body = (f'<div class="tag">{e(f.issue_type.replace("_", " "))} · {e(f.confidence)} confidence {ok}</div>'
                    f'<h3>{e(f.headline)}</h3><p>{e(f.evidence)}</p>'
                    f'<p><b>Action:</b> {e(f.recommended_action)} <span class="muted">({e(chg)})</span></p>')
        money = (f'<div class="money"><span class="pill p-{e(r.priority.lower())}">{e(r.priority)}</span> '
                 f'{_usd(r.exposure_usd)} simulated exposure · margin lost or at risk {_usd(r.lost_or_at_risk_margin_usd)} · '
                 f'carrying {_usd(r.carrying_cost_usd)} · markdown risk {_usd(r.markdown_risk_usd)}</div>')
        cards.append(
            f'<div class="card"><div class="head"><div><b>{e(r.sku)}</b> {e(r.description)}'
            f'<div class="muted">{e(r.flag_reasons)} · adjusted WAPE {_pct(r.adj_wape_pct)}</div>{money}</div>'
            f'{sparkline(wk.forecast_units, wk.actual_units)}</div>{body}</div>'
        )

    table_rows = "".join(
        f'<tr class="{"flag" if r.flagged else ""}"><td>{e(r.sku)}</td><td>{e(r.description)}</td>'
        f'<td>{r.total_forecast_units:,}</td><td>{r.total_actual_units:,}</td><td>{_pct(r.wape_pct)}</td>'
        f'<td>{_pct(r.adj_wape_pct)}</td><td>{r.bias_pct:+.1f}%</td><td>{r.tracking_signal:+.1f}</td>'
        f'<td>{_usd(r.exposure_usd)}</td></tr>'
        for _, r in m.sort_values("exposure_usd", ascending=False).iterrows()
    )

    check_html = ""
    if s:
        bad_cited = checks["cited"][~checks["cited"].match]
        bad_text = checks["in_text"][~checks["in_text"].found_in_data]
        issues = [f"<li>{e(b.sku)} {e(b.metric)}: Claude said {b.claude_value}, computed {b.computed_value}</li>"
                  for b in bad_cited.itertuples()]
        issues += [f"<li>{e(b.sku)}: the number {b.number:g} in the text is not in the data</li>" for b in bad_text.itertuples()]
        diag_line = (f"<li><b>Diagnosis:</b> {s['diag_ok']} of {s['diag_total']} root causes match the answer key "
                     f"planted in the sample data. The flag rules caught {checks['planted_flagged']} of {checks['planted_total']} planted problems.</li>"
                     if "diag_ok" in s else "<li><b>Diagnosis:</b> no answer key for this data.</li>")
        check_html = f"""<section><h2>How the AI output was checked</h2><ul>
<li><b>Cited numbers:</b> {s['cited_ok']} of {s['cited_total']} numbers Claude listed match the computed values.</li>
<li><b>Numbers in the text:</b> {s['text_ok']} of {s['text_total']} numbers written in Claude's notes appear in the data.</li>
<li><b>Coverage:</b> {s['explained']} of {s['flagged']} flagged SKUs explained. Missing: {e(', '.join(s['missing']) or 'none')}. Unflagged SKUs invented: {e(', '.join(s['extra']) or 'none')}. Duplicates: {e(', '.join(s['duplicates']) or 'none')}.</li>
{diag_line}
<li><b>Math:</b> metrics.xlsx recomputes raw and adjusted WAPE and bias with Excel formulas next to the Python values.</li>
</ul><p>Problems found:</p><ul>{''.join(issues) or '<li>None.</li>'}</ul></section>"""

    summary = (f'<section class="summary"><h2>S&amp;OP summary ({e(model)})</h2><p>{e(result.sop_summary)}</p></section>'
               if result else "")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Forecast Exception Triage</title><style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f5f7fa;color:#1c2128}}
main{{max-width:1100px;margin:auto;padding:28px}} h1{{margin:0 0 4px;color:#1b365d}} .muted{{color:#5b6573;font-size:13px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:20px 0}}
.tile{{background:#fff;border:1px solid #dfe3e8;border-radius:10px;padding:14px}} .v{{font-size:24px;font-weight:650;color:#1b365d}} .l{{color:#5b6573;font-size:13px}}
.card{{background:#fff;border:1px solid #dfe3e8;border-radius:10px;padding:16px;margin:12px 0}}
.head{{display:flex;justify-content:space-between;gap:16px;align-items:center}} h3{{margin:8px 0 4px;font-size:16px}}
.tag{{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#5b6573;margin-top:8px}}
.money{{font-size:13px;margin-top:4px}} .pill{{display:inline-block;border-radius:10px;padding:0 8px;font-weight:600;font-size:12px}}
.p-critical{{background:#fde2e1;color:#b42318}} .p-high{{background:#fdebd3;color:#9a4b00}} .p-medium{{background:#eef2f7;color:#1b365d}} .p-low{{background:#e3f4e8;color:#1a7f37}}
.ok{{color:#1a7f37;margin-left:8px}} .bad{{color:#b42318;margin-left:8px}}
section{{background:#fff;border:1px solid #dfe3e8;border-radius:10px;padding:16px;margin:16px 0}} .summary{{border-left:4px solid #1b365d}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}} tr.flag td{{background:#fff8e6}}
.legend span{{display:inline-block;margin-right:14px}}
</style></head><body><main>
<h1>Forecast Exception Triage</h1>
<div class="muted">Last {REVIEW_WEEKS} weeks · sample data only, dollar figures are simulated · flags: WAPE &gt; {WAPE_LIMIT:.0%}, |bias| &gt; {BIAS_LIMIT:.0%}, |tracking signal| &gt; {TRACKING_LIMIT:.0f} with |bias| &gt; {TRACKING_MIN_BIAS:.0%} · adjusted WAPE leaves out stockout and promo weeks</div>
<div class="tiles">{tiles_html}</div>
{summary}
<h2>Exceptions, highest dollar exposure first</h2><div class="legend muted"><span>— actual</span><span>- - forecast</span></div>
{''.join(cards)}
{check_html}
<section><h2>All SKUs</h2><table><tr><th>SKU</th><th>Description</th><th>Forecast</th><th>Actual</th><th>WAPE</th><th>Adj. WAPE</th><th>Bias</th><th>TS</th><th>Sim. exposure</th></tr>{table_rows}</table></section>
</main></body></html>"""
    if path:
        OUT.mkdir(exist_ok=True)
        path.write_text(page, encoding="utf-8")
    return page


# ---------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use-cached", action="store_true", help="reuse the saved answer for this exact data")
    ap.add_argument("--no-ai", action="store_true", help="skip Claude")
    ap.add_argument("--model", default=MODEL, help="Claude model id, e.g. claude-haiku-5-5 to compare")
    ap.add_argument("--export-prompt", metavar="DIR", help="write system.txt, prompt.txt and schema.json, then stop")
    ap.add_argument("--import-findings", metavar="FILE", help="store a JSON answer produced elsewhere for --model")
    ap.add_argument("--provider", choices=providers.PROVIDERS, default=None,
                    help="where the model runs (default: TRIAGE_PROVIDER or anthropic)")
    ap.add_argument("--out", metavar="DIR", help="output folder (default: TRIAGE_OUTPUT_DIR or ./output)")
    ap.add_argument("--fail-on-check", action="store_true",
                    help="exit with status 2 if any AI check fails (for scheduled jobs)")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    try:
        provider = args.provider or providers.default_provider()
    except providers.ProviderError as err:
        raise SystemExit(str(err))
    model = args.model if (args.model != MODEL or provider in ("anthropic", "foundry")) else os.environ.get("TRIAGE_MODEL", "")

    try:
        m, review, answer_key, warnings = run_pipeline()
    except DataError as err:
        raise SystemExit(f"Input data problem: {err}")
    for w in warnings:
        print("Warning:", w)
    flagged = m[m.flagged]
    print(f"Reviewed {len(m)} SKUs, flagged {len(flagged)}, simulated exposure {_usd(flagged.exposure_usd.sum())}")
    prompt = build_prompt(flagged, review)
    fingerprint = prompt_fingerprint(prompt, model)

    if args.export_prompt:
        d = Path(args.export_prompt)
        d.mkdir(parents=True, exist_ok=True)
        (d / "system.txt").write_text(SYSTEM)
        (d / "prompt.txt").write_text(prompt)
        (d / "schema.json").write_text(json.dumps(TriageResult.model_json_schema(), indent=2))
        print(f"Wrote the exact prompt to {d}")
        return

    result = checks = None
    if args.import_findings:
        result = TriageResult.model_validate_json(Path(args.import_findings).read_text())
        save_cache(model, fingerprint, result, {"source": "imported"}, provider)
        print(f"Stored the imported answer for {model}.")
    elif not args.no_ai:
        if args.use_cached:
            result, run = load_cache(model, fingerprint, provider)
            print("Using the saved answer (data unchanged).")
        else:
            print(f"Asking {model} ({providers.LABELS[provider]}) to diagnose {len(flagged)} exceptions...")
            result, run = ask_model(prompt, model, provider)
            save_cache(model, fingerprint, result, run, provider)
            cost = f", about ${run['cost_usd']}" if run.get("cost_usd") is not None else ""
            print(f"{run['seconds']}s, {run['input_tokens']:,} in / {run['output_tokens']:,} out tokens{cost}")
    if result:
        checks = validate(result, flagged, review, answer_key)
        s = summarize_checks(checks, len(flagged))
        print(f"Cited numbers verified: {s['cited_ok']}/{s['cited_total']}")
        print(f"Numbers in text found in data: {s['text_ok']}/{s['text_total']}")
        print(f"Flagged SKUs explained: {s['explained']}/{s['flagged']}; duplicates: {s['duplicates'] or 'none'}")
        if "diag_ok" in s:
            print(f"Diagnoses matching answer key: {s['diag_ok']}/{s['diag_total']}")
            print(checks["diagnosis"].to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    write_excel(m, review, OUT / "metrics.xlsx")
    write_html(m, review, result, checks, model, OUT / "report.html")
    print(f"Wrote {OUT/'report.html'} and {OUT/'metrics.xlsx'}")
    if args.fail_on_check and checks is not None:
        s = summarize_checks(checks, len(flagged))
        failed = (s["cited_ok"] < s["cited_total"] or s["text_ok"] < s["text_total"]
                  or s["explained"] < s["flagged"] or bool(s["duplicates"]) or bool(s["extra"]))
        if failed:
            bad_cited = checks["cited"][~checks["cited"].match]
            bad_text = checks["in_text"][~checks["in_text"].found_in_data]
            print("AI checks failed. The report was still written, with these problems marked:")
            if len(bad_cited):
                print(bad_cited.to_string(index=False))
            if len(bad_text):
                print("Numbers in the text that are not in the data:")
                print(bad_text.to_string(index=False))
            raise SystemExit(2)


if __name__ == "__main__":
    main()
