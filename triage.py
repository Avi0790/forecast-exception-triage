"""Forecast Exception Triage: score SKU forecasts, flag exceptions, and have Claude
explain each one for the demand planner, then check Claude's work.

Steps
  1. Python computes accuracy metrics per SKU for the review window (WAPE, bias, tracking signal).
  2. Simple, documented rules flag the SKUs a planner should look at.
  3. Claude reads each flagged SKU's weekly history and writes a diagnosis, the evidence,
     and a recommended forecast action, as structured JSON.
  4. Validation: every number Claude cites is checked against the computed metrics, and
     its diagnoses are scored against the answer key planted in the sample data.
  5. Outputs: an HTML report for the planner and an Excel workbook whose formulas
     recompute the metrics independently.

Run
  python triage.py                # full run, calls Claude
  python triage.py --use-cached   # reuse the last Claude answer (no API call)
  python triage.py --no-ai        # metrics and flags only
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

REVIEW_WEEKS = 13
MODEL = "claude-opus-5-5"
# USD per million tokens (input, output), from Anthropic's published price list
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}

# Exception rules (documented business rules, easy for a planner to change)
WAPE_LIMIT = 0.25          # more than 25% weighted error
BIAS_LIMIT = 0.15          # forecast more than 15% above or below actual in total
TRACKING_LIMIT = 6.0       # running error consistently one direction...
TRACKING_MIN_BIAS = 0.05   # ...and big enough to matter (ignore tiny persistent drift)
TOLERANCE = 0.6            # allowed gap (percentage points / units of TS) when checking Claude's numbers

IssueType = Literal[
    "over_forecast", "under_forecast", "promo_missed", "stockout", "new_item_volatility",
    "noise_no_action", "other",
]
MetricName = Literal[
    "wape_pct", "bias_pct", "tracking_signal", "stockout_weeks", "promo_weeks",
    "total_forecast_units", "total_actual_units", "weeks_of_history",
]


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


# ---------------------------------------------------------------- 1. metrics
def compute_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks = sorted(df.week_ending.unique())
    review = df[df.week_ending.isin(weeks[-REVIEW_WEEKS:])].copy()
    review["error"] = review.actual_units - review.forecast_units
    review["abs_error"] = review.error.abs()
    review["stockout"] = ((review.on_hand_units == 0) & (review.forecast_units > 0)).astype(int)

    history = df[df.actual_units > 0].groupby("sku").week_ending.nunique().rename("weeks_of_history")
    g = review.groupby(["sku", "description", "category"])
    m = g.agg(
        total_forecast_units=("forecast_units", "sum"),
        total_actual_units=("actual_units", "sum"),
        sum_abs_error=("abs_error", "sum"),
        sum_error=("error", "sum"),
        mad=("abs_error", "mean"),
        # A stockout week = nothing on the shelf in a week we expected to sell (ignores pre-launch weeks)
        stockout_weeks=("stockout", "sum"),
        promo_weeks=("promo_flag", "sum"),
    ).reset_index()
    m = m.merge(history, on="sku", how="left")
    m["wape_pct"] = 100 * m.sum_abs_error / m.total_actual_units
    # Bias: positive means forecast was too high
    m["bias_pct"] = 100 * (m.total_forecast_units - m.total_actual_units) / m.total_actual_units
    m["tracking_signal"] = m.sum_error / m.mad
    return m.round({"wape_pct": 1, "bias_pct": 1, "tracking_signal": 1}), review


# ---------------------------------------------------------------- 2. flags
def flag_exceptions(m: pd.DataFrame) -> pd.DataFrame:
    reasons = []
    for _, r in m.iterrows():
        why = []
        if r.wape_pct > WAPE_LIMIT * 100:
            why.append(f"WAPE {r.wape_pct:.0f}%")
        if abs(r.bias_pct) > BIAS_LIMIT * 100:
            why.append(f"bias {r.bias_pct:+.0f}%")
        if abs(r.tracking_signal) > TRACKING_LIMIT and abs(r.bias_pct) > TRACKING_MIN_BIAS * 100:
            why.append(f"tracking signal {r.tracking_signal:+.1f}")
        reasons.append(", ".join(why))
    m = m.copy()
    m["flag_reasons"] = reasons
    m["flagged"] = m.flag_reasons != ""
    return m


# ---------------------------------------------------------------- 3. Claude
SYSTEM = """You are a demand planning analyst at a consumer products company that sells resin
outdoor storage, patio furniture, garden and tool storage products through big-box retailers.
You review forecast exceptions and write short, practical notes a demand planner can act on.

Rules:
- Diagnose each flagged SKU with exactly one issue_type. Look at the weekly pattern, not just totals:
  zero on-hand weeks mean lost sales (a supply problem), not lower demand; promo_flag weeks that spike
  mean the promo was missing from the forecast; a short sales history means a new item.
- The flag rules are deliberately sensitive. If a SKU's miss is small and within normal noise, say so:
  use noise_no_action and do not invent a problem.
- Only quote numbers that appear in the metrics you were given. Put every number you mention in
  headline or evidence into cited_numbers, using the metric name and the value exactly as given.
- recommended_action is one or two sentences a planner can do this week.
- suggested_forecast_change_pct is the change to the go-forward baseline forecast, or null if the
  baseline should not change (for example a one-off promo or a stockout).
- sop_summary is three sentences or fewer for the monthly S&OP meeting."""


def build_prompt(flagged: pd.DataFrame, review: pd.DataFrame) -> str:
    parts = ["Flagged SKUs for the last 13 weeks. Metrics, then weekly detail.\n"]
    cols = ["wape_pct", "bias_pct", "tracking_signal", "stockout_weeks", "promo_weeks",
            "total_forecast_units", "total_actual_units", "weeks_of_history"]
    for _, r in flagged.iterrows():
        metrics = {c: (float(r[c]) if "pct" in c or c == "tracking_signal" else int(r[c])) for c in cols}
        weekly = review[review.sku == r.sku][
            ["week_ending", "forecast_units", "actual_units", "on_hand_units", "promo_flag"]
        ]
        parts.append(
            f"<sku id=\"{r.sku}\" description=\"{r.description}\" category=\"{r.category}\">\n"
            f"flag_reasons: {r.flag_reasons}\nmetrics: {json.dumps(metrics)}\n"
            f"weekly:\n{weekly.to_csv(index=False)}</sku>\n"
        )
    return "\n".join(parts)


def ask_claude(prompt: str, model: str) -> tuple[TriageResult, dict]:
    import time
    import anthropic

    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY or `ant auth login`
    started = time.time()
    response = client.messages.parse(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": prompt}],
        output_format=TriageResult,
    )
    if response.stop_reason == "refusal":
        raise SystemExit("Claude declined the request; see response.stop_details.")
    u = response.usage
    pin, pout = PRICES.get(model, (0, 0))
    run = {
        "model": model,
        "seconds": round(time.time() - started, 1),
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cost_usd": round((u.input_tokens * pin + u.output_tokens * pout) / 1e6, 4),
    }
    return response.parsed_output, run


# ---------------------------------------------------------------- 4. validation
def validate(result: TriageResult, flagged: pd.DataFrame, answer_key: pd.DataFrame) -> dict:
    metric_lookup = flagged.set_index("sku")
    checks = []
    for f in result.findings:
        for c in f.cited_numbers:
            if f.sku not in metric_lookup.index:
                checks.append((f.sku, c.metric, c.value, None, False))
                continue
            truth = float(metric_lookup.loc[f.sku, c.metric])
            tol = TOLERANCE if c.metric in ("wape_pct", "bias_pct", "tracking_signal") else 0.5
            checks.append((f.sku, c.metric, c.value, truth, abs(c.value - truth) <= tol))
    numbers = pd.DataFrame(checks, columns=["sku", "metric", "claude_value", "computed_value", "match"])

    covered = {f.sku for f in result.findings}
    missing = sorted(set(flagged.sku) - covered)
    extra = sorted(covered - set(flagged.sku))

    key = dict(zip(answer_key.sku, answer_key.planted_issue))
    diag = pd.DataFrame(
        [{"sku": f.sku, "claude_issue": f.issue_type, "planted_issue": key.get(f.sku, "noise_no_action")}
         for f in result.findings]
    )
    diag["correct"] = diag.claude_issue == diag.planted_issue
    planted_found = len(set(key) & set(flagged.sku))
    return {
        "numbers": numbers,
        "missing_skus": missing,
        "extra_skus": extra,
        "diagnosis": diag,
        "planted_total": len(key),
        "planted_flagged": planted_found,
    }


# ---------------------------------------------------------------- 5. outputs
def write_excel(m: pd.DataFrame, review: pd.DataFrame, path: Path) -> None:
    """Workbook whose formulas recompute WAPE and bias from the raw weeks, next to Python's values."""
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        weekly = review[["sku", "week_ending", "forecast_units", "actual_units", "on_hand_units", "promo_flag"]]
        weekly.to_excel(xw, sheet_name="weekly", index=False)
        cols = ["sku", "description", "total_forecast_units", "total_actual_units",
                "wape_pct", "bias_pct", "tracking_signal", "flag_reasons"]
        m[cols].to_excel(xw, sheet_name="metrics", index=False)
        ws = xw.sheets["metrics"]
        n = len(weekly) + 1
        ws["I1"], ws["J1"], ws["K1"] = "excel_wape_pct", "excel_bias_pct", "python_matches_excel"
        for i in range(2, len(m) + 2):
            sku = f"$A{i}"
            a = f"weekly!$D$2:$D${n}"
            f = f"weekly!$C$2:$C${n}"
            s = f"weekly!$A$2:$A${n}"
            ws[f"I{i}"] = f"=ROUND(100*SUMPRODUCT(({s}={sku})*ABS({a}-{f}))/SUMIF({s},{sku},{a}),1)"
            ws[f"J{i}"] = f"=ROUND(100*(SUMIF({s},{sku},{f})-SUMIF({s},{sku},{a}))/SUMIF({s},{sku},{a}),1)"
            ws[f"K{i}"] = f"=AND(ABS(E{i}-I{i})<0.11,ABS(F{i}-J{i})<0.11)"
        for col, w in zip("ABCDEFGHIJK", (12, 34, 12, 12, 10, 10, 10, 34, 14, 14, 18)):
            ws.column_dimensions[col].width = w


def sparkline(values_f, values_a, w=220, h=44) -> str:
    vals = list(values_f) + list(values_a)
    hi = max(vals) or 1
    def pts(vs):
        step = w / (len(vs) - 1)
        return " ".join(f"{i*step:.1f},{h - 4 - (v/hi)*(h-8):.1f}" for i, v in enumerate(vs))
    return (f'<svg width="{w}" height="{h}" role="img" aria-label="forecast vs actual">'
            f'<polyline fill="none" stroke="#9aa3ad" stroke-width="2" stroke-dasharray="4 3" points="{pts(values_f)}"/>'
            f'<polyline fill="none" stroke="#1f6feb" stroke-width="2" points="{pts(values_a)}"/></svg>')


def write_html(m, review, result, checks, run, path: Path) -> None:
    e = html.escape
    flagged = m[m.flagged]
    tot_a, tot_f = m.total_actual_units.sum(), m.total_forecast_units.sum()
    portfolio_wape = 100 * (review.abs_error.sum() / review.actual_units.sum())
    portfolio_bias = 100 * (tot_f - tot_a) / tot_a

    tiles = [
        ("SKUs reviewed", f"{len(m)}"),
        ("Portfolio WAPE", f"{portfolio_wape:.1f}%"),
        ("Portfolio bias", f"{portfolio_bias:+.1f}%"),
        ("Exceptions flagged", f"{len(flagged)}"),
    ]
    if checks:
        nums = checks["numbers"]
        tiles += [
            ("Claude numbers verified", f"{int(nums.match.sum())}/{len(nums)}"),
            ("Diagnoses vs answer key", f"{int(checks['diagnosis'].correct.sum())}/{len(checks['diagnosis'])}"),
        ]
    if run:
        tiles.append(("AI run cost", f"${run['cost_usd']:.2f} · {run['seconds']:.0f}s"))
    tiles_html = "".join(f'<div class="tile"><div class="v">{e(v)}</div><div class="l">{e(l)}</div></div>' for l, v in tiles)

    findings = {f.sku: f for f in result.findings} if result else {}
    diag = checks["diagnosis"].set_index("sku") if checks else None
    cards = []
    for _, r in flagged.sort_values("wape_pct", ascending=False).iterrows():
        wk = review[review.sku == r.sku]
        f = findings.get(r.sku)
        body = '<p class="muted">AI commentary not run.</p>'
        if f:
            ok = ""
            if diag is not None and r.sku in diag.index:
                d = diag.loc[r.sku]
                ok = (f'<span class="ok">matches answer key</span>' if d.correct
                      else f'<span class="bad">answer key: {e(d.planted_issue)}</span>')
            chg = ("no baseline change" if f.suggested_forecast_change_pct is None
                   else f"baseline {f.suggested_forecast_change_pct:+.0f}%")
            body = (f'<div class="tag">{e(f.issue_type.replace("_", " "))} · {e(f.confidence)} confidence {ok}</div>'
                    f'<h3>{e(f.headline)}</h3><p>{e(f.evidence)}</p>'
                    f'<p><b>Action:</b> {e(f.recommended_action)} <span class="muted">({e(chg)})</span></p>')
        cards.append(
            f'<div class="card"><div class="head"><div><b>{e(r.sku)}</b> {e(r.description)}'
            f'<div class="muted">{e(r.flag_reasons)}</div></div>{sparkline(wk.forecast_units, wk.actual_units)}</div>{body}</div>'
        )

    table_rows = "".join(
        f'<tr class="{"flag" if r.flagged else ""}"><td>{e(r.sku)}</td><td>{e(r.description)}</td>'
        f'<td>{r.total_forecast_units:,}</td><td>{r.total_actual_units:,}</td><td>{r.wape_pct:.1f}%</td>'
        f'<td>{r.bias_pct:+.1f}%</td><td>{r.tracking_signal:+.1f}</td></tr>'
        for _, r in m.sort_values("wape_pct", ascending=False).iterrows()
    )

    check_html = ""
    if checks:
        nums = checks["numbers"]
        bad = nums[~nums.match]
        bad_html = "".join(f"<li>{e(b.sku)} {e(b.metric)}: Claude said {b.claude_value}, computed {b.computed_value}</li>"
                           for b in bad.itertuples()) or "<li>None. Every cited number matched.</li>"
        check_html = f"""<section><h2>How the AI output was checked</h2><ul>
<li><b>Numbers:</b> {int(nums.match.sum())} of {len(nums)} numbers Claude quoted match the computed metrics (tolerance ±{TOLERANCE}).</li>
<li><b>Coverage:</b> {len(flagged) - len(checks['missing_skus'])} of {len(flagged)} flagged SKUs explained. Missing: {e(', '.join(checks['missing_skus']) or 'none')}. Unflagged SKUs invented: {e(', '.join(checks['extra_skus']) or 'none')}.</li>
<li><b>Diagnosis:</b> {int(checks['diagnosis'].correct.sum())} of {len(checks['diagnosis'])} root causes match the answer key planted in the sample data.</li>
<li><b>Flag rules:</b> caught {checks['planted_flagged']} of {checks['planted_total']} planted problems.</li>
<li><b>Math:</b> metrics.xlsx recomputes WAPE and bias with Excel formulas next to the Python values.</li>
</ul><p>Mismatched numbers:</p><ul>{bad_html}</ul></section>"""

    summary = f'<section class="summary"><h2>S&amp;OP summary ({e(run["model"]) if run else "Claude"})</h2><p>{e(result.sop_summary)}</p></section>' if result else ""

    path.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Forecast Exception Triage</title><style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1c2128}}
main{{max-width:1100px;margin:auto;padding:28px}} h1{{margin:0 0 4px}} .muted{{color:#636c76;font-size:13px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}}
.tile{{background:#fff;border:1px solid #e1e4e8;border-radius:10px;padding:14px}} .v{{font-size:26px;font-weight:650}} .l{{color:#636c76;font-size:13px}}
.card{{background:#fff;border:1px solid #e1e4e8;border-radius:10px;padding:16px;margin:12px 0}}
.head{{display:flex;justify-content:space-between;gap:16px;align-items:center}} h3{{margin:8px 0 4px;font-size:16px}}
.tag{{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#636c76;margin-top:8px}}
.ok{{color:#1a7f37;margin-left:8px}} .bad{{color:#cf222e;margin-left:8px}}
section{{background:#fff;border:1px solid #e1e4e8;border-radius:10px;padding:16px;margin:16px 0}} .summary{{border-left:4px solid #1f6feb}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}} tr.flag td{{background:#fff8e6}}
.legend span{{display:inline-block;margin-right:14px}}
</style></head><body><main>
<h1>Forecast Exception Triage</h1>
<div class="muted">Last {REVIEW_WEEKS} weeks · sample data only · flags: WAPE &gt; {WAPE_LIMIT:.0%}, |bias| &gt; {BIAS_LIMIT:.0%}, |tracking signal| &gt; {TRACKING_LIMIT:.0f} with |bias| &gt; {TRACKING_MIN_BIAS:.0%}</div>
<div class="tiles">{tiles_html}</div>
{summary}
<h2>Exceptions</h2><div class="legend muted"><span>— actual</span><span>- - forecast</span></div>
{''.join(cards)}
{check_html}
<section><h2>All SKUs</h2><table><tr><th>SKU</th><th>Description</th><th>Forecast</th><th>Actual</th><th>WAPE</th><th>Bias</th><th>TS</th></tr>{table_rows}</table></section>
</main></body></html>""", encoding="utf-8")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cached", action="store_true", help="reuse output/ai_findings.json")
    ap.add_argument("--no-ai", action="store_true", help="skip Claude")
    ap.add_argument("--model", default=MODEL, help="Claude model id, e.g. claude-haiku-5-5 to compare")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "sales_forecast.csv")
    answer_key = pd.read_csv(DATA / "answer_key.csv")
    m, review = compute_metrics(df)
    m = flag_exceptions(m)
    flagged = m[m.flagged]
    print(f"Reviewed {len(m)} SKUs, flagged {len(flagged)}: {', '.join(flagged.sku)}")

    result = checks = run = None
    cache = OUT / f"ai_findings_{args.model}.json"
    run_log = OUT / f"run_{args.model}.json"
    if not args.no_ai:
        if args.use_cached:
            result = TriageResult.model_validate_json(cache.read_text())
            run = json.loads(run_log.read_text()) if run_log.exists() else None
            print("Using cached Claude findings.")
        else:
            print(f"Asking {args.model} to diagnose {len(flagged)} exceptions...")
            result, run = ask_claude(build_prompt(flagged, review), args.model)
            cache.write_text(result.model_dump_json(indent=2))
            run_log.write_text(json.dumps(run, indent=2))
        if run:
            print(f"{run['model']}: {run['seconds']}s, {run['input_tokens']:,} in / {run['output_tokens']:,} out tokens, about ${run['cost_usd']}")
        checks = validate(result, flagged, answer_key)
        nums = checks["numbers"]
        print(f"Numbers verified: {int(nums.match.sum())}/{len(nums)}")
        print(f"Diagnoses matching answer key: {int(checks['diagnosis'].correct.sum())}/{len(checks['diagnosis'])}")
        print(checks["diagnosis"].to_string(index=False))

    write_excel(m, review, OUT / "metrics.xlsx")
    write_html(m, review, result, checks, run, OUT / "report.html")
    print(f"Wrote {OUT/'report.html'} and {OUT/'metrics.xlsx'}")


if __name__ == "__main__":
    main()
