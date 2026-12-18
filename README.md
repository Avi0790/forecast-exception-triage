# Forecast Exception Triage

A small tool for a demand planner's weekly review. It scores every SKU's forecast, flags the ones
that need attention, asks Claude to diagnose each one in plain English, and then checks Claude's work.

All data is made up. No company or customer data is used.

## Run it

```bash
pip install -r requirements.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...
python generate_sample_data.py
python triage.py                          # Claude Opus 5.5
python triage.py --model claude-haiku-5-5 # same job on a cheaper model, to compare
python triage.py --use-cached             # replay the last answer without an API call
```

Open `output/report.html` (planner view) and `output/metrics.xlsx` (Excel cross-check).

## How it works

| Step | Who does it | Why |
|---|---|---|
| WAPE, bias, tracking signal per SKU | Python (pandas) | Math should be exact and repeatable, not generated |
| Exception flags | Fixed business rules | Transparent; a planner can change the thresholds |
| Root cause, evidence, recommended action | Claude, structured JSON output | Reading a 13-week pattern and writing a note is the slow manual part |
| Validation | Python | AI output is checked before anyone acts on it |

## Business rules and assumptions

- Review window: last 13 weeks (one quarter).
- WAPE = sum of absolute errors / sum of actuals. Used instead of MAPE because MAPE blows up on low-volume weeks.
- Bias = (forecast − actual) / actual. Positive means over-forecast.
- Tracking signal = running sum of errors / mean absolute error. Positive means actuals running above forecast.
- Flag a SKU if WAPE > 25%, or |bias| > 15%, or |tracking signal| > 6 with |bias| > 5%.
- Stockout week = zero on hand in a week with a forecast. Sales in those weeks are lost demand, so they should not pull the forecast down.
- Claude may only quote numbers it was given, and must list each one in `cited_numbers` so it can be checked.

## How results are checked

1. **Numbers:** every number Claude cites is compared to the computed metric (±0.6).
2. **Coverage:** every flagged SKU must be explained, and no unflagged SKU may appear.
3. **Diagnosis:** the sample data has 7 planted problems (`data/answer_key.csv`) plus one flagged SKU that is just noise. Claude's root cause is scored against that key.
4. **Math:** `metrics.xlsx` recomputes WAPE and bias with Excel formulas next to the Python values (26 of 26 match).

## Going from sample to real

Swap `data/sales_forecast.csv` for a weekly export from SAP IBP or a retailer portal with the same columns:
`week_ending, sku, description, category, forecast_units, actual_units, on_hand_units, promo_flag`.
Before sending real data to any AI tool, follow company data policy and use an approved, enterprise account.

## How the saved results were produced

`output/ai_findings_claude-opus-5-5.json` and `output/ai_findings_claude-haiku-5-5.json` were made by giving
Claude Opus 5.5 and Claude Haiku 5.5 the exact system prompt, input and JSON schema that `triage.py` sends,
inside a Claude Code session, because no API key was available there. They did not see the answer key.
`python triage.py --use-cached` validates those saved answers. A live `python triage.py` run calls the API
and may word things differently, so re-check the numbers if you rerun it.
