# Forecast Exception Triage

![tests](https://github.com/Avi0790/forecast-exception-triage/actions/workflows/tests.yml/badge.svg)

**[Open the live dashboard on Azure](https://fctriage.wittybush-2b92031b.northcentralus.azurecontainerapps.io/?page=3&demo=1)**
(Azure Container Apps. It scales to zero when idle, so the first load can take about 20 seconds.)

A demand planner's weekly review tool. It scores every SKU's forecast, flags the ones that need
attention, sizes each miss in dollars, asks Claude to diagnose each one in plain English, and
then checks Claude's work.

It runs on a laptop, in a container on Azure Container Apps, or as a Databricks App with a scheduled job, and
the model can be Claude (Anthropic API or Microsoft Foundry), a model in Azure OpenAI, or a Databricks Model
Serving endpoint. Whichever model answers, the same code checks its work.

All data is made up, and every dollar figure is simulated from made-up costs and prices.
No company or customer data is used.

![Executive overview](docs/overview.png)

## Run it

```bash
pip install -r requirements.txt
python generate_sample_data.py        # sample data (already included in data/)
python triage.py --use-cached         # rebuild the report from the saved Claude answers
streamlit run app.py                  # open the dashboard
pytest                                # 37 tests: edge cases, dashboard, providers, deployment files
```

To call Claude live, sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`) and run
`python triage.py`, or `python triage.py --model claude-haiku-5-5` to compare models.

Outputs: `output/report.html` (planner report), `output/metrics.xlsx` (Excel cross-check) and the dashboard.

## Choose where the model runs

| Provider | Settings | Model argument |
| --- | --- | --- |
| `anthropic` (default) | `ANTHROPIC_API_KEY` or `ant auth login` | Claude model id |
| `foundry` | `ANTHROPIC_FOUNDRY_RESOURCE`, plus a key or Microsoft Entra ID | Claude model id |
| `azure-openai` | `AZURE_OPENAI_ENDPOINT`, plus a key or Microsoft Entra ID | deployment name |
| `databricks` | `DATABRICKS_HOST` and a token, or the app's identity inside Databricks | serving endpoint name |

```bash
pip install -r requirements-cloud.txt     # adds azure-identity and databricks-sdk
python triage.py --provider azure-openai --model triage
python triage.py --provider databricks --model databricks-claude-sonnet-4-5 --out /Volumes/main/planning/triage
```

Every provider gets the same system text, prompt and JSON schema (strict structured output), and returns the
same typed object. Without a key, Azure providers sign in with `DefaultAzureCredential`: a managed identity in
Azure, `az login` on a laptop. `--fail-on-check` makes the run exit with an error if any number the model
cites does not match the data, so a scheduled job fails loudly instead of publishing a wrong report. The
dashboard has the same provider choice in its sidebar. Cost is shown only where a public per-token price
exists. Azure and Databricks deployments show "billed by deployment".

## Deploy

| Target | What you get | Guide |
| --- | --- | --- |
| Azure Container Apps | `Dockerfile`, `infra/main.bicep` (registry, managed identity, Azure OpenAI with keyless access, Azure Files for the decision log, Log Analytics), and a GitHub Actions workflow that deploys with OpenID Connect | [docs/deploy-azure.md](docs/deploy-azure.md) |
| Databricks | `databricks.yml` bundle: the dashboard as a Databricks App with `CAN_QUERY` on one serving endpoint, and a weekly serverless job writing reports to a Unity Catalog volume | [docs/deploy-databricks.md](docs/deploy-databricks.md) |

CI builds the container and waits for its health check, compiles the Bicep template, and tests that the
Databricks job's parameters are accepted by `triage.py` and that the app config matches the endpoint it is
granted. The Azure template is deployed and running (link at the top), on an Azure for Students subscription.
The Databricks side runs on Databricks Free Edition: `databricks/setup_workspace.py` is a notebook that sets
everything up without the CLI (the app, the paused weekly job, the output volume and a first live run).
Databricks Apps are only open to people signed in to the workspace, so that one has no public link.

## How it works

| Step | Who does it | Why |
|---|---|---|
| Check the input (columns, blanks, duplicate SKU-weeks, negative units) | Python | Bad rows give wrong metrics without any error |
| WAPE, bias, tracking signal, plus adjusted WAPE and bias | Python (pandas) | Math should be exact and repeatable, not generated |
| Exception flags | Written business rules | Transparent; a planner can change the thresholds |
| Dollar exposure and priority | Python, simulated costs | Rank by money at stake, not by percentage error |
| Root cause, evidence, recommended action | Claude, structured JSON | Reading a 13-week pattern and writing a note is the slow manual part |
| Validation | Python | AI output is checked before anyone acts on it |

## Dashboard

- **Data:** use the sample data, or upload your own weekly CSV (a template is in the sidebar) plus an
  optional price and cost CSV. Uploaded files stay in the session and are not saved. An empty, unreadable
  or incomplete file gets a plain message saying what to fix, not a crash.
- **Executive overview:** KPIs, simulated exposure by flagged SKU, portfolio forecast vs. actual.
- **Forecast analysis:** any SKU's history, with stockout and promo weeks marked, raw vs. adjusted WAPE.
- **Exception management:** exceptions ranked by dollars, and a chart of WAPE against dollars at stake.
- **AI insights:**
  - **Run AI analysis** calls Claude live. It uses an API key typed into a password field (used for that
    run only, never saved), `ANTHROPIC_API_KEY`, or your `ant auth login` sign-in.
  - **Load saved demo** shows the saved answer, only if it was made for this exact data.
  - A badge always shows whether results are a **live run** or a **saved demo**.
  - **Download analysis report** saves the HTML report.
  - Under each recommendation a planner can **approve, modify or reject** it and add notes. Decisions are
    logged with a timestamp to `output/planner_decisions.csv`, which can be downloaded. Each decision
    carries a dataset id (a hash of the uploaded data), so a decision on one upload never shows up on
    another upload that happens to share a SKU.
- **Model comparison:** diagnosis accuracy, number checks and coverage for each model. Response time,
  tokens, API cost and cost per exception appear only for runs made through the API; until then they
  show "not measured yet".

| Forecast analysis | Exception management |
|---|---|
| ![](docs/forecast.png) | ![](docs/exceptions.png) |
| **AI insights** | **Model comparison** |
| ![](docs/ai-insights.png) | ![](docs/model-comparison.png) |

## Business rules and assumptions

- Review window: last 13 weeks.
- WAPE = sum of absolute errors / sum of actuals. Bias = (forecast − actual) / actual; positive means over-forecast.
  Both are left blank, not infinite, when actuals are zero.
- Tracking signal = running sum of errors / mean absolute error (0 for a perfect forecast).
- **Adjusted WAPE and bias** leave out stockout weeks (zero on hand in a week with a forecast) and promo
  weeks. If raw WAPE is high but adjusted WAPE is low, the baseline forecast is fine and the miss came
  from supply or a promo. Example: SH-0806-GR is 48.5% raw, 6.9% adjusted.
- Flag a SKU if WAPE > 25%, |bias| > 15%, or |tracking signal| > 6 with |bias| > 5%.
- **Simulated dollars** (unit price, cost and lead time in `data/sku_master.csv`):
  - Margin lost or at risk = (units lost in stockout weeks + baseline under-forecast units) × unit margin.
  - Excess inventory = baseline over-forecast units × unit cost.
  - Carrying cost = excess inventory × 25% a year × 13/52.
  - Markdown risk = 20% of excess inventory.
  - Exposure = margin lost or at risk + carrying cost + markdown risk.
  - Priority: Critical ≥ $20,000, High ≥ $5,000, Medium ≥ $1,000, else Low.
- Claude may only use numbers it was given and must list each one in `cited_numbers`.

## How results are checked

| Check | Claude Opus 5.5 | Claude Haiku 5.5 | GPT-OSS 120B on Databricks |
|---|---|---|---|
| Numbers the model listed match the computed values | 59 of 59 | 54 of 54 | 47 of 47 |
| Numbers written in the model's text appear in the data | 57 of 57 | 47 of 47 | 30 of 31 |
| Flagged SKUs explained, no duplicates or invented SKUs | 8 of 8 | 8 of 8 | 8 of 8 |
| Root cause matches the answer key | 8 of 8 | 8 of 8 | 8 of 8 |

The GPT-OSS column is a live run through Databricks Model Serving (`databricks-gpt-oss-120b`, 45 seconds,
4,423 tokens in and 3,395 out). It wrote one number in its text that is not in the data, so with
`--fail-on-check` the run is marked failed and the report flags that number. That is the check doing its job:
the diagnoses were right, but a planner should not see an unsupported figure without a warning.

- The sample data has 7 planted problems (`data/answer_key.csv`), and the rules also flag one SKU that
  is only noise, to test whether the AI invents a problem. The answer key is optional: real data has none.
- `metrics.xlsx` recomputes raw WAPE, bias and adjusted WAPE with Excel formulas; all 26 SKUs match Python.
- 37 automated tests cover zero sales, perfect forecasts, blank and duplicate rows, empty or broken uploads,
  number checks, stale saved answers, decisions kept per dataset, the dashboard buttons, every provider's
  setup and a full request through the real Anthropic and OpenAI SDKs (only the HTTP layer is replaced, so
  tests never use an API key), and the deployment files.
- Saved Claude answers carry a fingerprint of the data, rules, instructions and schema. If any of them
  change, `--use-cached` refuses the old answer.
- In an earlier version, Haiku skipped one flagged SKU; the coverage check caught it.

## How the saved results were produced

The two files in `output/ai_findings_*.json` were made by giving Claude Opus 5.5 and Claude Haiku 5.5 the
exact system prompt, input and schema that `triage.py` sends (`python triage.py --export-prompt DIR`),
inside a Claude Code session without an API key, then storing them with `--import-findings`. The models
did not see the answer key. A live `python triage.py` run calls the API and may word things differently,
and the same checks run on it.

## Going from sample to real

Replace `data/sales_forecast.csv` with a weekly export (for example from SAP IBP or a retailer portal) with
the columns `week_ending, sku, description, category, forecast_units, actual_units, on_hand_units, promo_flag`,
and `data/sku_master.csv` with real prices and costs. Remove `data/answer_key.csv`. Before sending real data
to any AI tool, follow company data policy and use an approved account.

### Check the price file before ranking exceptions

Use one description and category per SKU across the weekly history and one row
per SKU in the optional price file. Duplicates can multiply exposure when
weekly totals join to prices. The pipeline stops on conflicting labels or
duplicate price keys so a planner can correct the source.

Price and cost must be finite and nonnegative. This model assumes nonnegative
unit margin. For below-cost sales, omit the price file to review units only.
A missing price row leaves that SKU unpriced. Treat dollar totals as partial
until the unmatched SKUs have been reconciled.

Run the focused checks with `python -m unittest discover -s tests -p test_pricing.py`.
