# Deploy to Databricks

`databricks.yml` is a Databricks Asset Bundle with two parts:

- **A Databricks App** running the Streamlit dashboard. It calls a Model Serving endpoint as the app's own
  service principal, which the bundle grants `CAN_QUERY` on that endpoint and nothing else.
- **A weekly job** (`forecast-triage-weekly`) on serverless compute. It scores the data, asks the same endpoint
  to diagnose each exception, checks every number in the answer, and writes `report.html`, `metrics.xlsx` and
  the model's answer to a Unity Catalog volume. With `--fail-on-check`, a run whose answer cites a number that
  does not match the data fails, and the job's owner gets an email. The schedule (Mondays 06:00 Central) starts
  paused.

## Quickest path: Databricks Free Edition, no CLI

1. In the workspace, choose **Workspace > Create > Git folder** and paste
   `https://github.com/Avi0790/forecast-exception-triage`.
2. Open `databricks/setup_workspace.py` in that folder and choose **Run all**.

The notebook finds a chat model endpoint the workspace may call (on Free Edition, `databricks-gpt-oss-120b`
worked), creates the `workspace.planning.forecast_triage` volume, runs the triage once and writes the report
there, creates the paused weekly job, and deploys the dashboard as a Databricks App. The first time you open the
app, Databricks asks you to authorize it.

## Steps with the Databricks CLI

1. Install the Databricks CLI and sign in:

   ```sh
   databricks auth login --host https://<your-workspace>.cloud.databricks.com
   ```

2. Pick the endpoint and the schema for output. Defaults are in `databricks.yml` under `variables`. Override
   them per target or on the command line:

   ```sh
   databricks bundle validate -t dev --var serving_endpoint=databricks-claude-sonnet-4-5 --var schema=planning
   ```

   The schema must already exist. The bundle creates the `forecast_triage` volume in it.

3. Deploy, then start the app and run the job once:

   ```sh
   databricks bundle deploy -t dev
   databricks bundle run forecast_triage_app -t dev
   databricks bundle run weekly_triage -t dev
   ```

   In `dev` mode resources get your user name as a prefix, so teammates do not collide. Use `-t prod` for the
   shared deployment.

## Using real data

The job reads `data/sales_forecast.csv` and `data/sku_master.csv` from the bundle today. To read a governed
table instead, export it to those files in an earlier task, or point `load_data` at a volume path. Before
sending real data to any model, check that the endpoint is approved under your company's data policy.

## Notes

- `app.yaml` is for `databricks apps deploy` without a bundle. A bundle deploy uses the config in
  `databricks.yml`. A test checks that the two agree.
- The decision log in a Databricks App lives on the app's local disk and resets when the app restarts. For a
  shared log, write decisions to a Delta table.
