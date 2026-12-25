# Databricks notebook source
# MAGIC %md
# MAGIC # Set up Forecast Exception Triage in this workspace
# MAGIC
# MAGIC Run this notebook from a Git folder of the repository (Workspace > Create > Git folder >
# MAGIC `https://github.com/Avi0790/forecast-exception-triage`). It works on Databricks Free Edition, where the
# MAGIC Databricks CLI and bundles are not needed. It does the same things as `databricks.yml`:
# MAGIC
# MAGIC 1. Finds a chat model served in this workspace, if there is one.
# MAGIC 2. Creates the `planning` schema and the `forecast_triage` volume.
# MAGIC 3. Runs the triage once and writes the report and workbook to the volume.
# MAGIC 4. Creates the weekly job (paused) that does step 3 on a schedule.
# MAGIC 5. Creates and deploys the dashboard as a Databricks App.
# MAGIC
# MAGIC Every step can be run again: it reuses what already exists.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade "databricks-sdk>=0.100" openpyxl pydantic anthropic openai pyyaml

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import shutil
import subprocess
import sys
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from databricks.sdk.service import apps, catalog, compute, jobs

CATALOG = "workspace"  # the default catalog on Free Edition
SCHEMA = "planning"
VOLUME = "forecast_triage"
APP_NAME = "forecast-triage"
JOB_NAME = "forecast-triage-weekly"

w = WorkspaceClient()
me = w.current_user.me().user_name
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo = Path("/Workspace" + notebook_path).parent.parent  # .../forecast-exception-triage
assert (repo / "triage.py").exists(), f"Run this notebook from the repository's Git folder, not {repo}"
out_dir = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/latest"
print("Repository:", repo)
print("Signed in as:", me)

# COMMAND ----------

# MAGIC %md ## 1. Find a chat model endpoint

# COMMAND ----------

PREFERRED = ["claude-sonnet", "claude-opus", "claude", "gpt", "llama", "gemma"]


def chat_endpoints():
    found = []
    try:
        for e in w.serving_endpoints.list():
            task = (e.task or "").lower()
            if "chat" in task or e.name.startswith("databricks-"):
                found.append(e.name)
    except Exception as err:  # Free Edition can refuse the listing
        print("Could not list serving endpoints:", err)
    return found


def rank(name):
    return next((i for i, word in enumerate(PREFERRED) if word in name), len(PREFERRED))


candidates = sorted(chat_endpoints(), key=rank)
print("Chat endpoints:", candidates or "none")

# COMMAND ----------

# Try each candidate with a tiny request, and keep the first one this workspace is allowed to call.
endpoint = None
if candidates:
    client = w.serving_endpoints.get_open_ai_client()
    for name in candidates[:6]:
        try:
            client.chat.completions.create(model=name, messages=[{"role": "user", "content": "Reply OK"}], max_tokens=5)
            endpoint = name
            break
        except Exception as err:
            print(f"{name}: not usable here ({type(err).__name__})")
print("Using endpoint:", endpoint or "none, so the job runs without AI and the app shows the saved answers")

# COMMAND ----------

# MAGIC %md ## 2. Schema and volume for the outputs

# COMMAND ----------

for create in (
    lambda: w.schemas.create(name=SCHEMA, catalog_name=CATALOG, comment="Demand planning outputs"),
    lambda: w.volumes.create(CATALOG, SCHEMA, VOLUME, catalog.VolumeType.MANAGED,
                             comment="Weekly forecast triage reports and workbooks"),
):
    try:
        create()
    except ResourceAlreadyExists:
        pass
    except Exception as err:
        if "already exists" not in str(err).lower():
            raise
print("Output folder:", out_dir)

# COMMAND ----------

# MAGIC %md ## 3. Run the triage once

# COMMAND ----------

triage_args = (["--provider", "databricks", "--model", endpoint, "--fail-on-check"] if endpoint else ["--no-ai"])
# A child process cannot use the notebook's own sign-in, so hand it this session's host and token.
token = w.config.authenticate()["Authorization"].removeprefix("Bearer ")
child_env = {**os.environ, "DATABRICKS_HOST": w.config.host, "DATABRICKS_TOKEN": token}
child_env.pop("DATABRICKS_AUTH_TYPE", None)
result = subprocess.run([sys.executable, "triage.py", *triage_args, "--out", out_dir], cwd=repo,
                        capture_output=True, text=True, env=child_env)
print(result.stdout[-4000:])
print(result.stderr[-2000:])
# Exit code 2 means the model's answer failed a check: the report is still written, with the problems listed
# above. The scheduled job treats that as a failure (so its owner is emailed); here it is only a warning.
if result.returncode == 2:
    print("WARNING: the model's answer failed at least one check. See the lines above and the report.")
elif result.returncode != 0:
    raise RuntimeError(f"triage.py exited with {result.returncode}")
print(sorted(os.listdir(out_dir)))

# COMMAND ----------

# MAGIC %md ## 4. The weekly job (created paused)

# COMMAND ----------

job_settings = dict(
    name=JOB_NAME,
    max_concurrent_runs=1,
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 6 ? * MON", timezone_id="America/Chicago",
                               pause_status=jobs.PauseStatus.PAUSED),
    email_notifications=jobs.JobEmailNotifications(on_failure=[me]),
    environments=[jobs.JobEnvironment(environment_key="default", spec=compute.Environment(
        environment_version="2",
        dependencies=["openpyxl", "pydantic>=2", "anthropic>=2.22", "openai>=3.70", "databricks-sdk>=0.100"]))],
    tasks=[jobs.Task(
        task_key="triage",
        environment_key="default",
        spark_python_task=jobs.SparkPythonTask(
            python_file=str(repo / "triage.py"),
            source=jobs.Source.WORKSPACE,
            parameters=[*triage_args, "--out", out_dir]),
    )],
)
existing = [j for j in w.jobs.list(name=JOB_NAME)]
if existing:
    w.jobs.reset(existing[0].job_id, jobs.JobSettings(**job_settings))
    job_id = existing[0].job_id
else:
    job_id = w.jobs.create(**job_settings).job_id
print(f"Job {job_id}: {w.config.host}/jobs/{job_id}")

# COMMAND ----------

# MAGIC %md ## 5. The dashboard as a Databricks App

# COMMAND ----------

# Deploy from a copy so app.yaml can match what this workspace has (with or without a model endpoint).
app_src = Path(f"/Workspace/Users/{me}/{APP_NAME}-app")
if app_src.exists():
    shutil.rmtree(app_src)
shutil.copytree(repo, app_src, ignore=shutil.ignore_patterns(
    ".git", ".github", "tests", "docs", "infra", "databricks", "Dockerfile", "databricks.yml", "__pycache__"))

env = [
    "  - name: TRIAGE_PROVIDER\n    value: databricks",
    "  - name: STREAMLIT_BROWSER_GATHER_USAGE_STATS\n    value: \"false\"",
]
if endpoint:
    env.append("  - name: TRIAGE_MODEL\n    valueFrom: llm")
(app_src / "app.yaml").write_text('command: ["streamlit", "run", "app.py"]\nenv:\n' + "\n".join(env) + "\n")
with open(app_src / "requirements.txt", "a") as f:
    f.write("databricks-sdk>=0.100\n")

resources = ([apps.AppResource(name="llm", serving_endpoint=apps.AppResourceServingEndpoint(
    name=endpoint, permission=apps.AppResourceServingEndpointServingEndpointPermission.CAN_QUERY))] if endpoint else [])
app = apps.App(name=APP_NAME, description="Demand planner's weekly forecast exception review.", resources=resources)
try:
    w.apps.get(APP_NAME)
    w.apps.update(APP_NAME, app)
except NotFound:
    w.apps.create_and_wait(app)

try:
    w.apps.start_and_wait(APP_NAME)
except Exception as err:
    print("Start:", err)  # already running is fine

deployment = w.apps.deploy_and_wait(APP_NAME, apps.AppDeployment(source_code_path=str(app_src)))
print("Deployment:", deployment.status.state, deployment.status.message)
print("App URL:", w.apps.get(APP_NAME).url)
