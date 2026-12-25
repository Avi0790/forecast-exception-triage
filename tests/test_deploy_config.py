"""The deployment files must agree with the code they run."""
from pathlib import Path

import yaml

import providers
import triage as t

ROOT = Path(__file__).resolve().parents[1]


def test_databricks_job_parameters_are_accepted_by_the_cli():
    bundle = yaml.safe_load((ROOT / "databricks.yml").read_text())
    task = bundle["resources"]["jobs"]["weekly_triage"]["tasks"][0]
    assert (ROOT / task["spark_python_task"]["python_file"]).exists()
    params = [p.replace("${var.serving_endpoint}", "endpoint").replace("${var.catalog}", "main")
               .replace("${var.schema}", "planning") for p in task["spark_python_task"]["parameters"]]
    args = t.build_parser().parse_args(params)
    assert args.provider == "databricks" and args.fail_on_check
    assert args.out.startswith("/Volumes/main/planning/forecast_triage")


def test_databricks_app_and_app_yaml_agree():
    bundle = yaml.safe_load((ROOT / "databricks.yml").read_text())
    app = bundle["resources"]["apps"]["forecast_triage_app"]
    manual = yaml.safe_load((ROOT / "app.yaml").read_text())
    assert app["config"]["command"] == manual["command"]
    env = {e["name"]: e.get("value", e.get("value_from")) for e in app["config"]["env"]}
    assert env["TRIAGE_PROVIDER"] in providers.PROVIDERS
    # The endpoint the app is told to use is the one it is granted CAN_QUERY on.
    assert env["TRIAGE_MODEL"] == app["resources"][0]["name"]
    assert app["resources"][0]["serving_endpoint"]["permission"] == "CAN_QUERY"


def test_azure_template_providers_match_the_code():
    bicep = (ROOT / "infra" / "main.bicep").read_text()
    allowed = bicep.split("@allowed([", 1)[1].split("])", 1)[0]
    assert sorted(x.strip(" '") for x in allowed.split(",")) == sorted(providers.PROVIDERS)


def test_container_runs_the_dashboard_with_cloud_packages():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "requirements-cloud.txt" in dockerfile and "/_stcore/health" in dockerfile
    cloud = (ROOT / "requirements-cloud.txt").read_text()
    assert "azure-identity" in cloud and "databricks-sdk" in cloud
