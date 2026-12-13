"""Monitoring configuration only queries metrics the API really exposes."""
import json
import re
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from retail_churn.serving.app import create_app

ROOT = Path(__file__).resolve().parents[2]
PROMQL_FUNCTIONS = {"sum", "by", "rate", "increase", "histogram_quantile", "clamp_min", "le", "label", "route",
                    "status", "type", "is_uk", "job", "alertstate", "ALERTS", "up"}


def exposed_metric_names():
    with TestClient(create_app(lambda: (_ for _ in ()).throw(RuntimeError("no model")), retry_initial=60)) as client:
        text = client.get("/metrics").text
    names = {line.split()[2] for line in text.splitlines() if line.startswith("# TYPE")}
    expanded = set()
    for name in names:
        expanded |= {name, f"{name}_total", f"{name}_bucket", f"{name}_sum", f"{name}_count"}
    # Process metrics exist on Linux containers only; Prometheus adds up/ALERTS itself.
    return expanded | {"process_cpu_seconds_total", "process_resident_memory_bytes"}


def metric_names(expression):
    expression = re.sub(r'"[^"]*"', "", expression)
    expression = re.sub(r"\[[^\]]*\]", "", expression)
    expression = re.sub(r"\b\d+(\.\d+)?(e-?\d+)?\b", "", expression)  # numeric literals such as 1e-9
    return {token for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
            if token not in PROMQL_FUNCTIONS and not token.startswith("__")}


def test_dashboard_is_generated_from_the_committed_definition():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_dashboard", ROOT / "tools/build_dashboard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    committed = json.loads((ROOT / "monitoring/grafana/dashboards/retail-churn.json").read_text(encoding="utf-8"))
    assert committed == module.dashboard()


def test_dashboard_and_alerts_only_use_exposed_metrics():
    known = exposed_metric_names()
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/retail-churn.json").read_text(encoding="utf-8"))
    expressions = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
    alerts = yaml.safe_load((ROOT / "monitoring/alerts.yml").read_text())
    expressions += [rule["expr"] for group in alerts["groups"] for rule in group["rules"]]
    assert len(expressions) > 20
    unknown = {name for expression in expressions for name in metric_names(expression)} - known
    assert unknown == set()


def test_dashboard_uses_the_provisioned_datasource_and_covers_both_views():
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/retail-churn.json").read_text(encoding="utf-8"))
    source = yaml.safe_load((ROOT / "monitoring/grafana/provisioning/datasources/prometheus.yml").read_text())
    uid = source["datasources"][0]["uid"]
    panels = [p for p in dashboard["panels"] if p["type"] not in {"row", "text"}]
    assert all(p["datasource"]["uid"] == uid for p in panels)
    assert {p["title"] for p in dashboard["panels"] if p["type"] == "row"} == {"Technique", "Modele"}


def test_prometheus_scrapes_the_api_and_loads_the_alert_rules():
    config = yaml.safe_load((ROOT / "monitoring/prometheus.yml").read_text())
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    assert jobs["retail-churn-api"]["static_configs"][0]["targets"] == ["api:8000"]
    assert config["rule_files"] == ["/etc/prometheus/alerts.yml"]
    alerts = yaml.safe_load((ROOT / "monitoring/alerts.yml").read_text())
    names = {rule["alert"] for group in alerts["groups"] for rule in group["rules"]}
    assert names == {"ApiIndisponible", "ModeleNonCharge", "TauxErreursServeurEleve", "LatencePredictionElevee"}
