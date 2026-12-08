"""Audit remote tracking against frozen results without running inference."""
import hashlib
import json
from pathlib import Path

import requests


def main():
    root = Path(__file__).resolve().parent.parent
    receipt = json.loads((root / "reports/mlflow_registry.json").read_text())
    expected = json.loads((root / "reports/model_comparison_metrics.json").read_text())
    env = dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines()
               if line and not line.startswith("#"))
    base = f"http://127.0.0.1:{env['MLFLOW_PORT']}"
    response = requests.post(f"{base}/api/2.0/mlflow/runs/search", json={
        "experiment_ids": [receipt["experiment_id"]], "max_results": 100,
        "filter": f"tags.training_fingerprint = '{expected['fingerprint']}'"}, timeout=30)
    response.raise_for_status()
    runs = response.json()["runs"]
    assert len(runs) == len(expected["candidates"]) == 7
    test_runs = []
    for run in runs:
        tags = {item["key"]: item["value"] for item in run["data"]["tags"]}
        metrics = {item["key"]: item["value"] for item in run["data"]["metrics"]}
        assert tags["validation_data_hash"] == expected["provenance"]["validation_data_hash"]
        assert tags["upload_complete"] == "true" and run["info"]["status"] == "FINISHED"
        candidate = next(row for row in expected["candidates"] if row["name"] == tags["candidate"])
        assert abs(metrics["validation_pr_auc"] - candidate["validation_pr_auc"]) < 1e-12
        if "test_pr_auc" in metrics:
            assert abs(metrics["test_pr_auc"] - expected["test"]["pr_auc"]) < 1e-12
            test_runs.append(run["info"]["run_id"])
    assert test_runs == [receipt["selected_run_id"]]
    alias = requests.get(f"{base}/api/2.0/mlflow/registered-models/alias", params={
        "name": receipt["model_name"], "alias": "champion"}, timeout=30)
    alias.raise_for_status()
    version = alias.json()["model_version"]
    assert version["run_id"] == receipt["selected_run_id"]
    result = {"finished_runs": len(runs), "runs_with_test_metrics": len(test_runs),
              "identical_validation_observations": True, "remote_metrics_match_frozen_results": True,
              "champion_run_id": version["run_id"], "champion_version": version["version"],
              "test_receipt_sha256": hashlib.sha256((root / "data/models/test_receipt.json").read_bytes()).hexdigest()}
    (root / "reports/tracking_audit_metrics.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
