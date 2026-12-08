"""Publish offline results after Spark exits; register the validation-selected model."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from retail_churn.config import load_config
from retail_churn.measurement import measure
from retail_churn.training.artifacts import log_directory


def flattened_metrics(metric, prefix):
    result = {f"{prefix}_{key}": float(value) for key, value in metric.items()
              if isinstance(value, (int, float)) and value is not None}
    matrix = metric["confusion_matrix"]
    result.update({f"{prefix}_{key}": float(value) for key, value in
                   zip(("tn", "fp", "fn", "tp"), (*matrix[0], *matrix[1]), strict=True)})
    return result


def main():
    os.environ.setdefault("MLFLOW_ARTIFACT_UPLOAD_DOWNLOAD_TIMEOUT", "15")
    config = load_config()
    root = Path.cwd()
    reports = root / "reports"
    result = json.loads((reports / "model_comparison_metrics.json").read_text())
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment_name = config["training"]["experiment_name"]
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    runs = {}
    with measure(reports / "publication_metrics.json") as metric:
        for candidate in result["candidates"]:
            name = candidate["name"]
            matches = client.search_runs([experiment_id],
                filter_string=f"tags.training_fingerprint = '{result['fingerprint']}' AND tags.candidate = '{name}'")
            if matches and matches[0].data.tags.get("upload_complete") == "true":
                runs[name] = matches[0].info.run_id
                continue
            run = matches[0] if matches else client.create_run(experiment_id, tags={
                "mlflow.runName": name, "candidate": name, "family": candidate["family"],
                "training_fingerprint": result["fingerprint"],
                "mlflow.source.git.commit": result["provenance"]["git_commit"],
                "source_code_sha256": result["provenance"]["source_code_sha256"],
                "git_dirty": str(result["provenance"]["git_dirty"]).lower(),
                "features_dvc_md5": result["provenance"]["features_dvc_md5"],
                "validation_data_hash": candidate["validation_data_hash"],
                "selected_on": "validation_pr_auc"})
            run_id = run.info.run_id
            params = {"family": candidate["family"], "seed": 42, "feature_count": len(result["provenance"]["feature_columns"]),
                      "train_rows": result["provenance"]["train_rows"],
                      "validation_rows": result["provenance"]["validation_rows"],
                      "active_window_days": config["engineering"]["active_window_days"],
                      "horizon_days": config["labels"]["horizon_days"], **candidate["params"]}
            if candidate["family"] == "baseline":
                params.update(prediction_rule="recency_days > 90", ranking_score="recency_days")
            else:
                params.update(class_weight="balanced_train_only", prediction_threshold=0.5)
            values = flattened_metrics(candidate["validation"], "validation")
            if name == result["winner"]["name"]:
                values.update(flattened_metrics(result["test"], "test"))
                client.set_tag(run_id, "selected", "true")
            timestamp = int(time.time() * 1000)
            client.log_batch(run_id, metrics=[Metric(key, value, timestamp, 0) for key, value in values.items()],
                             params=[Param(key, str(value)) for key, value in params.items()])
            client.log_dict(run_id, result["provenance"], "provenance.json")
            client.log_dict(run_id, config, "pipeline_config.json")
            log_directory(client, run_id, root / candidate["artifact_path"], "validation")
            log_directory(client, run_id, root / candidate["model_path"], "model")
            if name == result["winner"]["name"]:
                log_directory(client, run_id, reports / "model_artifacts/selected_test", "test")
                client.log_artifact(run_id, str(reports / "error_segments_metrics.json"), "test")
            client.set_tag(run_id, "upload_complete", "true")
            client.set_terminated(run_id)
            runs[name] = run_id
        selected_run = runs[result["winner"]["name"]]
        model_name = config["training"]["registered_model_name"]
        versions = client.search_model_versions(f"name = '{model_name}'")
        matching = [version for version in versions if version.run_id == selected_run]
        version = matching[0] if matching else mlflow.register_model(f"runs:/{selected_run}/model", model_name)
        client.set_registered_model_alias(model_name, "champion", version.version)
        client.set_model_version_tag(model_name, version.version, "selected_on", "validation_pr_auc")
        client.set_model_version_tag(model_name, version.version, "features_dvc_md5", result["provenance"]["features_dvc_md5"])
        verified = client.get_model_version_by_alias(model_name, "champion")
        if verified.run_id != selected_run:
            raise ValueError("Registry alias does not resolve to the selected run")
        # Check a real model artifact roundtrip through MLflow's MinIO proxy.
        with tempfile.TemporaryDirectory(prefix="mlflow-roundtrip-") as folder:
            download = client.download_artifacts(selected_run, "model/MLmodel", folder)
            original = root / result["winner"]["model_path"] / "MLmodel"
            if hashlib.sha256(Path(download).read_bytes()).digest() != hashlib.sha256(original.read_bytes()).digest():
                raise ValueError("Remote model artifact checksum mismatch")
        receipt = {"experiment_id": experiment_id, "runs": runs, "selected_run_id": selected_run,
                   "model_name": model_name, "model_version": version.version, "alias": "champion",
                   "winner": result["winner"]["name"], "artifact_roundtrip_verified": True,
                   "artifact_uri": client.get_run(selected_run).info.artifact_uri}
        (reports / "mlflow_registry.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        metric.update(runs=len(runs), model_version=version.version, alias="champion")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
