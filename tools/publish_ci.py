"""Publish the isolated synthetic CI fixture, never the course champion."""
from pathlib import Path

from retail_churn.serving.export import publish

if __name__ == "__main__":
    import os

    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    root = Path.cwd()
    publish(root, MlflowClient(), name="retail-churn-api-ci", export_path=root / "data/ci/export.json",
            parity_path=root / "reports/ci_parity_metrics.json")
