"""Verify every champion artifact byte without loading Spark or evaluating data."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from mlflow import MlflowClient


def manifest(directory):
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def main():
    root = Path.cwd()
    registry = json.loads((root / "reports/mlflow_registry.json").read_text())
    result = json.loads((root / "reports/model_comparison_metrics.json").read_text())
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    expected = manifest(root / result["winner"]["model_path"])
    with tempfile.TemporaryDirectory(prefix="champion-audit-") as folder:
        downloaded = client.download_artifacts(registry["selected_run_id"], "model", folder)
        actual = manifest(Path(downloaded))
        if actual != expected:
            raise ValueError("Champion artifact files or checksums differ from the frozen model")
    audit = {"model_name": registry["model_name"], "model_version": registry["model_version"],
             "selected_run_id": registry["selected_run_id"], "verified_files": len(actual),
             "all_file_sha256_match": True, "files": actual}
    (root / "reports/model_store_audit_metrics.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "files"}))


if __name__ == "__main__":
    main()
