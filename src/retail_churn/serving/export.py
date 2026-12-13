"""Export only supported binary continuous Spark 4 RF pipelines, without fitting."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from retail_churn.training.artifacts import log_directory


def metadata(stage):
    return json.loads(next((stage / "metadata").glob("part*")).read_text())


def export_forest(spark_model):
    stages = sorted((Path(spark_model) / "stages").iterdir())
    if len(stages) != 2 or "VectorAssembler" not in stages[0].name or "RandomForestClassifier" not in stages[1].name:
        raise ValueError("Only an assembler followed by Random Forest is supported")
    features = metadata(stages[0])["paramMap"]["inputCols"]
    meta = metadata(stages[1])
    if meta["numClasses"] != 2 or meta["numFeatures"] != len(features) or not meta["sparkVersion"].startswith("4."):
        raise ValueError("Expected a binary Spark 4 forest")
    if "thresholds" in meta.get("paramMap", {}):
        raise ValueError("Custom class thresholds are not supported")
    weights = pd.read_parquet(stages[1] / "treesMetadata").sort_values("treeID")
    if not (weights.weights == 1).all():
        raise ValueError("Only equal tree weights are supported")
    data = pd.read_parquet(stages[1] / "data")
    trees = []
    for tree_id in weights.treeID:
        nodes = {}
        for node in data.loc[data.treeID == tree_id, "nodeData"]:
            if node["leftChild"] == -1:
                counts = node["impurityStats"]
                if len(counts) != 2 or sum(counts) <= 0:
                    raise ValueError("Invalid leaf class counts")
                value = {"probability": float(counts[1] / sum(counts))}
            else:
                split = node["split"]
                if split["numCategories"] != -1:
                    raise ValueError("Categorical splits are not supported")
                value = {"feature": int(split["featureIndex"]), "threshold": float(split["leftCategoriesOrThreshold"][0]),
                         "left": int(node["leftChild"]), "right": int(node["rightChild"])}
            nodes[str(node["id"])] = value
        trees.append(nodes)
    return {"features": features, "trees": trees}


def save_pyfunc(document, destination, provenance):
    package = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        forest_path = temp / "forest.json"
        forest_path.write_text(json.dumps(document, sort_keys=True))
        shutil.copytree(package, temp / "retail_churn", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        sample = pd.DataFrame([{feature: 0.0 for feature in document["features"]}])
        output = pd.DataFrame({"probability": [0.5], "label": [0]})
        mlflow.pyfunc.save_model(str(destination), loader_module="retail_churn.serving.forest",
            data_path=str(forest_path), code_paths=[str(temp / "retail_churn")], metadata=provenance,
            signature=infer_signature(sample, output), pip_requirements=[
                "mlflow-skinny==3.1.3", "numpy==2.2.6", "pandas==2.3.3"])


def fetch(root, client):
    version = client.get_model_version_by_alias("retail-churn", "champion")
    directory = root / "data/serving" / f"source_v{version.version}"
    directory.mkdir(parents=True, exist_ok=True)
    source = client.download_artifacts(version.run_id, "model", str(directory))
    record = {"source_model_name": "retail-churn", "source_model_version": str(version.version),
              "source_run_id": version.run_id, "source_path": Path(source).relative_to(root).as_posix()}
    (root / "data/serving/source.json").write_text(json.dumps(record, indent=2))


def convert(root):
    source = json.loads((root / "data/serving/source.json").read_text())
    document = export_forest(root / source["source_path"] / "sparkml")
    fingerprint = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    path = root / "data/serving" / f"pyfunc_{fingerprint[:12]}"
    if not path.exists():
        save_pyfunc(document, path, {key: value for key, value in source.items() if key != "source_path"})
    record = {**source, "forest_sha256": fingerprint, "pyfunc_path": path.relative_to(root).as_posix()}
    (root / "data/serving/export.json").write_text(json.dumps(record, indent=2))
    return record


def publish(root, client, name="retail-churn-api", export_path=None, parity_path=None):
    record = json.loads((export_path or root / "data/serving/export.json").read_text())
    parity = json.loads((parity_path or root / "reports/serving_parity_metrics.json").read_text())
    if parity["forest_sha256"] != record["forest_sha256"] or parity["max_probability_error"] > 1e-12 or not parity["labels_identical"]:
        raise ValueError("Export parity verification is required before promotion")
    existing = client.search_model_versions(f"name = '{name}'")
    matches = [version for version in existing if version.tags.get("forest_sha256") == record["forest_sha256"]]
    if matches:
        version = matches[0]
    else:
        experiment = client.get_experiment_by_name("retail-churn-serving")
        experiment_id = experiment.experiment_id if experiment else client.create_experiment("retail-churn-serving")
        previous = client.search_runs([experiment_id], filter_string=f"tags.forest_sha256 = '{record['forest_sha256']}'")
        run = previous[0] if previous else client.create_run(experiment_id, tags={"mlflow.runName": "verified-rf-export", "forest_sha256": record["forest_sha256"]})
        if run.info.status != "FINISHED":
            log_directory(client, run.info.run_id, root / record["pyfunc_path"], "model")
            client.log_dict(run.info.run_id, parity, "parity.json")
            client.set_terminated(run.info.run_id)
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
        for key in ("source_model_name", "source_model_version", "source_run_id", "forest_sha256"):
            client.set_model_version_tag(name, version.version, key, str(record[key]))
    client.set_registered_model_alias(name, "champion", version.version)
    receipt = {"model_name": name, "model_version": str(version.version), "alias": "champion",
               **{key: value for key, value in record.items() if key not in {"source_path", "pyfunc_path"}}}
    (root / "reports/serving_registry_metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=["fetch", "convert", "publish"])
    stage = parser.parse_args().stage
    root = Path.cwd()
    if stage == "convert":
        convert(root)
    else:
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        client = MlflowClient()
        fetch(root, client) if stage == "fetch" else publish(root, client)


if __name__ == "__main__":
    main()
