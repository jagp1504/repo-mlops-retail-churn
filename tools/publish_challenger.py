"""Register an already-trained candidate as a Registry challenger, to exercise promotion and rollback.

No fit and no test scoring: the candidate (default rf_0, validation PR-AUC 0.8378, not selected) was
trained with the champion. It is exported Spark-free, checked against Spark on validation rows only,
then registered under retail-churn-api with the alias "challenger". The champion alias is not moved.
Run inside the training image (Spark), with the tracking stack up and the API/monitoring stopped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from retail_churn.config import load_config
from retail_churn.serving.export import export_forest, save_pyfunc
from retail_churn.serving.forest import Forest
from retail_churn.spark_session import create_spark
from retail_churn.training.artifacts import log_directory

NAME = "retail-churn-api"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="rf_0")
    args = parser.parse_args()
    root = Path.cwd()
    sparkml = root / "data/models/candidates" / args.candidate / "sparkml"
    document = export_forest(sparkml)
    fingerprint = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    config = load_config()
    config["spark"].update(master="local[2]", driver_memory="2g")
    spark = create_spark(config)
    try:
        frame = (spark.read.format("delta").load("data/features/customer_snapshots")
                 .where("split = 'validation'").orderBy("cutoff", "customer_id").limit(512))
        result = PipelineModel.load(str(sparkml)).transform(frame).select(
            *document["features"], vector_to_array("probability")[1].alias("spark_probability"), "prediction").toPandas()
    finally:
        spark.stop()
    actual = Forest(document).predict(result[document["features"]])
    error = float(np.max(np.abs(actual.probability - result.spark_probability)))
    same = bool((actual.label.to_numpy() == result.prediction.to_numpy()).all())
    if error > 1e-12 or not same:
        raise ValueError("Challenger export parity failed")
    parity = {"candidate": args.candidate, "forest_sha256": fingerprint, "split": "validation", "rows": len(result),
              "max_probability_error": error, "labels_identical": same, "test_not_scored": True}
    destination = root / "data/serving" / f"challenger_{args.candidate}_{fingerprint[:12]}"
    if not destination.exists():
        save_pyfunc(document, destination, {"source_model_name": "retail-churn", "source_candidate": args.candidate,
                                            "source_model_version": f"candidate-{args.candidate}"})
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = MlflowClient()
    existing = [v for v in client.search_model_versions(f"name = '{NAME}'") if v.tags.get("forest_sha256") == fingerprint]
    if existing:
        version = existing[0]
    else:
        experiment = client.get_experiment_by_name("retail-churn-serving")
        experiment_id = experiment.experiment_id if experiment else client.create_experiment("retail-churn-serving")
        run = client.create_run(experiment_id, tags={"mlflow.runName": f"challenger-{args.candidate}",
                                                     "forest_sha256": fingerprint})
        log_directory(client, run.info.run_id, destination, "model")
        client.log_dict(run.info.run_id, parity, "parity.json")
        client.set_terminated(run.info.run_id)
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", NAME)
        for key, value in {"forest_sha256": fingerprint, "source_candidate": args.candidate,
                           "source_model_version": f"candidate-{args.candidate}"}.items():
            client.set_model_version_tag(NAME, version.version, key, value)
    client.set_registered_model_alias(NAME, "challenger", version.version)
    receipt = {"model_name": NAME, "challenger_version": str(version.version), **parity}
    (root / "reports/challenger_registry_metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
