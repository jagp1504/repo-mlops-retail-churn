"""Check exported probabilities against Spark on validation only, never test."""
import json
from pathlib import Path

import numpy as np
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from retail_churn.config import load_config
from retail_churn.serving.forest import Forest
from retail_churn.spark_session import create_spark


def main():
    root = Path.cwd()
    record = json.loads((root / "data/serving/export.json").read_text())
    document = json.loads((root / record["pyfunc_path"] / "data/forest.json").read_text())
    forest = Forest(document)
    spark = create_spark(load_config())
    try:
        model = PipelineModel.load(str(root / record["source_path"] / "sparkml"))
        frame = spark.read.format("delta").load("data/features/customer_snapshots").where("split = 'validation'").orderBy("cutoff", "customer_id").limit(512)
        result = model.transform(frame).select(*forest.features, vector_to_array("probability")[1].alias("spark_probability"), "prediction").toPandas()
        actual = forest.predict(result[forest.features])
        difference = float(np.max(np.abs(actual.probability - result.spark_probability)))
        same = bool((actual.label.to_numpy() == result.prediction.to_numpy()).all())
        if difference > 1e-12 or not same:
            raise ValueError("Spark export parity failed")
        proof = {"forest_sha256": record["forest_sha256"], "split": "validation", "rows": len(result),
                 "max_probability_error": difference, "labels_identical": same, "test_not_scored": True}
        (root / "reports/serving_parity_metrics.json").write_text(json.dumps(proof, indent=2) + "\n")
        print(json.dumps(proof))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
