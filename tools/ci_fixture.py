"""Deterministic 10k synthetic feature sample; no real data or holdout access."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession

from retail_churn.serving.export import export_forest, save_pyfunc
from retail_churn.serving.forest import Forest
from retail_churn.serving.schemas import Features


def main():
    root = Path.cwd(); output = root / "data/ci"; output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42); rows = 10000
    names = list(Features.model_fields)
    frame = pd.DataFrame({name: np.zeros(rows) for name in names})
    frame["recency_days"] = rng.integers(0, 366, rows)
    frame["tenure_days"] = 365 + rng.integers(0, 366, rows)
    frame["is_uk"] = rng.integers(0, 2, rows)
    frame["frequency_lifetime"] = 12; frame["distinct_products"] = 8
    for days, count in [(30, 1), (90, 3), (180, 6), (365, 12)]:
        frame[f"frequency_{days}d"] = count
        frame[f"monetary_{days}d"] = count * rng.uniform(10, 20, rows)
    # Monetary windows must remain cumulative for the serving contract.
    frame["monetary_30d"] = 10.0; frame["monetary_90d"] = 30.0
    frame["monetary_180d"] = 60.0; frame["monetary_365d"] = 120.0
    frame["churn"] = ((frame.recency_days > 100) ^ (rng.random(rows) < 0.1)).astype(float)
    spark = SparkSession.builder.master("local[2]").appName("ci-synthetic-fixture").config("spark.driver.memory", "2g").getOrCreate()
    try:
        dataset = spark.createDataFrame(frame)
        pipeline = Pipeline(stages=[VectorAssembler(inputCols=names, outputCol="features"),
            RandomForestClassifier(labelCol="churn", numTrees=3, maxDepth=3, seed=42)]).fit(dataset)
        model_dir = output / "spark_model"
        pipeline.write().overwrite().save(str(model_dir))
        forest = export_forest(model_dir)
        expected = pipeline.transform(dataset).select(*names, vector_to_array("probability")[1].alias("spark_probability"), "prediction").toPandas()
        actual = Forest(forest).predict(expected[names])
        difference = float(np.max(np.abs(actual.probability - expected.spark_probability)))
        same = bool((actual.label.to_numpy() == expected.prediction.to_numpy()).all())
        assert difference <= 1e-12 and same
        fingerprint = hashlib.sha256(json.dumps(forest, sort_keys=True).encode()).hexdigest()
        destination = output / f"pyfunc_{fingerprint[:12]}"
        provenance = {"source_model_name": "ci-synthetic-rf", "source_model_version": "fixture", "source_run_id": "synthetic"}
        if not destination.exists():
            save_pyfunc(forest, destination, provenance)
        record = {**provenance, "forest_sha256": fingerprint, "pyfunc_path": destination.relative_to(root).as_posix()}
        (output / "export.json").write_text(json.dumps(record, indent=2))
        parity = {"forest_sha256": fingerprint, "rows": rows, "split": "synthetic-ci", "max_probability_error": difference, "labels_identical": same}
        (root / "reports/ci_parity_metrics.json").write_text(json.dumps(parity, indent=2))
        example = expected[names].iloc[0].to_dict()
        for name in ["recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d", "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"]:
            example[name] = int(example[name])
        (output / "example.json").write_text(json.dumps({"features": example}))
        print(json.dumps(parity))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
