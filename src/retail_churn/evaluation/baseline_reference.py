"""Fixed test reference; never selects a model or writes the champion receipt."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retail_churn.config import load_config
from retail_churn.evaluation.metrics import evaluate_binary
from retail_churn.measurement import measure
from retail_churn.spark_session import create_spark


def fixed_reference(frame):
    recency = np.asarray(frame["recency_days"], dtype=float)
    if not np.isfinite(recency).all() or (recency < 0).any():
        raise ValueError("Recency must be finite and nonnegative")
    return evaluate_binary(frame["churn"], recency, (recency > 90).astype(int))


def main():
    root = Path.cwd()
    receipt = root / "data/models/test_receipt.json"
    before = hashlib.sha256(receipt.read_bytes()).hexdigest()
    with measure(root / "reports/baseline_reference_timing_metrics.json"):
        spark = create_spark(load_config())
        try:
            frame = spark.read.format("delta").load("data/features/customer_snapshots").where("split = 'test'").select(
                "customer_id", "cutoff", "churn", "recency_days").toPandas()
        finally:
            spark.stop()
        frozen = pd.read_parquet(root / "data/models/frozen_test_predictions.parquet")
        keys = ["customer_id", "cutoff", "churn"]
        def key_hash(data):
            return hashlib.sha256(data[keys].sort_values(keys).to_csv(index=False).encode()).hexdigest()
        if key_hash(frame) != key_hash(frozen):
            raise ValueError("Reference must use identical champion test observations")
        metrics, _ = fixed_reference(frame)
    after = hashlib.sha256(receipt.read_bytes()).hexdigest()
    if after != before:
        raise RuntimeError("Champion test receipt changed")
    result = {"purpose": "fixed_reference_only_not_selection", "rule": "recency_days > 90",
              "ranking_score": "recency_days", "metrics": metrics,
              "cutoffs": sorted(str(pd.Timestamp(value).date()) for value in frame.cutoff.unique()),
              "observation_hash": key_hash(frame), "champion_receipt_sha256": after,
              "champion_receipt_unchanged": True}
    (root / "reports/baseline_test_reference_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
