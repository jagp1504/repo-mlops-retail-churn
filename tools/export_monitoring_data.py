"""Export model features for monitoring: train = drift reference, validation = recent traffic.

Test-split rows are filtered out and never exported. Customer IDs and cutoffs are dropped: monitoring needs feature
distributions and labels only. Run inside the training image (Spark), with serving stopped.
"""
import json
from pathlib import Path

from retail_churn.config import load_config
from retail_churn.spark_session import create_spark
from retail_churn.training.train import FEATURES

OUTPUT = Path("data/monitoring")


def main():
    config = load_config()
    config["spark"].update(master="local[2]", driver_memory="2g")
    spark = create_spark(config)
    spark.sparkContext.setLogLevel("ERROR")
    try:
        data = spark.read.format("delta").load(config["engineering"]["paths"]["features"])
        OUTPUT.mkdir(parents=True, exist_ok=True)
        summary = {}
        for split, name in (("train", "reference"), ("validation", "current")):
            frame = data.where(f"split = '{split}'").select(*FEATURES, "churn").toPandas()
            frame.to_parquet(OUTPUT / f"{name}.parquet", index=False)
            summary[name] = {"split": split, "rows": len(frame), "churn_rate": float(frame.churn.mean())}
        summary["test_rows_exported"] = 0
        (Path("reports") / "monitoring_data_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
