"""Run each measured stage in a fresh Python process."""
import argparse
import json
import logging
from pathlib import Path

from retail_churn.config import load_config
from retail_churn.logging_setup import configure_logging
from retail_churn.measurement import measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["download", "convert", "spark"], required=True)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    reports = Path(args.config).resolve().parent.parent / "reports"
    log = logging.getLogger("poc")
    with measure(reports / f"{args.stage}_metrics.json") as result:
        if args.stage == "download":
            from retail_churn.ingestion.download import download
            result["manifest"] = download(config["data"]["url"], config["data"]["raw"],
                                          config["data"]["sha256"],
                                          manifest=config["data"]["manifest"], **config["download"])
        elif args.stage == "convert":
            from retail_churn.ingestion.excel_to_parquet import convert
            result.update(convert(config["data"]["raw"], config["data"]["parquet"],
                                  config["data"]["sheets"]))
            if result["rows"] != config["data"]["expected_rows"]:
                raise ValueError("Unexpected total row count")
        else:
            import tempfile
            import time

            from retail_churn.spark_session import create_spark
            spark = create_spark(config)
            try:
                start = time.perf_counter()
                rows = spark.read.parquet(config["data"]["parquet"]).count()
                result.update(rows=rows, spark_version=spark.version,
                              count_seconds=round(time.perf_counter() - start, 3))
                if rows != config["data"]["expected_rows"]:
                    raise ValueError("Spark row count differs from expected total")
                # Tiny temporary Delta roundtrip validates the factory without starting Step B.
                with tempfile.TemporaryDirectory(prefix="retail-delta-") as folder:
                    delta_path = str(Path(folder) / "smoke")
                    spark.range(3).write.format("delta").save(delta_path)
                    result["delta_smoke_rows"] = spark.read.format("delta").load(delta_path).count()
                    if result["delta_smoke_rows"] != 3:
                        raise ValueError("Delta smoke roundtrip failed")
            finally:
                spark.stop()
    log.info("stage_complete", extra={"context": result})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
