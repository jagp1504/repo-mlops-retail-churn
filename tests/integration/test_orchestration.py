"""Exercise real orchestration on temporary synthetic data, never the holdout."""
import json
from datetime import datetime

import pytest
import yaml

from retail_churn.config import load_config


def isolated_config(tmp_path):
    config = load_config()
    config["spark"].update(master="local[2]", driver_memory="2g", shuffle_partitions=2)
    config["data"].update(parquet=str(tmp_path / "raw.parquet"), expected_rows=7)
    config["engineering"]["paths"] = {
        name: str(tmp_path / name) for name in ("bronze", "purchases", "returns", "features")
    }
    config["engineering"].update(data_end="2011-01-01", cutoffs={
        "train": ["2010-02-01"], "validation": ["2010-06-01"], "test": ["2010-10-01"]})
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports").mkdir()
    path = tmp_path / "configs/pipeline.yaml"
    path.write_text(yaml.safe_dump(config))
    return config, path


def test_engineering_orchestration_and_snapshot_reuse(spark, tmp_path, monkeypatch):
    from retail_churn import data_engineering as module

    config, path = isolated_config(tmp_path)
    schema = ("Invoice string, StockCode string, Description string, Quantity string, "
              "InvoiceDate string, Price string, `Customer ID` string, Country string, source_sheet string")
    rows = [(str(i), "12345A", "item", "2", date, "3.0", customer, "United Kingdom", "synthetic")
            for i, (date, customer) in enumerate([
                ("2010-01-01 10:00:00", "1"), ("2010-01-02 10:00:00", "2"),
                ("2010-02-10 10:00:00", "1"), ("2010-06-10 10:00:00", "1"),
                ("2010-10-10 10:00:00", "1"), ("2010-01-03 10:00:00", None)])]
    rows.append(("C9", "12345A", "item", "-1", "2010-01-04 10:00:00", "3.0", "1", "United Kingdom", "synthetic"))
    spark.createDataFrame(rows, schema).write.parquet(config["data"]["parquet"])
    monkeypatch.setattr(module, "create_spark", lambda _: spark)
    monkeypatch.setattr(spark, "stop", lambda: None)
    monkeypatch.setattr("sys.argv", ["prepare", "--config", str(path)])
    module.main()
    reports = tmp_path / "reports"
    audit = json.loads((reports / "silver_metrics.json").read_text())
    assert (audit["purchase_rows"], audit["return_rows"]) == (5, 1)
    assert next(r for r in audit["rules"] if r["rule"] == "missing_customer_id")["removed"] == 1
    snapshots = spark.read.format("delta").load(config["engineering"]["paths"]["features"])
    before = sorted((r.customer_id, str(r.cutoff), r.churn, r.split) for r in snapshots.collect())
    assert len(before) == 6
    assert {r[3] for r in before} == {"train", "validation", "test"}
    comparison = {"before": json.loads((reports / "features_metrics.json").read_text())["splits"]}
    (reports / "population_comparison_metrics.json").write_text(json.dumps(comparison))
    monkeypatch.setattr("sys.argv", ["prepare", "--config", str(path), "--snapshots-only"])
    module.main()
    after = spark.read.format("delta").load(config["engineering"]["paths"]["features"])
    assert before == sorted((r.customer_id, str(r.cutoff), r.churn, r.split) for r in after.collect())
    assert "Population active : avant / apres" in (reports / "data_quality.md").read_text()
    assert json.loads((reports / "population_comparison_metrics.json").read_text())["after"]["test"]["observations"] == 2


def test_training_publication_and_reuse_on_synthetic_snapshots(spark, tmp_path, monkeypatch):
    import mlflow
    from mlflow import MlflowClient

    from retail_churn.training import publish, train

    config, _ = isolated_config(tmp_path)
    config["training"].update(experiment_name="synthetic-test", registered_model_name="synthetic-test",
                               candidates={"baseline": [{}], "rf": [{"numTrees": 2, "maxDepth": 2}]})
    rows = []
    for split, date in [("train", datetime(2010, 2, 1)), ("validation", datetime(2010, 6, 1)), ("test", datetime(2010, 10, 1))]:
        for i in range(8):
            row = {feature: float(i + 1) for feature in train.FEATURES}
            row.update(customer_id=i, cutoff=date, churn=int(i >= 4), split=split,
                       recency_days=float(20 + i * 30), tenure_days=float(10 + i * 10),
                       is_uk=float(i % 2), frequency_90d=float(i % 3))
            rows.append(row)
    spark.createDataFrame(rows).write.format("delta").save(config["engineering"]["paths"]["features"])
    # The controller records DVC provenance but never invokes DVC or real data.
    features = tmp_path / "data/features/customer_snapshots"
    features.mkdir(parents=True)
    (features / "synthetic.txt").write_text("synthetic fixture only")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/fixture.py").write_text("# synthetic source")
    (tmp_path / "dvc.lock").write_text(yaml.safe_dump({"stages": {"prepare": {"outs": [
        {"path": "data/features/customer_snapshots", "md5": "synthetic-only"}]}}}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAINING_GIT_COMMIT", "synthetic")
    monkeypatch.setenv("TRAINING_GIT_DIRTY", "true")
    tracking = (tmp_path / "tracking").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    mlflow.set_tracking_uri(tracking)
    monkeypatch.setattr(train, "load_config", lambda: config)
    monkeypatch.setattr(publish, "load_config", lambda: config)
    monkeypatch.setattr(train, "create_spark", lambda _: spark)
    monkeypatch.setattr(spark, "stop", lambda: None)
    train.main()
    receipt = tmp_path / "data/models/test_receipt.json"
    frozen = receipt.read_bytes()
    result = json.loads((tmp_path / "reports/model_comparison_metrics.json").read_text())
    assert len(result["candidates"]) == 2
    assert len({r["validation_data_hash"] for r in result["candidates"]}) == 1
    assert result["winner"]["validation_pr_auc"] == max(r["validation_pr_auc"] for r in result["candidates"])
    train.main()
    assert receipt.read_bytes() == frozen
    publish.main()
    registry = json.loads((tmp_path / "reports/mlflow_registry.json").read_text())
    client = MlflowClient(tracking_uri=tracking)
    version = client.get_model_version_by_alias("synthetic-test", "champion")
    assert version.run_id == registry["selected_run_id"]
    runs = client.search_runs([registry["experiment_id"]])
    assert len(runs) == 2
    assert sum("test_pr_auc" in r.data.metrics for r in runs) == 1
    assert registry["artifact_roundtrip_verified"]
    publish.main()
    assert len(client.search_model_versions("name = 'synthetic-test'")) == 1
    assert receipt.read_bytes() == frozen
    config["training"]["candidates"]["rf"][0]["numTrees"] = 3
    with pytest.raises(RuntimeError, match="differs"):
        train.main()
    assert receipt.read_bytes() == frozen
