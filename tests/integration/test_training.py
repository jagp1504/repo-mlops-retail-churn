import pytest

from retail_churn.training.models import add_class_weights, build_pipeline


def test_class_weights_come_only_from_training_labels(spark):
    train = spark.createDataFrame([(0, 0.0), (0, 2.0), (0, 4.0), (1, 6.0)], "churn int, x double")
    weighted = add_class_weights(train)
    values = {r.churn: r.class_weight for r in weighted.collect()}
    assert values[0] == pytest.approx(2 / 3)
    assert values[1] == 2
    with pytest.raises(ValueError):
        add_class_weights(train.where("churn = 0"))


@pytest.mark.parametrize("name,params", [
    ("lr", {"regParam": 0.1, "maxIter": 3}),
    ("rf", {"numTrees": 2, "maxDepth": 2}),
    ("gbt", {"maxIter": 2, "maxDepth": 2}),
    ("baseline", {}),
])
def test_four_pipelines_fit_and_predict_same_validation_rows(spark, name, params):
    train = spark.createDataFrame([(0, 0.0, 10), (0, 2.0, 20), (1, 4.0, 120), (1, 6.0, 140)],
                                  "churn int, x double, recency_days int")
    weighted = add_class_weights(train)
    model = build_pipeline(name, params, ["x", "recency_days"]).fit(weighted)
    actual = model.transform(train).select("prediction").collect()
    assert len(actual) == 4
    assert all(row.prediction in (0, 1) for row in actual)
    if name == "lr":
        # Scaler is fitted from the four training x values, not a future validation outlier.
        assert model.stages[1].std[0] == pytest.approx((20 / 3) ** 0.5)
    if name == "baseline":
        assert [row.prediction for row in actual] == [0, 0, 1, 1]


def test_mlflow_spark_flavor_roundtrip(spark, tmp_path):
    import mlflow.spark
    train = spark.createDataFrame([(0, 10), (1, 120)], "churn int, recency_days int")
    model = build_pipeline("baseline", {}, ["recency_days"]).fit(train)
    target = str(tmp_path / "mlflow_model")
    mlflow.spark.save_model(model, target, pip_requirements=["mlflow==3.1.3", "pyspark==4.0.1"])
    loaded = mlflow.spark.load_model(target)
    assert loaded.transform(train).select("prediction").collect() == model.transform(train).select("prediction").collect()
