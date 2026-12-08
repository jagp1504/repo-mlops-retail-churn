"""MLlib pipelines. Fit preprocessing and class weights on train only."""
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.sql import functions as F


def add_class_weights(train):
    counts = {int(row.churn): row["count"] for row in train.groupBy("churn").count().collect()}
    if set(counts) != {0, 1}:
        raise ValueError("Training must contain both binary classes")
    total = sum(counts.values())
    return train.withColumn("class_weight", F.when(F.col("churn") == 1, total / (2 * counts[1]))
                            .otherwise(total / (2 * counts[0])))


def build_pipeline(name, params, feature_columns):
    if name == "baseline":
        return Pipeline(stages=[SQLTransformer(statement="SELECT *, "
            "CASE WHEN recency_days > 90 THEN 1.0 ELSE 0.0 END AS prediction, "
            "CAST(recency_days AS DOUBLE) AS baseline_score FROM __THIS__")])
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features", handleInvalid="error")
    common = {"labelCol": "churn", "weightCol": "class_weight", **params}
    if name == "lr":
        scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withMean=False, withStd=True)
        estimator = LogisticRegression(featuresCol="scaled_features", elasticNetParam=0.0, **common)
        return Pipeline(stages=[assembler, scaler, estimator])
    if name == "rf":
        estimator = RandomForestClassifier(featuresCol="features", seed=42, featureSubsetStrategy="sqrt", **common)
    elif name == "gbt":
        estimator = GBTClassifier(featuresCol="features", seed=42, stepSize=0.1, **common)
    else:
        raise ValueError(f"Unknown model family: {name}")
    return Pipeline(stages=[assembler, estimator])
