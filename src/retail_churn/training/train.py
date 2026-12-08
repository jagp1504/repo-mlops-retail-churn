"""Train offline, select on validation only, and score the frozen test once."""
import gc
import hashlib
import json
import logging
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow.spark
import numpy as np
import yaml
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from retail_churn.config import load_config
from retail_churn.evaluation.metrics import evaluate_binary
from retail_churn.logging_setup import configure_logging
from retail_churn.measurement import measure
from retail_churn.spark_session import create_spark
from retail_churn.training.models import add_class_weights, build_pipeline
from retail_churn.training.selection import choose_best, evaluate_test_once

FEATURES = ["recency_days", "tenure_days", "frequency_lifetime", "distinct_products",
            "frequency_30d", "monetary_30d", "frequency_90d", "monetary_90d",
            "frequency_180d", "monetary_180d", "frequency_365d", "monetary_365d",
            "monetary_previous_90d", "mean_days_between_purchases", "std_days_between_purchases",
            "avg_basket_value", "return_ratio", "is_uk", "monetary_trend_90d"]


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def tree_hash(path):
    digest = hashlib.sha256()
    for file in sorted(Path(path).rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts:
            digest.update(str(file.relative_to(path)).replace("\\", "/").encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def score(model, frame, baseline=False):
    transformed = model.transform(frame)
    expression = F.col("baseline_score") if baseline else vector_to_array(F.col("probability"))[1]
    return transformed.select("customer_id", "cutoff", "churn", "tenure_days", "is_uk", "frequency_90d",
                               "prediction", expression.alias("score")).orderBy("cutoff", "customer_id").toPandas()


def evaluate(frame):
    return evaluate_binary(frame.churn.to_numpy(), frame.score.to_numpy(), frame.prediction.to_numpy())


def plots(folder, metric, curve, importance):
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder / "metrics.json", metric)
    dump(folder / "pr_curve.json", curve)
    dump(folder / "feature_importance.json", importance)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["recall"], curve["precision"])
    ax.set(xlabel="Rappel", ylabel="Precision", title="Courbe precision-rappel", xlim=(0, 1), ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(folder / "pr_curve.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(metric["confusion_matrix"], cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(metric["confusion_matrix"][i][j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Classe predite", ylabel="Classe reelle", title="Matrice de confusion")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=140)
    plt.close(fig)
    ordered = sorted(importance.items(), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([name for name, _ in ordered], [value for _, value in ordered])
    ax.set(xlabel="Importance normalisee", title="Importance des variables")
    fig.tight_layout()
    fig.savefig(folder / "feature_importance.png", dpi=140)
    plt.close(fig)


def get_importance(model, family):
    if family == "baseline":
        values = np.array([float(name == "recency_days") for name in FEATURES])
    elif family == "lr":
        values = np.abs(np.asarray(model.stages[-1].coefficients))
    else:
        values = np.asarray(model.stages[-1].featureImportances)
    if values.sum():
        values = values / values.sum()
    return dict(zip(FEATURES, map(float, values), strict=True))


def segment_analysis(frame):
    masks = {"ensemble": np.ones(len(frame), dtype=bool), "nouveaux_clients": frame.tenure_days <= 30,
             "hors_royaume_uni": frame.is_uk == 0, "faible_frequence": frame.frequency_90d <= 1}
    output = {}
    for name, mask in masks.items():
        segment = frame[mask]
        if len(segment):
            output[name] = evaluate(segment)[0]
    return output


def main():
    configure_logging()
    config = load_config()
    root = Path.cwd()
    reports = root / "reports"
    model_root = root / "data/models"
    receipt = model_root / "training_receipt.json"
    lock = yaml.safe_load((root / "dvc.lock").read_text())
    out = next(item for item in lock["stages"]["prepare"]["outs"] if item["path"] == "data/features/customer_snapshots")
    provenance = {"git_commit": os.environ["TRAINING_GIT_COMMIT"], "git_dirty": os.environ.get("TRAINING_GIT_DIRTY", "true") == "true",
                  "source_code_sha256": tree_hash(root / "src"), "features_dvc_md5": out["md5"],
                  "snapshot_sha256": tree_hash(root / "data/features/customer_snapshots"),
                  "source_zip_sha256": config["data"]["sha256"], "feature_columns": FEATURES}
    fingerprint = hashlib.sha256(json.dumps({**provenance, "training": config["training"]}, sort_keys=True).encode()).hexdigest()
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["fingerprint"] == fingerprint:
            print("Existing completed training reused; test not evaluated again.")
            return
        raise RuntimeError("Existing training experiment differs; review before creating another holdout experiment")
    spark = create_spark(config)
    spark.sparkContext.setLogLevel("WARN")
    log = logging.getLogger("training")
    candidates = []
    with measure(reports / "training_metrics.json") as timing:
        try:
            data = spark.read.format("delta").load(config["engineering"]["paths"]["features"])
            train = add_class_weights(data.where("split = 'train'")).cache()
            validation = data.where("split = 'validation'").cache()
            provenance["train_rows"] = train.count()
            keys = validation.select("customer_id", "cutoff", "churn").orderBy("cutoff", "customer_id").toPandas()
            validation_hash = hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()
            provenance.update(validation_rows=len(keys), validation_data_hash=validation_hash)
            for family, settings in config["training"]["candidates"].items():
                for index, params in enumerate(settings):
                    name = f"{family}_{index}"
                    with measure(reports / f"fit_{name}_metrics.json") as fit_metric:
                        model = build_pipeline(family, params, FEATURES).fit(train)
                        predictions = score(model, validation, baseline=family == "baseline")
                        actual_hash = hashlib.sha256(predictions[["customer_id", "cutoff", "churn"]].to_csv(index=False).encode()).hexdigest()
                        if actual_hash != validation_hash:
                            raise ValueError("Validation observation sets differ between candidates")
                        metric, curve = evaluate(predictions)
                        importance = get_importance(model, family)
                        artifact_dir = reports / "model_artifacts" / name
                        plots(artifact_dir, metric, curve, importance)
                        model_dir = model_root / "candidates" / name
                        mlflow.spark.save_model(model, str(model_dir), pip_requirements=[
                            "mlflow==3.1.3", "pyspark==4.0.1", "delta-spark==4.0.0", "pandas==2.3.3"])
                        record = {"name": name, "family": family, "params": params,
                                  "validation_pr_auc": metric["pr_auc"], "validation_data_hash": validation_hash,
                                  "validation": metric, "model_path": str(model_dir.relative_to(root)),
                                  "artifact_path": str(artifact_dir.relative_to(root))}
                        candidates.append(record)
                        fit_metric.update(name=name, family=family, validation=metric)
                        log.info("candidate_validated", extra={"context": {"name": name, "pr_auc": metric["pr_auc"]}})
                        del model, predictions
                        gc.collect()
            winner = choose_best(candidates)
            # Selection is persisted before any test prediction or label analysis.
            selection = {"fingerprint": fingerprint, "winner": winner, "provenance": provenance,
                         "candidates": candidates, "selection_metric": "validation_pr_auc"}
            dump(model_root / "selection.json", selection)
            selected_model = mlflow.spark.load_model(str(root / winner["model_path"]))

            def evaluate_holdout():
                predictions = score(selected_model, data.where("split = 'test'"), baseline=winner["family"] == "baseline")
                predictions.to_parquet(model_root / "frozen_test_predictions.parquet", index=False)
                metric, curve = evaluate(predictions)
                plots(reports / "model_artifacts" / "selected_test", metric, curve, get_importance(selected_model, winner["family"]))
                dump(reports / "error_segments_metrics.json", segment_analysis(predictions))
                return metric

            holdout = evaluate_test_once(model_root / "test_receipt.json", fingerprint, evaluate_holdout)
            comparison = {family: choose_best([row for row in candidates if row["family"] == family])
                          for family in config["training"]["candidates"]}
            final = {**selection, "test": holdout, "best_by_family": comparison}
            dump(reports / "model_comparison_metrics.json", final)
            dump(receipt, final)
            timing.update(winner=winner["name"], validation_pr_auc=winner["validation_pr_auc"], test=holdout,
                          fitted_candidates=len(candidates), train_rows=provenance["train_rows"], validation_rows=len(keys))
            train.unpersist()
            validation.unpersist()
        finally:
            spark.stop()
    log.info("training_complete", extra={"context": {"winner": winner["name"], "test": holdout}})


if __name__ == "__main__":
    main()
