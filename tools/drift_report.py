"""Drift study: real temporal drift (train -> validation) and controlled simulations.

For every case: Evidently drift report (HTML), share of drifted features, alert (> 30 %), and the
champion's real performance on the same rows (labels kept), using the Spark-free served forest.
Writes reports/drift/*.html and reports/drift/drift_summary.json. The test split is never used.
"""
import json
import logging
from pathlib import Path

import pandas as pd

from retail_churn.evaluation.metrics import evaluate_binary
from retail_churn.logging_setup import configure_logging
from retail_churn.monitoring.drift import SCENARIOS, drift_alert, evidently_drift, split_halves
from retail_churn.serving.forest import Forest

log = logging.getLogger("monitoring.drift")
ROOT = Path(__file__).resolve().parent.parent


def champion():
    record = json.loads((ROOT / "data/serving/export.json").read_text())
    forest = json.loads((ROOT / record["pyfunc_path"] / "data/forest.json").read_text())
    return Forest(forest), record


def performance(forest, frame):
    scored = forest.predict(frame[forest.features])
    metric, _ = evaluate_binary(frame.churn, scored.probability, scored.label)
    return {key: metric[key] for key in ("rows", "positives", "pr_auc", "roc_auc", "precision", "recall", "f1")} | {
        "mean_probability": float(scored.probability.mean()), "predicted_churn_rate": float(scored.label.mean())}


def case(name, reference, current, forest, output):
    features = [c for c in current.columns if c != "churn"]
    share, columns = evidently_drift(reference[features], current[features], output / f"{name}.html")
    alert = drift_alert(share)
    drifted = sorted(c for c, v in columns.items() if v["drifted"])
    result = {"case": name, "reference_rows": len(reference), "current_rows": len(current),
              "drift_share": share, "alert": alert, "drifted_features": drifted,
              "performance_current": performance(forest, current)}
    log.warning("drift_alert" if alert else "drift_checked", extra={"context": {
        "case": name, "drift_share": round(share, 4), "drifted_features": len(drifted), "alert": alert}})
    return result


def main():
    configure_logging()
    forest, record = champion()
    reference = pd.read_parquet(ROOT / "data/monitoring/reference.parquet")
    current = pd.read_parquet(ROOT / "data/monitoring/current.parquet")
    output = ROOT / "reports/drift"
    output.mkdir(parents=True, exist_ok=True)
    results = [case("reel_train_vers_validation", reference, current, forest, output)]
    baseline, recent = split_halves(current)
    for name, transform in SCENARIOS.items():
        results.append(case(f"simulation_{name}", baseline, transform(recent), forest, output))
    summary = {"model": {key: record[key] for key in ("source_model_name", "source_model_version", "forest_sha256")},
               "alert_rule": "share of drifted features > 0.3 (Evidently DataDriftPreset defaults per feature)",
               "reference_performance_validation_half": performance(forest, baseline),
               "test_split_used": False, "cases": results}
    (output / "drift_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    for result in results:
        perf = result["performance_current"]
        print(f"{result['case']}: drift_share={result['drift_share']:.3f} alert={result['alert']} "
              f"pr_auc={perf['pr_auc']:.4f} roc_auc={perf['roc_auc']:.4f} rows={perf['rows']}")


if __name__ == "__main__":
    main()
