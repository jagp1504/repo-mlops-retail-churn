"""Compute exact unweighted metrics on one fixed observation set."""
import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary(labels, scores, predictions):
    labels, scores, predictions = [np.asarray(values, dtype=float) for values in (labels, scores, predictions)]
    if not np.isfinite(labels).all() or not np.isfinite(predictions).all():
        raise ValueError("Labels and predictions must be finite binary values")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Labels and predictions must be binary values")
    labels, predictions = labels.astype(int), predictions.astype(int)
    if not len(labels) or len(labels) != len(scores) or len(labels) != len(predictions):
        raise ValueError("Nonempty labels, scores and predictions must have equal length")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    precision, recall, _ = precision_recall_curve(labels, scores)
    positives = int(labels.sum())
    metric = {
        "rows": len(labels), "positives": positives,
        "pr_auc": float(auc(recall, precision)) if positives else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if 0 < positives < len(labels) else None,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    return metric, {"precision": precision.tolist(), "recall": recall.tolist()}
