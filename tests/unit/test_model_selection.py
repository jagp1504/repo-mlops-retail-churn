from unittest.mock import Mock

import pytest

from retail_churn.evaluation.metrics import evaluate_binary
from retail_churn.training.selection import choose_best, evaluate_test_once


def test_binary_metrics_use_pr_area_not_accuracy_or_average_precision():
    metric, curve = evaluate_binary([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], [0, 0, 0, 1])
    assert metric["roc_auc"] == pytest.approx(0.75)
    assert metric["pr_auc"] == pytest.approx(19 / 24)
    assert metric["precision"] == 1
    assert metric["recall"] == 0.5
    assert metric["f1"] == pytest.approx(2 / 3)
    assert metric["confusion_matrix"] == [[2, 0], [1, 1]]
    assert len(curve["precision"]) == len(curve["recall"])


def test_validation_selection_requires_same_observations_and_ignores_test():
    rows = [{"name": "lr", "validation_pr_auc": 0.8, "validation_roc_auc": 0.99,
             "validation_data_hash": "same", "test_pr_auc": 0.99},
            {"name": "rf", "validation_pr_auc": 0.9, "validation_roc_auc": 0.90,
             "validation_data_hash": "same", "test_pr_auc": 0.1}]
    assert choose_best(rows)["name"] == "rf"
    with pytest.raises(ValueError, match="same"):
        choose_best([rows[0], {**rows[1], "validation_data_hash": "different"}])


def test_test_evaluation_is_cached_and_never_repeated(tmp_path):
    callback = Mock(return_value={"pr_auc": 0.8})
    receipt = tmp_path / "test_receipt.json"
    assert evaluate_test_once(receipt, "selection1", callback) == {"pr_auc": 0.8}
    assert evaluate_test_once(receipt, "selection1", callback) == {"pr_auc": 0.8}
    callback.assert_called_once()
    with pytest.raises(RuntimeError, match="already"):
        evaluate_test_once(receipt, "selection2", callback)


def test_incomplete_test_attempt_cannot_silently_repeat(tmp_path):
    receipt = tmp_path / "receipt.json"
    with pytest.raises(ValueError):
        evaluate_test_once(receipt, "selection1", Mock(side_effect=ValueError("failed")))
    with pytest.raises(RuntimeError, match="already"):
        evaluate_test_once(receipt, "selection1", Mock())


def test_spark_decimal_binary_predictions_are_supported():
    from decimal import Decimal
    metric, _ = evaluate_binary([0, 1], [0.1, 0.9], [Decimal("0.0"), Decimal("1.0")])
    assert metric["f1"] == 1
    assert metric["confusion_matrix"] == [[1, 0], [0, 1]]


def test_continuous_predictions_are_not_silently_truncated():
    with pytest.raises(ValueError):
        evaluate_binary([0, 1], [0.1, 0.9], [0.2, 1.0])
