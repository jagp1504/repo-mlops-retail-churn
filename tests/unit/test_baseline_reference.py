import pandas as pd
import pytest

from retail_churn.evaluation.baseline_reference import fixed_reference


def test_fixed_rule_uses_strict_90_day_boundary_and_untrained_ranking():
    frame = pd.DataFrame({"recency_days": [89, 90, 91, 200], "churn": [0, 1, 0, 1]})
    metric, _ = fixed_reference(frame)
    assert metric["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metric["roc_auc"] == pytest.approx(0.75)
    assert metric["precision"] == metric["recall"] == 0.5


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_invalid_recency_is_rejected(bad):
    with pytest.raises(ValueError):
        fixed_reference(pd.DataFrame({"recency_days": [bad], "churn": [1]}))
