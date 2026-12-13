"""Controlled drift simulations change only what they claim to change."""
import pandas as pd

from retail_churn.monitoring import drift


def frame(rows=200):
    return pd.DataFrame({
        "monetary_30d": [10.0] * rows, "monetary_90d": [30.0] * rows, "monetary_180d": [60.0] * rows,
        "monetary_365d": [120.0] * rows, "monetary_previous_90d": [20.0] * rows, "avg_basket_value": [5.0] * rows,
        "frequency_365d": list(range(rows)), "is_uk": [1] * (rows // 2) + [0] * (rows - rows // 2),
        "recency_days": [15] * rows, "churn": [0, 1] * (rows // 2)})


def test_inflation_scales_amounts_only():
    original = frame()
    inflated = drift.inflate_prices(original)
    assert (inflated[drift.MONETARY] == original[drift.MONETARY] * 1.5).all().all()
    unchanged = [c for c in original.columns if c not in drift.MONETARY]
    assert inflated[unchanged].equals(original[unchanged])
    assert original.monetary_30d.iloc[0] == 10.0  # input never mutated


def test_country_shift_moves_half_of_uk_customers_and_keeps_labels():
    original = frame()
    shifted = drift.shift_country_mix(original)
    assert original.is_uk.sum() == 100 and shifted.is_uk.sum() == 50
    assert shifted.churn.equals(original.churn)


def test_losing_loyal_customers_removes_top_quartile():
    original = frame()
    reduced = drift.lose_loyal_customers(original)
    assert reduced.frequency_365d.max() < original.frequency_365d.quantile(0.75)
    assert len(reduced) < len(original)


def test_control_halves_are_disjoint_and_complete():
    original = frame().reset_index(names="row")
    first, second = drift.split_halves(original)
    assert len(first) + len(second) == len(original)
    assert set(first.row).isdisjoint(second.row)


def test_alert_threshold_is_strictly_above_30_percent():
    assert drift.drift_alert(0.31) and not drift.drift_alert(0.30) and not drift.drift_alert(0.263)
