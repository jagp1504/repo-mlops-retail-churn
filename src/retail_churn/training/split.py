"""Validate ordered snapshot splits with fully purged label windows."""
from datetime import date, timedelta


def validate_cutoffs(splits, horizon_days, data_end):
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    result = {}
    previous_label_end = None
    for name in ("train", "validation", "test"):
        dates = sorted({date.fromisoformat(value) for value in splits[name]})
        dates = [value for value in dates if value + timedelta(days=horizon_days) <= date.fromisoformat(data_end)]
        if not dates:
            raise ValueError(f"No fully observed cutoffs in {name}")
        if previous_label_end is not None and previous_label_end >= dates[0]:
            raise ValueError(f"Label window overlap before {name}")
        previous_label_end = dates[-1] + timedelta(days=horizon_days)
        result[name] = [value.isoformat() for value in dates]
    return result
