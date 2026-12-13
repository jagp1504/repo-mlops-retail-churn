"""Data drift detection (Evidently) and controlled drift simulations, with label-based performance.

Reference and current sets come from data/monitoring (train and validation splits); the test split is
never used. Simulations only transform the *current* features; labels are kept so the real effect on
the champion's performance can be measured next to the input drift.
"""
import numpy as np

MONETARY = ["monetary_30d", "monetary_90d", "monetary_180d", "monetary_365d", "monetary_previous_90d",
            "avg_basket_value"]
DRIFT_SHARE_ALERT = 0.3  # alert when more than 30 % of the features drift


def inflate_prices(frame, factor=1.5):
    """Simulated inflation: every amount is multiplied (counts unchanged)."""
    result = frame.copy()
    result[MONETARY] = result[MONETARY] * factor
    return result


def shift_country_mix(frame, share=0.5, seed=0):
    """Simulated market change: half of the UK customers are now abroad."""
    result = frame.copy()
    uk = result.index[result.is_uk == 1]
    moved = np.random.default_rng(seed).choice(uk, size=int(len(uk) * share), replace=False)
    result.loc[moved, "is_uk"] = 0
    return result


def lose_loyal_customers(frame, quantile=0.75):
    """Simulated loss of the most frequent buyers (population change)."""
    limit = frame.frequency_365d.quantile(quantile)
    return frame[frame.frequency_365d < limit].copy()


SCENARIOS = {
    "controle_sans_derive": lambda frame: frame.copy(),
    "inflation_prix_x1_5": inflate_prices,
    "mix_pays_50pct_uk_vers_hors_uk": shift_country_mix,
    "perte_clients_fideles_q75": lose_loyal_customers,
}


def split_halves(frame, seed=42):
    """Random halves of one period: a no-drift baseline for the controlled simulation."""
    shuffled = frame.sample(frac=1.0, random_state=seed)
    middle = len(shuffled) // 2
    return shuffled.iloc[:middle].reset_index(drop=True), shuffled.iloc[middle:].reset_index(drop=True)


def drift_alert(share, threshold=DRIFT_SHARE_ALERT):
    return share > threshold


def evidently_drift(reference, current, html_path=None):
    """Return (share of drifted features, per-feature scores) from Evidently's DataDriftPreset."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset(drift_share=DRIFT_SHARE_ALERT)]).run(
        current_data=current, reference_data=reference)
    if html_path is not None:
        snapshot.save_html(str(html_path))
    metrics = snapshot.dict()["metrics"]
    summary = next(m for m in metrics if m["config"]["type"].endswith("DriftedColumnsCount"))
    columns = {}
    for metric in metrics:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            columns[config["column"]] = {"method": config["method"], "threshold": config["threshold"],
                                         "score": float(metric["value"])}
    for values in columns.values():
        # Distance methods: drift when the score exceeds the threshold; p-value tests: below it.
        distance = "distance" in values["method"].lower() or "divergence" in values["method"].lower()
        values["drifted"] = values["score"] >= values["threshold"] if distance else values["score"] < values["threshold"]
    return float(summary["value"]["share"]), columns
