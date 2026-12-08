"""Validation-only selection and a persistent one-shot holdout receipt."""
import json
from pathlib import Path


def choose_best(records):
    if not records or len({record["validation_data_hash"] for record in records}) != 1:
        raise ValueError("All candidates must use the same nonempty validation observation set")
    if any(record["validation_pr_auc"] is None for record in records):
        raise ValueError("Validation PR-AUC is undefined")
    # Fixed name order breaks exact ties; test metrics are never read here.
    return min(records, key=lambda row: (-row["validation_pr_auc"], row["name"]))


def evaluate_test_once(receipt, selection_id, callback):
    receipt = Path(receipt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["selection_id"] == selection_id and previous["status"] == "complete":
            return previous["metrics"]
        raise RuntimeError("Test already evaluated or started; explicit new experiment required")
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump({"selection_id": selection_id, "status": "started"}, stream)
    metrics = callback()
    receipt.write_text(json.dumps({"selection_id": selection_id, "status": "complete",
                                   "metrics": metrics}, indent=2) + "\n", encoding="utf-8")
    return metrics
