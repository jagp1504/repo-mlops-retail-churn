"""Training identity: unrelated code reuses the frozen experiment, training inputs fail loudly."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from retail_churn.training import identity

CONFIG = {"data": {"sha256": "zip-sha"}, "training": {"candidates": {"rf": [{"numTrees": 30}]}}}


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def source_tree(root):
    for relative in identity.TRAINING_FILES:
        write(root / relative, f"# {relative}\n")
    for relative in identity.KNOWN_UNHASHED:
        write(root / relative, f"# {relative}\n")
    write(root / "retail_churn/serving/app.py", "# serving\n")


def project(tmp_path, fingerprint="fp-1"):
    """Synthetic project state with a completed frozen experiment."""
    source_tree(tmp_path / "src")
    write(tmp_path / "data/features/customer_snapshots/part-0.parquet", "snapshot")
    write(tmp_path / "dvc.lock", yaml.safe_dump({"stages": {"prepare": {"outs": [
        {"path": "data/features/customer_snapshots", "md5": "features-md5"}]}}}))
    write(tmp_path / "data/models/training_receipt.json", json.dumps({"fingerprint": fingerprint}))
    write(tmp_path / "data/models/test_receipt.json", json.dumps(
        {"selection_id": fingerprint, "status": "complete", "metrics": {}}))
    return tmp_path


def record_identity(root, config=CONFIG):
    current = identity.current_identity(root, config)
    identity.write_sidecar(root, current, "fp-1", source="synthetic")
    return current


def test_code_hash_ignores_serving_and_monitoring_changes(tmp_path):
    source_tree(tmp_path)
    before = identity.training_code_sha256(tmp_path)
    write(tmp_path / "retail_churn/serving/app.py", "# changed serving\n")
    write(tmp_path / "retail_churn/monitoring/metrics.py", "# new monitoring\n")
    write(tmp_path / "retail_churn/training/publish.py", "# publication changed\n")
    assert identity.training_code_sha256(tmp_path) == before


@pytest.mark.parametrize("relative", ["retail_churn/training/train.py", "retail_churn/training/models.py",
                                      "retail_churn/features/build_features.py", "retail_churn/evaluation/metrics.py"])
def test_code_hash_changes_with_training_code(tmp_path, relative):
    source_tree(tmp_path)
    before = identity.training_code_sha256(tmp_path)
    write(tmp_path / relative, "# changed training logic\n")
    assert identity.training_code_sha256(tmp_path) != before


@pytest.mark.parametrize("folder", ["training", "features", "evaluation"])
def test_unknown_file_in_training_package_fails_loudly(tmp_path, folder):
    source_tree(tmp_path)
    write(tmp_path / f"retail_churn/{folder}/new_logic.py", "# unclassified\n")
    with pytest.raises(ValueError, match="new_logic.py"):
        identity.training_code_sha256(tmp_path)


def test_missing_training_file_fails_loudly(tmp_path):
    source_tree(tmp_path)
    (tmp_path / "retail_churn/training/models.py").unlink()
    with pytest.raises(ValueError, match="models.py"):
        identity.training_code_sha256(tmp_path)


def test_tree_hash_matches_training_implementation(tmp_path):
    train = pytest.importorskip("retail_churn.training.train")
    source_tree(tmp_path)
    write(tmp_path / "retail_churn/__pycache__/x.pyc", "ignored")
    assert identity.tree_hash(tmp_path) == train.tree_hash(tmp_path)


def test_no_receipt_means_a_fresh_training_is_required(tmp_path):
    source_tree(tmp_path / "src")
    assert identity.reuse_existing(tmp_path, CONFIG) is False


def test_matching_identity_reuses_without_training(tmp_path):
    root = project(tmp_path)
    record_identity(root)
    write(root / "src/retail_churn/serving/app.py", "# unrelated API change\n")
    assert identity.reuse_existing(root, CONFIG) is True


def test_receipt_without_sidecar_is_an_explicit_error(tmp_path):
    root = project(tmp_path)
    with pytest.raises(RuntimeError, match="receipt_identity.json"):
        identity.reuse_existing(root, CONFIG)


@pytest.mark.parametrize("change,component", [
    (lambda root: write(root / "src/retail_churn/training/train.py", "# new"), "training_code_sha256"),
    (lambda root: write(root / "data/features/customer_snapshots/part-0.parquet", "new"), "snapshot_sha256"),
])
def test_training_input_change_names_the_component(tmp_path, change, component):
    root = project(tmp_path)
    record_identity(root)
    change(root)
    with pytest.raises(RuntimeError, match=component):
        identity.reuse_existing(root, CONFIG)


def test_training_config_change_is_refused(tmp_path):
    root = project(tmp_path)
    record_identity(root)
    changed = {**CONFIG, "training": {"candidates": {"rf": [{"numTrees": 31}]}}}
    with pytest.raises(RuntimeError, match="training_config"):
        identity.reuse_existing(root, changed)


def test_sidecar_for_another_experiment_is_refused(tmp_path):
    root = project(tmp_path, fingerprint="fp-2")
    record_identity(root)
    with pytest.raises(RuntimeError, match="fingerprint"):
        identity.reuse_existing(root, CONFIG)


def test_incomplete_test_receipt_is_refused(tmp_path):
    root = project(tmp_path)
    record_identity(root)
    write(root / "data/models/test_receipt.json", json.dumps({"selection_id": "fp-1", "status": "started"}))
    with pytest.raises(RuntimeError, match="test receipt"):
        identity.reuse_existing(root, CONFIG)


def test_sidecar_is_never_silently_overwritten(tmp_path):
    root = project(tmp_path)
    current = record_identity(root)
    identity.write_sidecar(root, current, "fp-1", source="synthetic")  # identical rewrite is idempotent
    with pytest.raises(RuntimeError, match="already exists"):
        identity.write_sidecar(root, {**current, "snapshot_sha256": "other"}, "fp-1", source="synthetic")


def test_identity_hash_is_stable_and_key_order_independent():
    first = identity.identity_sha256({"a": 1, "b": [1, 2]})
    assert first == identity.identity_sha256({"b": [1, 2], "a": 1})
    assert first == hashlib.sha256(json.dumps({"a": 1, "b": [1, 2]}, sort_keys=True).encode()).hexdigest()
