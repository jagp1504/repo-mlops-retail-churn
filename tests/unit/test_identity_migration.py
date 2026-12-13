"""One-off migration of the frozen experiment identity; receipts are never modified."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from retail_churn.training import identity

TRAINING = {"candidates": {"rf": [{"numTrees": 30}]}}


def load_tool(name):
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(name, tools / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(tools))


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def fixture(tmp_path, snapshot_extra=None):
    """A historical training tree (snapshot) and a later HEAD that only adds publication code."""
    root, snapshot = tmp_path / "repo", tmp_path / "snapshot"
    for relative in identity.TRAINING_FILES:
        write(snapshot / relative, f"# {relative}\n")
        write(root / "src" / relative, f"# {relative}\n")
    write(root / "src/retail_churn/training/publish.py", "# later publication helper\n")
    write(root / "src/retail_churn/training/identity.py", "# guard\n")
    write(root / "src/retail_churn/serving/app.py", "# later API\n")
    if snapshot_extra:
        write(snapshot / snapshot_extra, "# different historical code\n")
    write(root / "data/features/customer_snapshots/part-0.parquet", "snapshot")
    write(root / "dvc.lock", yaml.safe_dump({"stages": {"prepare": {"outs": [
        {"path": "data/features/customer_snapshots", "md5": "features-md5"}]}}}))
    write(root / "configs/pipeline.yaml", yaml.safe_dump({
        "data": {"sha256": "zip-sha", "raw": "r", "parquet": "p", "manifest": "m"},
        "spark": {}, "download": {}, "training": TRAINING}))
    provenance = {"git_commit": "old", "git_dirty": True, "source_code_sha256": identity.tree_hash(snapshot),
                  "features_dvc_md5": "features-md5",
                  "snapshot_sha256": identity.tree_hash(root / "data/features/customer_snapshots"),
                  "source_zip_sha256": "zip-sha", "feature_columns": ["x"], "train_rows": 10}
    fingerprint = identity.legacy_fingerprint(provenance, TRAINING)
    write(root / "data/models/training_receipt.json", json.dumps({"fingerprint": fingerprint, "provenance": provenance}))
    write(root / "data/models/test_receipt.json", json.dumps(
        {"selection_id": fingerprint, "status": "complete", "metrics": {"pr_auc": 0.7}}))
    return root, snapshot, fingerprint


def receipts(root):
    return {name: (root / "data/models" / name).read_bytes() for name in ("training_receipt.json", "test_receipt.json")}


def test_migration_writes_sidecar_and_never_touches_receipts(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, fingerprint = fixture(tmp_path)
    before = receipts(root)
    result = tool.migrate(root, snapshot)
    assert receipts(root) == before
    sidecar = json.loads((root / identity.SIDECAR).read_text())
    assert sidecar["receipt_fingerprint"] == fingerprint
    assert result["snapshot_matches_receipt"] and result["training_code_matches_head"]
    config = yaml.safe_load((root / "configs/pipeline.yaml").read_text())
    assert identity.reuse_existing(root, config) is True
    assert tool.migrate(root, snapshot)["receipt_fingerprint"] == fingerprint  # idempotent


def test_migration_refuses_a_snapshot_that_did_not_train_the_champion(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, _ = fixture(tmp_path)
    write(snapshot / "retail_churn/stray.py", "# not in the training tree\n")
    with pytest.raises(ValueError, match="source_code_sha256"):
        tool.migrate(root, snapshot)
    assert not (root / identity.SIDECAR).exists()


def test_migration_refuses_when_head_training_code_differs(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, _ = fixture(tmp_path)
    write(root / "src/retail_churn/training/models.py", "# modified after training\n")
    with pytest.raises(ValueError, match="training code"):
        tool.migrate(root, snapshot)
    assert not (root / identity.SIDECAR).exists()


def test_migration_refuses_changed_training_config(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, _ = fixture(tmp_path)
    write(root / "configs/pipeline.yaml", yaml.safe_dump({
        "data": {"sha256": "zip-sha", "raw": "r", "parquet": "p", "manifest": "m"},
        "spark": {}, "download": {}, "training": {"candidates": {"rf": [{"numTrees": 31}]}}}))
    with pytest.raises(ValueError, match="fingerprint"):
        tool.migrate(root, snapshot)


def test_migration_refuses_changed_snapshots(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, _ = fixture(tmp_path)
    write(root / "data/features/customer_snapshots/part-0.parquet", "regenerated")
    with pytest.raises(ValueError, match="snapshot_sha256"):
        tool.migrate(root, snapshot)


def test_migration_refuses_incomplete_holdout_receipt(tmp_path):
    tool = load_tool("migrate_training_identity")
    root, snapshot, fingerprint = fixture(tmp_path)
    write(root / "data/models/test_receipt.json", json.dumps({"selection_id": fingerprint, "status": "started"}))
    with pytest.raises(ValueError, match="test receipt"):
        tool.migrate(root, snapshot)
