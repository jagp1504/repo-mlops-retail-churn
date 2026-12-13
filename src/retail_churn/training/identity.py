"""Identity of a frozen training experiment, independent of unrelated code and Git commits.

The legacy fingerprint written by train.py also hashes the Git commit and the whole src/ tree,
so any new commit (API, monitoring) made `dvc repro` refuse to reuse the frozen experiment.
This identity keeps only what can change the fitted models or the holdout evaluation.
Lightweight on purpose: no Spark, no MLflow, usable by the host-side DVC runner.
"""
import hashlib
import json
from pathlib import Path

import yaml

SIDECAR = "data/models/receipt_identity.json"
TRAINING_RECEIPT = "data/models/training_receipt.json"
TEST_RECEIPT = "data/models/test_receipt.json"
SNAPSHOTS = "data/features/customer_snapshots"

# Every file that can change what is fitted, selected or scored (paths relative to src/).
TRAINING_FILES = (
    "retail_churn/__init__.py",
    "retail_churn/config.py",
    "retail_churn/logging_setup.py",
    "retail_churn/measurement.py",
    "retail_churn/spark_session.py",
    "retail_churn/evaluation/__init__.py",
    "retail_churn/evaluation/metrics.py",
    "retail_churn/features/__init__.py",
    "retail_churn/features/build_features.py",
    "retail_churn/features/labels.py",
    "retail_churn/training/__init__.py",
    "retail_churn/training/models.py",
    "retail_churn/training/selection.py",
    "retail_churn/training/split.py",
    "retail_churn/training/train.py",
)
# Known files in the guarded packages that run after the receipt is written (publication,
# fixed reference, this guard). They never influence the fitted models or the holdout metrics.
KNOWN_UNHASHED = (
    "retail_churn/evaluation/baseline_reference.py",
    "retail_churn/training/artifacts.py",
    "retail_churn/training/identity.py",
    "retail_churn/training/publish.py",
)
GUARDED_PACKAGES = ("retail_churn/evaluation", "retail_churn/features", "retail_churn/training")
LEGACY_KEYS = ("git_commit", "git_dirty", "source_code_sha256", "features_dvc_md5",
               "snapshot_sha256", "source_zip_sha256", "feature_columns")


def tree_hash(path):
    """Same algorithm as train.tree_hash (checked by a unit test)."""
    digest = hashlib.sha256()
    for file in sorted(Path(path).rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts:
            digest.update(str(file.relative_to(path)).replace("\\", "/").encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def training_code_sha256(src):
    src = Path(src)
    missing = [relative for relative in TRAINING_FILES if not (src / relative).is_file()]
    if missing:
        raise ValueError(f"Training files missing: {', '.join(missing)}")
    classified = set(TRAINING_FILES) | set(KNOWN_UNHASHED)
    unknown = sorted(
        file.relative_to(src).as_posix()
        for package in GUARDED_PACKAGES if (src / package).is_dir()
        for file in (src / package).rglob("*")
        if file.is_file() and "__pycache__" not in file.parts
        and file.relative_to(src).as_posix() not in classified)
    if unknown:
        raise ValueError("Unclassified files in training packages (add them to TRAINING_FILES or "
                         f"KNOWN_UNHASHED in training/identity.py): {', '.join(unknown)}")
    digest = hashlib.sha256()
    for relative in TRAINING_FILES:
        digest.update(relative.encode())
        digest.update((src / relative).read_bytes())
    return digest.hexdigest()


def identity_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def legacy_fingerprint(provenance, training_config):
    """Recompute the fingerprint train.py stored, from the receipt's own provenance fields."""
    return identity_sha256({**{key: provenance[key] for key in LEGACY_KEYS}, "training": training_config})


def features_dvc_md5(root):
    lock = yaml.safe_load((Path(root) / "dvc.lock").read_text(encoding="utf-8"))
    outs = lock["stages"]["prepare"]["outs"]
    return next(item["md5"] for item in outs if item["path"] == SNAPSHOTS)


def current_identity(root, config):
    root = Path(root)
    return {"training_code_sha256": training_code_sha256(root / "src"),
            "features_dvc_md5": features_dvc_md5(root),
            "snapshot_sha256": tree_hash(root / SNAPSHOTS),
            "source_zip_sha256": config["data"]["sha256"],
            "training_config": config["training"]}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_sidecar(root, identity, receipt_fingerprint, source):
    path = Path(root) / SIDECAR
    record = {"schema_version": 1, "receipt_fingerprint": receipt_fingerprint,
              "identity_sha256": identity_sha256(identity), "identity": identity,
              "training_files": list(TRAINING_FILES), "source": source}
    if path.exists():
        if read_json(path) == record:
            return record
        raise RuntimeError(f"{SIDECAR} already exists with a different identity; review it, never overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def frozen_fingerprint(root):
    """Fingerprint of the completed experiment; both receipts must agree."""
    root = Path(root)
    receipt, test = root / TRAINING_RECEIPT, root / TEST_RECEIPT
    if not receipt.exists():
        if test.exists():
            raise RuntimeError("Frozen test receipt exists without a training receipt; review before training")
        return None
    fingerprint = read_json(receipt)["fingerprint"]
    holdout = read_json(test) if test.exists() else {}
    if holdout.get("selection_id") != fingerprint or holdout.get("status") != "complete":
        raise RuntimeError("Frozen test receipt is missing, incomplete or belongs to another selection")
    return fingerprint


def reuse_existing(root, config):
    """True: reuse the frozen experiment. False: nothing frozen, train. Raise: inputs changed."""
    root = Path(root)
    fingerprint = frozen_fingerprint(root)
    if fingerprint is None:
        return False
    if not (root / SIDECAR).exists():
        raise RuntimeError(f"{SIDECAR} is missing; run tools/migrate_training_identity.py before reusing "
                           "the frozen experiment")
    sidecar = read_json(root / SIDECAR)
    if sidecar["receipt_fingerprint"] != fingerprint:
        raise RuntimeError("Identity sidecar fingerprint does not match the training receipt fingerprint")
    if identity_sha256(sidecar["identity"]) != sidecar["identity_sha256"]:
        raise RuntimeError("Identity sidecar is inconsistent (identity_sha256 mismatch)")
    current = current_identity(root, config)
    changed = sorted(key for key in set(current) | set(sidecar["identity"])
                     if current.get(key) != sidecar["identity"].get(key))
    if changed:
        raise RuntimeError(f"Existing training experiment differs: {', '.join(changed)}; "
                           "review before creating another holdout experiment")
    return True


def record_completed_training(root, config):
    """After a fresh training: tie the new receipt to the inputs that produced it."""
    fingerprint = frozen_fingerprint(root)
    if fingerprint is None:
        raise RuntimeError("Training finished without a training receipt")
    return write_sidecar(root, current_identity(root, config), fingerprint, source="fresh training")
