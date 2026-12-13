"""One-off: tie the frozen champion experiment to its training identity, without touching receipts.

Proof chain checked before anything is written:
1. the supplied source snapshot is the tree that trained the champion (hash == receipt source_code_sha256);
2. the receipt fingerprint is reproduced from its own provenance and the current training config;
3. the frozen test receipt is complete and belongs to that fingerprint;
4. the training files are byte-identical between the snapshot and the current src/;
5. current DVC features hash, snapshot tree hash and source archive hash equal the receipt provenance.
No Spark, no training and no test scoring happen here.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from retail_churn.config import load_config
from retail_churn.training import identity


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def migrate(root, snapshot):
    root, snapshot = Path(root), Path(snapshot)
    receipt_paths = [root / identity.TRAINING_RECEIPT, root / identity.TEST_RECEIPT]
    before = {path.name: sha256(path) for path in receipt_paths}
    receipt = identity.read_json(root / identity.TRAINING_RECEIPT)
    provenance, fingerprint = receipt["provenance"], receipt["fingerprint"]
    config = load_config(root / "configs/pipeline.yaml")

    snapshot_hash = identity.tree_hash(snapshot)
    if snapshot_hash != provenance["source_code_sha256"]:
        raise ValueError(f"Snapshot tree hash {snapshot_hash} != receipt source_code_sha256 "
                         f"{provenance['source_code_sha256']}: not the champion training source")
    if identity.legacy_fingerprint(provenance, config["training"]) != fingerprint:
        raise ValueError("Receipt fingerprint cannot be reproduced: training config or provenance changed")
    holdout = identity.read_json(root / identity.TEST_RECEIPT)
    if holdout.get("selection_id") != fingerprint or holdout.get("status") != "complete":
        raise ValueError("Frozen test receipt is incomplete or belongs to another selection")
    snapshot_code = identity.training_code_sha256(snapshot)
    head_code = identity.training_code_sha256(root / "src")
    if snapshot_code != head_code:
        raise ValueError("Current training code differs from the champion training snapshot")
    current = identity.current_identity(root, config)
    for key, expected in (("features_dvc_md5", provenance["features_dvc_md5"]),
                          ("snapshot_sha256", provenance["snapshot_sha256"]),
                          ("source_zip_sha256", provenance["source_zip_sha256"])):
        if current[key] != expected:
            raise ValueError(f"Current {key} {current[key]} != receipt provenance {expected}")

    identity.write_sidecar(root, current, fingerprint,
                           source="migration from the champion training source snapshot")
    after = {path.name: sha256(path) for path in receipt_paths}
    if after != before:
        raise RuntimeError("Receipts changed during migration")
    return {"receipt_fingerprint": fingerprint, "snapshot_source_sha256": snapshot_hash,
            "snapshot_matches_receipt": True, "training_code_sha256": head_code,
            "training_code_matches_head": True, "identity_sha256": identity.identity_sha256(current),
            "receipt_sha256_unchanged": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True, help="src/ tree recovered from the training image")
    args = parser.parse_args()
    print(json.dumps(migrate(ROOT, Path(args.snapshot).resolve()), indent=2))


if __name__ == "__main__":
    main()
