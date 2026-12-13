import json

import pandas as pd
import pytest

from retail_churn.serving.export import export_forest


def fixture(root, categorical=-1):
    assembly = root / "stages/0_VectorAssembler/metadata"
    assembly.mkdir(parents=True)
    (assembly / "part.txt").write_text(json.dumps({"paramMap": {"inputCols": ["x"]}}))
    stage = root / "stages/1_RandomForestClassifier"
    (stage / "metadata").mkdir(parents=True)
    (stage / "metadata/part.txt").write_text(json.dumps({"numClasses": 2, "numFeatures": 1, "sparkVersion": "4.0.1"}))
    (stage / "data").mkdir()
    pd.DataFrame([{"treeID": 0, "nodeData": {"id": 0, "leftChild": -1, "rightChild": -1,
        "impurityStats": [2.0, 6.0], "split": {"numCategories": categorical}}}]).to_parquet(stage / "data/part.parquet")
    (stage / "treesMetadata").mkdir()
    pd.DataFrame([{"treeID": 0, "weights": 1.0}]).to_parquet(stage / "treesMetadata/part.parquet")


def test_leaf_class_counts_are_normalized_not_hard_votes(tmp_path):
    fixture(tmp_path)
    exported = export_forest(tmp_path)
    assert exported["features"] == ["x"]
    assert exported["trees"][0]["0"]["probability"] == 0.75


def test_unsupported_tree_weights_fail_loudly(tmp_path):
    fixture(tmp_path)
    pd.DataFrame([{"treeID": 0, "weights": 0.5}]).to_parquet(tmp_path / "stages/1_RandomForestClassifier/treesMetadata/part.parquet")
    with pytest.raises(ValueError, match="weights"):
        export_forest(tmp_path)
