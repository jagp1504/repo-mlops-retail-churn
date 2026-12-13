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


STAGE = "stages/1_RandomForestClassifier"


def rewrite(path, value):
    path.write_text(json.dumps(value))


def split_tree(tmp_path, categories):
    leaf = {"leftChild": -1, "rightChild": -1, "impurityStats": [1.0, 1.0], "split": {"numCategories": -1}}
    nodes = [{"id": 0, "leftChild": 1, "rightChild": 2, "impurityStats": [2.0, 2.0],
              "split": {"featureIndex": 0, "leftCategoriesOrThreshold": [1.5], "numCategories": categories}},
             {**leaf, "id": 1}, {**leaf, "id": 2}]
    pd.DataFrame([{"treeID": 0, "nodeData": node} for node in nodes]).to_parquet(tmp_path / STAGE / "data/part.parquet")


def test_continuous_split_keeps_threshold_and_children(tmp_path):
    fixture(tmp_path)
    split_tree(tmp_path, -1)
    root = export_forest(tmp_path)["trees"][0]["0"]
    assert root == {"feature": 0, "threshold": 1.5, "left": 1, "right": 2}


def test_categorical_split_is_rejected(tmp_path):
    fixture(tmp_path)
    split_tree(tmp_path, 3)
    with pytest.raises(ValueError, match="Categorical"):
        export_forest(tmp_path)


@pytest.mark.parametrize("change,message", [
    ({"numClasses": 3}, "binary"),
    ({"sparkVersion": "3.5.1"}, "Spark 4"),
    ({"numFeatures": 2}, "binary"),
    ({"paramMap": {"thresholds": [0.3, 0.7]}}, "thresholds"),
])
def test_unsupported_forest_metadata_is_rejected(tmp_path, change, message):
    fixture(tmp_path)
    meta = {"numClasses": 2, "numFeatures": 1, "sparkVersion": "4.0.1", **change}
    rewrite(tmp_path / STAGE / "metadata/part.txt", meta)
    with pytest.raises(ValueError, match=message):
        export_forest(tmp_path)


def test_pipeline_with_other_stages_is_rejected(tmp_path):
    fixture(tmp_path)
    (tmp_path / "stages/2_StandardScaler/metadata").mkdir(parents=True)
    with pytest.raises(ValueError, match="assembler followed by Random Forest"):
        export_forest(tmp_path)


@pytest.mark.parametrize("counts", [[0.0, 0.0], [1.0, 1.0, 1.0]])
def test_invalid_leaf_counts_are_rejected(tmp_path, counts):
    fixture(tmp_path)
    pd.DataFrame([{"treeID": 0, "nodeData": {"id": 0, "leftChild": -1, "rightChild": -1,
        "impurityStats": counts, "split": {"numCategories": -1}}}]).to_parquet(tmp_path / STAGE / "data/part.parquet")
    with pytest.raises(ValueError, match="leaf class counts"):
        export_forest(tmp_path)


def promotion_files(tmp_path, **parity_changes):
    record = {"forest_sha256": "a" * 64, "source_model_name": "retail-churn", "source_model_version": "1",
              "source_run_id": "run", "pyfunc_path": "data/serving/pyfunc"}
    parity = {"forest_sha256": "a" * 64, "max_probability_error": 0.0, "labels_identical": True, **parity_changes}
    rewrite(tmp_path / "export.json", record)
    rewrite(tmp_path / "parity.json", parity)
    return tmp_path / "export.json", tmp_path / "parity.json"


@pytest.mark.parametrize("change", [{"forest_sha256": "b" * 64}, {"max_probability_error": 1e-9},
                                    {"labels_identical": False}])
def test_promotion_refuses_unverified_export_before_touching_registry(tmp_path, change):
    from unittest.mock import Mock

    from retail_churn.serving.export import publish

    export_path, parity_path = promotion_files(tmp_path, **change)
    client = Mock()
    with pytest.raises(ValueError, match="parity verification"):
        publish(tmp_path, client, export_path=export_path, parity_path=parity_path)
    assert client.method_calls == []


def test_promotion_reuses_the_version_with_the_same_forest(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from retail_churn.serving.export import publish

    export_path, parity_path = promotion_files(tmp_path)
    (tmp_path / "reports").mkdir()
    client = Mock()
    client.search_model_versions.return_value = [
        SimpleNamespace(version="2", tags={"forest_sha256": "c" * 64}),
        SimpleNamespace(version="1", tags={"forest_sha256": "a" * 64})]
    publish(tmp_path, client, export_path=export_path, parity_path=parity_path)
    client.create_run.assert_not_called()
    client.set_registered_model_alias.assert_called_once_with("retail-churn-api", "champion", "1")
    receipt = json.loads((tmp_path / "reports/serving_registry_metrics.json").read_text())
    assert receipt["model_version"] == "1" and "pyfunc_path" not in receipt
