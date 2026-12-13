from types import SimpleNamespace
from unittest.mock import Mock

import mlflow.pyfunc

from retail_churn.serving import registry
from retail_churn.serving.export import save_pyfunc


def test_valid_integer_counts_are_adapted_to_actual_mlflow_double_signature(tmp_path):
    destination = tmp_path / "model"
    save_pyfunc({"features": ["x"], "trees": [{"0": {"probability": 0.75}}]}, destination, {})
    model = mlflow.pyfunc.load_model(str(destination))
    predictor = registry.RegistryPredictor(model, {})
    assert predictor.predict({"x": 1}) == {"probability": 0.75, "label": 1}


def test_registry_alias_is_resolved_once_and_exact_version_loaded(monkeypatch):
    client = Mock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="7", run_id="run")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setattr(registry, "MlflowClient", Mock(return_value=client))
    model = SimpleNamespace(metadata=SimpleNamespace(metadata={"source_model_version": "1"}))
    load = Mock(return_value=model)
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(registry.mlflow.pyfunc, "load_model", load)
    result = registry.load_champion()
    client.get_model_version_by_alias.assert_called_once_with("test-model", "champion")
    load.assert_called_once_with("models:/test-model/7")
    assert result.info["model_version"] == "7"
    assert result.info["source_model_version"] == "1"


def test_adapter_supplies_double_columns_independently_of_platform():
    import pandas as pd

    class DoubleModel:
        def predict(self, frame):
            assert all(str(dtype) == "float64" for dtype in frame.dtypes)
            return pd.DataFrame({"probability": [0.75], "label": [1]})

    assert registry.RegistryPredictor(DoubleModel(), {}).predict({"count": 1}) == {"probability": 0.75, "label": 1}
