from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retail_churn.serving.app import create_app
from retail_churn.serving.forest import Forest
from retail_churn.serving.schemas import Features


def payload():
    return {"features": {name: 0 if name in {"recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d", "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"} else 0.0 for name in Features.model_fields}}


def predictor():
    model = Mock()
    model.info = {"model_name": "retail-churn-api", "model_version": "1", "alias": "champion"}
    model.predict.return_value = {"probability": 0.75, "label": 1}
    return model


def test_health_info_and_prediction_include_resolved_model_version():
    model = predictor()
    with TestClient(create_app(lambda: model)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/model-info").json()["model_version"] == "1"
        response = client.post("/predict", json=payload())
        assert response.status_code == 200
        assert response.json() == {"probability": 0.75, "label": 1, "model_name": "retail-churn-api", "model_version": "1"}
    model.predict.assert_called_once()


@pytest.mark.parametrize("field,value", [("recency_days", -1), ("recency_days", 366), ("recency_days", "5"), ("recency_days", True), ("monetary_90d", -1), ("monetary_90d", "5"), ("monetary_90d", None), ("is_uk", 2), ("frequency_30d", 1.2)])
def test_invalid_features_return_clear_422(field, value):
    body = payload(); body["features"][field] = value
    with TestClient(create_app(predictor)) as client:
        response = client.post("/predict", json=body)
        assert response.status_code == 422
        assert "detail" in response.json()


def test_missing_extra_and_inconsistent_windows_are_rejected():
    with TestClient(create_app(predictor)) as client:
        body = payload(); del body["features"]["recency_days"]
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["churn"] = 1
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["frequency_30d"] = 1
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["monetary_trend_90d"] = -0.5
        assert client.post("/predict", json=body).status_code == 200


def test_nonfinite_values_return_json_422():
    with TestClient(create_app(predictor)) as client:
        body = __import__("json").dumps(payload()).replace('"monetary_30d": 0.0', '"monetary_30d": NaN')
        assert client.post("/predict", content=body, headers={"Content-Type": "application/json"}).status_code == 422


def test_registry_failure_is_unavailable_without_local_fallback():
    def unavailable():
        raise RuntimeError("private backend details")
    with TestClient(create_app(unavailable)) as client:
        for endpoint in ("/health", "/model-info"):
            response = client.get(endpoint)
            assert response.status_code == 503
            assert "private" not in response.text
        assert client.post("/predict", json=payload()).status_code == 503


def test_prediction_failure_is_safe_503():
    model = predictor(); model.predict.side_effect = RuntimeError("private details")
    with TestClient(create_app(lambda: model)) as client:
        response = client.post("/predict", json=payload())
        assert response.status_code == 503
        assert "private" not in response.text


def test_forest_uses_normalized_leaf_counts_and_inclusive_left_boundary():
    forest = Forest({"features": ["x"], "trees": [
        {"0": {"feature": 0, "threshold": 2, "left": 1, "right": 2}, "1": {"probability": 0.2}, "2": {"probability": 0.8}},
        {"0": {"probability": 0.8}}]})
    result = forest.predict(pd.DataFrame({"x": [2.0, 3.0]}))
    assert result.probability.tolist() == pytest.approx([0.5, 0.8])
    assert result.label.tolist() == [0, 1]
    with pytest.raises(ValueError):
        forest.predict(pd.DataFrame({"wrong": [1]}))
    with pytest.raises(ValueError):
        forest.predict(pd.DataFrame({"x": [float("inf")]}))
