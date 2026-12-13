import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retail_churn.serving.app import create_app
from retail_churn.serving.forest import Forest
from retail_churn.serving.schemas import Features

COUNTS = {"recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d",
          "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"}


def payload():
    """Smallest valid active customer: one purchase inside the last 365 days."""
    features = {name: 0 if name in COUNTS else 0.0 for name in Features.model_fields}
    features.update(frequency_365d=1, frequency_lifetime=1)
    return {"features": features}


def predictor():
    model = Mock()
    model.info = {"model_name": "retail-churn-api", "model_version": "1", "alias": "champion"}
    model.predict.return_value = {"probability": 0.75, "label": 1}
    return model


def wait_ready(client, seconds=5):
    deadline = time.monotonic() + seconds
    while client.get("/health/ready").status_code != 200:
        assert time.monotonic() < deadline, "model never became ready"
        time.sleep(0.01)


@contextmanager
def ready_client(loader, **options):
    """The model loads in the background; tests needing it wait for readiness first."""
    with TestClient(create_app(loader, **options)) as client:
        wait_ready(client)
        yield client


def test_health_info_and_prediction_include_resolved_model_version():
    model = predictor()
    with ready_client(lambda: model) as client:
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
    with ready_client(predictor) as client:
        body = payload(); del body["features"]["recency_days"]
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["churn"] = 1
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["frequency_30d"] = 1
        assert client.post("/predict", json=body).status_code == 422
        body = payload(); body["features"]["monetary_trend_90d"] = -0.5
        assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize("changes", [
    {"frequency_365d": 0, "frequency_lifetime": 0},   # no purchase in 365 days: outside the active population
    {"frequency_365d": 0},                            # lifetime purchase but none in the active window
    {"recency_days": 40, "tenure_days": 39},          # last purchase cannot precede the first one
])
def test_customers_outside_the_active_population_are_rejected(changes):
    body = payload(); body["features"].update(changes)
    with TestClient(create_app(predictor)) as client:
        response = client.post("/predict", json=body)
        assert response.status_code == 422
        assert "Population active" in response.text


def test_published_example_is_a_valid_active_customer():
    import json

    example = json.loads((Path(__file__).resolve().parents[2] / "docs/examples/predict.json").read_text())
    with ready_client(predictor) as client:
        assert client.post("/predict", json=example).status_code == 200


def test_liveness_is_independent_of_model_readiness():
    def unavailable():
        raise RuntimeError("registry down")
    with TestClient(create_app(unavailable, retry_initial=60)) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.get("/health").status_code == 503


def json_events(text):
    import json

    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def test_registry_outage_recovers_without_restart_and_logs_safely(capsys):
    model, attempts = predictor(), []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("http://user:secret@registry private details")
        return model

    with ready_client(flaky, retry_initial=0.01, retry_max=0.02) as client:
        ready = client.get("/health/ready").json()
        assert ready == {"status": "ready", "model_version": "1"}
        assert client.post("/predict", json=payload()).status_code == 200
    output = capsys.readouterr().out
    events = json_events(output)
    failures = [e for e in events if e["event"] == "model_load_failed"]
    assert [e["context"]["attempt"] for e in failures] == [1, 2]
    assert all(e["context"]["error_type"] == "ConnectionError" for e in failures)
    assert all(e["level"] == "ERROR" for e in failures)
    loaded = next(e for e in events if e["event"] == "model_loaded")
    assert loaded["context"]["attempt"] == 3 and loaded["context"]["model_version"] == "1"
    assert "secret" not in output and "private" not in output
    assert events[-1]["event"] == "service_stopped"


def test_slow_registry_never_blocks_liveness():
    """Real outage finding: an inline load blocked startup, so even liveness was unreachable."""
    release = threading.Event()
    model = predictor()

    def slow():
        release.wait(10)
        return model

    try:
        started = time.monotonic()
        with TestClient(create_app(slow)) as client:
            assert time.monotonic() - started < 2, "startup waited for the Registry"
            assert client.get("/health/live").json() == {"status": "alive"}
            assert client.get("/health/ready").status_code == 503
            release.set()
            wait_ready(client)
            assert client.post("/predict", json=payload()).status_code == 200
    finally:
        release.set()


def test_api_image_bounds_mlflow_client_retries():
    """The service retries itself; MLflow's own HTTP retries must not hold one attempt for minutes."""
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text()
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES=0" in dockerfile
    assert "MLFLOW_HTTP_REQUEST_TIMEOUT=30" in dockerfile
    assert "/health/ready" in dockerfile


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
    with ready_client(lambda: model) as client:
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
