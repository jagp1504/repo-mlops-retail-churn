"""Prometheus metrics: technical + model monitoring, bounded labels, no customer values."""
import sys
import time
from unittest.mock import Mock

from fastapi.testclient import TestClient

from retail_churn.serving.app import create_app
from retail_churn.serving.schemas import Features

COUNTS = {"recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d",
          "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"}


def payload(**changes):
    features = {name: 0 if name in COUNTS else 0.0 for name in Features.model_fields}
    features.update({"frequency_365d": 1, "frequency_lifetime": 1, "recency_days": 12, "tenure_days": 200,
                     "monetary_90d": 0.0, "is_uk": 1, **changes})
    return {"features": features}


def model():
    loaded = Mock()
    loaded.info = {"model_name": "retail-churn-api", "model_version": "7", "alias": "champion",
                   "source_model_version": "1"}
    loaded.predict.return_value = {"probability": 0.81, "label": 1}
    return loaded


def scrape(requests, loader=None):
    loaded = model()
    with TestClient(create_app(loader or (lambda: loaded), retry_initial=60)) as client:
        if loader is None:
            deadline = time.monotonic() + 5
            while client.get("/health/ready").status_code != 200:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        for method, path, kwargs in requests:
            client.request(method, path, **kwargs)
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        return response.text


def value(text, sample):
    for line in text.splitlines():
        if line.startswith(sample + " "):
            return float(line.split()[-1])
    raise AssertionError(f"metric sample not found: {sample}")


def test_request_and_prediction_metrics_are_exposed():
    text = scrape([("POST", "/predict", {"json": payload()}), ("POST", "/predict", {"json": payload()})])
    assert value(text, 'http_requests_total{method="POST",route="/predict",status="200"}') == 2
    assert value(text, 'predictions_total{label="1",model_version="7"}') == 2
    assert value(text, 'prediction_probability_count') == 2
    assert value(text, 'prediction_probability_bucket{le="0.9"}') == 2
    assert value(text, 'prediction_probability_bucket{le="0.8"}') == 0
    assert value(text, 'http_request_duration_seconds_count{route="/predict"}') == 2
    assert value(text, 'model_loaded') == 1
    assert value(text, 'model_info{model_name="retail-churn-api",model_version="7",source_model_version="1"}') == 1


def test_input_feature_distributions_are_summarised():
    text = scrape([("POST", "/predict", {"json": payload(recency_days=12)}),
                   ("POST", "/predict", {"json": payload(recency_days=200, tenure_days=300, is_uk=0)})])
    assert value(text, 'model_input_recency_days_count') == 2
    assert value(text, 'model_input_recency_days_bucket{le="30.0"}') == 1
    assert value(text, 'model_input_is_uk_total{is_uk="1"}') == 1
    assert value(text, 'model_input_is_uk_total{is_uk="0"}') == 1


def test_client_errors_and_unknown_routes_have_bounded_labels():
    text = scrape([("POST", "/predict", {"json": payload(recency_days=-1)}),
                   ("GET", "/customers/12345/history", {})])
    assert value(text, 'http_requests_total{method="POST",route="/predict",status="422"}') == 1
    assert value(text, 'validation_errors_total{type="greater_than_equal"}') == 1
    assert value(text, 'http_requests_total{method="GET",route="unmatched",status="404"}') == 1
    assert "12345" not in text


def test_registry_outage_is_visible_in_metrics():
    def down():
        raise ConnectionError("registry down")
    text = scrape([("POST", "/predict", {"json": payload()})], loader=down)
    assert value(text, 'model_loaded') == 0
    assert value(text, 'model_load_failures_total{error_type="ConnectionError"}') >= 1
    assert value(text, 'http_requests_total{method="POST",route="/predict",status="503"}') == 1


def test_each_app_has_its_own_registry_and_process_metrics_on_linux():
    first, second = scrape([("GET", "/health/live", {})]), scrape([("GET", "/health/live", {})])
    sample = 'http_requests_total{method="GET",route="/health/live",status="200"}'
    assert value(first, sample) == value(second, sample) == 1
    if sys.platform.startswith("linux"):
        assert "process_resident_memory_bytes" in first and "process_cpu_seconds_total" in first
