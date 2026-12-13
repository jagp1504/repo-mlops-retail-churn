"""Request IDs and structured access logs; feature values never reach the logs."""
import json
import logging
import time
import uuid
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from retail_churn.serving.app import create_app
from retail_churn.serving.observability import configure_serving_logging
from retail_churn.serving.schemas import Features

COUNTS = {"recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d",
          "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"}
SENTINEL = 98765.4321  # distinctive feature value that must never appear in any log line


def payload():
    features = {name: 0 if name in COUNTS else 0.0 for name in Features.model_fields}
    features.update(frequency_365d=1, frequency_lifetime=1, monetary_365d=SENTINEL, avg_basket_value=SENTINEL)
    return {"features": features}


def loaded_model():
    model = Mock()
    model.info = {"model_name": "retail-churn-api", "model_version": "7", "alias": "champion"}
    model.predict.return_value = {"probability": 0.25, "label": 0}
    return model


def events(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def run(requests):
    """Send (method, path, kwargs) requests to a ready app; return responses."""
    model = loaded_model()
    with TestClient(create_app(lambda: model)) as client:
        deadline = time.monotonic() + 5
        while client.get("/health/ready").status_code != 200:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return [client.request(method, path, **kwargs) for method, path, kwargs in requests]


def test_valid_incoming_request_id_is_propagated_to_response_and_logs(capsys):
    rid = "demo-request-0001"
    response, = run([("POST", "/predict", {"json": payload(), "headers": {"X-Request-ID": rid}})])
    assert response.status_code == 200 and response.headers["X-Request-ID"] == rid
    logged = [e for e in events(capsys.readouterr().out) if e.get("request_id") == rid]
    assert {e["event"] for e in logged} == {"prediction_completed", "http_request"}


@pytest.mark.parametrize("incoming", [None, "short", "bad id with spaces!", "x" * 65, "abc\ninjected"])
def test_missing_or_invalid_request_id_is_replaced_by_a_uuid(capsys, incoming):
    headers = {} if incoming is None else {"X-Request-ID": incoming}
    response, = run([("GET", "/model-info", {"headers": headers})])
    rid = response.headers["X-Request-ID"]
    assert rid != incoming and str(uuid.UUID(rid)) == rid
    access = [e for e in events(capsys.readouterr().out) if e["event"] == "http_request"]
    assert access[-1]["request_id"] == rid


def test_access_log_uses_route_template_status_and_duration(capsys):
    run([("POST", "/predict", {"json": payload()}), ("GET", "/no/such/customer/12345", {}),
         ("POST", "/predict", {"json": {"features": {"recency_days": -1}}})])
    access = [e for e in events(capsys.readouterr().out) if e["event"] == "http_request"]
    assert [(e["context"]["route"], e["context"]["status"]) for e in access] == [
        ("/predict", 200), ("unmatched", 404), ("/predict", 422)]
    assert all(e["context"]["method"] in {"GET", "POST"} and e["context"]["duration_ms"] >= 0 for e in access)
    assert access[0]["context"]["model_version"] == "7"
    assert "12345" not in json.dumps(access)  # raw paths (possible identifiers) are not logged


def test_validation_rejection_logs_fields_and_types_only(capsys):
    body = payload(); body["features"]["recency_days"] = -1; body["features"]["unexpected"] = SENTINEL
    response, = run([("POST", "/predict", {"json": body})])
    assert response.status_code == 422
    rejected = [e for e in events(capsys.readouterr().out) if e["event"] == "validation_rejected"]
    assert len(rejected) == 1
    errors = rejected[0]["context"]["errors"]
    assert {"field": "features.recency_days", "type": "greater_than_equal"} in errors
    assert {"field": "features.unexpected", "type": "extra_forbidden"} in errors


def test_no_feature_value_reaches_any_log_line(capsys):
    invalid = payload(); invalid["features"]["recency_days"] = -1
    malformed = f'{{"features": {{"monetary_365d": {SENTINEL}, '
    run([("POST", "/predict", {"json": payload()}), ("POST", "/predict", {"json": invalid}),
         ("POST", "/predict", {"content": malformed, "headers": {"Content-Type": "application/json"}})])
    output = capsys.readouterr().out
    assert str(SENTINEL) not in output and "98765" not in output


def test_every_line_is_structured_json(capsys):
    run([("POST", "/predict", {"json": payload()}), ("GET", "/health/live", {})])
    for event in events(capsys.readouterr().out):
        assert {"timestamp", "level", "component", "event", "context"} <= event.keys()


def test_health_probes_do_not_flood_info_logs(capsys):
    run([("GET", "/health/ready", {}), ("GET", "/health/live", {})])
    access = [e for e in events(capsys.readouterr().out) if e["event"] == "http_request"]
    assert access == []


def test_uvicorn_server_logs_are_rendered_as_json(capsys):
    server = logging.getLogger("uvicorn.error")
    server.addHandler(logging.StreamHandler())  # what uvicorn's default config installs
    server.propagate = False
    configure_serving_logging()
    server.info("Started server process")
    logging.getLogger("uvicorn.access").info("GET /predict 200")
    lines = events(capsys.readouterr().out)
    assert [(e["component"], e["event"]) for e in lines] == [("uvicorn.error", "Started server process")]
