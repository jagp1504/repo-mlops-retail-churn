"""Exercise real HTTP endpoints; record only synthetic request aggregates."""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def smoke(base, example, output):
    for _ in range(60):
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as response:
                health = json.load(response)
                break
        except (OSError, urllib.error.HTTPError):
            time.sleep(1)
    else:
        raise RuntimeError("API readiness timed out")
    with urllib.request.urlopen(base + "/health/live", timeout=3) as response:
        assert json.load(response) == {"status": "alive"}
    with urllib.request.urlopen(base + "/model-info", timeout=5) as response:
        info = json.load(response)
    body = json.loads(Path(example).read_text())
    request = urllib.request.Request(base + "/predict", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        prediction = json.load(response)
    assert 0 <= prediction["probability"] <= 1 and prediction["label"] in (0, 1)
    assert prediction["model_version"] == info["model_version"] == health["model_version"]
    bad = urllib.request.Request(base + "/predict", data=b'{"features":{"recency_days":-1}}', headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(bad, timeout=5)
    except urllib.error.HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError("Invalid input was not rejected")
    result = {"health": health, "model_info": info, "synthetic_request": body,
              "prediction": prediction, "invalid_request_status": 422}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"health": health, "prediction": prediction, "invalid_request_status": 422}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--example", default="docs/examples/predict.json")
    parser.add_argument("--output", default="reports/api_smoke_metrics.json")
    args = parser.parse_args()
    smoke(args.base, args.example, args.output)
