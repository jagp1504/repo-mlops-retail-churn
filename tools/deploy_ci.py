"""Deploy a pulled immutable API image with the successful CI synthetic fixture."""
import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import time

from ci_pipeline import DOCKER, ROOT, compose, container, run
from smoke_api import smoke


def verify_fixture():
    record = json.loads((ROOT / "data/ci/export.json").read_text())
    model_path = (ROOT / record["pyfunc_path"]).resolve()
    if not model_path.is_relative_to((ROOT / "data/ci").resolve()):
        raise ValueError("CI model path must stay inside data/ci")
    forest = json.loads((model_path / "data/forest.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(forest, sort_keys=True).encode()).hexdigest()
    parity = json.loads((ROOT / "reports/ci/ci_parity_metrics.json").read_text())
    if (fingerprint != record["forest_sha256"] or fingerprint != parity["forest_sha256"]
            or parity["rows"] != 10000 or parity["split"] != "synthetic-ci"
            or parity["max_probability_error"] > 1e-12 or parity["labels_identical"] is not True):
        raise ValueError("A verified 10000-row synthetic CI fixture is required")
    if not (ROOT / "data/ci/example.json").is_file():
        raise ValueError("Synthetic CI request example is missing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9.:/_-]*@sha256:[a-f0-9]{64}", args.image):
        parser.error("The API image must be an immutable registry reference with a sha256 digest")
    started = time.monotonic()
    verify_fixture()
    reports = ROOT / "reports/ci"
    for name in ("cd_smoke_metrics.json", "cd_deployment_metrics.json"):
        (reports / name).unlink(missing_ok=True)
    env_file = ROOT / ".env.ci"
    if not env_file.exists():
        env_file.write_text(f"POSTGRES_PASSWORD={secrets.token_hex(24)}\nMINIO_ROOT_USER=ci-artifacts\nMINIO_ROOT_PASSWORD={secrets.token_hex(24)}\nGRAFANA_ADMIN_PASSWORD={secrets.token_hex(16)}\n")
    if not args.skip_build:
        # Only support images are built. The API must come from the registry.
        for file, tag in [("Dockerfile.spark", "spark-poc"), ("Dockerfile.training", "training"),
                          ("Dockerfile.test", "test"), ("Dockerfile.minio", "minio")]:
            run([DOCKER, "build", "-f", file, "-t", f"mlops-retail-churn:{tag}", "."])
    run([DOCKER, "pull", args.image])
    expected = subprocess.check_output([DOCKER, "image", "inspect", "--format", "{{.Id}}", args.image], cwd=ROOT, text=True).strip()
    previous_image = os.environ.get("API_IMAGE")
    os.environ["API_IMAGE"] = args.image
    try:
        compose("down")
        compose("up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow")
        container(["tools/publish_ci.py"], network=True)
        compose("up", "-d", "api")
        smoke("http://127.0.0.1:18000", ROOT / "data/ci/example.json", reports / "cd_smoke_metrics.json")
        actual = subprocess.check_output([DOCKER, "inspect", "--format", "{{.Image}}", "retail-churn-ci-api-1"], cwd=ROOT, text=True).strip()
        if actual != expected:
            raise ValueError("The running API does not use the pulled image")
        result = {"status": "passed", "temporary": True, "fixture_rows": 10000,
                  "image_reference": args.image, "expected_image_id": expected, "served_image_id": actual,
                  "real_data_mounted": False, "seconds": round(time.monotonic() - started, 3),
                  "execution": "github" if os.environ.get("GITHUB_RUN_ID") else "local",
                  "github_run_url": (f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}" if os.environ.get("GITHUB_RUN_ID") else None)}
        (reports / "cd_deployment_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        try:
            compose("down")
        finally:
            if previous_image is None:
                os.environ.pop("API_IMAGE", None)
            else:
                os.environ["API_IMAGE"] = previous_image


if __name__ == "__main__":
    main()
