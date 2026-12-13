"""Same bounded Docker pipeline locally and in GitHub Actions, no real data mounts."""
import argparse
import json
import os
import secrets
import shutil
import subprocess
import time
from pathlib import Path

from package_ci_fixture import package_fixture
from smoke_api import smoke

ROOT = Path(__file__).resolve().parent.parent
DOCKER = shutil.which("docker.exe") or shutil.which("docker")


def run(args):
    subprocess.run(args, cwd=ROOT, check=True)


def compose(*args):
    run([DOCKER, "compose", "--project-name", "retail-churn-ci", "--env-file", ".env.ci", "-f", "docker-compose.ci.yml", *args])


def container(command, spark=False, network=False):
    args = [DOCKER, "run", "--rm", "--memory=6g" if spark else "--memory=2g", "--cpus=4", "--entrypoint", "python"]
    if network:
        args += ["--network", "retail-churn-ci_default", "--env", "MLFLOW_TRACKING_URI=http://mlflow:5000"]
    for source, target in [(ROOT / "data/ci", "/app/data/ci"), (ROOT / "reports/ci", "/app/reports")]:
        args += ["--mount", f"type=bind,source={source},target={target}"]
    args += ["--env", "COVERAGE_FILE=/app/reports/.coverage", "mlops-retail-churn:test", *command]
    run(args)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args(); started = time.monotonic()
    (ROOT / "data/ci").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/ci").mkdir(parents=True, exist_ok=True)
    env_file = ROOT / ".env.ci"
    if not env_file.exists():
        env_file.write_text(f"POSTGRES_PASSWORD={secrets.token_hex(24)}\nMINIO_ROOT_USER=ci-artifacts\nMINIO_ROOT_PASSWORD={secrets.token_hex(24)}\nGRAFANA_ADMIN_PASSWORD={secrets.token_hex(16)}\n")
    if not args.skip_build:
        for file, tag in [("Dockerfile.spark", "spark-poc"), ("Dockerfile.training", "training"),
                          ("Dockerfile.test", "test"), ("Dockerfile.minio", "minio"), ("Dockerfile", "api")]:
            run([DOCKER, "build", "-f", file, "-t", f"mlops-retail-churn:{tag}", "."])
    # Stop only project services. Spark cannot overlap either course tracking stack.
    run([DOCKER, "compose", "--env-file", ".env.ci", "--profile", "serving", "stop"])
    compose("down")
    try:
        run([DOCKER, "run", "--rm", "--memory=2g", "--entrypoint", "ruff", "--mount",
             f"type=bind,source={ROOT},target=/workspace,readonly", "--workdir", "/workspace", "mlops-retail-churn:test", "check", ".", "--no-cache"])
        container(["-m", "pytest", "tests", "-q", "--cov=retail_churn", "--cov-report=term", "--cov-report=xml:reports/coverage.xml",
                   "--cov-report=json:reports/coverage.json", "--cov-fail-under=70", "--junitxml=reports/step_d_pytest.xml"], spark=True)
        container(["tools/ci_fixture.py"], spark=True)
        compose("up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow")
        container(["tools/publish_ci.py"], network=True)
        compose("up", "-d", "api")
        smoke("http://127.0.0.1:18000", ROOT / "data/ci/example.json", ROOT / "reports/ci/ci_smoke_metrics.json")
        package_fixture(ROOT)
        coverage = json.loads((ROOT / "reports/ci/coverage.json").read_text())["totals"]["percent_covered"]
        result = {"status": "passed", "coverage_percent": coverage, "fixture_rows": 10000,
                  "real_data_mounted": False, "seconds": round(time.monotonic() - started, 3),
                  "github_run_url": (f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}" if os.environ.get("GITHUB_RUN_ID") else None), "execution": "github" if os.environ.get("GITHUB_RUN_ID") else "local"}
        (ROOT / "reports/ci/local_ci_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        compose("down")


if __name__ == "__main__":
    main()
