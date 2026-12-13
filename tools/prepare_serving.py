"""Prepare the lightweight serving Registry from the frozen training champion."""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKER = shutil.which("docker.exe") or shutil.which("docker")


def run(args):
    subprocess.run(args, cwd=ROOT, check=True)


def compose(*args):
    run([DOCKER, "compose", *args])


def container(stage):
    args = [DOCKER, "run", "--rm", "--cpus=4", "--memory=6g" if stage == "parity" else "--memory=2g",
            "--entrypoint", "python"]
    if stage in {"fetch", "publish"}:
        args += ["--network", "retail-churn_default", "--env",
                 "MLFLOW_TRACKING_URI=http://mlflow:5000"]
    for name in ("src", "tools", "configs", "data", "reports"):
        mount = f"type=bind,source={ROOT / name},target=/app/{name}"
        if name in {"src", "tools", "configs"}:
            mount += ",readonly"
        args += ["--mount", mount]
    args += ["mlops-retail-churn:training"]
    args += ["tools/check_export_parity.py"] if stage == "parity" else ["-m", "retail_churn.serving.export", stage]
    run(args)


def main():
    compose("up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow")
    container("fetch")
    compose("--profile", "serving", "stop")
    container("convert")
    container("parity")
    compose("up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow")
    container("publish")


if __name__ == "__main__":
    main()
