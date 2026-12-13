"""Portable DVC stage runner; never overlap Spark training and the tracking stack."""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from stack_control import stop_spark_conflicts

from retail_churn.config import load_config
from retail_churn.training import identity

VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
DOCKER = shutil.which("docker.exe") or shutil.which("docker")


def run(args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def env_values():
    values = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def container(module, training=False, extra_env=None):
    args = [DOCKER, "run", "--rm", "--cpus=4", "--memory=6g", "--entrypoint", "python"]
    for name in ("src", "configs", "data", "reports"):
        mount = f"type=bind,source={ROOT / name},target=/app/{name}"
        if name in ("src", "configs"):
            mount += ",readonly"
        args += ["--mount", mount]
    if training:
        args += ["--mount", f"type=bind,source={ROOT / 'dvc.lock'},target=/app/dvc.lock,readonly"]
    for key, value in (extra_env or {}).items():
        args += ["--env", f"{key}={value}"]
    args += ["mlops-retail-churn:training" if training else "mlops-retail-churn:spark-poc", "-m", module]
    run(args)


def main():
    stage = sys.argv[1]
    if stage in ("download", "convert"):
        run([PYTHON, "-m", "retail_churn.poc", "--stage", stage],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    elif stage == "prepare":
        stop_spark_conflicts(run, DOCKER)
        container("retail_churn.data_engineering")
    elif stage == "train":
        config = load_config(ROOT / "configs/pipeline.yaml")
        # Raises before any container if a training input changed; True = frozen experiment reused.
        if identity.reuse_existing(ROOT, config):
            print(json.dumps({"event": "training_reused", "reason": "identity unchanged",
                              "fit": False, "test_scored": False}))
            return
        stop_spark_conflicts(run, DOCKER)
        git = shutil.which("git.exe") or shutil.which("git")
        if not git:
            raise RuntimeError("Git executable unavailable")
        commit = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output([git, "status", "--porcelain"], cwd=ROOT, text=True).strip())
        container("retail_churn.training.train", training=True,
                  extra_env={"TRAINING_GIT_COMMIT": commit, "TRAINING_GIT_DIRTY": str(dirty).lower(), "MLFLOW_TRACKING_URI": "file:///app/data/offline-mlruns"})
        identity.record_completed_training(ROOT, config)
    elif stage == "publish":
        # The preceding train subprocess has exited, including its Spark JVM.
        run([DOCKER, "compose", "up", "-d"])
        port = env_values()["MLFLOW_PORT"]
        for attempt in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (OSError, TimeoutError):
                time.sleep(1)
        else:
            raise RuntimeError("MLflow health check timed out")
        container("retail_churn.training.publish", training=True,
                  extra_env={"MLFLOW_TRACKING_URI": f"http://host.docker.internal:{port}"})
    else:
        raise ValueError(f"Unknown stage: {stage}")


if __name__ == "__main__":
    main()
