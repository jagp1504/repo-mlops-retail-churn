"""Promote a Registry version or roll back to the previous champion, then verify the served model.

  python tools/rollback.py --to 2        # promote version 2 (e.g. the challenger)
  python tools/rollback.py --rollback    # return to the version saved as previous_champion

The champion alias moves; the replaced version is kept under the alias previous_champion. The API
resolves the alias at startup, so it is restarted and /model-info must report the target version.
Every operation is logged (JSON) and appended to reports/rollback_metrics.json.
"""
import argparse
import json
import logging
import shutil
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
NAME = "retail-churn-api"
DOCKER = shutil.which("docker.exe") or shutil.which("docker")
log = logging.getLogger("registry.rollback")


def env():
    return dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line)


def wait_for_version(base, expected, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base + "/model-info", timeout=3) as response:
                info = json.load(response)
            if info["model_version"] == expected:
                return info
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"API did not serve version {expected} within {timeout} s")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--to", help="Registry version to promote as champion")
    group.add_argument("--rollback", action="store_true", help="return to previous_champion")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    values = env()
    client = MlflowClient(tracking_uri=f"http://127.0.0.1:{values.get('MLFLOW_PORT', '5000')}")
    current = client.get_model_version_by_alias(NAME, "champion").version
    target = client.get_model_version_by_alias(NAME, "previous_champion").version if args.rollback else str(args.to)
    client.get_model_version(NAME, target)  # fails loudly if the version does not exist
    if target == current:
        raise SystemExit(f"Version {target} is already champion")
    started = time.monotonic()
    client.set_registered_model_alias(NAME, "previous_champion", current)
    client.set_registered_model_alias(NAME, "champion", target)
    subprocess.run([DOCKER, "compose", "--profile", "serving", "restart", "api"], cwd=ROOT, check=True)
    info = wait_for_version(args.api, target)
    record = {"timestamp": datetime.now(UTC).isoformat(), "operation": "rollback" if args.rollback else "promotion",
              "from_version": current, "to_version": target, "served_version": info["model_version"],
              "served_source": info.get("source_model_version"), "seconds": round(time.monotonic() - started, 1)}
    log.info(json.dumps({"event": "champion_changed", **record}))
    history = ROOT / "reports/rollback_metrics.json"
    entries = json.loads(history.read_text()) if history.exists() else []
    history.write_text(json.dumps(entries + [record], indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
