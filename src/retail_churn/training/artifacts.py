"""Bound artifact concurrency for a small local tracking stack."""
from pathlib import Path


def log_directory(client, run_id, directory, artifact_path):
    directory = Path(directory)
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            parent = Path(artifact_path) / path.relative_to(directory).parent
            client.log_artifact(run_id, str(path), parent.as_posix())
