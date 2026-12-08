"""Load configuration with paths relative to the repository, not the shell cwd."""
from pathlib import Path

import yaml


def load_config(path="configs/pipeline.yaml"):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not {"data", "spark", "download"} <= config.keys():
        raise ValueError("Configuration requires data, spark and download sections")
    root = path.parent.parent
    for key in ("raw", "parquet", "manifest"):
        config["data"][key] = str((root / config["data"][key]).resolve())
    return config
