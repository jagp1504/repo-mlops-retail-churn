import json
import logging

import pytest

from retail_churn.config import load_config
from retail_churn.logging_setup import JsonFormatter
from retail_churn.measurement import measure


def test_config_resolves_relative_to_repository(tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    path = folder / "pipeline.yaml"
    path.write_text("data: {raw: data/raw/a.zip, parquet: data/p.parquet, manifest: data/m.json}\n"
                    "spark: {}\ndownload: {}\n")
    assert load_config(path)["data"]["raw"] == str(tmp_path / "data/raw/a.zip")


def test_config_rejects_missing_sections(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("data: {}")
    with pytest.raises(ValueError):
        load_config(path)


def test_json_log_required_fields():
    record = logging.LogRecord("ingestion", logging.WARNING, "", 1, "missing_ids", (), None)
    record.context = {"rows": 3}
    payload = json.loads(JsonFormatter().format(record))
    assert set(payload) == {"timestamp", "level", "component", "event", "context"}
    assert payload["context"] == {"rows": 3}


def test_measure_records_success_and_failure(tmp_path):
    output = tmp_path / "metric.json"
    with measure(output) as result:
        result["rows"] = 5
    metric = json.loads(output.read_text())
    assert metric["status"] == "ok"
    assert metric["seconds"] > 0
    assert metric["peak_tree_rss_mib"] > 0
    assert metric["rows"] == 5
    with pytest.raises(RuntimeError), measure(output):
        raise RuntimeError("test failure")
    assert json.loads(output.read_text())["status"] == "failed"
