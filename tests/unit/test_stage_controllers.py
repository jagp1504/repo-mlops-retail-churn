"""Safety contracts for command controllers; no Docker process is started."""
import importlib.util
import sys
from pathlib import Path

import pytest


def load_tool(name):
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(name, tools / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(tools))


def stage_tool(monkeypatch, stage, reuse=False):
    tool = load_tool("run_stage")
    calls = []
    monkeypatch.setattr(tool, "DOCKER", "docker")
    monkeypatch.setattr(tool, "run", lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(tool, "container", lambda *args, **kwargs: calls.append(["spark"]))
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *a, **k: "synthetic")
    monkeypatch.setattr(tool.shutil, "which", lambda _: "git")
    monkeypatch.setattr(tool, "load_config", lambda *a: {"training": {}})
    if isinstance(reuse, Exception):
        def refuse(*args):
            raise reuse
        monkeypatch.setattr(tool.identity, "reuse_existing", refuse)
    else:
        monkeypatch.setattr(tool.identity, "reuse_existing", lambda *args: reuse)
    monkeypatch.setattr(tool.identity, "record_completed_training", lambda *args: calls.append(["identity"]))
    monkeypatch.setattr(sys, "argv", ["run_stage", stage])
    return tool, calls


@pytest.mark.parametrize("stage", ["prepare", "train"])
def test_stage_stops_serving_before_spark(stage, monkeypatch):
    tool, calls = stage_tool(monkeypatch, stage)
    tool.main()
    assert calls[0] == ["docker", "compose", "--profile", "serving", "--profile", "monitoring", "stop"]
    assert calls[1] == ["spark"]


def test_fresh_training_records_its_identity_after_the_receipt(monkeypatch):
    tool, calls = stage_tool(monkeypatch, "train")
    tool.main()
    assert calls[-2:] == [["spark"], ["identity"]]


def test_frozen_experiment_is_reused_without_docker_or_spark(monkeypatch, capsys):
    tool, calls = stage_tool(monkeypatch, "train", reuse=True)
    tool.main()
    assert calls == []
    assert "training_reused" in capsys.readouterr().out


def test_changed_training_inputs_fail_before_any_container(monkeypatch):
    tool, calls = stage_tool(monkeypatch, "train", reuse=RuntimeError("Existing training experiment differs: snapshot_sha256"))
    with pytest.raises(RuntimeError, match="snapshot_sha256"):
        tool.main()
    assert calls == []


def test_serving_preparation_orders_tracking_and_spark(monkeypatch):
    tool = load_tool("prepare_serving")
    calls = []
    monkeypatch.setattr(tool, "compose", lambda *args: calls.append(("compose", *args)))
    monkeypatch.setattr(tool, "container", lambda *args: calls.append(("container", *args)))
    tool.main()
    assert calls == [
        ("compose", "up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow"),
        ("container", "fetch"),
        ("compose", "--profile", "serving", "stop"),
        ("container", "convert"),
        ("container", "parity"),
        ("compose", "up", "-d", "--wait", "--wait-timeout", "120", "postgres", "minio", "mlflow"),
        ("container", "publish"),
    ]


def test_ci_needs_no_private_env_from_clean_checkout(tmp_path, monkeypatch):
    import json

    tool = load_tool("ci_pipeline")
    calls = []
    (tmp_path / "reports/ci").mkdir(parents=True)
    (tmp_path / "reports/ci/coverage.json").write_text(json.dumps({"totals": {"percent_covered": 80}}))
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "DOCKER", "docker")
    monkeypatch.setattr(tool, "run", lambda args: calls.append(args))
    monkeypatch.setattr(tool, "compose", lambda *args: None)
    monkeypatch.setattr(tool, "container", lambda *args, **kwargs: None)
    monkeypatch.setattr(tool, "smoke", lambda *args: None)
    monkeypatch.setattr(tool, "package_fixture", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["ci_pipeline", "--skip-build"])
    tool.main()
    assert not (tmp_path / ".env").exists()
    assert (tmp_path / ".env.ci").exists()
    assert calls[0] == ["docker", "compose", "--env-file", ".env.ci", "--profile", "serving", "stop"]


def deployment_fixture(tmp_path):
    import hashlib
    import json

    folder = tmp_path / "data/ci/pyfunc_fixture"
    (folder / "data").mkdir(parents=True)
    (folder / "data/forest.json").write_text(json.dumps({"features": ["x"], "trees": []}))
    fingerprint = hashlib.sha256(json.dumps({"features": ["x"], "trees": []}, sort_keys=True).encode()).hexdigest()
    (tmp_path / "data/ci/export.json").write_text(json.dumps({
        "pyfunc_path": "data/ci/pyfunc_fixture", "forest_sha256": fingerprint}))
    (tmp_path / "data/ci/example.json").write_text("{}")
    (tmp_path / "reports/ci").mkdir(parents=True)
    (tmp_path / "reports/ci/ci_parity_metrics.json").write_text(json.dumps({
        "forest_sha256": fingerprint, "rows": 10000, "split": "synthetic-ci",
        "max_probability_error": 0, "labels_identical": True}))


def test_temporary_deployment_pulls_digest_and_checks_running_image(tmp_path, monkeypatch):
    import json

    tool = load_tool("deploy_ci")
    deployment_fixture(tmp_path)
    image = "ghcr.io/example/api@sha256:" + "a" * 64
    calls = []
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "DOCKER", "docker")
    monkeypatch.setattr(tool, "run", lambda args: calls.append(tuple(args)))
    monkeypatch.setattr(tool, "compose", lambda *args: calls.append(("compose", *args)))
    monkeypatch.setattr(tool, "container", lambda *args, **kwargs: calls.append(("container", *args)))
    monkeypatch.setattr(tool, "smoke", lambda *args: calls.append(("smoke",)))
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *args, **kwargs: "sha256:resolved")
    monkeypatch.setattr(sys, "argv", ["deploy_ci", "--image", image])
    tool.main()
    assert ("docker", "pull", image) in calls
    assert all("Dockerfile" not in call for call in calls if "build" in call)
    assert not any("ci_fixture.py" in str(call) or "pytest" in str(call) for call in calls)
    assert calls[-1] == ("compose", "down")
    result = json.loads((tmp_path / "reports/ci/cd_deployment_metrics.json").read_text())
    assert result["image_reference"] == image
    assert result["expected_image_id"] == result["served_image_id"] == "sha256:resolved"
    assert result["temporary"] is True


def test_deployment_cleans_up_after_smoke_failure(tmp_path, monkeypatch):
    tool = load_tool("deploy_ci")
    deployment_fixture(tmp_path)
    calls = []
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "DOCKER", "docker")
    monkeypatch.setattr(tool, "run", lambda *args: None)
    monkeypatch.setattr(tool, "compose", lambda *args: calls.append(args))
    monkeypatch.setattr(tool, "container", lambda *args, **kwargs: None)
    monkeypatch.setattr(tool.subprocess, "check_output", lambda *args, **kwargs: "sha256:resolved")
    def fail(*args):
        raise RuntimeError("unhealthy API")
    monkeypatch.setattr(tool, "smoke", fail)
    monkeypatch.setattr(sys, "argv", ["deploy_ci", "--skip-build", "--image", "ghcr.io/example/api@sha256:" + "b" * 64])
    with pytest.raises(RuntimeError, match="unhealthy API"):
        tool.main()
    assert calls[-1] == ("down",)
    assert not (tmp_path / "reports/ci/cd_deployment_metrics.json").exists()


@pytest.mark.parametrize("reference", ["ghcr.io/example/api:latest", "ghcr.io/example/api@sha256:short"])
def test_deployment_rejects_mutable_or_invalid_image(reference, monkeypatch):
    tool = load_tool("deploy_ci")
    monkeypatch.setattr(sys, "argv", ["deploy_ci", "--image", reference])
    with pytest.raises(SystemExit):
        tool.main()


def test_fixture_archive_preserves_paths_and_excludes_other_data(tmp_path):
    import zipfile

    tool = load_tool("package_ci_fixture")
    deployment_fixture(tmp_path)
    (tmp_path / "data/ci/not_for_deployment.txt").write_text("exclude this")
    (tmp_path / ".env").write_text("SECRET=do-not-package")
    archive = tool.package_fixture(tmp_path)
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {
            "data/ci/export.json", "data/ci/example.json",
            "data/ci/pyfunc_fixture/data/forest.json", "reports/ci/ci_parity_metrics.json"}
