"""Publication preserves model paths and uploads files sequentially."""
from retail_churn.training.artifacts import log_directory


def test_directory_paths_and_model_bytes_are_preserved(tmp_path):
    (tmp_path / "sparkml/data").mkdir(parents=True)
    (tmp_path / "MLmodel").write_text("model")
    (tmp_path / "sparkml/data/part.parquet").write_bytes(b"parquet")
    calls = []

    class Client:
        def log_artifact(self, run_id, local_path, artifact_path):
            calls.append((run_id, local_path, artifact_path))

    log_directory(Client(), "run", tmp_path, "model")
    assert [(row[0], row[2]) for row in calls] == [("run", "model"), ("run", "model/sparkml/data")]
    assert (tmp_path / "sparkml/data/part.parquet").read_bytes() == b"parquet"
