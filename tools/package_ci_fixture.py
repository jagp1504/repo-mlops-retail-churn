"""Package only the synthetic serving fixture with stable repository-relative paths."""
import json
import zipfile
from pathlib import Path


def package_fixture(root):
    root = Path(root).resolve()
    record = json.loads((root / "data/ci/export.json").read_text())
    model = (root / record["pyfunc_path"]).resolve()
    if not model.is_relative_to(root / "data/ci"):
        raise ValueError("Synthetic model must stay inside data/ci")
    files = [root / "data/ci/export.json", root / "data/ci/example.json",
             root / "reports/ci/ci_parity_metrics.json"]
    files.extend(path for path in sorted(model.rglob("*")) if path.is_file())
    archive = root / "reports/ci/deployment_fixture.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            if path.is_symlink():
                raise ValueError("Synthetic fixture must not contain symlinks")
            bundle.write(path, path.relative_to(root).as_posix())
    return archive


if __name__ == "__main__":
    package_fixture(Path.cwd())
