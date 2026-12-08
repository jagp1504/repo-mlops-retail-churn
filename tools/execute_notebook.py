"""Execute the French EDA notebook in the current Python environment."""
import base64
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parent.parent
    target = root / "notebooks/01_exploration.ipynb"
    notebook = nbformat.read(target, as_version=4)
    manager = KernelManager(kernel_name="python3")
    # Make environment selection explicit; do not rely on a globally registered kernel.
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(notebook, km=manager, timeout=120,
                            resources={"metadata": {"path": str(root)}})
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    figures = 0
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "error":
                raise RuntimeError("Notebook contains an error output")
            data = output.get("data", {})
            if "image/png" in data:
                figures += 1
                (root / f"reports/notebook_preview{figures}.png").write_bytes(base64.b64decode(data["image/png"]))
    if figures != 6:
        raise RuntimeError(f"Expected six EDA figures, got {figures}")
    text = nbformat.writes(notebook)
    if str(root) in text or str(root).replace("\\", "\\\\") in text:
        raise RuntimeError("Notebook unexpectedly contains a machine-specific path")
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"Notebook executed successfully: {figures} figures, no error outputs.")


if __name__ == "__main__":
    main()
