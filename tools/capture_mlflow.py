"""Capture real MLflow experiment and champion Registry pages with installed Chrome."""
import json
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright


def main():
    root = Path(__file__).resolve().parent.parent
    env = dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines()
               if line and not line.startswith("#"))
    registry = json.loads((root / "reports/mlflow_registry.json").read_text())
    output = root / "reports/screenshots"
    output.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{env['MLFLOW_PORT']}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.goto(f"{base}/#/experiments/{registry['experiment_id']}", wait_until="networkidle", timeout=60000)
        page.get_by_text("baseline_0", exact=True).first.wait_for(timeout=60000)
        page.screenshot(path=str(output / "mlflow_experiments.png"), full_page=True, animations="disabled")
        page.goto(f"{base}/#/models/{quote(registry['model_name'])}", wait_until="networkidle", timeout=60000)
        intro = page.get_by_role("button", name="Try it now", exact=True)
        intro.wait_for(state="visible", timeout=10000)
        page.get_by_role("button", name="Close", exact=True).click()
        intro.wait_for(state="hidden", timeout=10000)
        page.get_by_text("champion", exact=False).first.wait_for(timeout=60000)
        page.screenshot(path=str(output / "mlflow_champion.png"), full_page=True, animations="disabled")
        page.set_viewport_size({"width": 1600, "height": 1400})
        page.goto(f"{base}/#/experiments/{registry['experiment_id']}/runs/{registry['selected_run_id']}", wait_until="networkidle", timeout=60000)
        page.get_by_text("validation_pr_auc", exact=True).first.wait_for(timeout=60000)
        page.get_by_text("validation_pr_auc", exact=True).first.scroll_into_view_if_needed()
        page.screenshot(path=str(output / "mlflow_selected_run.png"), full_page=True, animations="disabled")
        browser.close()
    print("Saved three screenshots of the real MLflow interface.")


if __name__ == "__main__":
    main()
