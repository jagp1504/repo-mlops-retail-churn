"""Capture the real Grafana dashboard and Prometheus targets/alerts with installed Chrome.

Logs in with the local Grafana admin password from the ignored .env (never printed).
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--range", default="now-15m", help="Grafana time range start")
    parser.add_argument("--suffix", default="", help="added to file names, e.g. _alerte")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    env = dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines()
               if line and not line.startswith("#"))
    output = root / "reports/screenshots"
    output.mkdir(parents=True, exist_ok=True)
    grafana = f"http://127.0.0.1:{env.get('GRAFANA_PORT', '3000')}"
    prometheus = f"http://127.0.0.1:{env.get('PROMETHEUS_PORT', '9090')}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.goto(f"{grafana}/login", wait_until="networkidle", timeout=60000)
        page.fill("input[name='user']", "admin")
        page.fill("input[name='password']", env["GRAFANA_ADMIN_PASSWORD"])
        page.click("button[type='submit']")
        page.wait_for_load_state("networkidle")
        # Grafana scrolls inside its own container: use a viewport tall enough for every panel
        # (panels render lazily when visible) instead of a full-page capture.
        page.set_viewport_size({"width": 1800, "height": 2350})
        page.goto(f"{grafana}/d/retail-churn-api?orgId=1&from={args.range}&to=now",
                  wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(10000)  # let every panel finish its queries
        page.screenshot(path=str(output / f"grafana_dashboard{args.suffix}.png"), animations="disabled")
        page.set_viewport_size({"width": 1600, "height": 900})
        page.goto(f"{prometheus}/targets", wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(output / f"prometheus_targets{args.suffix}.png"), full_page=True, animations="disabled")
        page.goto(f"{prometheus}/alerts", wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(output / f"prometheus_alerts{args.suffix}.png"), full_page=True, animations="disabled")
        browser.close()
    print("Saved Grafana and Prometheus screenshots.")


if __name__ == "__main__":
    main()
