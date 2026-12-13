"""Replay validation-period customers against the API in phases (warm-up, steady, spike).

Traffic: feature rows from data/monitoring/current.parquet (validation split, no customer IDs),
plus ~5 % deliberately invalid requests so the error panels are exercised. Never uses test rows.
Writes a curated summary (aggregates only) to reports/load_test_metrics.json.
"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

COUNTS = ["recency_days", "tenure_days", "frequency_lifetime", "distinct_products", "frequency_30d",
          "frequency_90d", "frequency_180d", "frequency_365d", "is_uk"]
PHASES = [("echauffement", 60, 2), ("charge_stable", 240, 15), ("pic", 60, 40)]


def requests_from(path, seed=7):
    frame = pd.read_parquet(path).drop(columns=["churn"])
    rows = []
    for record in frame.to_dict("records"):
        rows.append({key: int(value) if key in COUNTS else float(value) for key, value in record.items()})
    random.Random(seed).shuffle(rows)
    return rows


def body_for(row, rng, invalid_share):
    if rng.random() < invalid_share:
        broken = dict(row)
        if rng.random() < 0.5:
            broken["recency_days"] = -1          # out of range -> 422
        else:
            broken.pop("tenure_days")            # missing field -> 422
        return {"features": broken}, True
    return {"features": row}, False


def send(base, body, request_id):
    data = json.dumps(body).encode()
    request = urllib.request.Request(base + "/predict", data=data, headers={
        "Content-Type": "application/json", "X-Request-ID": request_id})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    except OSError:
        status = 0
    return status, time.perf_counter() - started


def run(base, rows, phases, invalid_share, seed=11):
    rng, lock, results = random.Random(seed), threading.Lock(), []
    counter = {"n": 0}

    def one(phase, body, invalid):
        with lock:
            counter["n"] += 1
            request_id = f"charge-{counter['n']:06d}"
        status, seconds = send(base, body, request_id)
        with lock:
            results.append({"phase": phase, "status": status, "seconds": seconds, "invalid": invalid})

    with ThreadPoolExecutor(max_workers=32) as pool:
        index = 0
        for phase, duration, rate in phases:
            end = time.monotonic() + duration
            while time.monotonic() < end:
                tick = time.monotonic()
                for _ in range(rate):
                    body, invalid = body_for(rows[index % len(rows)], rng, invalid_share)
                    index += 1
                    pool.submit(one, phase, body, invalid)
                time.sleep(max(0.0, 1.0 - (time.monotonic() - tick)))
    return results


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))] if ordered else None


def summarise(results, phases):
    summary = {"source": "validation split (current.parquet), never test", "phases": []}
    for phase, duration, rate in phases:
        rows = [r for r in results if r["phase"] == phase]
        ok = [r["seconds"] for r in rows if r["status"] == 200]
        summary["phases"].append({
            "phase": phase, "duration_s": duration, "target_rps": rate, "requests": len(rows),
            "throughput_rps": round(len(rows) / duration, 2),
            "status_counts": {str(s): sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
            "invalid_sent": sum(r["invalid"] for r in rows),
            "latency_ms_200": {"p50": round(1000 * percentile(ok, 0.5), 2), "p95": round(1000 * percentile(ok, 0.95), 2),
                               "p99": round(1000 * percentile(ok, 0.99), 2),
                               "mean": round(1000 * statistics.fmean(ok), 2)} if ok else None})
    total = len(results)
    summary["total_requests"] = total
    summary["server_errors_5xx"] = sum(1 for r in results if r["status"] >= 500 or r["status"] == 0)
    summary["invalid_rejected_422"] = sum(1 for r in results if r["invalid"] and r["status"] == 422)
    summary["invalid_sent"] = sum(r["invalid"] for r in results)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--data", default="data/monitoring/current.parquet")
    parser.add_argument("--output", default="reports/load_test_metrics.json")
    parser.add_argument("--invalid-share", type=float, default=0.05)
    parser.add_argument("--scale", type=float, default=1.0, help="multiply phase durations (demo: 0.25)")
    args = parser.parse_args()
    phases = [(name, max(5, int(seconds * args.scale)), rate) for name, seconds, rate in PHASES]
    results = run(args.base, requests_from(args.data), phases, args.invalid_share)
    summary = summarise(results, phases)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: summary[key] for key in ("total_requests", "server_errors_5xx",
                                                     "invalid_sent", "invalid_rejected_422")}))


if __name__ == "__main__":
    main()
