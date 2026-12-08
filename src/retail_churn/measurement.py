"""Sample aggregate resident memory of the current process and its descendants."""
import json
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psutil


@contextmanager
def measure(output):
    process = psutil.Process()
    stop = threading.Event()
    peak = 0

    def sample():
        nonlocal peak
        total = 0
        try:
            processes = [process, *process.children(recursive=True)]
        except psutil.Error:
            processes = [process]
        for item in processes:
            try:
                total += item.memory_info().rss
            except psutil.Error:
                pass
        peak = max(peak, total)

    def monitor():
        while not stop.wait(0.05):
            sample()

    result = {"started_at": datetime.now(UTC).isoformat(), "status": "ok"}
    sample()
    thread = threading.Thread(target=monitor, daemon=True)
    start = time.perf_counter()
    thread.start()
    try:
        yield result
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        sample()
        stop.set()
        thread.join()
        result.update(seconds=round(time.perf_counter() - start, 3),
                      peak_tree_rss_mib=round(peak / 1024 ** 2, 2), sample_interval_ms=50)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
