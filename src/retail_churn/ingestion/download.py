"""Download with checksum verification, atomic publication and bounded retries."""
import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

log = logging.getLogger(__name__)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, target, expected_sha256, *, session=None, attempts=3,
             backoff=1.0, timeout=60, sleep=time.sleep, manifest=None):
    target = Path(target)
    manifest = Path(manifest) if manifest else target.parent / "manifest.json"
    if attempts < 1 or backoff < 0:
        raise ValueError("attempts must be positive and backoff nonnegative")
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_sha256 = expected_sha256.lower()
    downloaded_at = None
    if target.exists():
        if sha256(target) != expected_sha256:
            raise ValueError(f"Existing file checksum mismatch: {target}")
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if previous.get("sha256") == expected_sha256 and previous.get("url") == url:
                downloaded_at = previous.get("downloaded_at")
        log.info("download_skipped_verified", extra={"context": {"size": target.stat().st_size}})
    else:
        http = session or requests
        partial = target.with_suffix(target.suffix + ".part")
        for attempt in range(attempts):
            response = None
            try:
                response = http.get(url, stream=True, timeout=timeout)
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                if sha256(partial) != expected_sha256:
                    raise ValueError("Downloaded file checksum mismatch")
                partial.replace(target)
                downloaded_at = datetime.now(UTC).isoformat()
                break
            except requests.RequestException:
                log.warning("download_retry", extra={"context": {"attempt": attempt + 1,
                                                                  "attempts": attempts}})
                if attempt == attempts - 1:
                    raise
                sleep(backoff * 2 ** attempt)
            finally:
                if response is not None:
                    response.close()
                partial.unlink(missing_ok=True)
    record = {"url": url, "sha256": expected_sha256, "size": target.stat().st_size,
              "downloaded_at": downloaded_at, "verified_at": datetime.now(UTC).isoformat()}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pending = manifest.with_suffix(".json.tmp")
    pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    pending.replace(manifest)
    return record
