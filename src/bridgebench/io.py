"""Small, auditable artifact and public HTTP helpers."""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path=None, start=None, end=None):
    """Require correct byte ranges; never silently download a full model shard."""
    headers = {"User-Agent": "bridgebench-course-project/0.1"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
        url += ("&" if "?" in url else "?") + f"range={start}-{end}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                if start is not None:
                    expected = f"bytes {start}-{end}/"
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                        raise ValueError("Server did not honor the requested byte range")
                if path is None:
                    data = response.read()
                    if start is not None and len(data) != end - start + 1:
                        raise ValueError("Truncated byte range")
                    return data
                path = Path(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                total = 0
                with tmp.open("wb") as f:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        f.write(chunk)
                        total += len(chunk)
                if start is not None and total != end - start + 1:
                    raise ValueError("Truncated byte range")
                tmp.replace(path)
                return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def read_json(path):
    return json.loads(Path(path).read_text())
