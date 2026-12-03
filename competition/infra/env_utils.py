"""Read local job settings, retry HTTP reads and serialize run records."""

import fcntl
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def load_env(path=ROOT / ".env") -> dict[str, str]:
    """Return dotenv settings overlaid by the process environment, without shell expansion."""
    values = {}
    source = Path(path)
    if source.exists():
        for number, line in enumerate(source.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.fullmatch(r"(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*)", line)
            if not match:
                raise ValueError(f"Malformed setting at {source.name} line {number}")
            key, value = match.groups()
            if value.startswith(('"', "'")):
                quoted = re.fullmatch(r"""(["'])(.*?)\1(?:\s*#.*)?""", value)
                if not quoted:
                    raise ValueError(f"Malformed quoted value at {source.name} line {number}")
                value = quoted[2]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
            values[key] = value
    return values | dict(os.environ)


def http_request_with_retry(method, url, *, attempts=4, timeout=30, backoff=1.0, **kwargs):
    """Return a successful requests response. Retry temporary HTTP or transport failures."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        delay = backoff * 2**attempt
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
            if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                response.raise_for_status()
                return response
            advertised = response.headers.get("Retry-After", "")
            if advertised.isdecimal():
                delay = max(delay, int(advertised))
            response.close()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts - 1:
                raise
        time.sleep(min(delay, 60))


def append_jsonl(path: Path, entry: dict):
    record = json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(record)
        stream.flush()
        os.fsync(stream.fileno())


def append_ledger(entry: dict):
    """Append one measured run record. Unknown cost or split may be null."""
    missing = {"provider", "account", "usd_est", "stage", "commit", "split", "metrics"} - entry.keys()
    if missing:
        raise ValueError(f"Missing ledger fields: {sorted(missing)}")
    append_jsonl(RUNS / "ledger.jsonl", entry)
