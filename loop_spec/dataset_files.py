"""Small locked Parquet downloads without Hub repository-discovery API calls.

The lock's SHA256 values are the LFS object IDs from the official datasets at
the exact revisions used by the original streaming loader. This changes only
transport; file order, dataset split, prompt construction and split hashes stay
the same. No model code or benchmark solutions are executed here.
"""

from __future__ import annotations
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

LOCK = Path(__file__).resolve().parents[1] / "configs/loop_spec/data.lock.json"


def retry_seconds(error, attempt, *, now=None):
    delay = min(60, 2 ** attempt * 2)
    value = (getattr(error, "headers", None) or {}).get("Retry-After")
    if value:
        try:
            delay = max(delay, float(value))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now))
            except (TypeError, ValueError, OverflowError):
                pass
    return max(0, delay)


def valid_file(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest() == record["sha256"]


def fetch(record, cache_dir, *, endpoints=None, opener=None, pause=None):
    """Cache atomic, hash-verified files; obey 429 Retry-After and retry 5xx.

    Public immutable file URLs use the resolver quota, independent of Hub's
    repository-info API. The existing mirror remains preferred; official HF
    is a fallback. No credential or shared network setting is changed.
    """
    opener, pause = opener or urlopen, pause or time.sleep
    if endpoints is None:
        endpoints = [os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "https://huggingface.co"]
    endpoints = list(dict.fromkeys(endpoint.rstrip("/") for endpoint in endpoints))
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (record["sha256"] + ".parquet")
    if valid_file(target, record):
        print(f"[spec-data] verified cache {record['repo']}:{record['split']} sha256={record['sha256']}", flush=True)
        return target
    last_error = None
    for endpoint in endpoints:
        url = f"{endpoint}/datasets/{record['repo']}/resolve/{record['revision']}/{record['filename']}"
        for attempt in range(1, 4):
            temporary = None
            try:
                request = Request(url, headers={"User-Agent": "huggingface_hub/2.5.0; loop-spec-pinned-data/1"})
                with opener(request, timeout=30) as response, tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as fp:
                    temporary = Path(fp.name)
                    count = 0
                    digest = hashlib.sha256()
                    while chunk := response.read(256 * 1024):
                        count += len(chunk)
                        if count > record["bytes"]:
                            raise ValueError("Pinned dataset response exceeds locked byte size")
                        fp.write(chunk)
                        digest.update(chunk)
                if count != record["bytes"] or digest.hexdigest() != record["sha256"]:
                    raise ValueError("Pinned dataset size/SHA256 mismatch; response is not accepted")
                os.replace(temporary, target)
                print(f"[spec-data] downloaded {record['repo']}:{record['split']} bytes={count} sha256={record['sha256']}", flush=True)
                return target
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                last_error = error
                status = getattr(error, "code", None)
                print(f"[spec-data] source={urlsplit(endpoint).hostname} attempt={attempt}/3 status={status} issue={type(error).__name__}", flush=True)
                retryable = not isinstance(error, (HTTPError, ValueError)) or status in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt == 3:
                    break
                delay = retry_seconds(error, attempt)
                if delay > 300:
                    print("[spec-data] requested wait exceeds 300s; trying another endpoint instead of retrying this source", flush=True)
                    break
                print(f"[spec-data] respecting retry delay {delay:.1f}s for {record['filename']}", flush=True)
                pause(delay)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Could not fetch locked {record['repo']}:{record['split']} from any source") from last_error


def locked_rows(key, repo, name, revision, split):
    record = json.loads(LOCK.read_text()).get(f"{key}:{split}")
    if record is None:
        return None, None
    if (record["repo"], record["config"], record["revision"], record["split"]) != (repo, name, revision, split):
        raise ValueError("Dataset lock and prompt source disagree")
    base = Path(os.environ.get("DATASET_DIR", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "loop-spec-datasets"))
    path = fetch(record, base / "loop-spec-pinned")

    def rows():
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()

    return rows(), record
