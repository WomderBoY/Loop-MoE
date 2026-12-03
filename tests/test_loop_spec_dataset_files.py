from contextlib import redirect_stdout
from email.message import Message
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError

from loop_spec.dataset_files import fetch, retry_seconds, valid_file


class DatasetFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name)
        self.content = b"PAR1-public-pinned-dataset-PAR1"
        self.record = dict(repo="public/data", revision="a" * 40, split="train",
                           filename="main/train.parquet", bytes=len(self.content),
                           sha256=hashlib.sha256(self.content).hexdigest())
        self.output = io.StringIO()
        context = redirect_stdout(self.output)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def test_direct_download_never_calls_repository_api(self):
        requests = []

        def opener(request, **kwargs):
            requests.append(request.full_url)
            return io.BytesIO(self.content)

        path = fetch(self.record, self.cache, endpoints=["https://mirror.example"], opener=opener)
        self.assertTrue(valid_file(path, self.record))
        self.assertEqual(requests, ["https://mirror.example/datasets/public/data/resolve/" + "a" * 40 + "/main/train.parquet"])
        self.assertEqual(list(self.cache.glob("*.part")), [])

    def test_rate_limit_retry_honors_retry_after(self):
        calls, sleeps = [], []
        headers = Message()
        headers["Retry-After"] = "12"

        def opener(request, **kwargs):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise HTTPError(request.full_url, 429, "limited", headers, None)
            return io.BytesIO(self.content)

        fetch(self.record, self.cache, endpoints=["https://mirror.example"], opener=opener, pause=sleeps.append)
        self.assertEqual(len(calls), 2)
        self.assertEqual(sleeps, [12])

    def test_bad_content_is_never_used_and_fallback_still_verifies(self):
        def opener(request, **kwargs):
            return io.BytesIO(b"wrong") if "mirror.example" in request.full_url else io.BytesIO(self.content)

        path = fetch(self.record, self.cache, endpoints=["https://mirror.example", "https://official.example"], opener=opener)
        self.assertEqual(path.read_bytes(), self.content)
        self.assertEqual(list(self.cache.glob("*.part")), [])

    def test_validated_cache_needs_no_network(self):
        path = self.cache / (self.record["sha256"] + ".parquet")
        path.write_bytes(self.content)

        def no_network(*args, **kwargs):
            self.fail("Valid immutable cache should not contact a server")

        self.assertEqual(fetch(self.record, self.cache, opener=no_network), path)

    def test_corrupt_complete_cache_is_replaced_only_after_verification(self):
        path = self.cache / (self.record["sha256"] + ".parquet")
        path.write_bytes(b"X" * len(self.content))
        self.assertFalse(valid_file(path, self.record))
        result = fetch(self.record, self.cache, endpoints=["https://official.example"],
                       opener=lambda *args, **kwargs: io.BytesIO(self.content))
        self.assertEqual(result.read_bytes(), self.content)

    def test_all_failures_preserve_existing_file_and_remove_partials(self):
        path = self.cache / (self.record["sha256"] + ".parquet")
        path.write_bytes(b"bad-cache")
        with self.assertRaisesRegex(RuntimeError, "Could not fetch locked"):
            fetch(self.record, self.cache, endpoints=["https://mirror.example"],
                  opener=lambda *args, **kwargs: io.BytesIO(b"wrong"))
        self.assertEqual(path.read_bytes(), b"bad-cache")
        self.assertEqual(list(self.cache.glob("*.part")), [])

    def test_http_date_retry_header(self):
        headers = Message()
        headers["Retry-After"] = "Thu, 01 Jan 1970 00:02:00 GMT"
        self.assertEqual(retry_seconds(HTTPError("https://example", 429, "limited", headers, None), 1, now=100), 20)


if __name__ == "__main__":
    unittest.main()
