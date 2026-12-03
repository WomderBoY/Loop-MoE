import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from loop_spec.toolchain import cuda_overlay, verified_download, write_environment


class ToolchainTests(unittest.TestCase):
    def test_versioned_pip_runtime_gets_linker_name_without_mutating_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cuda = root / "wheel/nvidia/cu13"
            for name in ("lib", "bin", "include", "nvvm"):
                (cuda / name).mkdir(parents=True)
            runtime = cuda / "lib/libcudart.so.13"
            runtime.write_bytes(b"synthetic layout fixture, not a CUDA library")
            first = cuda_overlay(cuda, root / "deps")
            self.assertEqual(
                (first / "lib64/libcudart.so").resolve(), runtime.resolve()
            )
            self.assertEqual((first / "lib/libcudart.so").resolve(), runtime.resolve())
            self.assertFalse((cuda / "lib64").exists())
            self.assertFalse((cuda / "lib/libcudart.so").exists())
            self.assertEqual(cuda_overlay(cuda, root / "deps"), first)

    def test_cuda_overlay_rejects_missing_locked_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "CUDA13 runtime"):
                cuda_overlay(Path(directory) / "wrong-wheel", Path(directory) / "deps")

    def fixture(self, payload):
        return dict(
            filename="headers.deb",
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            urls=["https://mirror.example/headers", "https://official.example/headers"],
        )

    def test_bad_download_is_not_extracted_or_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "headers.deb"
            with patch(
                "loop_spec.toolchain.urllib.request.urlopen",
                side_effect=lambda *a, **k: io.BytesIO(b"bad"),
            ):
                with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                    verified_download(self.fixture(b"real headers"), target)
            self.assertFalse(target.exists())

    def test_fallback_preserves_exact_hash_and_cached_bundle_needs_no_network(self):
        payload = b"verified headers"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "headers.deb"
            with patch(
                "loop_spec.toolchain.urllib.request.urlopen",
                side_effect=[OSError("mirror unavailable"), io.BytesIO(payload)],
            ) as request:
                verified_download(self.fixture(payload), target)
                self.assertEqual(request.call_count, 2)
            with patch("loop_spec.toolchain.urllib.request.urlopen") as request:
                verified_download(self.fixture(payload), target)
                request.assert_not_called()
            self.assertEqual(target.read_bytes(), payload)

    def test_corrupted_existing_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "headers.deb"
            target.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verified_download(self.fixture(b"verified headers"), target)

    def test_exported_paths_remain_literal_when_sourced(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "toolchain.env"
            value = "/private/path with spaces/'$(exit 42)'/$HOME"
            write_environment(target, dict(CPATH=value))
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1"; printf "%s" "$CPATH"',
                    "check",
                    str(target),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout, value)


if __name__ == "__main__":
    unittest.main()
