import os
import subprocess
import unittest
from unittest.mock import patch, MagicMock
from loop_spec.preflight import provenance, reserve_gpu
from loop_research.gpu_utils import GPUStatus


class DeviceGuardTests(unittest.TestCase):
    def test_snapshot_commit_uses_run_identity_without_invoking_git(self):
        with (
            patch.dict(os.environ, {"ORX_COMMIT": "recorded-snapshot"}),
            patch("loop_spec.preflight.platform.platform", return_value="test"),
            patch("loop_spec.preflight.subprocess.check_output") as git,
        ):
            self.assertEqual(provenance({})["commit"], "recorded-snapshot")
            git.assert_not_called()

    def test_unversioned_manual_checkout_falls_back_quietly(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("loop_spec.preflight.platform.platform", return_value="test"),
            patch(
                "loop_spec.preflight.subprocess.check_output",
                side_effect=FileNotFoundError,
            ) as git,
        ):
            self.assertEqual(provenance({})["commit"], "snapshot")
            self.assertEqual(git.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_mac_rejects_model_compute_before_any_gpu_query(self):
        with (
            patch("loop_spec.preflight.platform.system", return_value="Darwin"),
            patch("loop_research.gpu_utils.query_gpus") as query,
        ):
            with self.assertRaises(RuntimeError):
                with reserve_gpu({}):
                    self.fail("must never reserve a Mac GPU")
            query.assert_not_called()

    def test_explicit_busy_gpu_never_falls_back_to_someone_elses_device(self):
        busy = GPUStatus(0, "GPU-busy", "A800", 2000, 80000, 50, [999])
        free = GPUStatus(1, "GPU-free", "A800", 0, 80000, 0, [])
        with (
            patch("loop_spec.preflight.platform.system", return_value="Linux"),
            patch("loop_research.gpu_utils.query_gpus", return_value=[busy, free]),
            patch.dict(
                os.environ, {"LOOP_GPU_INDEX": "0", "CUDA_VISIBLE_DEVICES": "0"}
            ),
        ):
            with self.assertRaises(RuntimeError):
                with reserve_gpu({}):
                    self.fail("explicit occupied GPU must fail")

    def test_visible_device_allowlist_and_lock_release_on_failure(self):
        free = GPUStatus(1, "GPU-free", "A800", 0, 80000, 0, [])
        fake = MagicMock()
        fake.try_acquire.return_value = True
        with (
            patch("loop_spec.preflight.platform.system", return_value="Linux"),
            patch("loop_research.gpu_utils.query_gpus", return_value=[free]),
            patch("loop_research.gpu_utils.GPULock", return_value=fake),
            patch.dict(
                os.environ, {"LOOP_GPU_INDEX": "1", "CUDA_VISIBLE_DEVICES": "1"}
            ),
        ):
            with self.assertRaisesRegex(ValueError, "simulated"):
                with reserve_gpu({}) as info:
                    self.assertEqual(info["uuid"], "GPU-free")
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-free")
                    raise ValueError("simulated failure")
            fake.release.assert_called_once()

    def test_automatic_selection_skips_busy_gpu_and_respects_visibility(self):
        busy = GPUStatus(0, "GPU-busy", "PRO5000", 8000, 73415, 100, [999])
        free = GPUStatus(4, "GPU-free", "PRO5000", 0, 73415, 0, [])
        lock = MagicMock()
        lock.try_acquire.return_value = True
        with (
            patch("loop_spec.preflight.platform.system", return_value="Linux"),
            patch("loop_research.gpu_utils.query_gpus", return_value=[busy, free]),
            patch("loop_research.gpu_utils.GPULock", return_value=lock) as locks,
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,4"}, clear=True),
        ):
            with reserve_gpu({"gpu_index": None, "min_vram_mib": 32000}) as info:
                self.assertEqual(info["index"], 4)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-free")
            locks.assert_called_once_with(4)
            lock.release.assert_called_once()

    def test_automatic_selection_rechecks_after_lock_and_skips_newly_busy_gpu(self):
        free0 = GPUStatus(0, "GPU-0", "PRO5000", 0, 73415, 0, [])
        busy0 = GPUStatus(0, "GPU-0", "PRO5000", 8000, 73415, 100, [99])
        free4 = GPUStatus(4, "GPU-4", "PRO5000", 0, 73415, 0, [])
        locks = [MagicMock(), MagicMock()]
        for lock in locks:
            lock.try_acquire.return_value = True
        with (
            patch("loop_spec.preflight.platform.system", return_value="Linux"),
            patch("loop_research.gpu_utils.query_gpus", side_effect=[[free0, free4], [busy0, free4], [busy0, free4]]),
            patch("loop_research.gpu_utils.GPULock", side_effect=locks),
            patch.dict(os.environ, {}, clear=True),
        ):
            with reserve_gpu({"gpu_index": None}) as info:
                self.assertEqual(info["index"], 4)
            for lock in locks:
                lock.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
