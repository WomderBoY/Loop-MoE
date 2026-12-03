import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from contextlib import redirect_stderr

from loop_spec.readiness import check, exercise_head, _exercise_head_worker


def group_for(prompt):
    return hashlib.sha256(json.dumps(prompt, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model-00001-of-00001.safetensors").write_bytes(b"fixture-not-read-without-tensor-checks")
        self.evaluate = self.root / "eval"
        self.evaluate.mkdir()
        meta = dict(split="eval", group=group_for("held-out"), generated_tokens=8)
        (self.evaluate / "eval.pt").write_bytes(b"fixture-not-read-without-tensor-checks")
        (self.evaluate / "eval.json").write_text(json.dumps(meta))
        self.cfg = dict(model="inkling", local_dir="model", readiness={"eval_requests": 1},
                        inputs={"eval_trace_dir": str(self.evaluate)},
                        head=dict(horizon=4, train_window=2, context_window=4, epochs=1, gate_epochs=1),
                        data=dict(domains=["math"], train_per_domain=3))
        rows = [dict(prompt="head-fit", split="train")]
        for parity in (0, 1):
            prompt = next(f"fit-{i}" for i in range(100)
                          if int(hashlib.sha256((group_for(f"fit-{i}")[:24] + ".pt").encode()).hexdigest()[:8], 16) % 2 == parity)
            rows.append(dict(prompt=prompt, split="calibration"))
        self.prompts = self.root / "prompts.jsonl"
        self.write_rows(rows)

    def write_rows(self, rows):
        self.prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_checks_inputs_without_importing_or_using_torch(self):
        progress = []
        with patch.dict("sys.modules", {"torch": None}):
            result = check(self.cfg, self.root, self.prompts,
                           progress=lambda *values: progress.append(values))
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["fitting_prompt_groups"], dict(train=1, gate_train=1, gate_calibration=1))
        self.assertEqual(result["gpu_operations"], 0)
        self.assertFalse(result["tensor_checks"])
        self.assertEqual(progress, [(0, 3), (1, 3), (2, 3), (3, 3)])

    def test_missing_sharded_file_is_detected_before_model_loading(self):
        (self.root / "model" / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "missing-shard.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "weight shards"):
            check(self.cfg, self.root, self.prompts)

    def test_incomplete_evaluation_cache_is_detected(self):
        self.cfg["readiness"]["eval_requests"] = 64
        with self.assertRaisesRegex(ValueError, "Expected 64 held-out traces"):
            check(self.cfg, self.root, self.prompts)

    def test_leaked_eval_prompt_is_rejected_before_collection(self):
        rows = [json.loads(line) for line in self.prompts.read_text().splitlines()]
        rows[0]["prompt"] = "held-out"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "overlap evaluation"):
            check(self.cfg, self.root, self.prompts)

    def test_no_fitting_group_can_be_silently_empty(self):
        rows = [json.loads(line) for line in self.prompts.read_text().splitlines()]
        rows[-1]["split"] = "train"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "empty fitting group"):
            check(self.cfg, self.root, self.prompts)

    def test_synthetic_head_training_can_never_run_on_mac(self):
        with patch("loop_spec.readiness.platform.system", return_value="Darwin"):
            with self.assertRaisesRegex(RuntimeError, "server-only"):
                exercise_head()

    def test_cpu_check_runs_in_a_fresh_masked_worker_without_changing_parent(self):
        result = dict(status="passed", cuda_visible_devices="", cuda_available=False, cuda_initialized=False)
        with (
            patch("loop_spec.readiness.platform.system", return_value="Linux"),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-real-training"}, clear=True),
            patch("loop_spec.readiness.subprocess.run", return_value=Mock(returncode=0, stdout=json.dumps(result))) as run,
        ):
            self.assertEqual(exercise_head(), result)
            command = run.call_args.args[0]
            self.assertEqual(command[-1], "--exercise-head-worker")
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-real-training")

    def test_worker_rejects_visible_gpu_before_importing_torch(self):
        with (
            patch("loop_spec.readiness.platform.system", return_value="Linux"),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-visible"}, clear=True),
            patch.dict("sys.modules", {"torch": None}),
        ):
            with self.assertRaisesRegex(RuntimeError, "hidden before importing Torch"):
                _exercise_head_worker()

    def test_worker_failure_preserves_the_underlying_diagnostic(self):
        errors = io.StringIO()
        with (
            patch("loop_spec.readiness.platform.system", return_value="Linux"),
            patch("loop_spec.readiness.subprocess.run", return_value=Mock(returncode=1, stderr="worker sentinel traceback\n")),
            redirect_stderr(errors),
        ):
            with self.assertRaisesRegex(RuntimeError, "functional check failed"):
                exercise_head()
        self.assertIn("worker sentinel traceback", errors.getvalue())

    def test_worker_cannot_claim_success_with_initialized_cuda(self):
        result = dict(status="passed", cuda_visible_devices="", cuda_available=False, cuda_initialized=True)
        with (
            patch("loop_spec.readiness.platform.system", return_value="Linux"),
            patch("loop_spec.readiness.subprocess.run", return_value=Mock(returncode=0, stdout=json.dumps(result))),
        ):
            with self.assertRaisesRegex(RuntimeError, "certify GPU isolation"):
                exercise_head()


if __name__ == "__main__":
    unittest.main()
