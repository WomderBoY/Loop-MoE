import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from loop_spec.readiness import check, exercise_head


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


if __name__ == "__main__":
    unittest.main()
