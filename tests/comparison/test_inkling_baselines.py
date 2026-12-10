"""Pure Python scheduling tests. No weights, torch, CUDA, or local inference.

Point LOOP_COMPARE_UPSTREAM at the pinned source snapshots. The WaveFront
control-flow test supplies a minimal tensor/torch *test double*, so it verifies
logical scheduling only; it makes no numerical backend correctness claim.
"""
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from loop_spec.comparison import inkling_baselines as baseline

ROOT = Path(os.environ.get("LOOP_COMPARE_UPSTREAM", "/tmp/inkling-upstream-audit"))


class Scalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value


class ToyLogits:
    def __init__(self, token): self.token = token
    def dim(self): return 1
    def argmax(self, **kwargs): return Scalar(self.token)


class ToyTensor:
    device = types.SimpleNamespace(type="cpu")
    def __init__(self, ids): self.ids = ids
    def dim(self): return 1
    def unsqueeze(self, dim): return self
    def flatten(self): return self
    def tolist(self): return self.ids


class Oracle:
    total_depth = 3
    device = types.SimpleNamespace(type="cpu")
    def __init__(self, case="reject"): self.case = case
    def predict(self, prefix, depth):
        gold = (sum(prefix) + len(prefix)) % 11
        # q1 deliberately wrong; q2 agrees with final to exercise retained q2.
        return gold if self.case == "accept" or depth > 1 else (gold + 1) % 11
    def logits(self, prefix, depth): return ToyLogits(self.predict(prefix, depth))


class DepthOverrideTests(unittest.TestCase):
    def test_readonly_property_and_exception_restore(self):
        class Config:
            loop_num_passes = None
            @property
            def num_loop_passes(self):
                return 3 if self.loop_num_passes is None else self.loop_num_passes
        config = Config()
        with baseline.temporary_loop_depth(config, 1):
            self.assertEqual(config.num_loop_passes, 1)
        self.assertIsNone(config.loop_num_passes)
        with self.assertRaisesRegex(ValueError, "forward failure"):
            with baseline.temporary_loop_depth(config, 2):
                raise ValueError("forward failure")
        self.assertIsNone(config.loop_num_passes)
        self.assertEqual(config.num_loop_passes, 3)


class SchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ROOT.exists():
            raise unittest.SkipTest("Set LOOP_COMPARE_UPSTREAM to pinned source snapshots")
        cls.pipeline = baseline.load_loopspec(ROOT)

    def test_source_fingerprints(self):
        self.assertFalse(baseline.verify_sources(ROOT)["formal_speed_eligible"])

    def test_depth_constraints(self):
        with self.assertRaises(ValueError): self.pipeline.PipelineSchedule(3, 2)
        with self.assertRaises(ValueError): self.pipeline.PipelineSchedule(3, 1, 3)
        self.assertEqual(self.pipeline.PipelineSchedule(3, 1, 2).second_stage, 1)

    def test_loopspec_all_accept_and_reject_match_ar(self):
        for case in ("accept", "reject"):
            for second in (None, 2):
                oracle = Oracle(case)
                reference = baseline.generate_reference("ar", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=20)
                row = baseline.generate_reference("loopspec", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=20, second_step=second)
                self.assertEqual(row["token_ids"], reference["token_ids"])
                self.assertFalse(row["formal_speed_eligible"])
                if case == "reject" and second == 2:
                    self.assertGreater(row["trace"]["q2_acceptances"], 0)
                if case == "reject" and second is None:
                    self.assertGreater(row["trace"]["rejections"], 0)

    def test_eos_and_budget(self):
        oracle = Oracle()
        expected = baseline.generate_reference("ar", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=12)["token_ids"]
        for budget in (1, 2, 7):
            row = baseline.generate_reference("loopspec", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=budget)
            self.assertEqual(row["token_ids"], expected[:budget])
        for eos in (expected[0], expected[3]):
            row = baseline.generate_reference("loopspec", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=12, eos_token_id=eos)
            self.assertEqual(row["token_ids"], expected[:expected.index(eos) + 1])

    def test_wavefront_official_control_flow(self):
        torch_double = types.ModuleType("torch")
        torch_double.no_grad = lambda: lambda fn: fn
        torch_double.tensor = lambda ids, **kwargs: ToyTensor(ids)
        with patch.dict(sys.modules, {"torch": torch_double}):
            for case in ("accept", "reject"):
                for depth in (1, 2):
                    oracle = Oracle(case)
                    ar = baseline.generate_reference("ar", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=20)
                    row = baseline.generate_reference("wavefront", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=20, draft_depth=depth)
                    self.assertEqual(row["token_ids"], ar["token_ids"])
                    if case == "reject" and depth == 1:
                        self.assertGreater(row["trace"]["rejections"], 0)
                    eos = ar["token_ids"][3]
                    stopped = baseline.generate_reference("wavefront", oracle, [2, 5], upstream_root=ROOT, max_new_tokens=20, draft_depth=depth, eos_token_id=eos)
                    self.assertEqual(stopped["token_ids"], ar["token_ids"][:ar["token_ids"].index(eos) + 1])


if __name__ == "__main__": unittest.main()
