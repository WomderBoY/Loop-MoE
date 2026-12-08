"""CPU unit tests for Phase 2 P0-B: ZeroOverheadLoop1Probe, PreEntryBrakeController,
§17.1 Position-Fixed Gumbel-Max verification invariance under arbitrary shedding & B>1 padding,
summary aggregation, and P0-B1 / P0-B2 configs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from loop_spec.config import load as load_cfg
from loop_spec.phase2.inkling_two_stage_engine import (
    PreEntryBrakeController,
    ZeroOverheadLoop1Probe,
    summarize_p0b_results,
    train_zero_overhead_loop1_probe,
    verify_position_fixed_gumbel_exact,
)


class Phase2P0BTests(unittest.TestCase):
    def test_zero_overhead_probe_decontaminated_training_and_bucket_decision(self) -> None:
        rng = np.random.default_rng(7)
        hidden_dim = 24
        w_sig = rng.standard_normal(hidden_dim).astype(np.float32)
        w_sig /= np.linalg.norm(w_sig)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "traces"
            tdir.mkdir()
            for r in range(10):
                split = "calib" if r < 6 else "eval"
                steps = []
                for s in range(8):
                    acc = int(rng.integers(0, 8))
                    h = rng.standard_normal((8, hidden_dim)).astype(np.float32) * 0.4
                    for j in range(1, 8):
                        h[j] = h[j - 1] + (2.0 if j <= acc else -2.0) * w_sig + rng.standard_normal(hidden_dim).astype(np.float32) * 0.15
                    steps.append({"draft_k": 7, "accepted_len": acc, "h_loop1": torch.from_numpy(h.astype(np.float16))})
                torch.save({"request_id": f"r{r}", "domain": "math", "calib_split": split, "verify_steps": steps}, tdir / f"r{r}.pt")

            probe, meta = train_zero_overhead_loop1_probe(tdir, device=torch.device("cpu"), epochs=24, batch_size=32)
            self.assertGreater(meta["eval_clean_auroc"], 0.85)
            self.assertGreater(meta["eval_causal_auroc"], 0.85)

            # In-graph bucket decision works for B=1 and B=4 and outputs valid buckets in {1, 2, 4, 8}
            h_batch = torch.randn(4, 8, hidden_dim)
            kk, qb, surv = probe.decide_buckets(h_batch)
            self.assertEqual(tuple(kk.shape), (4,))
            self.assertEqual(tuple(qb.shape), (1,))
            self.assertIn(int(qb.item()), (1, 2, 4, 8))
            self.assertEqual(int(qb.item()), int(kk.max().item()) + 1)
            # Survival must be monotonically non-increasing along slots
            diffs = surv[:, 1:] - surv[:, :-1]
            self.assertTrue(bool((diffs <= 1e-6).all().item()))

    def test_section_17_1_gumbel_exact_verification_invariant_to_shedding_and_padding(self) -> None:
        # Target sequence fixed by position-keyed Gumbel-Max: y_0..y_7
        target_full = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.int64)
        # Draft matches first 4 slots (10, 20, 30, 40), fails at slot 5 (99 != 50)
        draft_full = torch.tensor([[1, 10, 20, 30, 40, 99, 60, 70]], dtype=torch.int32)

        # Un-shed q=8 commits [10, 20, 30, 40, 50] (5 tokens)
        s8, ns8, nr8 = verify_position_fixed_gumbel_exact(target_full, draft_full, max_num_sampled=8)
        self.assertEqual(int(ns8[0]), 5)
        self.assertEqual(int(nr8[0]), 3)
        self.assertEqual(s8[0, :5].tolist(), [10, 20, 30, 40, 50])

        # Shed to q_B=4 (keep_k=3): commits exact prefix [10, 20, 30, 40] (4 tokens) — ZERO divergence!
        s4, ns4, nr4 = verify_position_fixed_gumbel_exact(target_full[:, :4], draft_full[:, :4], max_num_sampled=8)
        self.assertEqual(int(ns4[0]), 4)
        self.assertEqual(int(nr4[0]), 0)
        self.assertEqual(s4[0, :4].tolist(), [10, 20, 30, 40])

        # Shed to q_B=1 (keep_k=0): commits exact [10] (1 token)
        s1, ns1, nr1 = verify_position_fixed_gumbel_exact(target_full[:, :1], draft_full[:, :1], max_num_sampled=8)
        self.assertEqual(int(ns1[0]), 1)
        self.assertEqual(int(nr1[0]), 0)
        self.assertEqual(s1[0, :1].tolist(), [10])

        # B=2 with req 0 shed to keep_k=1 (padded slots 2,3 set to -1 per §17.4 #3!), req 1 keep_k=3
        t_b2 = target_full[:, :4].repeat(2, 1)
        d_b2 = draft_full[:, :4].repeat(2, 1)
        d_b2[0, 2:] = -1  # Force-reject slots 2..3 for req 0 even though draft would have matched!
        sb2, nsb2, nrb2 = verify_position_fixed_gumbel_exact(t_b2, d_b2, max_num_sampled=8)
        self.assertEqual(int(nsb2[0]), 2)  # req 0 stops cleanly at keep_k=1 -> commits [10, 20]
        self.assertEqual(int(nrb2[0]), 2)
        self.assertEqual(sb2[0, :2].tolist(), [10, 20])
        self.assertEqual(int(nsb2[1]), 4)  # req 1 keeps all 3 drafts -> commits [10, 20, 30, 40]
        self.assertEqual(int(nrb2[1]), 0)

    def test_pre_entry_brake_controller_monotonic_on_entropy(self) -> None:
        policy = {
            "weights": [2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "bias": 0.0,
            "feature_mean": [1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "feature_std": [1.0, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "selected_threshold_from_calib": 0.5,
        }
        brake = PreEntryBrakeController(policy)
        # Sharp confident logits -> should NOT brake
        sharp = torch.zeros(1000)
        sharp[5] = 15.0
        self.assertFalse(brake.update_and_decide_skip("r0", sharp, accepted_len=None, is_prefill=True))
        # Flat high-entropy logits -> SHOULD brake
        flat = torch.zeros(1000)
        self.assertTrue(brake.update_and_decide_skip("r0", flat, accepted_len=0, is_prefill=False))

    def test_p0b_configs_and_summary(self) -> None:
        c1 = load_cfg("configs/loop_spec/phase2_p0b1_inkling.json")
        c2 = load_cfg("configs/loop_spec/phase2_p0b2_inkling.json")
        self.assertEqual(c1["stage"], "phase2_p0b_engine")
        self.assertEqual(c2["stage"], "phase2_p0b_engine")
        self.assertFalse(c1["verification_early_exit"])
        self.assertFalse(c2["verification_early_exit"])

        dummy_row = {
            "request_id": "r0", "domain": "text", "calib_split": "eval",
            "decode_ms": 500.0, "decode_tokens": 100, "decode_ms_per_tok": 5.0, "token_ids": [1, 2, 3],
        }
        dummy_row_1 = {
            "request_id": "r1", "domain": "math", "calib_split": "eval",
            "decode_ms": 400.0, "decode_tokens": 100, "decode_ms_per_tok": 4.0, "token_ids": [4, 5, 6],
        }
        dummy_ar = [{**dummy_row, "decode_ms": 900.0, "decode_ms_per_tok": 9.0}, {**dummy_row_1, "decode_ms": 900.0, "decode_ms_per_tok": 9.0}]
        dummy_k7 = [{**dummy_row, "decode_ms": 550.0, "decode_ms_per_tok": 5.5}, {**dummy_row_1, "decode_ms": 420.0, "decode_ms_per_tok": 4.2}]
        dummy_k4 = [{**dummy_row, "decode_ms": 540.0, "decode_ms_per_tok": 5.4}, {**dummy_row_1, "decode_ms": 460.0, "decode_ms_per_tok": 4.6}]
        pay_ar = {"temperature": 0.0, "gumbel_exact": False, "parity_max_diff": None, "bucket_counts": {}, "brake_rate": 0.0, "b1_rows": dummy_ar, "batch_rows": []}
        pay_k7 = {**pay_ar, "b1_rows": dummy_k7}
        pay_k4 = {**pay_ar, "b1_rows": dummy_k4}
        pay_ts = {**pay_ar, "b1_rows": [dummy_row, dummy_row_1]}
        s = summarize_p0b_results(
            {"ar_greedy": pay_ar, "dspark_k7": pay_k7, "dspark_k4": pay_k4, "mid_loop_shedding_only": pay_ts},
            ar_mode="ar_greedy",
        )
        ev = s["modes"]["mid_loop_shedding_only"]["eval_split"]
        self.assertAlmostEqual(ev["exact_req_match_rate"], 1.0)
        self.assertAlmostEqual(ev["exact_req_match_vs_k7_rate"], 1.0)
        self.assertAlmostEqual(ev["speedup_vs_ar"], 2.0)
        self.assertIsNotNone(ev["diff_vs_k7_ms_ci"])
        self.assertIsNotNone(ev["diff_vs_k4_ms_ci"])


if __name__ == "__main__":
    unittest.main()
