"""Pure-CPU unit tests for Phase 1 analysis (E1, E2, E6, E7, E8-Part2), prompts, configs, and GPU locks."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from loop_research.gpu_utils import GPUStatus
from loop_spec.config import load, topology
from loop_spec.phase1.prompts import load_phase1_prompts
from loop_spec.phase1.stats import (
    HardwareCostModel,
    analyze_e1_batch_phase_transition,
    analyze_e1_break_even,
    analyze_e2_routing_structure,
    analyze_e6_paradigm_duel,
    analyze_e7_waste_autopsy_and_shedding,
    analyze_e8_candidate_variance,
    verify_mid_loop_shedding_losslessness,
)
from loop_spec.preflight import reserve_gpu


class Phase1PromptsAndConfigsTests(unittest.TestCase):
    def test_load_phase1_prompts_balanced_three_domains(self):
        rows = load_phase1_prompts(per_domain=16)
        self.assertEqual(len(rows), 48)
        counts = {d: sum(1 for r in rows if r["domain"] == d) for d in ("math", "code", "text")}
        self.assertEqual(counts, {"math": 16, "code": 16, "text": 16})
        splits = {r["calib_split"] for r in rows}
        self.assertEqual(splits, {"calib", "eval"})

    def test_all_four_phase1_configs_validate(self):
        cfg_paths = [
            "configs/loop_spec/phase1_e1_inkling.json",
            "configs/loop_spec/phase1_trace_inkling.json",
            "configs/loop_spec/phase1_ifm_ouro.json",
            "configs/loop_spec/phase1_ifm_huginn.json",
        ]
        for p in cfg_paths:
            cfg = load(p)
            self.assertEqual(cfg["idea"], "loop_moe_spec")
            self.assertFalse(cfg["verification_early_exit"])
            self.assertGreater(cfg["gpu_wait_for_sibling_sec"], 0)


class Phase1AnalysisTests(unittest.TestCase):
    def _synthetic_topology(self):
        # Compact 1 prelude + 2 core layers x 3 loops + 1 coda = 8 visits
        return [
            {"layer": 0, "loop": 0, "stage": "prelude"},
            {"layer": 1, "loop": 0, "stage": "core"},
            {"layer": 2, "loop": 0, "stage": "core"},
            {"layer": 1, "loop": 1, "stage": "core"},
            {"layer": 2, "loop": 1, "stage": "core"},
            {"layer": 1, "loop": 2, "stage": "core"},
            {"layer": 2, "loop": 2, "stage": "core"},
            {"layer": 3, "loop": 0, "stage": "coda"},
        ]

    def _synthetic_cost_model(self):
        pts = []
        for lid in (0, 1, 2, 3):
            for tok in (1, 2, 4, 8):
                for u in (2, 4, 8, 16):
                    if u <= tok * 2 or u == 2:
                        pts.append({"layer": lid, "tokens": tok, "union": u, "median_us": 20.0 + 5.0 * u})
        return HardwareCostModel(
            moe_points=pts,
            non_moe_us_by_stage={
                "prelude": {1: 15.0, 4: 18.0, 8: 22.0},
                "core": {1: 15.0, 4: 18.0, 8: 22.0},
                "coda": {1: 15.0, 4: 18.0, 8: 22.0},
            },
            bytes_per_expert_by_layer={0: 1_000_000, 1: 1_000_000, 2: 1_000_000, 3: 1_000_000},
            draft_overhead_us_per_step=50.0,
        )

    def test_e1_break_even_and_batch_phase_transition(self):
        steps = [
            {
                "request_id": "r1",
                "domain": "math",
                "step_idx": 1,
                "draft_k": 7,
                "accepted_len": 4,
                "committed_len": 5,
                "step_verify_ms": 22.0,
                "step_draft_ms": 2.0,
                "step_total_ms": 25.0,  # 5 ms/tok vs AR 10 ms/tok -> 2.0x
                "mean_visit_union": 20.0,
                "total_visit_union": 960.0,
                "delta_visit_union_vs_spine": 576.0,
            },
            {
                "request_id": "r2",
                "domain": "text",
                "step_idx": 1,
                "draft_k": 7,
                "accepted_len": 0,
                "committed_len": 1,
                "step_verify_ms": 30.0,
                "step_draft_ms": 2.0,
                "step_total_ms": 33.0,  # 33 ms/tok vs AR 10 ms/tok -> negative speedup!
                "mean_visit_union": 30.0,
                "total_visit_union": 1440.0,
                "delta_visit_union_vs_spine": 1056.0,
            },
        ]
        res = analyze_e1_break_even(
            steps, {"math": 10.0, "text": 10.0}, ar_tpot_ms_overall=10.0, num_visits=48, seed=1
        )
        self.assertAlmostEqual(res["overall"]["negative_speedup_step_frac"], 0.5)
        self.assertAlmostEqual(res["by_domain"]["math"]["negative_speedup_step_frac"], 0.0)
        self.assertAlmostEqual(res["by_domain"]["text"]["negative_speedup_step_frac"], 1.0)
        frontier = res["hardware_break_even_frontier"]
        self.assertGreater(frontier["verify_ms_vs_delta_visit_union"]["slope"], 0.0)
        self.assertGreater(frontier["min_extra_accepted_tokens_per_avg_layer_expert"], 0.0)

        batch_rows = [
            {"batch_size": 1, "mean_spine_union": 8.0, "mean_total_union": 36.0, "mean_delta_union": 28.0, "draft_free_ride_hit_rate": 0.25, "marginal_experts_per_draft_token": 4.0},
            {"batch_size": 16, "mean_spine_union": 72.0, "mean_total_union": 116.0, "mean_delta_union": 44.0, "draft_free_ride_hit_rate": 0.72, "marginal_experts_per_draft_token": 0.4},
        ]
        b_res = analyze_e1_batch_phase_transition(batch_rows, num_experts=128)
        self.assertEqual(len(b_res["by_batch_size"]), 2)
        self.assertGreater(b_res["by_batch_size"][1]["spine_saturation_frac"], b_res["by_batch_size"][0]["spine_saturation_frac"])
        self.assertGreater(b_res["by_batch_size"][1]["draft_free_ride_hit_rate"], b_res["by_batch_size"][0]["draft_free_ride_hit_rate"])

    def test_e2_and_e6_wavefront_vs_lockstep(self):
        topo = self._synthetic_topology()
        rng = np.random.default_rng(42)
        traces = []
        for r in range(6):
            # Layer 1 stable across loops; Layer 2 shifts across loops (mimicking Inkling Layer 17!)
            routes = np.zeros((24, len(topo), 2), dtype=np.int16)
            for t in range(24):
                routes[t, 0] = [0, 1]  # prelude
                # layer 1 (visits 1, 3, 5): stable [2, 3]
                routes[t, 1] = [2, 3]
                routes[t, 3] = [2, 3]
                routes[t, 5] = [2, 3]
                # layer 2 (visits 2, 4, 6): disjoint per loop!
                routes[t, 2] = [4, 5]
                routes[t, 4] = [6, 7]
                routes[t, 6] = [8, 9]
                routes[t, 7] = [10, 11]
            # 60% acceptance rate
            flags = [bool(rng.random() < 0.6) for _ in range(24)]
            traces.append({"request_id": f"req-{r}", "domain": "math" if r % 2 == 0 else "code", "routes": routes, "accept_flags": flags})

        e2 = analyze_e2_routing_structure(traces, topo, num_experts=16, k_experts=2, seed=42, resamples=100)
        wf3 = e2["wavefront_vs_same_loop"]["3"]
        l1 = next(x for x in wf3["per_core_layer"] if x["layer"] == 1)
        l2 = next(x for x in wf3["per_core_layer"] if x["layer"] == 2)
        # Layer 1 mixed - same == 0; Layer 2 mixed (6) - same (2) == +4 -> 100% of extra share!
        self.assertAlmostEqual(l1["mixed_minus_same"]["diff"]["mean"], 0.0, places=5)
        self.assertAlmostEqual(l2["mixed_minus_same"]["diff"]["mean"], 4.0, places=5)
        self.assertAlmostEqual(l2["share_of_net_extra_experts"], 1.0, places=5)

        cm = self._synthetic_cost_model()
        e6 = analyze_e6_paradigm_duel(traces, topo, draft_budgets=(1, 2, 4), cost_model=cm, seed=42, resamples=100)
        self.assertEqual(len(e6["by_draft_budget"]), 3)
        for row in e6["by_draft_budget"]:
            self.assertGreater(row["paradigm_a_lockstep"]["expert_loads_per_tok"]["mean"], 0.0)
            self.assertGreater(row["paradigm_b_wavefront"]["expert_loads_per_tok"]["mean"], 0.0)
            self.assertGreater(row["paradigm_a_lockstep"]["modeled_total_ms_per_tok"]["mean"], 0.0)

    def test_e7_three_way_autopsy_shedding_and_losslessness(self):
        topo = self._synthetic_topology()
        steps = []
        for idx in range(20):
            # Spine uses [0, 1], accepted draft 1 uses [1, 2] (+1 useful), rejected drafts 2..3 use [3, 4], [5, 6] (+4 wasted!)
            routes = np.zeros((4, len(topo), 2), dtype=np.int16)
            routes[0, :, :] = [0, 1]
            routes[1, :, :] = [1, 2]
            routes[2, :, :] = [3, 4]
            routes[3, :, :] = [5, 6]
            ent = np.full((4, len(topo)), 0.5, dtype=np.float32)
            ent[2:, :] = 1.8  # rejected drafts have higher entropy
            steps.append(
                {
                    "request_id": f"req-{idx}",
                    "domain": "math" if idx % 2 == 0 else "text",
                    "calib_split": "calib" if idx < 10 else "eval",
                    "accepted_len": 1,
                    "routes": routes,
                    "gate_entropy": ent,
                    "gate_margin": np.full((4, len(topo)), 0.2, dtype=np.float32),
                    "draft_probs": [0.9, 0.2, 0.1],
                    "readout_by_loop": {
                        0: {"draft_prob": [0.85, 0.05, 0.02], "top1_match": [True, False, False], "draft_rank": [0, 12, 40]},
                    },
                }
            )
        e7 = analyze_e7_waste_autopsy_and_shedding(steps, topo, cut_loops=(0,), seed=42, resamples=100)
        # Extra experts = 1 useful + 4 wasted = 5 -> wasted share of extra = 4/5 = 0.80 exact!
        self.assertAlmostEqual(e7["autopsy_by_stage"]["all"]["wasted_share_of_extra"]["mean"], 0.8, places=5)
        l1_shed = e7["mid_loop_shedding"]["after_loop_1"]
        self.assertGreater(l1_shed["rejection_signal_auroc"]["readout_neg_prob"], 0.95)
        self.assertAlmostEqual(l1_shed["oracle_upper_bound"]["deep_wasted_expert_savings_rate"], 1.0)
        # Top1 mismatch rule cuts slot 2 (exact rejection boundary!) -> 0% prefix damage, 100% waste saved!
        tm_pt = l1_shed["pareto_readout_top1_mismatch"][0]
        self.assertAlmostEqual(tm_pt["accepted_prefix_damage_rate"], 0.0)
        self.assertAlmostEqual(tm_pt["deep_wasted_expert_savings_rate"], 1.0)

        # Mathematical losslessness verification (greedy T=0.0 + coupled Gumbel-Max T=0.7)
        rng = np.random.default_rng(7)
        logits_seq = [rng.normal(size=64).astype(np.float32) for _ in range(30)]
        drafts_seq = [[int(rng.integers(0, 64)) for _ in range(7)] for _ in range(30)]
        chk = verify_mid_loop_shedding_losslessness(logits_seq, drafts_seq, temperatures=(0.0, 0.7), seed=99)
        self.assertTrue(chk["all_exact_match"])

    def test_e8_part2_candidate_variance(self):
        topo = self._synthetic_topology()
        probes = []
        for idx in range(10):
            spine = np.full((len(topo), 2), [0, 1], dtype=np.int16)
            cands = np.zeros((4, len(topo), 2), dtype=np.int16)
            # Candidate 0 adds 2 experts, candidate 1 adds 0 experts (hits spine [0,1]!)
            cands[0, :, :] = [2, 3]
            cands[1, :, :] = [0, 1]
            cands[2, :, :] = [1, 4]
            cands[3, :, :] = [5, 6]
            probes.append(
                {
                    "request_id": f"req-{idx}",
                    "domain": "code",
                    "step_idx": idx,
                    "candidate_probs": [0.35, 0.30, 0.20, 0.15],
                    "candidate_routes": cands,
                    "spine_routes": spine,
                }
            )
        e8 = analyze_e8_candidate_variance(probes, topo, seed=42, resamples=100)
        core = e8["by_region"]["core"]
        self.assertAlmostEqual(core["within_step_range"]["mean"], 2.0, places=5)
        self.assertAlmostEqual(core["top1_minus_cheapest_candidate"]["mean"], 2.0, places=5)
        self.assertGreater(core["variance_decomposition"]["within_share_of_total_var"], 0.99)

    def test_benchmark_helpers_import_and_keys(self):
        # Guard against missing exports or mismatched dict keys in hw_microbench
        from loop_spec.metrics import summarize

        s = summarize([10.0, 20.0, 30.0, 40.0])
        self.assertIn("median", s)
        self.assertIn("iqr", s)
        # Inspect benchmark module AST/source to verify balanced_routes and fit_union_cost live in benchmark.py
        import ast
        from pathlib import Path

        tree = ast.parse(Path("loop_spec/benchmark.py").read_text())
        defs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"balanced_routes", "capture", "time_graphs", "fit_union_cost"} <= defs)
        # Verify no phase1 module imports balanced_routes from ..core or fit_union_cost from ..metrics
        for py in Path("loop_spec/phase1").glob("*.py"):
            src = py.read_text()
            self.assertNotIn("from ..core import balanced_routes", src)
            self.assertNotIn("from ..metrics import fit_union_cost", src)

    def test_preflight_sibling_wait_never_touches_other_users_gpu(self):
        other_user_busy = GPUStatus(0, "GPU-other", "RTX", 30000, 72000, 95, [12345])
        fake_lock = MagicMock()
        # Other user doesn't hold our GPULock -> try_acquire succeeds & immediately releases -> sibling_locked_any=False -> fail fast!
        fake_lock.try_acquire.return_value = True
        with (
            patch("loop_spec.preflight.platform.system", return_value="Linux"),
            patch("loop_research.gpu_utils.query_gpus", return_value=[other_user_busy]),
            patch("loop_research.gpu_utils.GPULock", return_value=fake_lock),
            patch("loop_spec.preflight.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(RuntimeError):
                with reserve_gpu({"gpu_wait_for_sibling_sec": 60}):
                    self.fail("must not touch another user's GPU")
            mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
