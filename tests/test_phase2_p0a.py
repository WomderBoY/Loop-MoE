"""CPU unit tests for Phase 2 P0-A: §17.6 decontamination, parent-child alignment,
Loop-1 Coda-Bypass probe architectures, causal survival Pareto, Pre-Entry Brake & config."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from loop_spec.config import load as load_cfg
from loop_spec.phase2.inkling_probe_brake import (
    Loop1CodaBypassProbe,
    evaluate_joint_two_stage_offline,
    evaluate_probe_on_split,
    fit_and_eval_pre_entry_brake,
    load_inkling_trace_dataset,
    train_probe_with_group_cv,
)


def _make_synthetic_trace_dir(root: Path, *, hidden_dim: int = 32, n_reqs: int = 12) -> tuple[Path, list[dict]]:
    rng = np.random.default_rng(12345)
    trace_dir = root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    brake_records: list[dict] = []
    domains = ("math", "code", "text")

    # True linear signal separating accepted vs first-rejected using parent+child hidden delta
    w_sig = rng.standard_normal(hidden_dim).astype(np.float32)
    w_sig /= np.linalg.norm(w_sig)

    for r_idx in range(n_reqs):
        rid = f"syn-req-{r_idx:03d}"
        dom = domains[r_idx % 3]
        split = "calib" if r_idx < n_reqs // 2 else "eval"
        verify_steps = []
        ema_fast, ema_slow, streak_zero, prev_acc = 2.0, 2.0, 0, 2

        for s_idx in range(1, 11):
            k = 7
            acc = int(rng.integers(0, k + 1))
            h = rng.standard_normal((1 + k, hidden_dim)).astype(np.float32) * 0.5
            # Inject strong aligned signal ONLY between parent j-1 and child j
            for j in range(1, k + 1):
                if j <= acc:
                    h[j] = h[j - 1] + 2.0 * w_sig + rng.standard_normal(hidden_dim).astype(np.float32) * 0.2
                else:
                    h[j] = h[j - 1] - 2.0 * w_sig + rng.standard_normal(hidden_dim).astype(np.float32) * 0.2
            routes = rng.integers(0, 128, size=(1 + k, 48, 8), dtype=np.int16)
            gate_ent = rng.uniform(1.0, 4.0, size=(1 + k, 48)).astype(np.float16)
            gate_mar = rng.uniform(0.0, 0.5, size=(1 + k, 48)).astype(np.float16)
            draft_probs = [
                float(rng.uniform(0.65, 0.98) if j <= acc else rng.uniform(0.05, 0.45))
                for j in range(1, k + 1)
            ]
            ro0 = {
                "draft_prob": [float(rng.uniform(0.05, 0.9)) for _ in range(k)],
                "top1_match": [bool(j <= acc) for j in range(1, k + 1)],
                "draft_rank": [0 if j <= acc else int(rng.integers(1, 50)) for j in range(1, k + 1)],
                "readout_entropy": [float(rng.uniform(0.5, 4.0)) for _ in range(k)],
            }
            verify_steps.append(
                {
                    "step_idx": s_idx,
                    "draft_k": k,
                    "accepted_len": acc,
                    "draft_tokens": list(range(100, 100 + k)),
                    "draft_probs": draft_probs,
                    "routes": torch.from_numpy(routes),
                    "gate_entropy": torch.from_numpy(gate_ent),
                    "gate_margin": torch.from_numpy(gate_mar),
                    "readout_by_loop": {0: ro0},
                    "h_loop1": torch.from_numpy(h.astype(np.float16)),
                }
            )
            # Correlated post-Coda entropy for Pre-Entry Brake
            ent = float(rng.uniform(2.5, 4.5) if acc == 0 else rng.uniform(0.1, 1.4))
            top1 = float(rng.uniform(0.15, 0.45) if acc == 0 else rng.uniform(0.65, 0.98))
            brake_records.append(
                {
                    "request_id": rid,
                    "domain": dom,
                    "calib_split": split,
                    "step_idx": s_idx,
                    "draft_k": k,
                    "accepted_len": acc,
                    "last_anchor_entropy": ent,
                    "last_anchor_top1_prob": top1,
                    "last_anchor_logit_margin": 0.3 if acc == 0 else 4.0,
                    "prev_acc_len": prev_acc,
                    "ema_acc_fast": ema_fast,
                    "ema_acc_slow": ema_slow,
                    "streak_zero": streak_zero,
                }
            )
            prev_acc = acc
            ema_fast = 0.5 * acc + 0.5 * ema_fast
            ema_slow = 0.2 * acc + 0.8 * ema_slow
            streak_zero = (streak_zero + 1) if acc == 0 else 0

        torch.save(
            {
                "request_id": rid,
                "domain": dom,
                "calib_split": split,
                "model": "inkling",
                "verify_steps": verify_steps,
            },
            trace_dir / f"{rid}.pt",
        )
    return trace_dir, brake_records


class Phase2P0ATests(unittest.TestCase):
    def test_section_17_6_decontamination_and_parent_child_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "traces"
            tdir.mkdir()
            # Explicit distinct marker rows in h_loop1 so parent/child indexing is verified directly!
            h = np.zeros((8, 16), dtype=np.float32)
            for row in range(8):
                h[row, row] = float(row + 1)
            step = {
                "step_idx": 1,
                "draft_k": 7,
                "accepted_len": 2,  # slots 1,2 accepted; slot 3 first rejected; slots 4..7 contaminated!
                "draft_tokens": [10, 11, 12, 13, 14, 15, 16],
                "draft_probs": [0.9, 0.8, 0.3, 0.4, 0.5, 0.6, 0.7],
                "routes": torch.zeros((8, 48, 8), dtype=torch.int16),
                "gate_entropy": torch.zeros((8, 48), dtype=torch.float16),
                "gate_margin": torch.zeros((8, 48), dtype=torch.float16),
                "readout_by_loop": {0: {"draft_prob": [0.5]*7, "top1_match": [True]*7, "draft_rank": [0]*7, "readout_entropy": [1.0]*7}},
                "h_loop1": torch.from_numpy(h.astype(np.float16)),
            }
            torch.save({"request_id": "r0", "domain": "math", "calib_split": "calib", "verify_steps": [step]}, tdir / "r0.pt")
            ds = load_inkling_trace_dataset(tdir)

            # Verify §17.6 uncontaminated mask: ONLY slots 1, 2, 3 (indices 0, 1, 2) are uncontaminated!
            np.testing.assert_array_equal(ds["uncontaminated"], np.array([True, True, True, False, False, False, False]))
            # Verify labels: slots 1, 2 accepted (1.0), slot 3..7 rejected (0.0); among uncontaminated, ONLY slot 3 is 0.0!
            np.testing.assert_array_equal(ds["y_accept"], np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            self.assertEqual(int(((ds["uncontaminated"]) & (ds["y_accept"] == 0.0)).sum()), 1)

            # Verify exact parent-child alignment: slot j (index j-1) has h_parent = h[j-1], h_child = h[j]!
            for j in range(1, 8):
                idx = j - 1
                self.assertAlmostEqual(float(ds["h_parents"][idx, j - 1]), float(j), places=3)
                self.assertAlmostEqual(float(ds["h_children"][idx, j]), float(j + 1), places=3)

    def test_all_probe_modes_train_eval_and_joint_two_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir, brake_recs = _make_synthetic_trace_dir(Path(tmp), hidden_dim=32, n_reqs=12)
            ds = load_inkling_trace_dataset(tdir)
            modes = (
                "draft_prob_only",
                "scalar_no_readout",
                "scalar_with_readout",
                "linear_pair",
                "bottleneck_parent_only",
                "bottleneck_child_only",
                "bilinear_residual",
                "bottleneck_pair_mlp",
                "bottleneck_pair_plus_readout",
            )
            trained = {}
            for m in modes:
                model, meta = train_probe_with_group_cv(
                    ds,
                    m,
                    seed=20261205,
                    device=torch.device("cpu"),
                    n_folds=3,
                    epochs=6,
                    batch_size=64,
                    wd_grid=(1e-2,),
                    rank=16,
                    mlp_hidden=32,
                )
                self.assertGreater(meta["calib_uncontaminated_slots"], 0)
                ev = evaluate_probe_on_split(model, ds, split="eval", device=torch.device("cpu"))
                self.assertGreaterEqual(ev["clean_conditional_auroc"], 0.5)
                self.assertGreaterEqual(ev["causal_prefix_all_slot_auroc"], 0.5)
                self.assertIn("op_best_tpot_bayes_bucketed", ev)
                trained[m] = model

            # Pair MLP on strong parent-child signal should achieve high held-out AUROC
            ev_pair = evaluate_probe_on_split(trained["bottleneck_pair_mlp"], ds, split="eval", device=torch.device("cpu"))
            self.assertGreater(ev_pair["clean_conditional_auroc"], 0.85)

            # Pre-entry brake & joint two-stage evaluation
            brake_pol = fit_and_eval_pre_entry_brake(brake_recs)
            self.assertGreater(brake_pol["eval_auroc_acc_zero"], 0.85)
            joint = evaluate_joint_two_stage_offline(
                trained["bottleneck_pair_mlp"],
                ds,
                brake_recs,
                brake_pol,
                stage_b_ms_by_bucket={0: 4.55, 1: 5.55, 3: 6.95, 7: 8.35},
                fixed_step_ms=2.741 + 5.20,
                device=torch.device("cpu"),
            )
            self.assertGreater(joint["matched_eval_steps"], 0)
            self.assertGreater(joint["joint_two_stage_gain_pct"], 0.0)

    def test_p0a_config_validates(self) -> None:
        cfg = load_cfg("configs/loop_spec/phase2_p0a_inkling.json")
        self.assertEqual(cfg["stage"], "phase2_p0a_probe_brake")
        self.assertEqual(cfg["model"], "inkling")
        self.assertFalse(cfg["verification_early_exit"])


if __name__ == "__main__":
    unittest.main()
