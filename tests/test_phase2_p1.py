"""Deterministic CPU tests for saved-trace P1 replay."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from loop_spec.cli import main
from loop_spec.config import PROFILES, topology
from loop_spec.phase2 import p1_oracle_check as p1
from loop_spec.phase2.p1_predictors import RoutingPredictors


def _trace_payload(model, rid, split, accepted=2, step_idx=1):
    visits, top_k = len(topology(model)), PROFILES[model]["k"]
    routes = np.tile(np.arange(top_k), (8, visits, 1))
    routes[1:, :, 0] = np.arange(top_k, top_k + 7)[:, None]
    drafts = list(range(100, 107))
    generated = [1, *drafts[:accepted], 5, *drafts[1:2], 9]
    return {
        "request_id": rid, "domain": "math", "calib_split": split, "model": model,
        "generated_token_ids": torch.tensor(generated),
        "committed_routes": torch.tensor(routes[:len(generated)]),
        "verify_steps": [
            {"step_idx": step_idx, "accepted_len": accepted, "draft_tokens": drafts,
             "routes": torch.tensor(routes)},
            {"step_idx": step_idx + 1, "accepted_len": 1, "draft_tokens": drafts[1:2],
             "routes": torch.tensor(routes[:2])},
        ],
    }


def _probe_payload(trace, step_idx=1, ids=None, probs=None):
    anchor = trace["verify_steps"][0]["routes"][0].numpy()
    routes = np.broadcast_to(anchor, (8, *anchor.shape)).copy()
    routes[0, :, 0] = anchor.shape[-1]
    routes[2, :, 0] = anchor.shape[-1] + 1
    return {
        "request_id": trace["request_id"], "domain": trace["domain"], "step_idx": step_idx,
        "candidate_ids": list(range(100, 108)) if ids is None else ids,
        "candidate_probs": [.45, .40, .10, .02, .01, .005, .003, .002] if probs is None else probs,
        "candidate_routes": routes, "spine_routes": anchor,
    }


def _hardware(model):
    p = PROFILES[model]
    size = {str(i): 8_000_000 if model == "inkling" and i >= 20 else 4_000_000
            for i in range(p["layers"])}
    slopes = {"0": 4., "23": 8.} if model == "inkling" else {"0": 19.2}
    return {
        "bytes_per_expert_by_layer": size, "layer_slope_us_at_t8": slopes,
        "draft_overhead_us_per_step": 2500.,
        "non_moe_us_by_stage": {"core": {"1": 80., "8": 122.}},
        "moe_points": [{"layer": 0, "tokens": 8, "union": p["k"], "median_us": 100.}],
    }


def _e1():
    return {
        "ar_tpot_ms_overall": 8.868,
        "modes": {f"dspark_k{k}": {"accept_summary": {
            "mean_verify_ms": ms,
            "mean_draft_ms": 2.741,
            "mean_step_total_ms": ms + 4.,
        }} for k, ms in [(1, 9.74), (2, 10.61), (4, 11.97), (7, 13.554)]},
    }


class SavedTraceTests(unittest.TestCase):
    def test_join_cursor_target_prefix_and_continuation(self):
        payload = _trace_payload("inkling", "req", "calib")
        trace = p1.trace_from_payload(payload, "inkling")
        self.assertEqual(trace.steps[1][:4], (0, 100, 2, 100))
        self.assertEqual(trace.steps[2][:4], (3, 101, 1, 101))
        first = _probe_payload(payload)
        second = _probe_payload(payload, 2)
        probes, diagnostics = p1.join_probes([first, second], {"req": trace}, "inkling")
        self.assertEqual(probes[0].continuation, 2)
        self.assertEqual(probes[1].continuation, 0)
        self.assertTrue(probes[1].hits[1])
        self.assertEqual(diagnostics["joined_probes"], 2)
        self.assertEqual(diagnostics["top1_matches_original_draft_steps"], 1)
        self.assertEqual(diagnostics["mean_probe_trace_anchor_expert_recall"], 1.0)
        with self.assertRaisesRegex(ValueError, "Duplicate or unjoined"):
            p1.join_probes([first, first], {"req": trace}, "inkling")
        payload["generated_token_ids"][2] = 999
        with self.assertRaisesRegex(ValueError, "accepted draft prefix"):
            p1.trace_from_payload(payload, "inkling")

    def test_rejected_slot_target_and_terminal_missing_bonus(self):
        payload = _trace_payload("ifm_ouro", "req", "eval", accepted=0, step_idx=0)
        trace = p1.trace_from_payload(payload, "ifm_ouro")
        self.assertEqual(trace.steps[0][:4], (0, 5, 0, 100))
        self.assertEqual(trace.steps[1][:4], (1, 101, 1, 101))
        payload["generated_token_ids"] = torch.tensor([1, 5])
        trace = p1.trace_from_payload(payload, "ifm_ouro")
        self.assertEqual(trace.steps[1][:4], (1, 101, 1, 101))

    def test_balanced_splits_stable_across_input_order_and_labels(self):
        payloads = [_trace_payload("inkling", str(i), "calib" if i < 5 else "eval")
                    for i in range(8)]
        def get_split(rows):
            traces = {row["request_id"]: p1.trace_from_payload(row, "inkling") for row in rows}
            p1.split_requests(traces, 17)
            return {rid: t.split for rid, t in traces.items()}
        splits = get_split(payloads)
        self.assertEqual(splits, get_split(reversed(payloads)))
        self.assertEqual(sum(split == "calib" for split in splits.values()), 4)
        self.assertTrue(all(splits[str(i)] == "eval" for i in range(5, 8)))


class OracleMathTests(unittest.TestCase):
    def test_visit_weighted_cost_and_deduplicated_tree_union(self):
        routes = np.array([
            [[0, 1], [0, 1], [0, 1]],
            [[1, 2], [2, 3], [0, 1]],
            [[2, 3], [0, 3], [1, 2]],
            [[0, 0], [1, 1], [2, 2]],
        ])
        masks = p1.expert_mask(routes, 4)
        np.testing.assert_array_equal(p1.single_deltas(masks), [[1, 2, 0], [2, 1, 1], [0, 0, 1]])
        subsets = np.array([[0, 1], [0, 2], [1, 2]])
        counts = p1.tree_deltas(masks, subsets)
        np.testing.assert_array_equal(counts, [[2, 2, 1], [1, 2, 1], [2, 1, 1]])
        np.testing.assert_array_equal(counts @ [4., 4., 8.], [24, 20, 20])
        visits = topology("inkling")
        warm, sizes = p1._layer_values(_hardware("inkling"), visits)
        np.testing.assert_array_equal(warm[-6:], [4, 4, 8, 8, 8, 8])
        self.assertAlmostEqual(float(sizes[-1] / sizes[0]), 2.0)

    def test_matched_width_e1_calibration(self):
        trace = p1.trace_from_payload(_trace_payload("inkling", "cal", "calib"), "inkling")
        prefix, steps = p1._prefix_unions([trace], 128)
        self.assertEqual(steps, 1)
        np.testing.assert_array_equal(prefix[:, 0], np.arange(1, 8))
        _, sizes = p1._layer_values(_hardware("inkling"), topology("inkling"))
        fit = p1.inkling_calibration(_e1(), prefix, sizes)
        self.assertEqual(fit["weighted_extra_experts_k7_minus_k1"], 6 * (44 + 2 * 4))
        self.assertAlmostEqual(fit["e1_us_per_light_expert"], (13.554 - 9.74) * 1000 / (6 * 52))
        cold = sizes / fit["effective_bytes_per_us"]
        fixed = p1._inkling_base(fit, prefix, cold)
        self.assertAlmostEqual(fixed["chain"] + prefix[0] @ cold, 17554)
        self.assertAlmostEqual(fixed[2] + prefix[1] @ cold, 14610)
        self.assertAlmostEqual(fixed[3] + prefix[2] @ cold, (14610 + 15970) / 2)
        self.assertAlmostEqual(fixed[4] + prefix[3] @ cold, 15970)

    def test_chain_policy_probability_gap_and_expected_value(self):
        probs = np.array([[.45, .40, .12, .01, .01, .01, 0, 0],
                          [.65, .32, .03, 0, 0, 0, 0, 0]])
        costs = np.array([[130, 110, 114, 80, 100, 100, 100, 100],
                          [130, 110, 114, 120, 120, 120, 120, 120]])
        chosen = {name: row[1].tolist() for name, row in p1._chain_choices(probs, costs).items()}
        self.assertEqual(chosen["baseline_top1"], [0, 0])
        self.assertEqual(chosen["oracle_neartie_top2_0.05"], [1, 0])
        self.assertEqual(chosen["oracle_neartie_top2_0.10"], [1, 0])
        self.assertEqual(chosen["oracle_neartie_top2_0.20"], [1, 0])
        self.assertEqual(chosen["oracle_cheapest_top8"], [3, 1])
        self.assertEqual(chosen["oracle_ev_top8"], [1, 0])

    def test_tree_optimizes_all_subsets_at_fixed_width(self):
        probs = np.array([[.34, .27, .15, .12, .06, .03, .02, .01]])
        routes = np.array([[[0]], [[1]], [[2]], [[1]], [[1]], [[0]], [[0]], [[0]], [[0]]])
        masks = p1.expert_mask(routes, 3)[None]
        hits = np.array([[False, False, True, False, False, False, False, False]])
        for w, count in [(2, 28), (3, 56), (4, 70)]:
            trees = p1._trees(masks, probs, probs, hits, w)
            self.assertEqual(len(trees.subsets), count)
            np.testing.assert_array_equal(trees.subsets[0], np.arange(w))
            cost = 320 + (trees.deltas @ [90])
            pick = p1._tree_choices(trees, cost)[0]
            self.assertIn(2, trees.subsets[pick])
            self.assertTrue(trees.hits[0, pick])
            self.assertNotIn(1, trees.subsets[pick])
            self.assertEqual(cost[0, pick], 410)

    def test_bootstrap_by_request_latency_and_net_token_denominators(self):
        bootstrap = p1.RequestBootstrap(["a", "a", "b"], 23, 1500)
        result = bootstrap.compare(np.array([100, 100, 200]), np.array([80, 80, 220]),
                                   np.array([2, 2, 1]), np.array([2, 2, 2]))
        self.assertAlmostEqual(result["net_wall_clock_gain_pct"], 100 * (1 - (380 / 6) / 80))
        self.assertAlmostEqual(result["ms_per_token_before"], .080)
        self.assertAlmostEqual(result["ms_per_token_after"], 380 / 6000)
        self.assertAlmostEqual(result["max_allowable_predictor_latency_us"], 100 / 3)
        self.assertEqual(result["ci95"]["resamples"], 1500)
        self.assertEqual(result["ci95"]["unit"], "request")
        self.assertEqual(result["ci95"]["requests"], 2)
        # A resample consisting only of request a or b has gain 20% or 45%.
        self.assertAlmostEqual(result["ci95"]["low"], 20.0)
        self.assertAlmostEqual(result["ci95"]["high"], 45.0)
        loss = bootstrap.compare(np.full(3, 100), np.full(3, 125), np.ones(3), np.ones(3))
        self.assertEqual(loss["max_allowable_predictor_latency_us"], 0.0)
        self.assertEqual(loss["break_even_predictor_latency_us_signed"], -25.0)

    def test_decision_at_exact_thresholds(self):
        self.assertEqual(p1.go_nogo(2.999, 4.999), "CLOSE_INTRA_STEP_SELECTION")
        self.assertEqual(p1.go_nogo(2.999, 5.0), "KEEP_TREE_ONLY")
        self.assertEqual(p1.go_nogo(3.0, -5.0), "GO")


class PredictionTests(unittest.TestCase):
    def test_acceptance_fit_ignores_eval_outcomes_and_keeps_probability_mass(self):
        payloads = [_trace_payload("inkling", label, label) for label in ("calib", "eval")]
        traces = {row["request_id"]: p1.trace_from_payload(row, "inkling") for row in payloads}
        probes, _ = p1.join_probes([_probe_payload(row) for row in payloads], traces, "inkling")
        before = p1._acceptance_calibration(probes)
        probes[1].hits = np.zeros(8, dtype=bool)
        probes[1].continuation = 7
        self.assertEqual(before, p1._acceptance_calibration(probes))
        self.assertEqual(before["top1_chain_tokens_given_hit"], 2.0)
        self.assertEqual(before["calibration_probes"], 1)
        calibrated = p1._calibrated_probs(np.stack([p.probs for p in probes]), before["group_scales"])
        self.assertTrue(np.all(calibrated.sum(axis=1) <= 1.000001))
        self.assertTrue(np.all(calibrated >= 0))

    def test_heldout_transition_recovers_l17_flip_and_predicts_coda(self):
        visits, p = topology("inkling"), PROFILES["inkling"]
        routes = np.broadcast_to(np.arange(p["k"]), (4, len(visits), p["k"])).copy()
        dest = [29, 41, *range(42, 48)]
        routes[:, dest] += 16
        trace = p1.Trace("fit", "math", "calib", np.array([10, 10, 11, 11]), routes, {})
        predictor = RoutingPredictors([trace], visits, p["experts"], p["k"])
        with self.assertRaisesRegex(ValueError, "eval request"):
            RoutingPredictors([p1.Trace("holdout", "math", "eval", trace.generated, routes, {})],
                              visits, p["experts"], p["k"])
        # Eval input provides only shallow routing. Tail labels cannot alter predictions.
        chosen = predictor.predict_all([10, 999], routes[0], routes[:2, :18])
        np.testing.assert_array_equal(chosen["loop1_direct_copy"][1, 41], np.arange(8))
        np.testing.assert_array_equal(chosen["loop1_transition_matrix"][1, 41], np.arange(16, 24))
        np.testing.assert_array_equal(chosen["loop1_transition_matrix"][1, 42:], routes[1, 42:])
        changed = routes.copy()
        changed[1, 18:] = 99
        again = predictor.predict_all([10, 999], changed[0], changed[:2, :18])
        for name in chosen:
            np.testing.assert_array_equal(chosen[name], again[name])
        self.assertNotIn(999, predictor.token_prob)

    def test_tie_aware_mae_spearman_and_accuracy(self):
        actual = np.array([[0, 1, 2], [2, 0, 1]])
        outcome = p1.ranking_metrics(actual, np.array([[2, 1, 0], [5, 5, 5]]))
        self.assertAlmostEqual(outcome["mae"], 16 / 6)
        self.assertAlmostEqual(outcome["within_step_spearman_rho"], -1.)
        self.assertEqual(outcome["spearman_defined_steps"], 1)
        self.assertEqual(outcome["cheapest_candidate_top1_accuracy"], 0.)
        self.assertAlmostEqual(outcome["cheapest_candidate_tie_averaged_accuracy"], 1 / 6)


class OfflineCliTests(unittest.TestCase):
    def test_full_cli_writes_summary_and_progress_without_gpu_or_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {
                "stage": "phase2_p1_oracle", "model": "ifm_ouro", "seed": 2,
                "phase2_p1": {"models": {}, "inkling_e1_summary": str(root / "e1.json"),
                              "bootstrap_resamples": 1500},
            }
            (root / "e1.json").write_text(json.dumps(_e1()))
            for model in PROFILES:
                model_dir = root / model
                model_dir.mkdir()
                hw = model_dir / "hardware.json"
                hw.write_text(json.dumps(_hardware(model)))
                probes = []
                for split, accepted in (("calib", 2), ("eval", 0)):
                    for i in range(2):
                        rid = f"{split}-{i}"
                        payload = _trace_payload(model, rid, split, accepted=accepted)
                        torch.save(payload, model_dir / f"{rid}.pt")
                        ids = list(range(100, 108))
                        if split == "eval":
                            ids[1] = 5
                        probes.append(_probe_payload(payload, ids=ids))
                probe_file = root / f"{model}_probes.pt"
                torch.save(probes, probe_file)
                cfg["phase2_p1"]["models"][model] = {
                    "trace_dir": str(model_dir), "probes": str(probe_file), "hardware": str(hw),
                    "expected_requests": 4, "expected_probes": 4,
                }
            cfg_path = root / "config.json"
            cfg_path.write_text(json.dumps(cfg))
            output = root / "output"
            log = io.StringIO()
            with contextlib.redirect_stdout(log), patch(
                "loop_spec.preflight.reserve_gpu", side_effect=AssertionError("GPU used")
            ), patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA used")):
                main(["--config", str(cfg_path), "--stage", "phase2_p1_oracle",
                      "--model-dir", str(root / "missing_weights"), "--out-dir", str(output)])
            provenance = json.loads((output / "provenance.json").read_text())
            self.assertEqual(provenance["device"], "cpu")
            summary = json.loads((output / "p1_oracle_summary.json").read_text())
            self.assertEqual(summary["go_nogo_verdict"], p1.go_nogo(
                summary["chain_oracle_net_gain_pct"],
                max(summary[f"tree_w{w}_oracle_net_gain_pct"] for w in p1.WIDTHS),
            ))
            for model in PROFILES:
                result = summary["models"][model]
                self.assertEqual(result["join"]["request_ids_by_split"],
                                 {"calib": ["calib-0", "calib-1"], "eval": ["eval-0", "eval-1"]})
                self.assertEqual(len(result["regimes"]), 5)
                self.assertEqual(set(result["oracle_candidate_costs"][0]["by_region"]),
                                 {"all", "prelude", "core", "coda"})
                for regime in result["regimes"].values():
                    baseline = regime["chain"]["baseline_top1"]
                    self.assertEqual(baseline["exact"]["net_wall_clock_gain_pct"], 0.)
                    self.assertEqual(baseline["mean_exact_accepted_draft_tokens"], 1.)
                    self.assertEqual(baseline["exact_slot1_acceptance"], .5)
                    cheapest = regime["chain"]["oracle_cheapest_top8"]
                    self.assertEqual(cheapest["exact_slot1_acceptance"], .5)
                    self.assertEqual(cheapest["mean_exact_accepted_draft_tokens"], .5)
                    self.assertGreater(cheapest["mean_us_saved_per_step"], 0.)
                    self.assertEqual(cheapest["exact"]["ci95"]["requests"], 4)
                    self.assertEqual(cheapest["calibrated_expected_heldout"]["ci95"]["requests"], 2)
                    self.assertEqual(cheapest["exact"]["ci95"]["resamples"], 1500)
                    self.assertEqual(set(regime["trees"]), {"2", "3", "4"})
                if model == "inkling":
                    predictors = summary["e3_inkling"]["predictors"]
                    self.assertEqual(len(predictors), 7)
                    self.assertEqual(summary["e3_inkling"]["eval_steps"], 2)
                    self.assertEqual(set(predictors["loop1_transition_matrix"]["coda_expert_recall_l18_to_l23"]),
                                     {str(l) for l in range(18, 24)})
            msgs = [json.loads(line.removeprefix("::orx:: ")) for line in log.getvalue().splitlines()]
            plan = json.loads(Path("configs/loop_spec/phase2_p1_plan.json").read_text())["plan"][1:]
            self.assertEqual([(m["phase"], m["of"]) for m in msgs if m["step"] == 0],
                             [(row["phase"], row["of"]) for row in plan])
            xml = Path("configs/loop_spec/phase2_p1_view.xml").read_text()
            signals = ET.fromstring(f"<root>{xml}</root>").findall("signal")
            self.assertEqual(set(msgs[-1]["m"]), {signal.attrib["name"] for signal in signals})


if __name__ == "__main__":
    unittest.main()
