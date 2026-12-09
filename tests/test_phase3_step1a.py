"""CPU-only mathematical, metadata, orchestration and serialization tests."""
from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path
import py_compile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from loop_spec.cli import parser
from loop_spec.config import load
from loop_spec.phase2.inkling_two_stage_engine import (
    InklingTwoStageCUDAGraphController, ZeroOverheadLoop1Probe,
    STAGE_B_KEEP_BUCKETS_COARSE, STAGE_B_KEEP_BUCKETS_FINE,
    UNIFIED_CUDAGRAPH_CAPTURE_SIZES,
)
from loop_spec.phase3.inkling_step1 import (
    ALL_MODES, PHASES, build_context_length_prompts, build_llm_kwargs,
    compare_token_rows, three_way_parity, collect_ar_divergences,
    aggregate_rows, summarize_step1, headline_metrics, _diagnose_ar_margins,
    calibrate_cold_l2, _timed_rows,
)


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, **kwargs):
        return self.encode("USER:" + messages[0]["content"] + "\nASSISTANT:")


def sample_row(rid="r0", tokens=None, domain="math", **kwargs):
    return dict(request_id=rid, domain=domain, prompt_len=20,
                token_ids=[1, 2, 3] if tokens is None else tokens,
                decode_tokens=2, decode_ms=10.0, context_length=None,
                bucket_counts={1: 2, 4: 1}, **kwargs)


def compact_fixture(q_b=3):
    ctrl = InklingTwoStageCUDAGraphController.__new__(InklingTwoStageCUDAGraphController)
    ctrl.q_a = 8
    buffers = SimpleNamespace(seq_lens=torch.tensor([108], dtype=torch.int32),
                              query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
                              positions=torch.arange(100, 108), input_ids=torch.arange(10, 18),
                              is_padding=torch.zeros(8, dtype=torch.bool))
    ctrl.runner = SimpleNamespace(input_buffers=buffers)
    ctrl._const_qsl = {(1, q_b): torch.tensor([0, q_b], dtype=torch.int32)}
    ctrl._const_qsl_np = {(1, q_b): np.array([0, q_b], dtype=np.int32)}
    ctrl._const_scheduled_np = {(1, q_b): np.array([q_b], dtype=np.int32)}
    ctrl._const_drafts_np = {(1, q_b): np.array([q_b - 1], dtype=np.int32)}
    ctrl._const_logits_idx = {(1, q_b): torch.arange(q_b)}
    ctrl._const_local_pos = {(1, q_b): torch.arange(q_b, dtype=torch.int32)}
    # No carry/sb/sconv/slot-map attributes: the B=1 path MUST NOT access them.
    values = dict(has_prefill=False, num_reqs=1, num_scheduled_tokens=np.array([8], dtype=np.int32),
                  num_tokens=8, num_tokens_after_padding=8, num_draft_tokens=7,
                  num_draft_tokens_per_req=np.array([7], dtype=np.int32),
                  query_start_loc=buffers.query_start_loc, query_start_loc_np=np.array([0, 8], dtype=np.int32),
                  seq_lens=buffers.seq_lens, seq_lens_cpu_upper_bound=torch.tensor([108], dtype=torch.int32),
                  input_ids=buffers.input_ids, positions=buffers.positions, is_padding=buffers.is_padding,
                  logits_indices=torch.arange(8), cu_num_logits=buffers.query_start_loc,
                  cu_num_logits_np=np.array([0, 8], dtype=np.int32), idx_mapping=torch.tensor([9], dtype=torch.int32),
                  expanded_idx_mapping=torch.full((8,), 9, dtype=torch.int32),
                  expanded_local_pos=torch.arange(8, dtype=torch.int32), max_query_len=8)
    batch = dataclasses.make_dataclass("Batch", [(k, object) for k in values])(**values)
    return ctrl, batch


class ProbeTests(unittest.TestCase):
    def test_generalized_bayes_matches_brute_force(self):
        for k, buckets in ((7, STAGE_B_KEEP_BUCKETS_FINE), (7, STAGE_B_KEEP_BUCKETS_COARSE), (4, (0, 1, 2, 3, 4))):
            probe = ZeroOverheadLoop1Probe(5, k, buckets)
            # Different rows deliberately require different buckets.
            logits = torch.tensor([[12.0] * k, [-12.0] * k, [2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0][:k]])
            costs = {j: 2.0 + j * 0.6 for j in buckets}
            probe.set_bucket_costs(3.0, costs)
            with patch.object(probe, "forward_slot_logits", return_value=logits):
                keep, qb, survival = probe.decide_buckets(torch.empty(3, k + 1, 5))
            expect = []
            for row in survival:
                objectives = [(3.0 + costs[j]) / (1.0 + sum(float(row[s]) for s in range(j))) for j in buckets]
                expect.append(buckets[min(range(len(buckets)), key=lambda i: objectives[i])])
            self.assertEqual(keep.tolist(), expect)
            self.assertEqual(qb.item(), max(expect) + 1)
            self.assertEqual(tuple(survival.shape), (3, k))
            torch.testing.assert_close(probe.bucket_step_cost_ms, torch.tensor([3.0 + costs[j] for j in buckets]))

    def test_survival_quantization_matches_brute_force(self):
        for k, buckets in ((7, STAGE_B_KEEP_BUCKETS_FINE), (7, STAGE_B_KEEP_BUCKETS_COARSE), (4, (0, 1, 2, 3, 4))):
            probe = ZeroOverheadLoop1Probe(4, k, buckets)
            probe.policy_mode = "survival_threshold"
            for threshold in (0.0, 0.2, 0.5, 1.0):
                probe.survival_threshold.fill_(threshold)
                torch.manual_seed(42)
                logits = torch.randn(32, k)
                with patch.object(probe, "forward_slot_logits", return_value=logits):
                    keep, qb, surv = probe.decide_buckets(torch.empty(32, k + 1, 4))
                expect = [min(j for j in buckets if j >= sum(float(p) >= threshold for p in row)) for row in surv]
                self.assertEqual(keep.tolist(), expect)
                self.assertEqual(qb.item(), max(expect) + 1)

    def test_real_probe_k4_forward(self):
        probe = ZeroOverheadLoop1Probe(8, 4)
        self.assertEqual(probe.bucket_keep_k.tolist(), [0, 1, 2, 3, 4])
        keep, qb, survival = probe.decide_buckets(torch.randn(3, 5, 8))
        self.assertTrue(all(0 <= k <= 4 for k in keep.tolist()))
        self.assertEqual(tuple(survival.shape), (3, 4))
        self.assertEqual(int(qb), int(keep.max()) + 1)

    def test_bad_buckets_fail_early(self):
        for buckets in ((1, 3, 7), (0, 3, 3, 7), (0, 7, 3), (0, 1, 4)):
            with self.assertRaises(ValueError):
                ZeroOverheadLoop1Probe(4, 7, buckets)

    def test_no_python_bucket_loop_in_decision(self):
        import inspect
        tree = ast.parse(__import__("textwrap").dedent(inspect.getsource(ZeroOverheadLoop1Probe.decide_buckets)))
        self.assertFalse(any(isinstance(x, (ast.For, ast.While, ast.ListComp)) for x in ast.walk(tree)))


class CompactTests(unittest.TestCase):
    def test_b1_zero_copy_all_seven_buckets_and_rollback(self):
        for keep in STAGE_B_KEEP_BUCKETS_FINE:
            q = keep + 1
            ctrl, orig = compact_fixture(q)
            ids_before, pos_before = orig.input_ids.clone(), orig.positions.clone()
            result = ctrl._build_compact_input_batch(orig, 1, q, [keep])
            self.assertEqual(result.seq_lens.item(), 100 + q)
            self.assertEqual(result.seq_lens_cpu_upper_bound.item(), 100 + q)
            self.assertEqual(orig.seq_lens_cpu_upper_bound.item(), 108)
            self.assertEqual(result.query_start_loc.tolist(), [0, q])
            self.assertIs(result.num_scheduled_tokens, ctrl._const_scheduled_np[(1, q)])
            self.assertIs(result.query_start_loc_np, ctrl._const_qsl_np[(1, q)])
            self.assertEqual(result.num_draft_tokens, keep)
            self.assertEqual(result.input_ids.data_ptr(), orig.input_ids.data_ptr())
            self.assertEqual(result.positions.data_ptr(), orig.positions.data_ptr())
            self.assertEqual(result.expanded_idx_mapping.data_ptr(), orig.expanded_idx_mapping.data_ptr())
            self.assertEqual(result.expanded_local_pos.tolist(), list(range(q)))
            torch.testing.assert_close(orig.input_ids, ids_before)
            torch.testing.assert_close(orig.positions, pos_before)
            self.assertEqual(result.num_tokens, q)
            for sampled in range(1, q + 1):
                rejected = q - sampled
                self.assertEqual((8 - q) + rejected, 8 - sampled)
                self.assertEqual(int(result.seq_lens.item()) - rejected, 100 + sampled)

    def test_b1_rejects_padded_bucket(self):
        ctrl, orig = compact_fixture(4)
        with self.assertRaises(AssertionError):
            ctrl._build_compact_input_batch(orig, 1, 4, [1])

    def test_decode_hook_defers_until_execute_state_and_mixed_prefill_bypasses(self):
        from collections import namedtuple
        for mixed in (True, False):
            ctrl, batch = compact_fixture(3)
            ctrl.mode, ctrl.enable_shedding = "mid_loop_shedding_only", True
            ctrl._has_aux = False
            ctrl._out_hidden = torch.zeros(8, 2)
            ctrl._sync_pack_cpu = torch.tensor([3, 2], dtype=torch.int32)
            ctrl._sync_pack_gpu = ctrl._sync_pack_cpu.clone()
            ctrl.q_b_buckets, ctrl.bucket_counts = (1, 2, 3, 4, 5, 6, 8), {q: 0 for q in (1, 2, 3, 4, 5, 6, 8)}
            ctrl.shed_steps_total, ctrl.pending_ttft_arm = 0, False
            counts = dict(a=0, b=0, native=0)
            def inc(key):
                counts[key] += 1
            ctrl.stage_a_graphs = {(1, 8): SimpleNamespace(replay=lambda: inc("a"))}
            ctrl.stage_b_graphs = {(1, 3): SimpleNamespace(replay=lambda: inc("b"))}
            desc = SimpleNamespace(num_reqs=1, uniform_token_count=8)
            runner = ctrl.runner
            runner.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda d: inc("native"))
            state_cls = namedtuple("State", "input_batch hidden_states aux_hidden_states")
            def execute(scheduler):
                runner.cudagraph_manager.run_fullgraph(desc)
                runner.execute_model_state = state_cls(batch, torch.zeros(8, 2), None)
            runner.execute_model = execute
            runner.sample_tokens = lambda grammar: runner.execute_model_state.input_batch.num_tokens
            ctrl._install_hooks()
            scheduler = SimpleNamespace(num_scheduled_tokens={"r0": 8},
                                        scheduled_spec_decode_tokens={"r0": [1] * 7},
                                        scheduled_new_reqs=[object()] if mixed else [])
            runner.execute_model(scheduler)
            if mixed:
                self.assertEqual(counts, dict(a=0, b=0, native=1))
                self.assertEqual(runner.sample_tokens(None), 8)
            else:
                self.assertEqual(counts, dict(a=1, b=1, native=0))
                self.assertEqual(runner.sample_tokens(None), 3)
                self.assertEqual(runner.execute_model_state.hidden_states.shape[0], 3)
                self.assertEqual(ctrl.bucket_counts[3], 1)


class ParityTests(unittest.TestCase):
    def test_divergence_autopsy_substitution_and_length(self):
        ar = [sample_row(), sample_row("r1", [4, 5], "code")]
        other = [sample_row(tokens=[1, 9, 3]), sample_row("r1", [4, 5, 6], "code")]
        result = compare_token_rows(ar, other)
        self.assertEqual(result["exact_prompt_match_rate"], 0.0)
        self.assertAlmostEqual(result["exact_token_match_rate"], 4 / 6)
        self.assertEqual(result["divergence_autopsy"][0], dict(request_id="r0", domain="math", prompt_len=20,
                        first_mismatch_pos=1, token_ar=2, token_other=9, ar_len=3, other_len=3))
        self.assertIsNone(result["divergence_autopsy"][1]["token_ar"])

    def test_parity_never_silently_intersects_requests(self):
        with self.assertRaises(ValueError):
            compare_token_rows([sample_row()], [])
        with self.assertRaises(ValueError):
            compare_token_rows([sample_row(), sample_row()], [sample_row()])

    def test_three_way_exact_and_independent_failure(self):
        rows = {m: [sample_row()] for m in ALL_MODES if not m.endswith("_gumbel")}
        rows["ar"] = [sample_row(tokens=[1, 8, 3])]
        parity = three_way_parity(rows)
        self.assertEqual(parity["mid_loop_shedding_fine7_vs_k7"]["exact_prompt_match_rate"], 1.0)
        self.assertEqual(parity["k7_vs_ar"]["exact_prompt_match_rate"], 0.0)
        self.assertEqual(parity["k4_vs_ar"]["exact_prompt_match_rate"], 0.0)

    def test_full_summary_all_regimes_and_context(self):
        payloads = {}
        for m in ALL_MODES:
            prefix = "gumbel" if m.endswith("_gumbel") else "greedy"
            payloads[m] = dict(mode=m, regimes={prefix + "_eos": [sample_row()], prefix + "_fixed": [sample_row()]},
                               context_rows=[] if prefix == "gumbel" else [{**sample_row(), "context_length": 4096}])
        payloads["ar"]["regimes"]["greedy_eos"] = [sample_row(tokens=[1, 8, 3])]
        divs = collect_ar_divergences(payloads["ar"], list(payloads.values()))
        self.assertEqual(len(divs), 1)  # same prefix diagnostic shared by all comparisons
        payloads["ar"]["margin_diagnostics"] = [{**divs[0], "top1_top2_logit_margin": 0.001,
                                                 "margin_method": "untimed_teacher_forced_prefill_logprobs5"}]
        summary = summarize_step1(payloads)
        self.assertEqual(set(summary["regimes"]), {"greedy_eos", "greedy_fixed", "gumbel_eos", "gumbel_fixed"})
        self.assertEqual(len(summary["divergence_autopsy"]), 4)
        self.assertEqual(summary["divergence_autopsy"][0]["top1_top2_logit_margin"], 0.001)
        self.assertEqual(summary["context_lengths"]["4096"]["modes"]["mid_loop_shedding_fine7"]["gain_vs_k4_pct"], 0.0)
        self.assertEqual(headline_metrics(summary)["ctx4096_parity_ours_vs_k7"], 1.0)
        self.assertEqual(headline_metrics(summary)["gumbel_parity_ours_vs_k7"], 1.0)
        json.dumps(summary, allow_nan=False)

    def test_zero_decode_tokens_no_fabricated_tpot(self):
        result = aggregate_rows([{**sample_row(), "decode_tokens": 0}])
        self.assertIsNone(result["decode_ms_per_tok"])

    def test_untimed_margin_replays_original_ar_path_seed_and_logprobs5(self):
        import sys
        calls = []
        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        runner = SimpleNamespace(model_state=SimpleNamespace(compute_sample_logits=lambda h: torch.tensor([[1.0, 1.5]])))
        def generate(prompts, sp, use_tqdm):
            calls.append((prompts, sp))
            for _ in range(3):
                runner.model_state.compute_sample_logits(None)
            lp = {4: SimpleNamespace(logprob=-0.2), 5: SimpleNamespace(logprob=-0.7)}
            return [SimpleNamespace(outputs=[SimpleNamespace(logprobs=[lp] * 3, token_ids=[1, 2, 3])])]
        reqs = [dict(regime="greedy_eos", request_id="r0", first_mismatch_pos=2)] * 15
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SamplingParams)}):
            result = _diagnose_ar_margins(SimpleNamespace(generate=generate),
                    [{**sample_row(), "regime": "greedy_eos", "ignore_eos": False, "seed": 73}],
                    {"r0": {"prompt_token_ids": [10, 11]}}, reqs, 8, runner=runner)
        self.assertEqual(len(result), 10)
        self.assertEqual(calls[0][0][0]["prompt_token_ids"], [10, 11])
        self.assertEqual(calls[0][1].seed, 73)
        self.assertFalse(calls[0][1].ignore_eos)
        self.assertEqual(calls[0][1].logprobs, 5)
        self.assertEqual(calls[0][1].max_tokens, 3)
        self.assertTrue(result[0]["replay_matches_timed_ar_prefix"])
        self.assertAlmostEqual(result[0]["top1_top2_logit_margin"], 0.5)


class CalibrationAndTimingTests(unittest.TestCase):
    def test_live_calibration_flush_is_outside_every_timing_interval(self):
        ops = []
        current = [0.0]
        class Event:
            def __init__(self, **kwargs):
                pass
            def record(self):
                ops.append("event")
            def synchronize(self):
                pass
            def elapsed_time(self, other):
                return current[0]
        def graph(cost):
            def replay():
                current[0] = cost
                ops.append("replay")
            return SimpleNamespace(replay=replay)
        calls = []
        ctrl = SimpleNamespace(device="cpu", q_a=8, q_b_buckets=(1, 2, 3, 4, 5, 6, 8),
                               stage_a_graphs={(1, 8): graph(4.0)},
                               stage_b_graphs={(1, q): graph(6.0 + q * 0.2) for q in (1, 2, 3, 4, 5, 6, 8)},
                               probe=SimpleNamespace(set_bucket_costs=lambda fixed, costs: calls.append((fixed, costs))),
                               runner=SimpleNamespace(input_buffers=SimpleNamespace(query_start_loc=torch.zeros(2, dtype=torch.int32),
                                                                                  seq_lens=torch.zeros(1, dtype=torch.int32))),
                               _const_qsl={(1, q): torch.tensor([0, q]) for q in (1, 2, 3, 4, 5, 6, 8)})
        flush = SimpleNamespace(zero_=lambda: ops.append("flush"))
        with patch("torch.empty", return_value=flush) as allocation, patch("torch.cuda.Event", Event), patch("torch.cuda.synchronize"):
            result = calibrate_cold_l2(ctrl)
        allocation.assert_called_once_with(256 * 1024 * 1024, dtype=torch.uint8, device="cpu")
        self.assertEqual(ops, ["flush", "event", "replay", "event"] * (18 * 8))
        self.assertAlmostEqual(calls[0][0], 6.74)
        self.assertEqual(set(calls[0][1]), set(STAGE_B_KEEP_BUCKETS_FINE))
        self.assertEqual(result["stage_a_ms"], 4.0)
        self.assertEqual(len(result["stage_a"]["samples_ms"]), 15)
        self.assertEqual(ctrl.runner.input_buffers.query_start_loc.tolist(), [0, 8])

    def test_timed_modes_have_identical_seeds_and_no_logprobs(self):
        import sys
        calls = []
        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        class Event:
            def __init__(self, **kwargs):
                pass
            def record(self):
                pass
            def synchronize(self):
                pass
            def elapsed_time(self, other):
                return 20.0 if other is not ctrl.ev_ttft else 5.0
        ctrl = SimpleNamespace(bucket_counts={1: 0})
        def generate(prompts, sp, use_tqdm):
            calls.append(sp)
            ctrl.ev_ttft = Event()
            ctrl.bucket_counts[1] += 1
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3, 4])])]
        rows = [dict(id="a", domain="math", prompt_token_ids=[2, 3]),
                dict(id="b", domain="code", prompt_token_ids=[3, 4])]
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SamplingParams)}), patch("torch.cuda.Event", Event), patch("torch.cuda.synchronize"):
            for fixed in (False, True):
                output = _timed_rows(SimpleNamespace(generate=generate), ctrl, rows,
                                     temperature=0.6, ignore_eos=fixed, seed=19, max_tokens=128)
                self.assertEqual([r["seed"] for r in output], [19, 36])
                self.assertEqual([r["decode_ms_per_tok"] for r in output], [5.0, 5.0])
                self.assertEqual([r["bucket_counts"][1] for r in output], [1, 1])
        self.assertEqual([sp.seed for sp in calls], [19, 36, 19, 36])
        self.assertTrue(all(sp.logprobs is None for sp in calls))


class ContextTests(unittest.TestCase):
    def fixture(self):
        calib = [dict(id="c0", domain="text", calib_split="calib", prompt="background corpus alpha"),
                 dict(id="c1", domain="code", calib_split="calib", prompt="background corpus beta")]
        evaluation = [dict(id=f"{d}{i}", domain=d, calib_split="eval", prompt=f"Question {d}{i}?")
                      for d in ("math", "code", "text") for i in range(2)]
        return calib, evaluation

    def test_exact_lengths_balanced_questions_clean_tail_and_calib_only_prefix(self):
        calib, evaluation = self.fixture()
        tokenizer = CharTokenizer()
        rows = build_context_length_prompts(calib, evaluation, tokenizer, vocab_size=256)
        self.assertEqual(len(rows), 24)
        for r in rows:
            self.assertEqual(len(r["prompt_token_ids"]), r["context_length"])
            tail = tokenizer.apply_chat_template([{"content": r["prompt"]}])
            self.assertEqual(r["prompt_token_ids"][-len(tail):], tail)
            self.assertTrue(set(r["background_source_ids"]) <= {"c0", "c1"})
            prefix = ''.join(map(chr, r["prompt_token_ids"][:r["prefix_length"]]))
            self.assertFalse(any(q["prompt"] in prefix for q in evaluation))
        for length in (256, 1024, 2048, 4096):
            self.assertEqual(sorted(r["domain"] for r in rows if r["context_length"] == length),
                             ["code", "code", "math", "math", "text", "text"])
        self.assertEqual(rows, build_context_length_prompts(calib, evaluation, tokenizer, vocab_size=256))

    def test_wrong_split_and_overlap_are_rejected(self):
        calib, evaluation = self.fixture()
        with self.assertRaises(ValueError):
            build_context_length_prompts(evaluation, evaluation, CharTokenizer())
        with self.assertRaises(ValueError):
            build_context_length_prompts([{**calib[0], "id": evaluation[0]["id"]}], evaluation, CharTokenizer())
        with self.assertRaises(ValueError):
            build_context_length_prompts([{**calib[0], "prompt": evaluation[0]["prompt"]}], evaluation, CharTokenizer())

    def test_oversized_questions_fail_without_tail_truncation(self):
        calib, evaluation = self.fixture()
        evaluation[0]["prompt"] = "Q" * 300
        with self.assertRaises(ValueError):
            build_context_length_prompts(calib, evaluation, CharTokenizer())


class ConfigTests(unittest.TestCase):
    def test_shared_capture_native_defaults_and_exact_spec_configs(self):
        cfg = load("configs/loop_spec/phase3_step1a_inkling.json")
        active = load("configs/experiment.json")
        active_config = {"phase3_step1a_inkling": "configs/loop_spec/phase3_step1a_inkling.json",
                         "phase3_step1b_ragged": "configs/loop_spec/phase3_step1b_ragged.json"}
        self.assertEqual(active, load(active_config[active["stage"]]))
        for mode in ALL_MODES:
            kwargs = build_llm_kwargs(mode, cfg, Path("model"))
            self.assertEqual(kwargs["compilation_config"]["cudagraph_capture_sizes"], UNIFIED_CUDAGRAPH_CAPTURE_SIZES)
            self.assertEqual(kwargs["gpu_memory_utilization"], 0.78)
            self.assertEqual(kwargs["max_model_len"], 4608)
            self.assertTrue(kwargs["enable_chunked_prefill"])
            self.assertTrue(kwargs["async_scheduling"])
            if mode.startswith("ar"):
                self.assertIsNone(kwargs["speculative_config"])
            elif mode == "dspark_k4":
                self.assertEqual(kwargs["speculative_config"], dict(method="dspark", num_speculative_tokens=7,
                                 num_speculative_tokens_per_batch_size=[[1, 16, 4]]))
            else:
                self.assertEqual(kwargs["speculative_config"], dict(method="dspark", num_speculative_tokens=7))
        cfg["phase3_step1a"]["async_scheduling"] = False
        self.assertFalse(build_llm_kwargs("ar", cfg, Path("m"))["async_scheduling"])

    def test_cli_plan_view_and_all_modified_python_compile(self):
        self.assertEqual(parser().parse_args(["--stage", "phase3_step1a_inkling"]).stage, "phase3_step1a_inkling")
        plan = json.loads(Path("configs/loop_spec/phase3_step1a_plan.json").read_text())
        self.assertEqual(tuple(p["phase"] for p in plan["plan"]), PHASES)
        self.assertEqual(plan["plan"][2]["of"], len(ALL_MODES))
        # View DSL is an XML fragment, as in all existing project views.
        root = ET.fromstring("<root>" + Path("configs/loop_spec/phase3_step1a_view.xml").read_text() + "</root>")
        signals = {e.attrib["name"] for e in root.findall("signal")}
        self.assertTrue({"ar_eos_ms", "dspark_k7_eos_ms", "fine7_eos_ms", "fine7_gain_vs_k7_pct",
                         "parity_ours_vs_k7_eos", "parity_k7_vs_ar_eos", "gumbel_parity_ours_vs_k7", "ctx4096_gain_vs_k7_pct"} <= signals)
        for e in root.findall(".//stats"):
            self.assertTrue(set(e.attrib["of"].split()) <= signals)
        with tempfile.TemporaryDirectory() as tmp:
            for idx, path in enumerate(("loop_spec/cli.py", "loop_spec/phase2/inkling_two_stage_engine.py",
                                        "loop_spec/phase3/__init__.py", "loop_spec/phase3/inkling_step1.py",
                                        "tests/test_phase3_step1a.py")):
                py_compile.compile(path, cfile=str(Path(tmp) / f"{idx}.pyc"), doraise=True)


if __name__ == "__main__":
    unittest.main()
