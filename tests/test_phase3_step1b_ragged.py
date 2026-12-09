"""CPU checks for bounded ragged layouts, exact policy math and sampling contracts."""
from __future__ import annotations

import dataclasses
import inspect
import itertools
import json
from pathlib import Path
import py_compile
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from loop_spec.cli import parser
from loop_spec.config import load
from loop_spec.phase2.inkling_two_stage_engine import install_coupled_gumbel_dspark
from loop_spec.phase3.ragged_engine import (
    RAGGED_TOKEN_BUCKETS, MarginalRaggedProbe, RaggedTwoStageController,
    fit_marginal_cost, make_ragged_layout, exact_bucket_costs, select_ragged_keep_vector,
    populate_diverse_stage_b,
    _stable_survival_ranks,
)
from loop_spec.phase3.inkling_step1_ragged import (
    MODES, PHASES, balanced_eval_prompts, ragged_llm_kwargs,
    summarize_ragged, compact_log_summary, ragged_headlines, run_ragged_worker,
    _timed_batch, aggregate_batches,
    load_ragged_probe,
)
from loop_spec.phase3.inkling_step1 import UNIFIED_CUDAGRAPH_CAPTURE_SIZES


def controller_fixture(b=4, q_a=5):
    ctrl = RaggedTwoStageController.__new__(RaggedTwoStageController)
    ctrl.q_a, ctrl.capture_batch_sizes = q_a, (b,)
    ctrl._max_b, ctrl._max_t, ctrl.hidden_dim, ctrl.device = b, b * q_a, 3, torch.device("cpu")
    ctrl.uniform_ablation = False
    ctrl.collect_warmup_moments = False
    ctrl.warmup_carry_moments = {}
    ctrl.zero_copy_full_counts = {}
    ctrl.ragged_bucket_counts, ctrl.bucket_counts, ctrl.native_fallback_counts = {}, {}, {}
    ctrl.shed_steps_total, ctrl.pending_ttft_arm = 0, False
    t = b * q_a
    buffers = SimpleNamespace(positions=torch.arange(t, dtype=torch.int64) + 40,
        input_ids=torch.arange(t, dtype=torch.int32) + 100,
        seq_lens=torch.arange(b, dtype=torch.int32) * 100 + 105,
        query_start_loc=torch.arange(b + 1, dtype=torch.int32) * q_a,
        is_padding=torch.zeros(t, dtype=torch.bool))
    slots = torch.arange(t, dtype=torch.int64)[None, :].repeat(2, 1)
    slots[1] += 1000
    ctrl.runner = SimpleNamespace(input_buffers=buffers, block_tables=SimpleNamespace(slot_mappings=slots))
    conv = SimpleNamespace(seq_idx_buffer=torch.repeat_interleave(torch.arange(b), q_a).to(torch.int32),
                           query_start_buffer=torch.repeat_interleave(torch.arange(b) * q_a, q_a).to(torch.int32))
    ctrl._sconv_builders = [conv]
    ctrl._carry_stack_0 = torch.arange(t * 3, dtype=torch.float32).view(t, 3)
    ctrl._carry_prelude_partial = ctrl._carry_stack_0 + 100
    ctrl._carry_prelude_dests = torch.stack([ctrl._carry_stack_0 + 200, ctrl._carry_stack_0 + 300])
    ctrl._carry_bank = ctrl._carry_prelude_dests + 500
    ctrl._carry_aux_a = [ctrl._carry_stack_0 + 1000]
    ctrl._sb_stack_0 = torch.empty_like(ctrl._carry_stack_0)
    ctrl._sb_prelude_partial = torch.empty_like(ctrl._carry_prelude_partial)
    ctrl._sb_prelude_dests = torch.empty_like(ctrl._carry_prelude_dests)
    ctrl._sb_bank = torch.empty_like(ctrl._carry_bank)
    ctrl._sb_aux_a = [torch.empty_like(ctrl._carry_aux_a[0])]
    with patch.object(torch.Tensor, "pin_memory", lambda self: self):
        ctrl._init_layout_table()
    idx = torch.tensor([9, 3, 7, 2][:b], dtype=torch.int64)
    values = dict(num_reqs=b, num_reqs_after_padding=b, has_prefill=False,
        idx_mapping=idx, idx_mapping_np=idx.numpy(),
        num_scheduled_tokens=np.full(b, q_a, dtype=np.int32), num_tokens=t, num_tokens_after_padding=t,
        num_draft_tokens=t - b, num_draft_tokens_per_req=np.full(b, q_a - 1, dtype=np.int32),
        query_start_loc=buffers.query_start_loc, query_start_loc_np=np.arange(b + 1, dtype=np.int32) * q_a,
        cu_num_logits=buffers.query_start_loc, cu_num_logits_np=np.arange(b + 1, dtype=np.int32) * q_a,
        seq_lens=buffers.seq_lens, seq_lens_cpu_upper_bound=buffers.seq_lens.clone(),
        input_ids=buffers.input_ids, positions=buffers.positions, is_padding=buffers.is_padding,
        logits_indices=torch.arange(t), expanded_idx_mapping=idx.repeat_interleave(q_a),
        expanded_local_pos=torch.arange(q_a, dtype=torch.int32).repeat(b), max_query_len=q_a)
    batch = dataclasses.make_dataclass("Batch", [(key, object) for key in values])(**values)
    return ctrl, batch


class LayoutTests(unittest.TestCase):
    def test_all_4810_possible_layouts_are_bounded_and_exact(self):
        checked = 0
        for (b, qa), buckets in RAGGED_TOKEN_BUCKETS.items():
            if qa == 4:
                continue
            for keep in itertools.product(range(qa), repeat=b):
                layout = make_ragged_layout(keep, qa)
                self.assertTrue(np.all(layout.q_active <= layout.q_pad))
                self.assertTrue(np.all(layout.q_pad <= qa))
                self.assertTrue(np.all(layout.q_pad >= 1))
                self.assertEqual(int(layout.q_pad.sum()), layout.total_tokens)
                self.assertLessEqual(int(layout.q_pad.max()), min(qa, layout.total_tokens - (b - 1)))
                self.assertEqual(layout.total_tokens, min(t for t in buckets if t >= sum(k + 1 for k in keep)))
                expected_gather = [i * qa + j for i, q in enumerate(layout.q_pad) for j in range(q)]
                self.assertEqual(layout.gather_idx.tolist(), expected_gather)
                self.assertLess(max(expected_gather), b * qa)
                self.assertEqual(layout.query_start_loc.tolist(), [0] + list(np.cumsum(layout.q_pad)))
                self.assertEqual(layout.seq_idx.tolist(), [i for i, q in enumerate(layout.q_pad) for _ in range(q)])
                self.assertEqual(layout.query_start.tolist(), [int(layout.query_start_loc[i]) for i, q in enumerate(layout.q_pad) for _ in range(q)])
                self.assertEqual(layout.pad_mask.tolist(), [j > keep[i] for i, q in enumerate(layout.q_pad) for j in range(q)])
                checked += 1
        self.assertEqual(checked, 4810)

    def test_tail_padding_walks_back_when_last_request_is_full(self):
        self.assertEqual(make_ragged_layout((0, 2, 3, 4), 5).q_pad.tolist(), [1, 5, 5, 5])
        self.assertEqual(make_ragged_layout((4, 4, 4, 3), 5).q_pad.tolist(), [5, 5, 5, 5])
        self.assertEqual(make_ragged_layout((0, 4), 5, (2, 10)).q_pad.tolist(), [5, 5])
        for keep in ((0, 4), (4, 4), (0, 0, 0, 0)):
            layout = make_ragged_layout(keep, 5)
            self.assertEqual(layout.total_active, sum(k + 1 for k in keep))

    def test_bad_layouts_rejected_and_no_silent_slot_extension(self):
        for keep in ((-1, 0), (5, 0), ()):
            with self.assertRaises(ValueError):
                make_ragged_layout(keep, 5)
        with self.assertRaises(ValueError):
            make_ragged_layout((4, 4), 5, (2, 4))

    def test_rectangular_ablation_has_same_cuts_and_more_tokens(self):
        rag = make_ragged_layout((0, 0, 1, 3), 5)
        uniform = make_ragged_layout((0, 0, 1, 3), 5, rectangular=True)
        self.assertEqual(rag.total_tokens, 8)
        self.assertEqual(uniform.total_tokens, 16)
        self.assertEqual(uniform.q_pad.tolist(), [4] * 4)
        self.assertEqual(uniform.q_active.tolist(), rag.q_active.tolist())


class MetadataTests(unittest.TestCase):
    def test_full_bucket_is_zero_copy_but_masked_full_bucket_is_not(self):
        from collections import namedtuple
        for keep in ((4, 4), (4, 3)):
            ctrl, batch = controller_fixture(2)
            runner = ctrl.runner
            ctrl._has_aux = False
            ctrl._out_hidden = torch.zeros(10, 3)
            ctrl._sync_pack_cpu = torch.tensor([sum(k + 1 for k in keep), *keep], dtype=torch.int32)
            ctrl._sync_pack_gpu = ctrl._sync_pack_cpu.clone()
            events = []
            ctrl.stage_a_graphs = {(2, 5): SimpleNamespace(replay=lambda: events.append("A"))}
            ctrl.full_stage_b_graphs = {2: SimpleNamespace(replay=lambda: events.append("fullB"))}
            ctrl.stage_b_graphs = {(2, 10): SimpleNamespace(replay=lambda: events.append("maskedB"))}
            runner.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda d: self.fail("unexpected native graph"))
            state_cls = namedtuple("State", "input_batch hidden_states aux_hidden_states attn_metadata slot_mappings_by_layer")
            native_state = []
            def execute(scheduler):
                output = runner.cudagraph_manager.run_fullgraph(SimpleNamespace(num_reqs=2, uniform_token_count=5))
                state = state_cls(batch, output, None, object(), object())
                native_state.append(state)
                runner.execute_model_state = state
            runner.execute_model = execute
            runner.sample_tokens = lambda grammar: runner.execute_model_state.input_batch.num_tokens
            original_compact = ctrl.compact_ragged
            def compact(*args):
                events.append("compact")
                if keep == (4, 4):
                    self.fail("Full survivors must not compact")
                return original_compact(*args)
            ctrl.compact_ragged = compact
            ctrl._install_hooks()
            ids, positions, lengths = batch.input_ids.clone(), batch.positions.clone(), batch.seq_lens.clone()
            schedule = SimpleNamespace(num_scheduled_tokens={"a": 5, "b": 5},
                scheduled_spec_decode_tokens={"a": [1] * 4, "b": [1] * 4}, scheduled_new_reqs=[])
            runner.execute_model(schedule)
            if keep == (4, 4):
                self.assertEqual(events, ["A", "fullB"])
                self.assertIs(runner.execute_model_state, native_state[0])
                self.assertIs(runner.execute_model_state.input_batch, batch)
                self.assertEqual(ctrl.zero_copy_full_counts, {"2": 1})
                torch.testing.assert_close(batch.input_ids, ids)
                torch.testing.assert_close(batch.positions, positions)
                torch.testing.assert_close(batch.seq_lens, lengths)
            else:
                self.assertEqual(events, ["A", "compact", "maskedB"])
                self.assertIsNot(runner.execute_model_state, native_state[0])
                self.assertEqual(int(runner.execute_model_state.input_batch.input_ids[-1]), -1)
                self.assertEqual(ctrl.zero_copy_full_counts, {})
            self.assertEqual(ctrl.ragged_bucket_counts, {"B2_T10": 1})
            self.assertIs(runner.execute_model_state.attn_metadata, native_state[0].attn_metadata)
            self.assertIs(runner.execute_model_state.slot_mappings_by_layer, native_state[0].slot_mappings_by_layer)

    def test_exact_compaction_metadata_and_rejection_rollback(self):
        cases = ((0, 4), (4, 4), (0, 3), (0, 2, 3, 4), (0, 0, 0, 0), (4, 4, 4, 3), (0, 1, 2, 3))
        for keep in cases:
            ctrl, orig = controller_fixture(len(keep))
            ids, pos = orig.input_ids.clone(), orig.positions.clone()
            slots = ctrl.runner.block_tables.slot_mappings.clone()
            seqs = orig.seq_lens.clone()
            compact, layout = ctrl.compact_ragged(orig, keep)
            t = layout.total_tokens
            expected_ids = ids[layout.gather_idx].clone()
            expected_ids[layout.pad_mask] = -1
            torch.testing.assert_close(compact.input_ids, expected_ids)
            torch.testing.assert_close(compact.positions, pos[layout.gather_idx])
            torch.testing.assert_close(ctrl.runner.block_tables.slot_mappings[:, :t], slots[:, layout.gather_idx])
            torch.testing.assert_close(ctrl._sb_stack_0[:t], ctrl._carry_stack_0[layout.gather_idx])
            torch.testing.assert_close(ctrl._sb_prelude_partial[:t], ctrl._carry_prelude_partial[layout.gather_idx])
            torch.testing.assert_close(ctrl._sb_bank[:, :t], ctrl._carry_bank[:, layout.gather_idx])
            torch.testing.assert_close(ctrl._sb_prelude_dests[:, :t], ctrl._carry_prelude_dests[:, layout.gather_idx])
            torch.testing.assert_close(ctrl._sb_aux_a[0][:t], ctrl._carry_aux_a[0][layout.gather_idx])
            self.assertEqual(compact.query_start_loc.tolist(), layout.query_start_loc.tolist())
            self.assertEqual(compact.query_start_loc_np.tolist(), layout.query_start_loc.tolist())
            self.assertEqual(compact.num_scheduled_tokens.tolist(), layout.q_pad.tolist())
            self.assertEqual(compact.num_draft_tokens, t - len(keep))
            if t == len(keep):
                self.assertIsNone(compact.num_draft_tokens_per_req)
            else:
                self.assertEqual(compact.num_draft_tokens_per_req.tolist(), (layout.q_pad - 1).tolist())
            self.assertEqual(compact.expanded_idx_mapping.tolist(), orig.idx_mapping[layout.seq_idx].tolist())
            self.assertEqual(compact.expanded_local_pos.tolist(), layout.local_pos.tolist())
            self.assertEqual(compact.max_query_len, int(layout.q_pad.max()))
            self.assertEqual(ctrl._sconv_builders[0].seq_idx_buffer[:t].tolist(), layout.seq_idx.tolist())
            self.assertEqual(ctrl._sconv_builders[0].query_start_buffer[:t].tolist(), layout.query_start.tolist())
            torch.testing.assert_close(compact.seq_lens, seqs - torch.from_numpy(layout.q_drop))
            torch.testing.assert_close(compact.seq_lens_cpu_upper_bound, seqs - torch.from_numpy(layout.q_drop))
            torch.testing.assert_close(orig.seq_lens_cpu_upper_bound, seqs)
            for i, k in enumerate(keep):
                for sampled in range(1, k + 2):
                    rejected = int(layout.q_pad[i]) - sampled
                    self.assertEqual(int(layout.q_drop[i]) + rejected, 5 - sampled)
                    # Native post_update adds q_pad - rejected == sampled to
                    # num_computed_tokens, so q_drop is not subtracted twice.
                    self.assertEqual(int(layout.q_pad[i]) - rejected, sampled)

    def test_q_a8_compaction_and_no_aliasing_of_input_gathers(self):
        ctrl, orig = controller_fixture(4, 8)
        before = orig.input_ids.clone()
        compact, layout = ctrl.compact_ragged(orig, (0, 1, 2, 7))
        expected = before[layout.gather_idx].clone()
        expected[layout.pad_mask] = -1
        torch.testing.assert_close(compact.input_ids, expected)
        self.assertEqual(layout.q_pad[-1], 8)

    def test_uniform_controller_reuses_token_graphs_with_rectangular_layouts(self):
        ctrl, orig = controller_fixture(4)
        ctrl.stage_b_graphs = {(4, 4 * q): object() for q in range(1, 6)}
        with patch.object(torch.Tensor, "pin_memory", lambda self: self):
            ctrl.enable_uniform_ablation()
        compact, layout = ctrl.compact_ragged(orig, (0, 0, 1, 3))
        self.assertEqual(layout.q_pad.tolist(), [4, 4, 4, 4])
        self.assertEqual(compact.num_tokens, 16)
        self.assertEqual(compact.input_ids.tolist().count(-1), 8)
        self.assertEqual(compact.query_start_loc.tolist(), [0, 4, 8, 12, 16])

    def test_hook_preserves_native_metadata_without_any_rebuild(self):
        from collections import namedtuple
        ctrl, batch = controller_fixture(2)
        keep = (0, 3)
        layout = make_ragged_layout(keep, 5)
        runner = ctrl.runner
        events = []
        ctrl._has_aux = False
        ctrl._out_hidden = torch.zeros(10, 3)
        ctrl._sync_pack_cpu = torch.tensor([5, 0, 3], dtype=torch.int32)
        ctrl._sync_pack_gpu = ctrl._sync_pack_cpu.clone()
        ctrl.stage_a_graphs = {(2, 5): SimpleNamespace(replay=lambda: events.append("A"))}
        ctrl.stage_b_graphs = {(2, layout.total_tokens): SimpleNamespace(replay=lambda: events.append("B"))}
        runner.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda d: events.append("native"))
        cls = namedtuple("State", "input_batch hidden_states aux_hidden_states attn_metadata slot_mappings_by_layer")
        desc = SimpleNamespace(num_reqs=2, uniform_token_count=5)
        def execute(scheduler):
            runner.cudagraph_manager.run_fullgraph(desc)
            runner.execute_model_state = cls(batch, torch.zeros(10, 3), None, "oldmd", "oldslots")
        runner.execute_model = execute
        runner.sample_tokens = lambda grammar: runner.execute_model_state.input_batch.num_tokens
        def md(compact):
            raise AssertionError("Per-step metadata rebuilding is forbidden")
        ctrl._runtime_metadata = md
        ctrl._install_hooks()
        scheduler = SimpleNamespace(num_scheduled_tokens={"a": 5, "b": 5},
            scheduled_spec_decode_tokens={"a": [1] * 4, "b": [1] * 4}, scheduled_new_reqs=[])
        runner.execute_model(scheduler)
        self.assertEqual(events, ["A", "B"])
        self.assertEqual(runner.sample_tokens(None), 5)
        self.assertEqual(runner.execute_model_state.attn_metadata, "oldmd")
        self.assertEqual(runner.execute_model_state.slot_mappings_by_layer, "oldslots")
        self.assertEqual(ctrl.ragged_bucket_counts, {"B2_T5": 1})
        # A mixed step cannot enter Stage A.
        scheduler.scheduled_new_reqs = [object()]
        runner.execute_model(scheduler)
        self.assertEqual(events[-1], "native")
        # A padded graph descriptor must not manufacture an extra request.
        scheduler.scheduled_new_reqs = []
        scheduler.num_scheduled_tokens = {"a": 5}
        runner.execute_model(scheduler)
        self.assertEqual(events[-1], "native")

    def test_exact_gumbel_wrapper_handles_heterogeneous_zero_draft_row(self):
        sampler = SimpleNamespace(use_flashinfer=True, use_fp64_gumbel=False,
            req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(2))),
            apply_sampling_params=lambda logits, *a, **k: logits,
            sampling_states=SimpleNamespace(temperature=SimpleNamespace(gpu=torch.ones(2)),
                seeds=SimpleNamespace(gpu=torch.ones(2)), get_top_k_top_p=lambda *a: (None, None, False)))
        inner = SimpleNamespace(sampler=sampler, num_speculative_steps=7)
        runner = SimpleNamespace(sampler=sampler, speculator=None, rejection_sampler=inner)
        batch = SimpleNamespace(num_reqs=2, input_ids=torch.tensor([100, 100, 20, 30, -1], dtype=torch.int32),
            positions=torch.arange(5), logits_indices=torch.arange(5),
            expanded_idx_mapping=torch.tensor([0, 1, 1, 1, 1]), expanded_local_pos=torch.tensor([0, 0, 1, 2, 3]),
            idx_mapping=torch.tensor([0, 1]), idx_mapping_np=np.array([0, 1]),
            seq_lens_cpu_upper_bound=torch.tensor([100, 200]), cu_num_logits_np=np.array([0, 1, 5]))
        fake = {
            "vllm.v1.sample.ops.topk_topp_sampler": SimpleNamespace(apply_top_k_top_p=lambda logits, *a, **k: logits),
            "vllm.v1.worker.gpu.sample.gumbel": SimpleNamespace(gumbel_sample=lambda *a, **k: torch.tensor([10, 20, 30, 40, 50])),
            "vllm.v1.worker.gpu.sample.output": SimpleNamespace(SamplerOutput=lambda **kw: SimpleNamespace(**kw)),
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler": SimpleNamespace(gather_draft_sampled=lambda ids, positions, *a: (ids, positions)),
        }
        with patch.dict(sys.modules, fake):
            install_coupled_gumbel_dspark(runner)
            out = runner.rejection_sampler(torch.zeros(5, 8), batch)
        self.assertFalse(sampler.use_flashinfer)
        self.assertEqual(out.num_sampled.tolist(), [1, 3])
        self.assertEqual(out.num_rejected.tolist(), [0, 1])
        self.assertEqual(out.sampled_token_ids[0, :1].tolist(), [10])
        self.assertEqual(out.sampled_token_ids[1, :3].tolist(), [20, 30, 40])


class PolicyTests(unittest.TestCase):
    def test_no_host_scalar_dynamic_index_or_sort_in_any_captured_policy(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        class CaptureOperationGuard(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                forbidden = ("_local_scalar_dense", "nonzero", "aten.index.Tensor", "aten.sort", "aten.topk")
                if any(pattern in name for pattern in forbidden):
                    raise AssertionError(f"Captured policy used forbidden operator: {name}")
                return func(*args, **(kwargs or {}))
        probe = MarginalRaggedProbe(4, 4)
        h = torch.randn(4, 5, 4)
        for policy in ("exact_bucket_tpot", "marginal_batch_tpot", "per_request_bayes", "survival_threshold"):
            probe.policy_mode = policy
            with CaptureOperationGuard():
                keep, total, survival = probe.decide_buckets(h)
            self.assertEqual(tuple(keep.shape), (4,))
            self.assertEqual(tuple(total.shape), (1,))
            self.assertEqual(tuple(survival.shape), (4, 4))
        # Confirm the guard detects the exact regression, even on CPU.
        with self.assertRaises(AssertionError):
            with CaptureOperationGuard():
                torch.tensor([4, 6, 8])[torch.tensor(1)]

    def test_pairwise_ranks_preserve_adjacent_float_values_without_epsilon(self):
        p = torch.tensor(0.5, dtype=torch.float32)
        lower = torch.nextafter(p, torch.tensor(0.0))
        higher = torch.nextafter(p, torch.tensor(1.0))
        survival = torch.stack([torch.stack([p, lower]), torch.stack([higher, p])])
        ranks, ordered = _stable_survival_ranks(survival)
        self.assertEqual(ranks.tolist(), [1, 3, 0, 2])
        torch.testing.assert_close(ordered, torch.stack([higher, p, p, lower]), rtol=0, atol=0)
        keep, total = select_ragged_keep_vector(survival, torch.tensor([2, 3, 4, 6]),
                                               torch.tensor([100., 1., 100., 100.]))
        self.assertEqual(keep.tolist(), [0, 1])
        self.assertEqual(int(total), 3)

    def test_phase1_probe_checkpoint_loads_into_exact_k3_and_k4_policies(self):
        from loop_spec.phase2.inkling_two_stage_engine import ZeroOverheadLoop1Probe
        original = ZeroOverheadLoop1Probe(hidden_dim=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.pt"
            torch.save(dict(hidden_dim=4, state_dict=original.state_dict()), path)
            for qa in (4, 5, 8):
                restored = load_ragged_probe(path, qa, torch.device("cpu"))
                torch.testing.assert_close(restored.linear.weight, original.linear.weight)
                self.assertEqual(len(restored.slot_idx_1based), qa - 1)
                self.assertEqual(restored.exact_bucket_tokens.shape, (5, 9))

    def test_exact_nonlinear_bucket_policy_against_all_4810_layouts(self):
        visited = 0
        for (b, qa), buckets in RAGGED_TOKEN_BUCKETS.items():
            if qa == 4:
                continue
            cuts = np.array(list(itertools.product(range(qa), repeat=b)))
            active = b + cuts.sum(1)
            snapped = np.searchsorted(buckets, active)
            rng = np.random.default_rng(b * 100 + qa)
            for scale in (1.0, 1.25):
                for shape in ("cliff", "nonmonotone", "ties"):
                    probabilities = rng.uniform(0.2, 0.99, (b, qa - 1))
                    survival = np.cumprod(probabilities, axis=1).astype(np.float32)
                    if shape == "ties":
                        survival.fill(0.5)
                    measured = {t: 3.0 + 0.23 * t + (1.24 if t > 16 else 0) for t in buckets}
                    if shape == "nonmonotone":
                        measured[buckets[-2]] = 2.0  # arbitrary nonmonotone hardware curve
                    curve = exact_bucket_costs(b, qa, 4.0, measured, cost_scale=scale)
                    costs = np.array([curve["total_step_ms_by_total_tokens"][t] for t in buckets])
                    cs = np.concatenate([np.zeros((b, 1)), np.cumsum(survival, axis=1)], axis=1)
                    expected = b + cs[np.arange(b)[None, :], cuts].sum(1)
                    optimum = np.min(costs[snapped] / expected)
                    keep, total = select_ragged_keep_vector(torch.from_numpy(survival), torch.tensor(buckets),
                                                            torch.tensor(costs, dtype=torch.float32))
                    got = tuple(keep.tolist())
                    self.assertEqual(sum(got) + b, int(total))
                    actual = curve["total_step_ms_by_total_tokens"][int(total)] / (b + sum(cs[i, k] for i, k in enumerate(got)))
                    self.assertAlmostEqual(actual, optimum, places=6)
                    self.assertTrue(all(0 <= k < qa for k in got))
            visited += len(cuts)
        self.assertEqual(visited, 4810)

    def test_stable_ties_fill_exact_budget_and_cliff_is_not_smoothed(self):
        buckets = torch.tensor([4, 6, 8, 10, 12, 16, 20])
        costs = torch.tensor([100., 1., 100., 100., 100., 100., 100.])
        keep, total = select_ragged_keep_vector(torch.full((4, 4), 0.5), buckets, costs)
        self.assertEqual(keep.tolist(), [2, 0, 0, 0])
        self.assertEqual(int(total), 6)
        survival = torch.cumprod(torch.full((4, 4), 0.98), -1)
        curve = {int(t): 4.0 + 0.2 * int(t) + (8.0 if t > 16 else 0) for t in buckets}
        exact = exact_bucket_costs(4, 5, 3.0, curve)
        keep, total = select_ragged_keep_vector(survival, buckets,
            torch.tensor(list(exact["total_step_ms_by_total_tokens"].values())))
        self.assertEqual(int(total), 16)
        self.assertEqual(int(keep.sum()), 12)

    def test_exact_policy_buffers_and_k3_b4_diagnostic_capacity(self):
        probe = MarginalRaggedProbe(4, 3)
        probe.policy_mode = "exact_bucket_tpot"
        buckets = RAGGED_TOKEN_BUCKETS[(4, 4)]
        curve = exact_bucket_costs(4, 4, 3.0, {t: 2.0 + 0.2 * t for t in buckets}, cost_scale=1.25)
        probe.set_exact_costs(curve)
        logits = torch.tensor([[1.0, 0.0, -1.0]] * 4)
        with patch.object(probe, "forward_slot_logits", return_value=logits):
            keep, total, _ = probe.decide_buckets(torch.empty(4, 4, 4))
        self.assertIn(int(total), buckets)
        self.assertLessEqual(int(total), 16)
        self.assertEqual(int(keep.sum()) + 4, int(total))

    def test_marginal_batch_cut_matches_exhaustive_joint_objective(self):
        for b, k in ((2, 4), (4, 4), (2, 7), (4, 7)):
            probe = MarginalRaggedProbe(4, k)
            torch.manual_seed(13)
            logits = torch.randn(b, k) * 2
            probe.batch_fixed_ms[b], probe.batch_c_tok_ms[b] = 6.0, 0.4
            with patch.object(probe, "forward_slot_logits", return_value=logits):
                keep, total, survival = probe.decide_buckets(torch.empty(b, k + 1, 4))
            s = survival.numpy()
            def obj(cuts):
                return (6.0 + 0.4 * (b + sum(cuts))) / (b + sum(float(s[i, :m].sum()) for i, m in enumerate(cuts)))
            best = min(obj(cuts) for cuts in itertools.product(range(k + 1), repeat=b))
            self.assertAlmostEqual(obj(keep.tolist()), best, places=6)
            self.assertEqual(int(total), b + int(keep.sum()))
            self.assertTrue(all(0 <= m <= k for m in keep.tolist()))

    def test_per_request_bayes_and_threshold_overrides(self):
        p = MarginalRaggedProbe(4, 4)
        logits = torch.tensor([[-5.0] * 4, [8.0] * 4])
        p.policy_mode = "survival_threshold"
        p.survival_threshold.fill_(0.5)
        with patch.object(p, "forward_slot_logits", return_value=logits):
            keep, total, survival = p.decide_buckets(torch.empty(2, 5, 4))
        self.assertEqual(keep.tolist(), [0, 4])
        self.assertEqual(int(total), 6)
        p.policy_mode = "per_request_bayes"
        with patch.object(p, "forward_slot_logits", return_value=logits):
            keep, _, survival = p.decide_buckets(torch.empty(2, 5, 4))
        for i in range(2):
            objectives = [(8.0 / 2 + 0.25 * (1 + m)) / (1 + float(survival[i, :m].sum())) for m in range(5)]
            self.assertEqual(int(keep[i]), min(range(5), key=lambda j: objectives[j]))

    def test_live_linear_fit_and_cost_scale_buffers(self):
        fit = fit_marginal_cost(2, 5, 2.0, {t: 4.0 + 0.3 * t for t in (2, 3, 4, 5, 6, 8, 10)}, cost_scale=1.5)
        self.assertAlmostEqual(fit["c_tok_ms"], 0.45)
        self.assertAlmostEqual(fit["fixed_ms"], 8.74)
        self.assertAlmostEqual(fit["rmse_ms"], 0.0)
        probe = MarginalRaggedProbe(4, 4)
        probe.set_batch_costs(fit)
        self.assertAlmostEqual(float(probe.batch_fixed_ms[2]), 8.74, places=5)
        self.assertAlmostEqual(float(probe.batch_c_tok_ms[2]), 0.45, places=5)
        with self.assertRaises(ValueError):
            fit_marginal_cost(2, 5, 2.0, {2: 4.0, 6: 5.0})

    def test_policy_branch_is_selected_before_capture(self):
        src = inspect.getsource(run_ragged_worker)
        self.assertLess(src.index('probe.policy_mode ='), src.index('ctrl = RaggedTwoStageController('))


class DiverseCalibrationTests(unittest.TestCase):
    def test_diverse_normals_match_real_rms_and_are_reproducible(self):
        ctrl = SimpleNamespace(device=torch.device("cpu"), _sb_stack_0=torch.empty(32, 256),
            _sb_prelude_partial=torch.empty(32, 256), _sb_prelude_dests=torch.empty(2, 32, 256),
            _sb_bank=torch.empty(2, 32, 256), _sb_aux_a=[torch.empty(32, 256)])
        rms = dict(stack_0=0.5, prelude_partial=1.0, prelude_dests=1.5, bank=2.0, aux_0=2.5)
        stats = populate_diverse_stage_b(ctrl, 20, rms, seed=71)
        before = ctrl._sb_stack_0[:20].clone()
        self.assertFalse(torch.equal(before[0], before[1]))
        self.assertGreater(stats["stack0_row_variance"], 0.1)
        for name, target in rms.items():
            self.assertAlmostEqual(stats["observed_rms"][name] / target, 1.0, delta=0.05)
        again = populate_diverse_stage_b(ctrl, 20, rms, seed=71)
        torch.testing.assert_close(ctrl._sb_stack_0[:20], before, rtol=0, atol=0)
        self.assertEqual(stats, again)
        populate_diverse_stage_b(ctrl, 16, rms, seed=71)
        torch.testing.assert_close(ctrl._sb_stack_0[:16], before[:16], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            populate_diverse_stage_b(ctrl, 20, {**rms, "bank": 0.0}, seed=71)

    def test_warmup_moments_are_measured_and_capped_before_calibration(self):
        ctrl, _ = controller_fixture(2)
        for _ in range(6):
            ctrl._record_warmup_moments(2)
        self.assertEqual(len(ctrl.warmup_carry_moments[2]), 4)
        self.assertAlmostEqual(ctrl.warmup_carry_moments[2][0]["stack_0"],
                               float(ctrl._carry_stack_0.square().mean().sqrt()))
        source = inspect.getsource(run_ragged_worker)
        self.assertLess(source.index("ctrl.collect_warmup_moments = True"), source.index("live = cold_l2_ragged_calibration"))
        self.assertLess(source.index("llm.generate"), source.index("live = cold_l2_ragged_calibration"))


class SummaryAndConfigTests(unittest.TestCase):
    def test_eos_sampling_uses_native_defaults_and_records_stopping(self):
        calls = []
        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        ctrl = SimpleNamespace(bucket_counts={}, ragged_bucket_counts={})
        class Event:
            def __init__(self, **kwargs):
                pass
            def record(self):
                pass
            def synchronize(self):
                pass
            def elapsed_time(self, other):
                return 5.0 if other is ctrl.ev_ttft else 20.0
        def generate(prompts, params, use_tqdm):
            calls.extend(params)
            ctrl.ev_ttft = Event()
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2], finish_reason="stop", stop_reason=99)]),
                    SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length", stop_reason=None)])]
        rows = [dict(id="a", domain="math", prompt_token_ids=[5]), dict(id="b", domain="code", prompt_token_ids=[6])]
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SamplingParams)}), patch("torch.cuda.Event", Event), patch("torch.cuda.synchronize"):
            timing, tokens = _timed_batch(SimpleNamespace(generate=generate), ctrl, rows, b=2, rep=0,
                ignore_eos=False, temperature=0.0, seed=7, max_new_tokens=128, indices={"a": 0, "b": 1})
        self.assertTrue(all(p.ignore_eos is False for p in calls))
        self.assertTrue(all(p.logprobs is None and not hasattr(p, "stop_token_ids") for p in calls))
        self.assertEqual(timing["finish_reason_counts"], {"stop": 1, "length": 1})
        aggregate = aggregate_batches(dict(batch_rows=[timing], token_rows=tokens), 2)
        self.assertEqual(aggregate["ignore_eos_values"], [False])
        self.assertEqual(aggregate["generated_length_distribution"], {2: 1, 3: 1})

    def test_balanced_mixed_domain_batches_are_deterministic(self):
        prompts = [dict(id=f"{d}{i}", domain=d, calib_split="eval") for d in ("math", "code", "text") for i in range(8)]
        result = balanced_eval_prompts(prompts)
        self.assertEqual([r["domain"] for r in result], ["math", "code", "text"] * 8)
        self.assertEqual(result, balanced_eval_prompts(prompts))
        for start in range(0, len(result), 2):
            self.assertNotEqual(result[start]["domain"], result[start + 1]["domain"])

    def test_summary_keeps_every_parity_and_table_cell_for_stdout(self):
        payloads = {}
        for mode in MODES:
            ms = 5 if mode == "ar" else (2 if mode.startswith("ragged_") else 4)
            regimes = {}
            for regime in ("eos", "fixed"):
                regimes[regime] = {}
                for b in (2, 4):
                    tokens = [dict(request_id=f"r{i}", domain="math", prompt_len=20, token_ids=[1, 2, 3]) for i in range(b)]
                    timing = dict(decode_ms=ms * b * 2, decode_tokens=b * 2,
                                  ragged_bucket_counts={f"B{b}_T{b}": 10} if mode.startswith("ragged_") else {})
                    regimes[regime][str(b)] = dict(batch_rows=[timing], token_rows=tokens)
            payloads[mode] = dict(mode=mode, regimes=regimes)
        summary = summarize_ragged(payloads)
        self.assertTrue(summary["regimes"]["fixed"]["2"]["modes"]["ragged_shed_k4"]["hard_acceptance_gate"])
        self.assertEqual(summary["gumbel"]["eos"]["4"]["exact_token_match_rate"], 1.0)
        heads = ragged_headlines(summary)
        self.assertEqual(heads["b4_parity_ragged_k7"], 1.0)
        self.assertEqual(heads["b2_ragged_k4_gain_vs_k4_pct"], 100.0)
        compact = compact_log_summary(summary)
        self.assertEqual(compact["regimes"], summary["regimes"])
        self.assertEqual(compact["gumbel"], summary["gumbel"])
        json.dumps(compact, allow_nan=False)
        summary["calibration"]["ragged_shed_k4"] = {"by_batch": {"2": {
            "stage_a": {"median_ms": 4.0, "samples_ms": [4.0] * 15},
            "stage_b": {2: {"median_ms": 5.0, "samples_ms": [5.0] * 15},
                        10: {"median_ms": 7.0, "samples_ms": [7.0] * 15}},
            "marginal_fit": {"c_tok_ms": 0.25, "fixed_ms": 11.24}}}}
        summary["startup_checks"]["ragged_shed_k4"] = {"ragged_parity_max_diff": 0.0}
        compact = compact_log_summary(summary)
        self.assertEqual(compact["calibration"]["ragged_shed_k4"]["2"]["stage_b_ms_by_total_tokens"], {2: 5.0, 10: 7.0})
        self.assertEqual(compact["startup_checks"]["ragged_shed_k4"]["ragged_parity_max_diff"], 0.0)
        self.assertNotIn("samples_ms", json.dumps(compact))
        # A negative result must be retained, not discarded or declared accepted.
        payloads["ragged_shed_k4"]["regimes"]["fixed"]["2"]["token_rows"][0]["token_ids"] = [1, 99, 3]
        result = summarize_ragged(payloads)
        self.assertFalse(result["regimes"]["fixed"]["2"]["modes"]["ragged_shed_k4"]["hard_acceptance_gate"])

    def test_all_mode_configs_reuse_aligned_defaults_and_k4_cap(self):
        cfg = load("configs/loop_spec/phase3_step1b_ragged.json")
        self.assertEqual(cfg, load("configs/experiment.json"))
        for mode in MODES:
            kw = ragged_llm_kwargs(mode, cfg, Path("model"))
            self.assertEqual(kw["compilation_config"]["cudagraph_capture_sizes"], UNIFIED_CUDAGRAPH_CAPTURE_SIZES)
            self.assertTrue(kw["async_scheduling"])
            self.assertTrue(kw["enable_chunked_prefill"])
            self.assertEqual(kw["max_model_len"], 4608)
            self.assertEqual(kw["gpu_memory_utilization"], 0.78)
            if mode == "ar":
                self.assertIsNone(kw["speculative_config"])
            elif "k4" in mode or "k3" in mode:
                k = 3 if "k3" in mode else 4
                self.assertEqual(kw["speculative_config"]["num_speculative_tokens_per_batch_size"], [[1, 16, k]])
            else:
                self.assertNotIn("num_speculative_tokens_per_batch_size", kw["speculative_config"])

    def test_plan_view_cli_and_python_syntax(self):
        self.assertEqual(parser().parse_args(["--stage", "phase3_step1b_ragged"]).stage, "phase3_step1b_ragged")
        plan = json.loads(Path("configs/loop_spec/phase3_step1b_ragged_plan.json").read_text())
        self.assertEqual(tuple(item["phase"] for item in plan["plan"]), PHASES)
        self.assertEqual(plan["plan"][2]["of"], len(MODES))
        view = ET.fromstring("<root>" + Path("configs/loop_spec/phase3_step1b_ragged_view.xml").read_text() + "</root>")
        signals = {s.attrib["name"] for s in view.findall("signal")}
        self.assertFalse(any(e.attrib.get("unit") == "" for e in view.iter()))
        self.assertIn("probe_clean_auroc", view.find("view").attrib["headline"].split())
        for stats in view.findall(".//stats"):
            self.assertTrue(set(stats.attrib["of"].split()) <= signals)
        with tempfile.TemporaryDirectory() as tmp:
            for i, name in enumerate(("loop_spec/cli.py", "loop_spec/phase3/ragged_engine.py", "loop_spec/phase3/inkling_step1_ragged.py",
                                       "tests/test_phase3_step1a.py", "tests/test_phase3_step1b_ragged.py")):
                py_compile.compile(name, cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)


if __name__ == "__main__":
    unittest.main()
