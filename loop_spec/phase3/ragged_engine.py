"""Ragged token-bucket layouts, marginal TPOT policy and CUDA Graph controller.

Layout and policy helpers are CPU-testable. GPU capture imports stay inside
controller methods. All tail padding comes from real Stage-A slots, never from
an out-of-range extension of the final request.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import lru_cache
import itertools
from typing import Any, Sequence
import types

import numpy as np
import torch

from ..phase2.inkling_two_stage_engine import (
    InklingTwoStageCUDAGraphController, ZeroOverheadLoop1Probe,
    _model_forward_stage_b,
)

RAGGED_TOKEN_BUCKETS = {
    (2, 5): (2, 3, 4, 5, 6, 8, 10),
    (2, 8): (2, 3, 4, 5, 6, 8, 10, 12, 16),
    (4, 5): (4, 6, 8, 10, 12, 16, 20),
    (4, 8): (4, 6, 8, 10, 12, 16, 20, 24, 32),
}


@dataclass(frozen=True)
class RaggedLayout:
    keep_k: tuple[int, ...]
    q_active: np.ndarray
    q_pad: np.ndarray
    total_active: int
    total_tokens: int
    gather_idx: np.ndarray
    query_start_loc: np.ndarray
    seq_idx: np.ndarray
    query_start: np.ndarray
    local_pos: np.ndarray
    pad_mask: np.ndarray
    q_drop: np.ndarray


def token_buckets(b: int, q_a: int) -> tuple[int, ...]:
    if b == 1:
        return tuple(range(1, q_a + 1))
    return RAGGED_TOKEN_BUCKETS[(b, q_a)]


@lru_cache(maxsize=16384)
def make_ragged_layout(keep_k: tuple[int, ...], q_a: int,
                       buckets: tuple[int, ...] | None = None, *, rectangular: bool = False) -> RaggedLayout:
    """Round total tokens up, then allocate bounded padding from the last row back."""
    b = len(keep_k)
    if not b or any(k < 0 or k >= q_a for k in keep_k):
        raise ValueError("Every keep length must be in 0..q_A-1")
    buckets = token_buckets(b, q_a) if buckets is None else buckets
    if not buckets or tuple(sorted(set(buckets))) != buckets or buckets[0] < b or buckets[-1] > b * q_a:
        raise ValueError("Invalid token bucket table")
    active = np.array(keep_k, dtype=np.int32) + 1
    total_active = int(active.sum())
    total = b * int(active.max()) if rectangular else next((t for t in buckets if t >= total_active), None)
    if total is None:
        raise ValueError("No captured bucket can hold the surviving tokens")
    padded = np.full_like(active, int(active.max())) if rectangular else active.copy()
    rem = total - total_active
    if rectangular:
        rem = 0
    for row in range(b - 1, -1, -1):
        add = min(q_a - int(padded[row]), rem)
        padded[row] += add
        rem -= add
    if rem or int(padded.sum()) != total or np.any(padded > q_a):
        raise AssertionError("Tail padding overflow")
    qsl = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(padded, dtype=np.int32)])
    seq_idx = np.repeat(np.arange(b, dtype=np.int32), padded)
    local = np.concatenate([np.arange(q, dtype=np.int32) for q in padded])
    gather = seq_idx * q_a + local
    starts = qsl[:-1][seq_idx]
    pad = local >= active[seq_idx]
    drop = q_a - padded
    # Cached arrays are read-only by convention; vLLM wraps qsl with from_numpy,
    # which requires writable storage even though no caller mutates the array.
    return RaggedLayout(keep_k, active, padded, total_active, total, gather,
                        qsl, seq_idx, starts, local, pad, drop)


def fit_marginal_cost(b: int, q_a: int, stage_a_ms: float,
                      stage_b_ms: dict[int, float], *, draft_ms: float = 2.74,
                      cost_scale: float = 1.0) -> dict[str, Any]:
    """Fit t_B(T)=intercept+c_tok*T; dynamic policy optimizes this explicit model."""
    if cost_scale <= 0 or stage_a_ms < 0 or draft_ms < 0:
        raise ValueError("Costs must be nonnegative and cost_scale positive")
    xs = np.array(sorted(stage_b_ms), dtype=np.float64)
    ys = np.array([stage_b_ms[int(x)] for x in xs], dtype=np.float64)
    if len(xs) < 2 or xs[0] < b or xs[-1] != b * q_a or not np.all(np.isfinite(ys)) or np.any(ys <= 0):
        raise ValueError("Need positive finite timings including the full token bucket")
    raw_slope, raw_intercept = np.polyfit(xs, ys, 1)
    slope = max(1e-6, float(raw_slope))
    intercept = max(0.0, float(raw_intercept))
    residual = ys - (intercept + slope * xs)
    return dict(batch_size=b, q_a=q_a, stage_a_ms=stage_a_ms,
                stage_b_ms_by_total_tokens={int(x): float(y) for x, y in zip(xs, ys)},
                raw_c_tok_ms=float(raw_slope), c_tok_ms=slope * cost_scale,
                intercept_ms=intercept, cost_scale=cost_scale,
                fixed_ms=draft_ms + stage_a_ms + intercept,
                rmse_ms=float(np.sqrt(np.mean(residual ** 2))), draft_ms=draft_ms)


class MarginalRaggedProbe(ZeroOverheadLoop1Probe):
    """Graph-safe per-request cuts using live marginal batch cost, with no max-k coupling.

    For linear batch cost F+c*(B+n), globally sort the monotone survival slots,
    evaluate every possible total kept count, then apply tau=c/min_TPOT to each
    request independently. This is exact for the fitted linear cost model; it
    does not claim to optimize the discontinuous measured bucket curve exactly.
    """
    def __init__(self, hidden_dim: int, draft_k: int = 7, *, rectangular: bool = False):
        super().__init__(hidden_dim, draft_k, tuple(range(draft_k + 1)))
        self.rectangular = rectangular
        self.policy_mode = "marginal_batch_tpot"
        self.register_buffer("batch_fixed_ms", torch.full((5,), 8.0))
        self.register_buffer("batch_c_tok_ms", torch.full((5,), 0.25))

    def set_batch_costs(self, fit: dict[str, Any]) -> None:
        b = int(fit["batch_size"])
        self.batch_fixed_ms[b] = float(fit["fixed_ms"])
        self.batch_c_tok_ms[b] = float(fit["c_tok_ms"])

    def decide_buckets(self, h_loop1_3d: torch.Tensor):
        logits = self.forward_slot_logits(h_loop1_3d)
        prob = torch.sigmoid(logits / self.temperature.clamp_min(0.05)).clamp(1e-6, 1.0 - 1e-6)
        survival = torch.cumprod(prob, dim=-1)
        b, k = survival.shape
        fixed, c = self.batch_fixed_ms[b], self.batch_c_tok_ms[b]
        if self.policy_mode == "survival_threshold":
            keep = (survival >= self.survival_threshold).sum(dim=-1).to(torch.int32)
        elif self.policy_mode == "per_request_bayes":
            cs = torch.cat([torch.zeros_like(survival[:, :1]), survival.cumsum(-1)], dim=-1)
            m = torch.arange(k + 1, dtype=survival.dtype, device=survival.device)
            obj = (fixed / b + c * (1 + m)[None, :]) / (1 + cs)
            keep = obj.argmin(dim=-1).to(torch.int32)
        elif self.policy_mode == "marginal_batch_tpot":
            sorted_surv = survival.flatten().sort(descending=True).values
            cs = torch.cat([torch.zeros_like(sorted_surv[:1]), sorted_surv.cumsum(0)])
            n = torch.arange(b * k + 1, dtype=survival.dtype, device=survival.device)
            tpot = ((fixed + c * (b + n)) / (b + cs)).min()
            tau = c / tpot
            keep = (survival >= tau).sum(dim=-1).to(torch.int32)
        else:
            raise ValueError(f"Unknown ragged policy {self.policy_mode}")
        size = keep.max() + 1 if self.rectangular else (keep + 1).sum()
        return keep, size.reshape(1).to(torch.int32), survival


class RaggedTwoStageController(InklingTwoStageCUDAGraphController):
    """Uniform Stage A, total-token-bucket Stage B, exact heterogeneous metadata."""
    def __init__(self, runner: Any, *, probe: MarginalRaggedProbe, q_a: int,
                 capture_batch_sizes: Sequence[int] = (2, 4)):
        self.ragged_bucket_counts: dict[str, int] = {}
        self.ragged_parity_by_case: dict[str, float] = {}
        self.ragged_parity_max_diff = 0.0
        self.native_fallback_counts: dict[str, int] = {}
        self.capture_audit: list[dict[str, Any]] = []
        self.uniform_ablation = False
        self._b_metadata: dict[tuple[int, int], tuple[Any, Any]] = {}
        super().__init__(runner, mode="mid_loop_shedding_only", probe=probe,
                         q_a=q_a, capture_batch_sizes=capture_batch_sizes,
                         q_b_buckets=(q_a,), verify_parity_on_capture=True)

    def _init_layout_table(self) -> None:
        mt, mb = self._max_t, self._max_b
        self._pack_width = 5 * mt + 2 * mb + 1
        self._layout_keys: dict[tuple[int, ...], int] = {}
        self._layouts: list[RaggedLayout] = []
        packed = []
        for b in self.capture_batch_sizes:
            for keep in itertools.product(range(self.q_a), repeat=b):
                layout = make_ragged_layout(keep, self.q_a, rectangular=self.uniform_ablation)
                row = np.zeros(self._pack_width, dtype=np.int32)
                t = layout.total_tokens
                for off, val in ((0, layout.gather_idx), (mt, layout.seq_idx),
                                 (2 * mt, layout.query_start), (3 * mt, layout.local_pos),
                                 (4 * mt, layout.pad_mask), (5 * mt, layout.q_drop),
                                 (5 * mt + mb, layout.query_start_loc)):
                    row[off:off + len(val)] = val
                self._layout_keys[keep] = len(packed)
                self._layouts.append(layout)
                packed.append(row)
        self._layout_table_cpu = torch.from_numpy(np.stack(packed)).pin_memory()
        self._layout_gpu = torch.empty(self._pack_width, dtype=torch.int32, device=self.device)
        self._pad_gpu = torch.empty(mt, dtype=torch.bool, device=self.device)
        self._expanded_gpu = torch.empty(mt, dtype=torch.int64, device=self.device)
        self._positions_tmp = torch.empty_like(self.runner.input_buffers.positions[:mt])
        self._ids_tmp = torch.empty_like(self.runner.input_buffers.input_ids[:mt])
        self._slots_tmp = torch.empty_like(self.runner.block_tables.slot_mappings[:, :mt])
        self._logits_indices = torch.arange(mt, dtype=torch.int64, device=self.device)

    def enable_uniform_ablation(self) -> None:
        """Same per-request policy, but every row pays max(keep)+1 query slots."""
        self.uniform_ablation = True
        # Every B*q rectangle is already a captured ragged total-token bucket.
        for b in self.capture_batch_sizes:
            if any((b, b * q) not in self.stage_b_graphs for q in range(1, self.q_a + 1)):
                raise RuntimeError("Uniform ablation lacks a rectangular token bucket")
        self._init_layout_table()

    def compact_ragged(self, orig_ib: Any, keep: tuple[int, ...]) -> tuple[Any, RaggedLayout]:
        """Single small H2D layout copy, indexed gathers, in-place persistent metadata."""
        index = self._layout_keys[keep]
        layout = self._layouts[index]
        b, t, mt, mb = len(keep), layout.total_tokens, self._max_t, self._max_b
        self._layout_gpu.copy_(self._layout_table_cpu[index], non_blocking=True)
        pack = self._layout_gpu
        gather = pack[:t]
        seq_idx = pack[mt:mt + t]
        starts = pack[2 * mt:2 * mt + t]
        local = pack[3 * mt:3 * mt + t]
        self._pad_gpu[:t].copy_(pack[4 * mt:4 * mt + t])
        drop = pack[5 * mt:5 * mt + b]
        qsl = pack[5 * mt + mb:5 * mt + mb + b + 1]
        r = self.runner
        # Carry buffers are disjoint from Stage-B buffers; token buffers overlap
        # their gathered prefixes and therefore MUST go through dedicated scratch.
        for src, dst, dim in ((self._carry_stack_0, self._sb_stack_0, 0),
                              (self._carry_prelude_partial, self._sb_prelude_partial, 0),
                              (self._carry_prelude_dests, self._sb_prelude_dests, 1),
                              (self._carry_bank, self._sb_bank, 1)):
            view = dst[:t] if dim == 0 else dst[:, :t]
            torch.index_select(src, dim, gather, out=view)
        for src, dst in zip(self._carry_aux_a, self._sb_aux_a):
            torch.index_select(src, 0, gather, out=dst[:t])
        torch.index_select(r.input_buffers.positions, 0, gather, out=self._positions_tmp[:t])
        torch.index_select(r.input_buffers.input_ids, 0, gather, out=self._ids_tmp[:t])
        torch.index_select(r.block_tables.slot_mappings, 1, gather, out=self._slots_tmp[:, :t])
        self._ids_tmp[:t].masked_fill_(self._pad_gpu[:t], -1)
        r.input_buffers.positions[:t].copy_(self._positions_tmp[:t])
        r.input_buffers.input_ids[:t].copy_(self._ids_tmp[:t])
        r.block_tables.slot_mappings[:, :t].copy_(self._slots_tmp[:, :t])
        r.input_buffers.seq_lens[:b].sub_(drop)
        r.input_buffers.query_start_loc[:b + 1].copy_(qsl)
        for builder in self._sconv_builders:
            builder.seq_idx_buffer[:t].copy_(seq_idx)
            builder.query_start_buffer[:t].copy_(starts)
        torch.index_select(orig_ib.idx_mapping, 0, seq_idx, out=self._expanded_gpu[:t])
        ib = dataclasses.replace(
            orig_ib, num_scheduled_tokens=layout.q_pad, num_tokens=t,
            num_tokens_after_padding=t, num_reqs_after_padding=b,
            num_draft_tokens=t - b,
            num_draft_tokens_per_req=(layout.q_pad - 1) if t > b else None,
            query_start_loc=r.input_buffers.query_start_loc[:b + 1],
            query_start_loc_np=layout.query_start_loc,
            cu_num_logits=r.input_buffers.query_start_loc[:b + 1], cu_num_logits_np=layout.query_start_loc,
            seq_lens=r.input_buffers.seq_lens[:b],
            seq_lens_cpu_upper_bound=(orig_ib.seq_lens_cpu_upper_bound[:b] - torch.from_numpy(layout.q_drop.copy())).clamp_min(1),
            input_ids=r.input_buffers.input_ids[:t], positions=r.input_buffers.positions[:t],
            is_padding=r.input_buffers.is_padding[:t], logits_indices=self._logits_indices[:t],
            expanded_idx_mapping=self._expanded_gpu[:t], expanded_local_pos=local,
            max_query_len=int(layout.q_pad.max()))
        return ib, layout

    def _init_and_capture_graphs(self, *, verify_parity: bool = True) -> None:
        # Reuse exact carry allocation, Stage-A decomposition and full-width
        # Stage-B reference. Only the second stage's layout/capture is replaced.
        super()._init_and_capture_graphs(verify_parity=verify_parity)
        self.full_stage_b_graphs = {b: self.stage_b_graphs[(b, self.q_a)] for b in self.capture_batch_sizes}
        self.stage_b_graphs = {}
        self._init_layout_table()
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
        pool = getattr(self.runner.cudagraph_manager, "pool", None)
        r = self.runner
        for b in self.capture_batch_sizes:
            for total in token_buckets(b, self.q_a):
                max_q = min(self.q_a, total - (b - 1))
                # Pinned vLLM make_dummy distributes total%B over the final rows,
                # with an explicit max_query_len promise; non-divisible T works.
                try:
                    md, slots = prepare_inputs_to_capture(
                        b, total, r.model_state, r.input_buffers, r.block_tables,
                        r.attn_groups, r.kv_cache_config, full_cudagraph=True, max_query_len=max_q)
                except (AssertionError, ValueError, RuntimeError) as exc:
                    raise RuntimeError(f"Ragged metadata capture failed B={b}, T={total}, max_q={max_q}; no bucket was silently skipped") from exc
                self._b_metadata[(b, total)] = (md, slots)
                def run_b(total=total, md=md, slots=slots):
                    with set_forward_context(md, r.vllm_config, num_tokens=total,
                         cudagraph_runtime_mode=CUDAGraphMode.FULL, slot_mapping=slots,
                         is_padding=r.input_buffers.is_padding[:total]):
                        out = _model_forward_stage_b(self.loop_model, r.input_buffers.positions[:total],
                            self._sb_stack_0[:total], self._sb_prelude_partial[:total],
                            self._sb_prelude_dests[:, :total], self._sb_bank[:, :total],
                            [x[:total] for x in self._sb_aux_a])
                        self._store_output(out, total)
                with torch.inference_mode():
                    # Initialize inputs rather than capturing uninitialized activations.
                    for src, dst in ((self._carry_stack_0, self._sb_stack_0),
                                     (self._carry_prelude_partial, self._sb_prelude_partial)):
                        dst[:total].copy_(src[:total])
                    self._sb_prelude_dests[:, :total].copy_(self._carry_prelude_dests[:, :total])
                    self._sb_bank[:, :total].copy_(self._carry_bank[:, :total])
                    for src, dst in zip(self._carry_aux_a, self._sb_aux_a):
                        dst[:total].copy_(src[:total])
                    for _ in range(3):
                        run_b()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        run_b()
                    self.stage_b_graphs[(b, total)] = graph
                    self.capture_audit.append(dict(batch_size=b, total_tokens=total, max_query_len=max_q,
                                                   non_divisible=bool(total % b), captured=True))
                    if verify_parity:
                        self._self_test_bucket(b, total)
        torch.cuda.synchronize()

    def _store_output(self, out: Any, total: int) -> None:
        if self._has_aux:
            hidden, aux = out
            self._out_hidden[:total].copy_(hidden)
            for dst, src in zip(self._out_aux, aux):
                dst[:total].copy_(src)
        else:
            self._out_hidden[:total].copy_(out)

    def _self_test_bucket(self, b: int, total: int) -> None:
        """Compare ALL surviving rows to full-batch A+B, with several hetero splits."""
        from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
        from vllm.v1.worker.gpu.input_batch import InputBatch
        r = self.runner
        cases = [layout for layout in self._layouts if len(layout.keep_k) == b and layout.total_tokens == total]
        # Test earliest/latest layouts and heterogeneous named regression examples.
        selected = [cases[0], cases[-1]]
        examples = ((0, 3),) if b == 2 else ((0, 0, 1, 3), (0, 1, 2, 3))
        for keep in examples:
            if max(keep) < self.q_a:
                layout = make_ragged_layout(keep, self.q_a)
                if layout.total_tokens == total:
                    selected.append(layout)
        for case_idx, layout in enumerate(selected):
            # The helper restores uniform A metadata and all shared sconv buffers.
            prepare_inputs_to_capture(b, b * self.q_a, r.model_state, r.input_buffers,
                                     r.block_tables, r.attn_groups, r.kv_cache_config,
                                     full_cudagraph=True, max_query_len=self.q_a)
            r.input_buffers.input_ids[:b * self.q_a].copy_(torch.arange(b * self.q_a, device=self.device).remainder(997) + 1)
            r.input_buffers.positions[:b * self.q_a].copy_(torch.arange(self.q_a, device=self.device).repeat(b))
            r.input_buffers.is_padding.fill_(True)
            self.stage_a_graphs[(b, self.q_a)].replay()
            self.full_stage_b_graphs[b].replay()
            expected = self._out_hidden[:b * self.q_a].clone()
            expected_aux = [x[:b * self.q_a].clone() for x in self._out_aux]
            # make_dummy is CPU/GPU metadata only; restore A inputs afterwards
            # because it zeros IDs/positions, which the compaction must gather.
            ids = r.input_buffers.input_ids[:b * self.q_a].clone()
            positions = r.input_buffers.positions[:b * self.q_a].clone()
            dummy = InputBatch.make_dummy(b, b * self.q_a, r.input_buffers, max_query_len=self.q_a)
            r.input_buffers.input_ids[:b * self.q_a].copy_(ids)
            r.input_buffers.positions[:b * self.q_a].copy_(positions)
            compact, actual = self.compact_ragged(dummy, layout.keep_k)
            self._runtime_metadata(compact, dummy=True)
            self.stage_b_graphs[(b, total)].replay()
            valid = torch.from_numpy((~layout.pad_mask).copy()).to(self.device)
            gather = torch.from_numpy(layout.gather_idx.copy()).long().to(self.device)
            diff = float((self._out_hidden[:total][valid] - expected[gather][valid]).abs().max().item())
            for output, ref in zip(self._out_aux, expected_aux):
                diff = max(diff, float((output[:total][valid] - ref[gather][valid]).abs().max().item()))
            key = f"B{b}_T{total}_case{case_idx}_keep{','.join(map(str, layout.keep_k))}"
            self.ragged_parity_by_case[key] = diff
            self.ragged_parity_max_diff = max(self.ragged_parity_max_diff, diff)
            if diff != 0.0:
                raise RuntimeError(f"Ragged startup parity failure {key}: max_abs_diff={diff}; q_pad={actual.q_pad.tolist()}")

    def _install_hooks(self) -> None:
        r, ctrl = self.runner, self
        orig_graph = r.cudagraph_manager.run_fullgraph
        orig_execute = r.execute_model
        orig_sample = r.sample_tokens
        ctrl._pending = None
        ctrl._decode_reqs = 0

        def graph_hook(manager, desc):
            b, q = int(desc.num_reqs or 0), int(desc.uniform_token_count or 0)
            key = (b, q)
            if key not in ctrl.stage_a_graphs or not ctrl._allow_two_stage_step or b != ctrl._decode_reqs:
                name = f"actualB{ctrl._decode_reqs}_descB{b}_q{q}"
                ctrl.native_fallback_counts[name] = ctrl.native_fallback_counts.get(name, 0) + 1
                return orig_graph(desc)
            ctrl.stage_a_graphs[key].replay()
            ctrl._sync_pack_cpu[:b + 1].copy_(ctrl._sync_pack_gpu[:b + 1], non_blocking=False)
            total_active = int(ctrl._sync_pack_cpu[0])
            keep = tuple(int(x) for x in ctrl._sync_pack_cpu[1:b + 1])
            if total_active != sum(1 + k for k in keep):
                raise RuntimeError("Stage-A total-active packet disagrees with per-request cuts")
            ctrl._pending = (b, keep)
            if ctrl._has_aux:
                return ctrl._out_hidden[:b * q], [x[:b * q] for x in ctrl._out_aux]
            return ctrl._out_hidden[:b * q]

        def execute_hook(scheduler_output, *args, **kwargs):
            ctrl._pending = None
            scheduled = scheduler_output.num_scheduled_tokens
            drafts = scheduler_output.scheduled_spec_decode_tokens
            ctrl._decode_reqs = len(scheduled)
            ctrl._allow_two_stage_step = (not scheduler_output.scheduled_new_reqs and bool(scheduled)
                and all(n == ctrl.q_a and len(drafts.get(rid, ())) == ctrl.q_a - 1 for rid, n in scheduled.items()))
            out = orig_execute(scheduler_output, *args, **kwargs)
            if ctrl._pending is not None:
                b, keep = ctrl._pending
                ctrl._pending = None
                st = r.execute_model_state
                if st is None or st.input_batch.has_prefill or st.input_batch.num_reqs != b:
                    raise RuntimeError("Ragged graph reached an incompatible/mixed execute state")
                compact, layout = ctrl.compact_ragged(st.input_batch, keep)
                md, slots = ctrl._runtime_metadata(compact)
                ctrl.stage_b_graphs[(b, layout.total_tokens)].replay()
                name = f"B{b}_T{layout.total_tokens}"
                if ctrl.uniform_ablation:
                    q = int(layout.q_pad[0])
                    uniform_name = f"B{b}_q{q}"
                    ctrl.bucket_counts[uniform_name] = ctrl.bucket_counts.get(uniform_name, 0) + 1
                else:
                    ctrl.ragged_bucket_counts[name] = ctrl.ragged_bucket_counts.get(name, 0) + 1
                ctrl.shed_steps_total += 1
                # DSpark consumes target attention/slot metadata during context-KV
                # precompute; replace it together with the compact InputBatch.
                r.execute_model_state = st._replace(input_batch=compact, attn_metadata=md,
                    slot_mappings_by_layer=slots, hidden_states=ctrl._out_hidden[:layout.total_tokens],
                    aux_hidden_states=[x[:layout.total_tokens] for x in ctrl._out_aux] if ctrl._has_aux else st.aux_hidden_states)
            return out

        def sample_hook(grammar_output):
            st = r.execute_model_state
            prefill = st is not None and st.input_batch.has_prefill
            out = orig_sample(grammar_output)
            if ctrl.pending_ttft_arm and prefill:
                ctrl.ev_ttft = torch.cuda.Event(enable_timing=True)
                ctrl.ev_ttft.record()
                ctrl.pending_ttft_arm = False
            return out

        r.cudagraph_manager.run_fullgraph = types.MethodType(graph_hook, r.cudagraph_manager)
        r.execute_model, r.sample_tokens = execute_hook, sample_hook

    def _runtime_metadata(self, compact: Any, *, dummy: bool = False) -> tuple[Any, Any]:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        r, b, t = self.runner, compact.num_reqs, compact.num_tokens
        if dummy:
            block_tables = r.block_tables.get_dummy_block_tables(b)
            slots = r.block_tables.get_dummy_slot_mappings(t)
        else:
            block_tables, slots = r.prepare_attn(compact)
        promised_max_q = min(self.q_a, t - b + 1)
        metadata_ib = dataclasses.replace(compact, max_query_len=promised_max_q)
        md = r.model_state.prepare_attn(metadata_ib, CUDAGraphMode.FULL, block_tables,
                                       slots, r.attn_groups, r.kv_cache_config,
                                       for_capture=dummy)
        return md, build_slot_mappings_by_layer(slots, r.kv_cache_config)
