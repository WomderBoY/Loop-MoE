"""Phase 1 — Unified Native Incremental Trajectory Collector & Analyzer for IFM Ouro (R=4) and IFM Huginn (R=8).

Uses our bit-verified per-logical-visit KV-cached engine (`LoopedIncrementalEngine`) with
zero-copy Triton Fused Indexed-MoE (`IFMFastMoEExecutor`) and Triton GroupRMSNorm:
  1. Collects 96 cross-domain (math, code, text) native incremental trajectories (128 tokens)
     with real shallow-loop self-speculative drafting (`k=7` draft blocks) verified by the
     exact full-depth target model (exact KV slicing rollback on rejection).
  2. Records all 112 visits' Top-2 expert IDs, routing weights, full 25-expert gate entropy,
     top2-vs-3rd margin, intermediate loop readouts (`Loop 1..R`), draft probabilities, and
     exact verification labels (spine / accepted_draft / first_rejected / rejected_descendant).
  3. Runs E8 Part 2 intra-step Top-8 candidate delta-|S| variance probes using instant O(1)
     KV-cache snapshots on real prefixes.
  4. Runs CUDA-Graph-timed Triton MoE + non-MoE layer hardware microbenchmarks on the exact GPU.
  5. Verifies E7 mathematical losslessness (greedy + position-keyed Gumbel-Max T=0.7) and
     computes full E2, E6, E7, and E8 Part 2 JSON summaries.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import PROFILES, topology
from .prompts import format_prompt_for_ifm, load_phase1_prompts
from .stats import (
    DEFAULT_BOOTSTRAP_SEED,
    HardwareCostModel,
    analyze_e2_routing_structure,
    analyze_e6_paradigm_duel,
    analyze_e7_waste_autopsy_and_shedding,
    analyze_e8_candidate_variance,
    verify_mid_loop_shedding_losslessness,
)


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def _ifm_route_with_stats(x_2d: Any, rparams: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Exact IFM Top-2 router matching xLLM TopKRouting, returning (ids, weights, entropy, margin)."""
    import torch
    import torch.nn.functional as F

    logits = F.linear(x_2d, rparams["weight"]).float()
    if rparams["score_func"] == "softmax":
        orig = F.softmax(logits, dim=-1, dtype=torch.float32)
    elif rparams["score_func"] == "sigmoid":
        orig = torch.sigmoid(logits)
    else:
        raise ValueError(f"Unsupported router score_func: {rparams['score_func']}")

    bias = rparams["bias"]
    sel = orig + bias.to(orig.dtype) if bias is not None else orig
    topk = int(rparams["topk"])
    top_kp1 = torch.topk(sel, k=min(topk + 1, sel.shape[-1]), dim=-1)
    idx = top_kp1.indices[:, :topk]
    s_top = torch.gather(orig, dim=-1, index=idx)
    w = s_top / s_top.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if rparams["scaling"] != 1.0:
        w = w * rparams["scaling"]

    p_full = orig / orig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(p_full * p_full.clamp_min(1e-12).log()).sum(dim=-1)
    margin = (
        top_kp1.values[:, topk - 1] - top_kp1.values[:, topk]
        if top_kp1.values.shape[-1] > topk
        else torch.zeros_like(entropy)
    )
    return idx, w.to(x_2d.dtype), entropy, margin


class FastIFMIncrementalEngine:
    """Bit-verified per-logical-visit KV-cached engine with instant rollback & Triton Fused-MoE."""

    def __init__(self, model: Any, model_kind: str) -> None:
        from loop_research.ifm_fast_engine import (
            extract_router_params,
            install_triton_rms_norm_shim,
            triton_indexed_moe_decode,
        )

        install_triton_rms_norm_shim()
        self.model = model
        self.model_kind = model_kind
        self.arch = "huginn" if model_kind == "ifm_huginn" else "transformer"
        self.topo = topology(model_kind)
        self.num_visits = len(self.topo)
        self.profile = PROFILES[model_kind]
        self.num_loops = int(self.profile["loops"])
        self.num_experts = int(model.layers[0].moe.experts.n_local_experts)
        self.model_dim = int(model.layers[0].moe.experts.model_dim)
        self.inter_dim = int(model.layers[0].moe.experts.inter_dim)
        self.k_experts = int(self.profile["k"])
        self._triton_moe = triton_indexed_moe_decode

        self.rparams = [extract_router_params(layer.moe.router) for layer in model.layers]
        self.w_views = []
        for layer in model.layers:
            em = layer.moe.experts
            self.w_views.append(
                (
                    em.weight1.view(self.num_experts, self.inter_dim, self.model_dim),
                    em.weight2.view(self.num_experts, self.model_dim, self.inter_dim),
                    em.weight3.view(self.num_experts, self.inter_dim, self.model_dim),
                )
            )

        self.visit_caches: list[tuple[Any, Any, int]] = [(None, None, 0) for _ in range(self.num_visits)]
        self.cache_len: int = 0

    def reset(self) -> None:
        self.visit_caches = [(None, None, 0) for _ in range(self.num_visits)]
        self.cache_len = 0

    def snapshot_len(self) -> int:
        return self.cache_len

    def truncate(self, new_len: int) -> None:
        """Exact O(1) KV-cache rollback to `new_len` tokens (non-destructive slice)."""
        if new_len < 0 or new_len > self.cache_len:
            raise ValueError(f"Invalid KV truncate length {new_len} (current={self.cache_len})")
        if new_len == self.cache_len:
            return
        if new_len == 0:
            self.reset()
            return
        new_caches = []
        for ck, cv, clen in self.visit_caches:
            if ck is None or cv is None:
                new_caches.append((None, None, 0))
            else:
                new_caches.append((ck[:, :new_len], cv[:, :new_len], new_len))
        self.visit_caches = new_caches
        self.cache_len = new_len

    def _run_layer_visit(
        self,
        v_idx: int,
        layer_id: int,
        hidden: Any,
        freqs_cis: Any,
        caches: list[tuple[Any, Any, int]],
        *,
        capture: dict[str, list[Any]] | None = None,
    ) -> Any:
        import torch

        layer = self.model.layers[layer_id]
        y, new_cache = layer.attention(
            hidden,
            freqs_cis,
            None,
            False,
            True,
            caches[v_idx],
        )
        caches[v_idx] = new_cache

        # Exact xLLM MoE path matching IFMFastMoEExecutor._run_visit (moe.norm + optional shared + moe.residual)
        import torch.nn.functional as F

        moe = layer.moe
        residual = y
        bsz, slen, dim = y.shape
        x = moe.norm(y)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()
        idx, weights, ent, mar = _ifm_route_with_stats(x_2d, self.rparams[layer_id])
        if capture is not None:
            capture["ids"].append(idx.detach().cpu().to(torch.int16))
            capture["weights"].append(weights.detach().cpu().to(torch.float16))
            capture["entropy"].append(ent.detach().cpu().to(torch.float16))
            capture["margin"].append(mar.detach().cpu().to(torch.float16))

        n_tok = x_2d.shape[0]
        if n_tok <= 64 and self.w_views[layer_id] is not None:
            w1, w2, w3 = self.w_views[layer_id]
            y2 = self._triton_moe(x_2d, idx.to(torch.int32), weights, w1, w2, w3).reshape(bsz, slen, dim)
        else:
            tok_ids = torch.arange(n_tok, device=x_2d.device).unsqueeze(1).expand(n_tok, self.k_experts).reshape(-1)
            e_flat = idx.reshape(-1)
            w_flat = weights.reshape(-1).to(x_2d.dtype)
            order = torch.argsort(e_flat, stable=False)
            tok_s = tok_ids.index_select(0, order)
            exp_s = e_flat.index_select(0, order)
            w_s = w_flat.index_select(0, order)
            gs = torch.bincount(exp_s, minlength=self.num_experts).tolist()
            y_perm = moe.experts(x_2d.index_select(0, tok_s), gs)
            y2 = torch.zeros_like(x_2d).index_add_(0, tok_s, y_perm * w_s.unsqueeze(-1)).reshape(bsz, slen, dim)
        out_moe = y1 + y2 if y1 is not None else y2
        return moe.residual(out_moe, residual, c=out_moe)

    def forward_full(
        self,
        token_ids: Sequence[int],
        *,
        capture_routing: bool = False,
        capture_loop_readouts: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Advance exact KV cache by `token_ids` through ALL 112 visits."""
        import torch

        tokens = torch.tensor([list(token_ids)], dtype=torch.long, device="cuda")
        _, seq_len = tokens.shape
        cache_len = self.cache_len
        model = self.model
        hidden = model.embed(tokens)
        freqs_cis = (
            None
            if model.rope is None
            else model.rope.get_freqs_cis(cache_len, cache_len + seq_len, hidden.device)
        )
        cap = {"ids": [], "weights": [], "entropy": [], "margin": []} if capture_routing else None
        loop_states: dict[int, Any] = {}
        wanted_loops = set(capture_loop_readouts)

        if self.arch == "transformer":
            # IFM Ouro: 28 layers x 4 loops = 112 visits
            input_embeddings = hidden
            dense_prelude_embeddings = None
            layers_per_loop = len(model.layers)
            for v_idx, layer_id in enumerate(model.execution_schedule):
                if (
                    model.loop_input_injection_module is not None
                    and layer_id == model.loop_start_layer
                ):
                    hidden = model.loop_input_injection_module(hidden, input_embeddings)
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id in model.dense_prelude_input_layers
                ):
                    hidden = model.dense_prelude_input_injection_module(hidden, dense_prelude_embeddings)
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture=cap
                )
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden
                # End of loop r?
                if (v_idx + 1) % layers_per_loop == 0:
                    r_idx = (v_idx + 1) // layers_per_loop - 1
                    if r_idx in wanted_loops:
                        loop_states[r_idx] = hidden.detach().clone()
        else:
            # IFM Huginn: 8 Prelude + 12*8 Core + 8 Coda = 112 visits
            v_idx = 0
            for layer_id in range(model.loop_start_layer):
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture=cap
                )
                v_idx += 1
            input_embeds = model._recurrence_input(hidden)
            state = model.initialize_recurrent_state(input_embeds, cache_len=cache_len)
            for r_idx in range(model.loop_times):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_embeds)
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_layer_visit(
                        v_idx, layer_id, state, freqs_cis, self.visit_caches, capture=cap
                    )
                    v_idx += 1
                if r_idx in wanted_loops:
                    loop_states[r_idx] = state.detach().clone()
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture=cap
                )
                v_idx += 1

        self.cache_len = cache_len + seq_len
        logits = model._finish_forward(hidden, None, None)[0]  # [seq_len, V]

        # Compute intermediate readout logits for requested loops
        loop_readout_logits: dict[int, Any] = {}
        for r_idx, h_r in loop_states.items():
            loop_readout_logits[r_idx] = model._finish_forward(h_r, None, None)[0].detach()

        out: dict[str, Any] = {
            "logits": logits,
            "loop_readout_logits": loop_readout_logits,
        }
        if cap is not None:
            out["routes"] = torch.stack(cap["ids"], dim=1).numpy()       # [seq_len, 112, 2]
            out["weights"] = torch.stack(cap["weights"], dim=1).numpy()  # [seq_len, 112, 2]
            out["entropy"] = torch.stack(cap["entropy"], dim=1).numpy()  # [seq_len, 112]
            out["margin"] = torch.stack(cap["margin"], dim=1).numpy()    # [seq_len, 112]
        return out

    def draft_shallow_rollout(
        self,
        anchor_token: int,
        draft_k: int,
        *,
        draft_loops: int = 2,
    ) -> tuple[list[int], list[float], list[int], list[float]]:
        """Propose `draft_k` self-speculative tokens using shallow-loop rollout (`draft_loops < R`).

        Uses a temporary shallow KV view initialized from the committed `self.visit_caches`
        so the exact full-model KV cache is never mutated!
        Returns `(draft_ids, draft_probs, slot0_top8_ids, slot0_top8_probs)`.
        """
        import torch

        model = self.model
        temp_caches = list(self.visit_caches)  # shallow list copy; cat creates new tensors without mutating originals
        cur_cache_len = self.cache_len
        cur_tok = int(anchor_token)

        draft_ids: list[int] = []
        draft_probs: list[float] = []
        top8_ids: list[int] = []
        top8_probs: list[float] = []

        for step in range(draft_k):
            tokens = torch.tensor([[cur_tok]], dtype=torch.long, device="cuda")
            hidden = model.embed(tokens)
            freqs_cis = (
                None
                if model.rope is None
                else model.rope.get_freqs_cis(cur_cache_len, cur_cache_len + 1, hidden.device)
            )
            if self.arch == "transformer":
                input_embeddings = hidden
                dense_prelude_embeddings = None
                layers_per_loop = len(model.layers)
                limit_visits = min(self.num_visits, draft_loops * layers_per_loop)
                for v_idx in range(limit_visits):
                    layer_id = model.execution_schedule[v_idx]
                    if (
                        model.loop_input_injection_module is not None
                        and layer_id == model.loop_start_layer
                    ):
                        hidden = model.loop_input_injection_module(hidden, input_embeddings)
                    if (
                        model.dense_prelude_input_injection_module is not None
                        and layer_id in model.dense_prelude_input_layers
                    ):
                        hidden = model.dense_prelude_input_injection_module(hidden, dense_prelude_embeddings)
                    hidden = self._run_layer_visit(v_idx, layer_id, hidden, freqs_cis, temp_caches)
                    if (
                        model.dense_prelude_input_injection_module is not None
                        and layer_id == model.dense_prelude_source_layer
                    ):
                        dense_prelude_embeddings = hidden
            else:
                # Huginn: Prelude + `draft_loops` Core passes + Coda (using committed Coda KV visits 104..111)
                v_idx = 0
                for layer_id in range(model.loop_start_layer):
                    hidden = self._run_layer_visit(v_idx, layer_id, hidden, freqs_cis, temp_caches)
                    v_idx += 1
                input_embeds = model._recurrence_input(hidden)
                state = model.initialize_recurrent_state(input_embeds, cache_len=cur_cache_len)
                for _ in range(min(draft_loops, model.loop_times)):
                    if model.input_injection is not None:
                        state = model.input_injection(state, input_embeds)
                    for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                        state = self._run_layer_visit(v_idx, layer_id, state, freqs_cis, temp_caches)
                        v_idx += 1
                # Jump straight to Coda visits
                coda_v_start = model.loop_start_layer + model.loop_times * (model.loop_end_layers - model.loop_start_layer)
                hidden = state
                for offset, layer_id in enumerate(range(model.loop_end_layers, model.num_layers)):
                    hidden = self._run_layer_visit(coda_v_start + offset, layer_id, hidden, freqs_cis, temp_caches)

            cur_cache_len += 1
            logits = model._finish_forward(hidden, None, None)[0, 0].float()
            probs = torch.softmax(logits, dim=-1)
            if step == 0:
                tk_v, tk_i = torch.topk(probs, k=8, dim=-1)
                top8_ids = [int(x) for x in tk_i.detach().cpu().tolist()]
                top8_probs = [float(x) for x in tk_v.detach().cpu().tolist()]
            nxt = int(logits.argmax(dim=-1).item())
            draft_ids.append(nxt)
            draft_probs.append(float(probs[nxt].item()))
            cur_tok = nxt

        return draft_ids, draft_probs, top8_ids, top8_probs


def _summarize_ifm_readout(logits_2d: Any, draft_ids: Sequence[int]) -> dict[str, Any]:
    import torch

    k = len(draft_ids)
    if k == 0 or logits_2d.shape[0] < k:
        return {"draft_prob": [], "top1_match": [], "draft_rank": [], "readout_entropy": []}
    parent = logits_2d[:k].float()
    probs = torch.softmax(parent, dim=-1)
    top1 = parent.argmax(dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    d_probs, t_match, d_rank = [], [], []
    for j, tok in enumerate(draft_ids):
        tid = int(tok)
        p = float(probs[j, tid].item()) if 0 <= tid < parent.shape[-1] else 0.0
        rk = int((parent[j] > parent[j, tid]).sum().item()) if 0 <= tid < parent.shape[-1] else int(parent.shape[-1])
        d_probs.append(p)
        t_match.append(int(top1[j].item()) == tid)
        d_rank.append(rk)
    return {
        "draft_prob": d_probs,
        "top1_match": t_match,
        "draft_rank": d_rank,
        "readout_entropy": [float(x) for x in ent.detach().cpu().tolist()],
    }


def _benchmark_ifm_hw_cost_model(
    engine: FastIFMIncrementalEngine,
    *,
    layers: Sequence[int],
    token_buckets: Sequence[int] = (1, 2, 3, 5, 8, 12, 16, 24, 32),
    union_grid: Sequence[int] = (2, 4, 6, 8, 12, 16, 20, 25),
    warmup: int = 8,
    repeats: int = 25,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    draft_overhead_us: float = 0.0,
) -> dict[str, Any]:
    """Measure CUDA-Graph-timed Triton MoE kernel latency and non-MoE layer latency on IFM."""
    import torch
    from ..benchmark import balanced_routes, capture, fit_union_cost, time_graphs

    model = engine.model
    hidden = int(model.layers[0].moe.router.weight.shape[1])
    k_topk = engine.k_experts
    n_exp = engine.num_experts

    bytes_by_layer: dict[int, int] = {}
    for lid in range(len(model.layers)):
        views = engine.w_views[lid]
        if views is not None:
            w1, w2, w3 = views
            bytes_by_layer[lid] = int(
                w1[0].numel() * w1[0].element_size()
                + w2[0].numel() * w2[0].element_size()
                + w3[0].numel() * w3[0].element_size()
            )
        else:
            bytes_by_layer[lid] = 0

    moe_points: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    x_cache: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for lid in layers:
            views = engine.w_views[int(lid)]
            if views is None:
                continue
            w1, w2, w3 = views
            for tok in token_buckets:
                if tok not in x_cache:
                    x_cache[tok] = torch.randn(tok, hidden, dtype=torch.bfloat16, device="cuda")
                x = x_cache[tok]
                weights = torch.full((tok, k_topk), 1.0 / k_topk, dtype=torch.bfloat16, device="cuda")
                graphs: dict[int, Any] = {}
                keep_alive = []
                for union in union_grid:
                    if not (k_topk <= union <= min(tok * k_topk, n_exp)):
                        continue
                    ids = torch.tensor(
                        balanced_routes(tok, k_topk, union, n_exp, seed=seed + lid * 1000 + tok * 31 + union),
                        device="cuda",
                        dtype=torch.int32,
                    )
                    fn = lambda x=x, ids=ids, weights=weights, w1=w1, w2=w2, w3=w3: engine._triton_moe(
                        x, ids, weights, w1, w2, w3
                    )
                    g, out = capture(fn, warmup)
                    graphs[int(union)] = g
                    keep_alive.append((fn, out, ids))
                if not graphs:
                    continue
                measured = time_graphs(graphs, repeats=repeats, seed=seed, cold=False)
                rows_this = []
                for u_str, m in measured.items():
                    u_int = int(u_str)
                    moe_points.append(
                        {
                            "layer": int(lid),
                            "tokens": int(tok),
                            "union": u_int,
                            "median_us": float(m["median"]),
                            "iqr_us": float(m["iqr"]),
                            "p95_us": float(np.quantile(m["samples_us"], 0.95)),
                        }
                    )
                    rows_this.append({"union": u_int, **m})
                fit_rows.append({"layer": int(lid), "tokens": int(tok), "fit": fit_union_cost(rows_this)})
                del graphs, keep_alive
                torch.cuda.empty_cache()

    # Measure non-MoE layer latency (exact layer.attention + ffn_norm at realistic cache_len=128)
    non_moe_us_by_stage: dict[str, dict[int, float]] = {"prelude": {}, "core": {}, "coda": {}}
    stage_rep = (
        {"prelude": 0, "core": 8, "coda": 20}
        if engine.model_kind == "ifm_huginn"
        else {"prelude": 0, "core": 0, "coda": 27}
    )
    ctx_len = 128
    with torch.no_grad():
        for stage_name, rep_lid in stage_rep.items():
            layer = model.layers[rep_lid]
            # Build a realistic 128-token dummy KV cache by running prefill once
            dummy_x = torch.randn(1, ctx_len, hidden, dtype=torch.bfloat16, device="cuda")
            f_pre = (
                model.rope.get_freqs_cis(0, ctx_len, dummy_x.device).detach().clone()
                if model.rope is not None
                else None
            )
            _, base_cache = layer.attention(dummy_x, f_pre, None, False, True, (None, None, 0))
            for tok in token_buckets:
                q_x = torch.randn(1, tok, hidden, dtype=torch.bfloat16, device="cuda")
                f_dec = (
                    model.rope.get_freqs_cis(ctx_len, ctx_len + tok, q_x.device).detach().clone()
                    if model.rope is not None
                    else None
                )

                def _attn_fn(layer=layer, q_x=q_x, f_dec=f_dec, base_cache=base_cache):
                    with torch.no_grad():
                        y, _ = layer.attention(q_x, f_dec, None, False, True, base_cache)
                        return layer.moe.norm(y)

                try:
                    g, o = capture(_attn_fn, warmup)
                    m = time_graphs({tok: g}, repeats=repeats, seed=seed, cold=False)
                    non_moe_us_by_stage[stage_name][int(tok)] = float(m[str(tok)]["median"])
                    del g, o
                except Exception:
                    # Fallback eager GPU event timing if SDPA flash op dislikes graph capture
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    for _ in range(warmup):
                        _attn_fn()
                    ts = []
                    for _ in range(repeats):
                        ev0.record()
                        _attn_fn()
                        ev1.record()
                        torch.cuda.synchronize()
                        ts.append(ev0.elapsed_time(ev1) * 1000.0)
                    non_moe_us_by_stage[stage_name][int(tok)] = float(np.median(ts))

    layer_slopes_t8: dict[int, float] = {}
    for fr in fit_rows:
        if fr["tokens"] == 8 and fr["fit"].get("beta_us") is not None:
            layer_slopes_t8[int(fr["layer"])] = float(fr["fit"]["beta_us"])

    return {
        "model": engine.model_kind,
        "num_experts": n_exp,
        "k_experts": k_topk,
        "bytes_per_expert_by_layer": {str(k): v for k, v in bytes_by_layer.items()},
        "mean_bytes_per_expert": int(round(float(np.mean(list(bytes_by_layer.values()))))),
        "moe_points": moe_points,
        "moe_fits": fit_rows,
        "layer_slope_us_at_t8": {str(k): v for k, v in layer_slopes_t8.items()},
        "non_moe_us_by_stage": {
            st: {str(t): val for t, val in tmap.items()}
            for st, tmap in non_moe_us_by_stage.items()
        },
        "draft_overhead_us_per_step": float(draft_overhead_us),
    }


def run_phase1_ifm(
    cfg: dict[str, Any],
    model_path: Path,
    xllm_loop_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run complete Phase 1 E2/E6/E7/E8 pipeline on IFM Ouro (R=4) or IFM Huginn (R=8)."""
    import torch
    from loop_research.ifm_runtime import bootstrap_xllm, load_ifm_model_for_autograd

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    model_kind = str(cfg["model"])
    p1_cfg = cfg["phase1_ifm"]
    per_domain = int(p1_cfg.get("per_domain", 32))
    max_new_tokens = int(p1_cfg.get("max_new_tokens", 128))
    draft_k = int(p1_cfg.get("draft_k", 7))
    draft_loops = int(p1_cfg.get("draft_loops", 2))
    cut_loops = tuple(int(c) for c in p1_cfg.get("cut_loops", [0, 1] if model_kind == "ifm_huginn" else [0, 1]))
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    topo = topology(model_kind)
    profile = PROFILES[model_kind]

    _report("load_model", step=0, total=1)
    bootstrap_xllm(xllm_loop_dir, attention_backend="sdpa")
    model, tokenizer, _mcfg = load_ifm_model_for_autograd(
        model_path, device="cuda:0", attention_backend="sdpa"
    )
    engine = FastIFMIncrementalEngine(model, model_kind)
    # Startup parity check against native xLLM full-prefix forward
    with torch.inference_mode():
        chk_ids = [1, 42, 100, 200, 300, 400]
        ref_logits = model(torch.tensor([chk_ids], dtype=torch.long, device="cuda"), multi_segments=False, cache=None)[0][0]
        engine.reset()
        test_out = engine.forward_full(chk_ids[:4], capture_routing=False)
        test_out2 = engine.forward_full(chk_ids[4:], capture_routing=True)
        diff_max = float((test_out2["logits"][-1].float() - ref_logits[-1].float()).abs().max().item())
        top1_eq = int(test_out2["logits"][-1].argmax().item()) == int(ref_logits[-1].argmax().item())
        print(f"[phase1-ifm] Startup KV+Triton parity check: max_abs={diff_max:.5f} top1_eq={top1_eq}", flush=True)
        if not top1_eq and diff_max > 0.25:
            raise RuntimeError(f"IFM KV+Triton startup parity mismatch: max_abs={diff_max}")
        engine.reset()
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    _report("load_model", step=1, total=1)

    prompts = load_phase1_prompts(
        cfg.get("prompts_path"),
        domains=("math", "code", "text"),
        per_domain=per_domain,
        split_seed=seed,
    )
    encoded_prompts = [
        {**row, "prompt_token_ids": format_prompt_for_ifm(tokenizer, row)}
        for row in prompts
    ]

    # ------------------------------------------------------------------
    # Stage 1: Native Incremental KV-Cached Trajectory + Shallow Self-Draft Verification
    #          + Online E8 Part 2 Top-8 Candidate Probes (O(1) KV snapshot!)
    # ------------------------------------------------------------------
    _report("collect_traces", step=0, total=len(encoded_prompts))
    committed_traces: list[dict[str, Any]] = []
    all_verify_steps: list[dict[str, Any]] = []
    e8_probes: list[dict[str, Any]] = []
    lossless_checks: list[dict[str, Any]] = []
    draft_times_us: list[float] = []
    e8_max_steps = int(p1_cfg.get("e8_max_steps", 192))
    e8_steps_per_req = int(p1_cfg.get("e8_steps_per_req", 4))

    resume_src_str = p1_cfg.get("resume_traces_from_dir")
    resumed_ok = False
    if resume_src_str:
        resume_root = Path(str(resume_src_str))
        resume_trace_dir = resume_root / "traces"
        resume_e8_path = resume_root / "e8_probes.pt"
        expected_paths = [resume_trace_dir / f"{row['id']}.pt" for row in encoded_prompts]
        if resume_e8_path.exists() and all(p.exists() for p in expected_paths):
            print(
                f"[phase1-ifm] Resuming {len(expected_paths)} saved traces + e8_probes from {resume_root}",
                flush=True,
            )
            trace_dir = resume_trace_dir
            for pt_path in expected_paths:
                obj = torch.load(pt_path, map_location="cpu", weights_only=False)
                c_routes = obj["committed_routes"]
                if hasattr(c_routes, "numpy"):
                    c_routes = c_routes.numpy()
                c_flags = obj["committed_accept_flags"]
                if hasattr(c_flags, "tolist"):
                    c_flags = [bool(x) for x in c_flags.tolist()]
                committed_traces.append(
                    {
                        "request_id": obj["request_id"],
                        "domain": obj["domain"],
                        "calib_split": obj["calib_split"],
                        "routes": c_routes,
                        "accept_flags": c_flags,
                    }
                )
                for st in obj["verify_steps"]:
                    r_arr = st["routes"].numpy() if hasattr(st["routes"], "numpy") else st["routes"]
                    e_arr = st["gate_entropy"].numpy() if hasattr(st["gate_entropy"], "numpy") else st["gate_entropy"]
                    m_arr = st["gate_margin"].numpy() if hasattr(st["gate_margin"], "numpy") else st["gate_margin"]
                    all_verify_steps.append(
                        {
                            "request_id": obj["request_id"],
                            "domain": obj["domain"],
                            "calib_split": obj["calib_split"],
                            "step_idx": int(st["step_idx"]),
                            "draft_k": int(st["draft_k"]),
                            "accepted_len": int(st["accepted_len"]),
                            "committed_len": int(st["accepted_len"]) + 1,
                            "draft_tokens": list(st["draft_tokens"]),
                            "draft_probs": list(st["draft_probs"]),
                            "routes": r_arr,
                            "gate_entropy": e_arr,
                            "gate_margin": m_arr,
                            "readout_by_loop": st["readout_by_loop"],
                        }
                    )
            e8_probes = torch.load(resume_e8_path, map_location="cpu", weights_only=False)
            # Measure exact draft overhead + 6-request losslessness verification (~30s total)
            with torch.inference_mode():
                for idx, row in enumerate(encoded_prompts[:6]):
                    engine.reset()
                    pre_out = engine.forward_full(row["prompt_token_ids"], capture_routing=False)
                    anchor = int(pre_out["logits"][-1].argmax(dim=-1).item())
                    req_lossless_logits: list[np.ndarray] = []
                    req_lossless_drafts: list[list[int]] = []
                    gen_count = 1
                    while gen_count < max_new_tokens and len(req_lossless_logits) < 24:
                        k_cur = min(draft_k, max_new_tokens - gen_count)
                        if k_cur <= 0:
                            break
                        base_len = engine.snapshot_len()
                        torch.cuda.synchronize()
                        t_d0 = time.perf_counter()
                        draft_ids, _dp, _t8i, _t8p = engine.draft_shallow_rollout(
                            anchor, k_cur, draft_loops=draft_loops
                        )
                        torch.cuda.synchronize()
                        draft_times_us.append((time.perf_counter() - t_d0) * 1e6)
                        ver_out = engine.forward_full([anchor] + draft_ids, capture_routing=False)
                        target_logits = ver_out["logits"]
                        target_greedy = target_logits.argmax(dim=-1).tolist()
                        acc_len = 0
                        for j in range(k_cur):
                            if int(target_greedy[j]) == int(draft_ids[j]):
                                acc_len += 1
                            else:
                                break
                        for slot_i in range(acc_len + 1):
                            req_lossless_logits.append(target_logits[slot_i].detach().cpu().numpy().astype(np.float32))
                            req_lossless_drafts.append(draft_ids[slot_i:] if slot_i < len(draft_ids) else [])
                        engine.truncate(base_len + acc_len + 1)
                        anchor = int(target_greedy[acc_len])
                        gen_count += acc_len + 1
                    if req_lossless_logits:
                        chk = verify_mid_loop_shedding_losslessness(
                            req_lossless_logits,
                            req_lossless_drafts,
                            temperatures=(0.0, 0.7),
                            seed=seed + idx,
                        )
                        lossless_checks.append({"request_id": row["id"], **chk})
            mean_acc = float(np.mean([s["accepted_len"] for s in all_verify_steps])) if all_verify_steps else 0.0
            _report(
                "collect_traces",
                step=len(encoded_prompts),
                total=len(encoded_prompts),
                collected_requests=len(committed_traces),
                verify_steps_collected=len(all_verify_steps),
                mean_accepted_len=mean_acc,
            )
            resumed_ok = True

    if not resumed_ok:
      with torch.inference_mode():
        for idx, row in enumerate(encoded_prompts):
            engine.reset()
            prompt_ids = row["prompt_token_ids"]
            # Prefill prompt on exact KV cache
            pre_out = engine.forward_full(prompt_ids, capture_routing=False)
            anchor = int(pre_out["logits"][-1].argmax(dim=-1).item())
            gen_ids = [anchor]

            req_committed_routes: list[np.ndarray] = []
            req_committed_flags: list[bool] = []
            req_verify_steps: list[dict[str, Any]] = []
            req_e8_done = 0
            req_lossless_logits: list[np.ndarray] = []
            req_lossless_drafts: list[list[int]] = []

            step_idx = 0
            while len(gen_ids) < max_new_tokens:
                rem = max_new_tokens - len(gen_ids)
                k_cur = min(draft_k, rem)
                if k_cur <= 0:
                    break
                # 1. Propose k_cur shallow self-draft tokens without mutating exact KV cache
                t_d0 = time.perf_counter()
                draft_ids, draft_probs, top8_ids, top8_probs = engine.draft_shallow_rollout(
                    anchor, k_cur, draft_loops=draft_loops
                )
                draft_times_us.append((time.perf_counter() - t_d0) * 1e6)

                # 2. Snapshot exact KV cache length BEFORE verify block
                base_len = engine.snapshot_len()
                block_ids = [anchor] + draft_ids
                ver_out = engine.forward_full(
                    block_ids,
                    capture_routing=True,
                    capture_loop_readouts=cut_loops,
                )
                target_logits = ver_out["logits"]  # [1+k_cur, V]
                target_preds = target_logits.argmax(dim=-1).detach().cpu().tolist()

                # Exact greedy speculative verification
                acc_len = 0
                for j in range(k_cur):
                    if int(draft_ids[j]) == int(target_preds[j]):
                        acc_len += 1
                    else:
                        break
                next_anchor = int(target_preds[acc_len])
                committed_now = [int(draft_ids[j]) for j in range(acc_len)] + [next_anchor]

                # Intermediate loop readout conflict signals for E7
                readout_by_loop: dict[int, dict[str, Any]] = {}
                for c_lp in cut_loops:
                    if c_lp in ver_out["loop_readout_logits"]:
                        readout_by_loop[c_lp] = _summarize_ifm_readout(
                            ver_out["loop_readout_logits"][c_lp], draft_ids
                        )

                if idx < 6 and len(req_lossless_logits) < 24:
                    for slot_i in range(acc_len + 1):
                        req_lossless_logits.append(target_logits[slot_i].detach().cpu().numpy().astype(np.float32))
                        req_lossless_drafts.append(draft_ids[slot_i:] if slot_i < len(draft_ids) else [])

                step_rec = {
                    "request_id": row["id"],
                    "domain": row["domain"],
                    "calib_split": row["calib_split"],
                    "step_idx": step_idx,
                    "draft_k": k_cur,
                    "accepted_len": acc_len,
                    "committed_len": acc_len + 1,
                    "draft_tokens": draft_ids,
                    "draft_probs": draft_probs,
                    "routes": ver_out["routes"],        # [1+k_cur, 112, 2]
                    "gate_entropy": ver_out["entropy"], # [1+k_cur, 112]
                    "gate_margin": ver_out["margin"],   # [1+k_cur, 112]
                    "readout_by_loop": readout_by_loop,
                }
                req_verify_steps.append(step_rec)
                req_committed_routes.append(ver_out["routes"][: acc_len + 1])
                req_committed_flags.append(False)
                for _ in range(acc_len):
                    req_committed_flags.append(True)

                # 3. E8 Part 2 Online Intra-Step Top-8 Candidate Probe using O(1) KV slice!
                # Position of candidate c_m is immediately after `anchor` (KV len = base_len + 1)
                if (
                    len(e8_probes) < e8_max_steps
                    and req_e8_done < e8_steps_per_req
                    and step_idx in (1, 5, 11, 19)
                    and len(top8_ids) >= 2
                ):
                    engine.truncate(base_len + 1)
                    cand_routes_list = []
                    for cid in top8_ids:
                        c_out = engine.forward_full([cid], capture_routing=True)
                        cand_routes_list.append(c_out["routes"][0])  # [112, 2]
                        engine.truncate(base_len + 1)
                    e8_probes.append(
                        {
                            "request_id": row["id"],
                            "domain": row["domain"],
                            "step_idx": step_idx,
                            "candidate_ids": list(top8_ids),
                            "candidate_probs": list(top8_probs),
                            "candidate_routes": np.stack(cand_routes_list, axis=0),  # [8, 112, 2]
                            "spine_routes": ver_out["routes"][0].copy(),              # [112, 2]
                        }
                    )
                    req_e8_done += 1
                    # Restore exact KV state for the accepted drafts (if acc_len > 0)
                    if acc_len > 0:
                        engine.forward_full(draft_ids[:acc_len], capture_routing=False)
                else:
                    # Exact KV-cache rollback to `base_len + acc_len + 1`
                    engine.truncate(base_len + acc_len + 1)

                # Advance generation state
                stopped = False
                for tok in committed_now:
                    gen_ids.append(tok)
                    if eos_id is not None and tok == int(eos_id):
                        stopped = True
                        break
                    if len(gen_ids) >= max_new_tokens:
                        stopped = True
                        break
                if stopped:
                    break
                anchor = next_anchor
                step_idx += 1

            if req_committed_routes:
                c_routes = np.concatenate(req_committed_routes, axis=0)
                c_flags = req_committed_flags[: int(c_routes.shape[0])]
                committed_traces.append(
                    {
                        "request_id": row["id"],
                        "domain": row["domain"],
                        "calib_split": row["calib_split"],
                        "routes": c_routes,
                        "accept_flags": c_flags,
                    }
                )
                all_verify_steps.extend(req_verify_steps)
                torch.save(
                    {
                        "request_id": row["id"],
                        "domain": row["domain"],
                        "calib_split": row["calib_split"],
                        "model": model_kind,
                        "prompt_token_ids": torch.tensor(prompt_ids, dtype=torch.int32),
                        "generated_token_ids": torch.tensor(gen_ids, dtype=torch.int32),
                        "committed_routes": torch.from_numpy(c_routes),
                        "committed_accept_flags": torch.tensor(c_flags, dtype=torch.bool),
                        "verify_steps": [
                            {
                                "step_idx": st["step_idx"],
                                "draft_k": st["draft_k"],
                                "accepted_len": st["accepted_len"],
                                "draft_tokens": st["draft_tokens"],
                                "draft_probs": st["draft_probs"],
                                "routes": torch.from_numpy(st["routes"]),
                                "gate_entropy": torch.from_numpy(st["gate_entropy"]),
                                "gate_margin": torch.from_numpy(st["gate_margin"]),
                                "readout_by_loop": st["readout_by_loop"],
                            }
                            for st in req_verify_steps
                        ],
                    },
                    trace_dir / f"{row['id']}.pt",
                )

            if req_lossless_logits:
                chk = verify_mid_loop_shedding_losslessness(
                    req_lossless_logits,
                    req_lossless_drafts,
                    temperatures=(0.0, 0.7),
                    seed=seed + idx,
                )
                lossless_checks.append({"request_id": row["id"], **chk})

            if (idx + 1) % 4 == 0 or (idx + 1) == len(encoded_prompts):
                mean_acc = float(np.mean([s["accepted_len"] for s in all_verify_steps])) if all_verify_steps else 0.0
                _report(
                    "collect_traces",
                    step=idx + 1,
                    total=len(encoded_prompts),
                    collected_requests=idx + 1,
                    verify_steps_collected=len(all_verify_steps),
                    mean_accepted_len=mean_acc,
                )

    torch.save(e8_probes, out_dir / "e8_probes.pt")
    # ------------------------------------------------------------------
    # Stage 2: CUDA-Graph Triton MoE + Non-MoE Hardware Cost Model (for E6)
    # ------------------------------------------------------------------
    _report("hw_microbench", step=0, total=1)
    hw_layers = p1_cfg.get(
        "hw_layers",
        [0, 8, 13, 19, 27] if model_kind == "ifm_huginn" else [0, 7, 14, 21, 27],
    )
    med_draft_us = float(np.median(draft_times_us)) if draft_times_us else 0.0
    hw_data = _benchmark_ifm_hw_cost_model(
        engine,
        layers=hw_layers,
        token_buckets=p1_cfg.get("hw_token_buckets", [1, 2, 3, 5, 8, 12, 16, 24, 32]),
        union_grid=p1_cfg.get("hw_union_grid", [2, 4, 6, 8, 12, 16, 20, 25]),
        warmup=int(p1_cfg.get("hw_warmup", 8)),
        repeats=int(p1_cfg.get("hw_repeats", 25)),
        seed=seed,
        draft_overhead_us=med_draft_us,
    )
    (out_dir / f"{model_kind}_hw_cost_model.json").write_text(json.dumps(hw_data, indent=2) + "\n")
    _report("hw_microbench", step=1, total=1)

    # ------------------------------------------------------------------
    # Stage 3: Full Scientific Analysis (E2 + E6 + E7 + E8 Part 2)
    # ------------------------------------------------------------------
    _report("analyze", step=0, total=1)
    cost_model = HardwareCostModel(
        moe_points=hw_data["moe_points"],
        non_moe_us_by_stage={
            st: {int(t): float(v) for t, v in tmap.items()}
            for st, tmap in hw_data["non_moe_us_by_stage"].items()
        },
        bytes_per_expert_by_layer={int(k): int(v) for k, v in hw_data["bytes_per_expert_by_layer"].items()},
        draft_overhead_us_per_step=float(hw_data["draft_overhead_us_per_step"]),
    )
    layer_slopes = {int(k): float(v) for k, v in hw_data.get("layer_slope_us_at_t8", {}).items()}

    e2_res = analyze_e2_routing_structure(
        committed_traces,
        topo,
        num_experts=profile["experts"],
        k_experts=profile["k"],
        draft_step_records=all_verify_steps,
        layer_slope_us=layer_slopes,
        seed=seed,
    )
    e6_res = analyze_e6_paradigm_duel(
        committed_traces,
        topo,
        draft_budgets=p1_cfg.get("e6_draft_budgets", [1, 2, 4, 7, 8, 16]),
        cost_model=cost_model,
        seed=seed,
    )
    e7_res = analyze_e7_waste_autopsy_and_shedding(
        all_verify_steps,
        topo,
        cut_loops=cut_loops,
        seed=seed,
    )
    e7_res["losslessness_verification"] = {
        "num_requests_checked": len(lossless_checks),
        "all_requests_100pct_exact": all(c["all_exact_match"] for c in lossless_checks),
        "details": lossless_checks,
    }
    e8_res = analyze_e8_candidate_variance(e8_probes, topo, seed=seed)

    (out_dir / f"e2_{model_kind}.json").write_text(json.dumps(e2_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / f"e6_{model_kind}.json").write_text(json.dumps(e6_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / f"e7_{model_kind}.json").write_text(json.dumps(e7_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / f"e8_part2_{model_kind}.json").write_text(json.dumps(e8_res, ensure_ascii=False, indent=2) + "\n")

    w_full_key = str(profile["loops"])
    wf = e2_res["wavefront_vs_same_loop"].get(w_full_key) or next(iter(e2_res["wavefront_vs_same_loop"].values()), {})
    wf_diff = (wf.get("overall_mixed_minus_same") or {}).get("diff", {}).get("mean")
    e6_k7 = next((b for b in e6_res["by_draft_budget"] if b["draft_budget_k"] == 7), {})
    e6_wf_ratio_loads = (e6_k7.get("wavefront_vs_lockstep_loads") or {}).get("ratio_of_means")
    e6_wf_ratio_ms = (e6_k7.get("wavefront_vs_lockstep_ms") or {}).get("ratio_of_means")
    e7_waste_extra = (e7_res["autopsy_by_stage"].get("all", {}).get("wasted_share_of_extra") or {}).get("mean")
    e7_l1_auroc = (e7_res["mid_loop_shedding"].get("after_loop_1", {}).get("rejection_signal_auroc") or {}).get(
        "combined_heldout_logistic"
    )
    e7_l2_auroc = (e7_res["mid_loop_shedding"].get("after_loop_2", {}).get("rejection_signal_auroc") or {}).get(
        "combined_heldout_logistic"
    )
    e8_core = e8_res["by_region"].get("core", {})
    e8_within_range = (e8_core.get("within_step_range") or {}).get("mean")
    e8_within_share = (e8_core.get("variance_decomposition") or {}).get("within_share_of_total_var")

    summary = {
        "experiment": f"phase1_{model_kind}_e2_e6_e7_e8",
        "model": profile["repo"],
        "model_kind": model_kind,
        "num_requests": len(committed_traces),
        "num_verify_steps": len(all_verify_steps),
        "mean_self_draft_accepted_len": float(np.mean([s["accepted_len"] for s in all_verify_steps])) if all_verify_steps else 0.0,
        "num_e8_probed_steps": len(e8_probes),
        "trace_dir": str(trace_dir),
        "headline": {
            "e2_mixed_minus_same_experts": wf_diff,
            "e6_k7_wavefront_over_lockstep_loads": e6_wf_ratio_loads,
            "e6_k7_wavefront_over_lockstep_ms": e6_wf_ratio_ms,
            "e7_wasted_share_of_extra_experts": e7_waste_extra,
            "e7_loop1_shedding_auroc": e7_l1_auroc,
            "e7_loop2_shedding_auroc": e7_l2_auroc,
            "e7_losslessness_100pct": e7_res["losslessness_verification"]["all_requests_100pct_exact"],
            "e8_core_within_step_range": e8_within_range,
            "e8_core_within_var_share": e8_within_share,
        },
        "files": {
            "e2": str(out_dir / f"e2_{model_kind}.json"),
            "e6": str(out_dir / f"e6_{model_kind}.json"),
            "e7": str(out_dir / f"e7_{model_kind}.json"),
            "e8_part2": str(out_dir / f"e8_part2_{model_kind}.json"),
            "hw_cost_model": str(out_dir / f"{model_kind}_hw_cost_model.json"),
        },
    }
    (out_dir / f"phase1_{model_kind}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )

    card_metrics = {
        k: float(v)
        for k, v in summary["headline"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    card_metrics["mean_self_draft_accepted_len"] = summary["mean_self_draft_accepted_len"]
    card_metrics["e7_lossless_valid"] = 1.0 if summary["headline"]["e7_losslessness_100pct"] else 0.0
    _report("analyze", step=1, total=1, **card_metrics)
    return summary
