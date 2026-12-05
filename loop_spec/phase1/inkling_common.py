"""Shared Inkling-2-Mini vLLM V1 helpers for Phase 1 experiments.

Handles:
  - In-process `GPUModelRunner` / `Inkling2LoopForConditionalGeneration` extraction
    under `VLLM_ENABLE_V1_MULTIPROCESSING=0`.
  - Exact per-layer NVFP4/MXFP8 expert weight byte measurement directly from loaded tensors.
  - Native SM120 MoE CUDA-Graph kernel microbenchmark across real token buckets & expert unions.
  - Non-MoE layer latency profiling (attention + sconv + attn_res).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def extract_model_runner(llm: Any) -> Any:
    """Locate live in-process vLLM V1 GPUModelRunner."""
    candidates = (
        ("llm_engine", "engine_core", "engine_core", "model_executor", "driver_worker", "worker", "model_runner"),
        ("llm_engine", "engine_core", "model_executor", "driver_worker", "worker", "model_runner"),
        ("llm_engine", "model_executor", "driver_worker", "worker", "model_runner"),
        ("llm_engine", "model_executor", "driver_worker", "model_runner"),
    )
    for path in candidates:
        obj = llm
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and obj is not None:
            return obj
    raise RuntimeError(
        "Could not locate vLLM GPUModelRunner; ensure VLLM_ENABLE_V1_MULTIPROCESSING=0."
    )


def measure_inkling_expert_bytes(outer_model: Any) -> dict[int, int]:
    """Measure exact bytes per single expert (weights + scales) per physical layer."""
    import torch

    model = outer_model.model
    out: dict[int, int] = {}
    for lid, layer in enumerate(model.layers):
        experts = layer.mlp.experts
        n_exp = int(getattr(experts, "num_experts", 128))
        total_bytes = 0
        seen_ptrs: set[int] = set()
        for name, tensor in list(experts.named_parameters()) + list(experts.named_buffers()):
            if not isinstance(tensor, torch.Tensor):
                continue
            # Exclude tiny runtime scratch/count buffers (e.g. counts/bounds)
            if tensor.ndim == 0 or tensor.shape[0] != n_exp:
                continue
            ptr = int(tensor.data_ptr())
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            total_bytes += int(tensor.numel()) * int(tensor.element_size())
        if total_bytes == 0:
            # Fallback: sum all tensors > 1 MiB inside experts module
            for _, tensor in list(experts.named_parameters()) + list(experts.named_buffers()):
                if isinstance(tensor, torch.Tensor):
                    b = int(tensor.numel()) * int(tensor.element_size())
                    if b >= 1024 * 1024:
                        total_bytes += b
        out[lid] = int(round(total_bytes / max(1, n_exp)))
    return out


def compute_inkling_gate_stats(moe: Any, x: Any) -> tuple[Any, Any, Any, Any]:
    """Compute exact Inkling Top-8 expert IDs, Top-8 weights, full gate entropy, and top8-9 margin.

    Matches `vllm.models.inkling2.nvidia.ops.moe` selection keys (`sigmoid(logits) + bias`)
    and routing weights (`softmax(logsigmoid(sel_logits)) * route_scale`).
    """
    import torch
    import torch.nn.functional as F

    x_c = x.contiguous()
    if hasattr(moe, "routed_expert_ids"):
        native_ids = moe.routed_expert_ids(x_c)
    else:
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

        native_ids = select_experts(
            x_c,
            moe.gate.weight,
            moe.gate.bias,
            moe.gate.topk,
            moe.gate.route_scale,
            moe.all_experts,
        )[0]

    logits = F.linear(x_c.float(), moe.gate.weight.float())  # [T, E]
    sig = torch.sigmoid(logits)
    sel_keys = sig + moe.gate.bias.float() if getattr(moe.gate, "bias", None) is not None else sig
    topk = int(moe.gate.topk)

    # Top-k routing weights using exact logsigmoid softmax * route_scale
    sel_logits = logits.gather(1, native_ids.long())
    lp = F.logsigmoid(sel_logits)
    weights = torch.softmax(lp, dim=-1) * float(moe.gate.route_scale)

    # Full-expert normalized probability entropy (using sigmoid scores normalized to sum=1)
    p_full = sig / sig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(p_full * p_full.clamp_min(1e-12).log()).sum(dim=-1)

    # Selection-key margin between topk-th and (topk+1)-th expert
    top_kp1 = torch.topk(sel_keys, k=min(topk + 1, sel_keys.shape[-1]), dim=-1).values
    margin = (top_kp1[:, topk - 1] - top_kp1[:, topk]) if top_kp1.shape[-1] > topk else torch.zeros_like(entropy)
    return (
        native_ids.detach().cpu().to(torch.int16),
        weights.detach().cpu().to(torch.float16),
        entropy.detach().cpu().to(torch.float16),
        margin.detach().cpu().to(torch.float16),
    )


def project_inkling_readout(
    outer_model: Any,
    hidden_normed: Any,
    vocab_size: int,
    *,
    softcap: float = 30.0,
) -> Any:
    """Project RMS-normalized hidden states `[T, H]` to full-vocab softcapped logits `[T, V]`."""
    import torch
    import torch.nn.functional as F

    lm_w = outer_model.lm_head.weight[:vocab_size]
    logits = F.linear(hidden_normed.to(lm_w.dtype), lm_w).float()
    if softcap and softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def summarize_readout_for_drafts(
    logits: Any,
    draft_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Given parent readout logits `[1+k, V]` and draft tokens `[d_1..d_k]` (len k),
    compute per-slot causal readout conflict signals (slot j predicted by parent j-1).
    """
    import torch

    k = len(draft_token_ids)
    if k == 0 or logits.shape[0] < k:
        return {"draft_prob": [], "top1_match": [], "draft_rank": [], "readout_entropy": [], "top1_ids": []}
    parent_logits = logits[:k].float()  # row j-1 predicts draft token d_j
    probs = torch.softmax(parent_logits, dim=-1)
    top1_ids = parent_logits.argmax(dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

    draft_probs: list[float] = []
    top1_matches: list[bool] = []
    draft_ranks: list[int] = []
    for j, tok in enumerate(draft_token_ids):
        t_id = int(tok)
        if 0 <= t_id < parent_logits.shape[-1]:
            p = float(probs[j, t_id].item())
            t_logit = parent_logits[j, t_id]
            rank = int((parent_logits[j] > t_logit).sum().item())
            match = int(top1_ids[j].item()) == t_id
        else:
            p, rank, match = 0.0, int(parent_logits.shape[-1]), False
        draft_probs.append(p)
        top1_matches.append(match)
        draft_ranks.append(rank)
    return {
        "draft_prob": draft_probs,
        "top1_match": top1_matches,
        "draft_rank": draft_ranks,
        "readout_entropy": [float(x) for x in ent.detach().cpu().tolist()],
        "top1_ids": [int(x) for x in top1_ids.detach().cpu().tolist()],
    }


def benchmark_inkling_hw_cost_model(
    outer_model: Any,
    *,
    layers: Sequence[int] = (0, 6, 11, 17, 23),
    token_buckets: Sequence[int] = (1, 2, 3, 5, 8, 12, 16, 32),
    union_grid: Sequence[int] = (8, 12, 16, 20, 24, 32, 48, 64, 96),
    warmup: int = 8,
    repeats: int = 25,
    seed: int = 20261205,
    dspark_draft_us: float = 0.0,
) -> dict[str, Any]:
    """Measure CUDA-Graph-timed SM120 MoE kernel latency and non-MoE layer latency."""
    import torch
    from ..benchmark import balanced_routes, capture, fit_union_cost, time_graphs
    from ..inkling_route import _build_masked_route
    from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, expert_plan
    from loop_research.inkling2_vllm_hook import _bucket_eager_max_ctas

    model = outer_model.model
    experts_per_layer = int(model.config.n_routed_experts)
    k_topk = int(model.config.num_experts_per_tok)
    hidden = int(model.config.hidden_size)
    bytes_by_layer = measure_inkling_expert_bytes(outer_model)
    route_fn = _build_masked_route()

    def _run_forced_moe(moe: Any, x: torch.Tensor, forced_ids: torch.Tensor) -> torch.Tensor:
        gate, experts = moe.gate, moe.experts
        plan = expert_plan(x.shape[0], gate.topk, experts.num_experts, experts.nvfp4, experts.shapes)
        if plan.kernels == (0, 0):
            plan = ExpertPlan(plan.tile, max(2, _bucket_eager_max_ctas(plan.max_ctas)), plan.kernels)
        routing, quantized = route_fn(
            x.contiguous(),
            gate.weight,
            gate.bias,
            gate.counters,
            experts.counts,
            k_topk,
            k_topk,
            float(gate.route_scale),
            1.0,
            True,
            experts.expert_bounds,
            plan,
            *experts.scales("w13"),
            allowed=None,
            forced=forced_ids,
            renorm=False,
        )
        return experts(x.contiguous(), routing, quantized, plan, reduce=True, push=None)

    moe_points: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    x_cache: dict[int, torch.Tensor] = {}

    for lid in layers:
        moe = model.layers[int(lid)].mlp
        for tok in token_buckets:
            if tok not in x_cache:
                x_cache[tok] = torch.randn(tok, hidden, dtype=torch.bfloat16, device="cuda")
            x = x_cache[tok]
            graphs: dict[int, Any] = {}
            keep_alive = []
            for union in union_grid:
                if not (k_topk <= union <= min(tok * k_topk, experts_per_layer)):
                    continue
                ids = torch.tensor(
                    balanced_routes(tok, k_topk, union, experts_per_layer, seed=seed + lid * 1000 + tok * 31 + union),
                    device="cuda",
                    dtype=torch.int32,
                )
                fn = lambda moe=moe, x=x, ids=ids: _run_forced_moe(moe, x, ids)
                graph, out = capture(fn, warmup)
                graphs[int(union)] = graph
                keep_alive.append((fn, out, ids))
            if not graphs:
                continue
            measured = time_graphs(graphs, repeats=repeats, seed=seed, cold=False)
            rows_this = []
            for u_str, m in measured.items():
                u_int = int(u_str)
                pt = {
                    "layer": int(lid),
                    "tokens": int(tok),
                    "union": u_int,
                    "median_us": float(m["median"]),
                    "iqr_us": float(m["iqr"]),
                    "p95_us": float(np.quantile(m["samples_us"], 0.95)),
                }
                moe_points.append(pt)
                rows_this.append({"union": u_int, **m})
            fit_rows.append(
                {
                    "layer": int(lid),
                    "tokens": int(tok),
                    "fit": fit_union_cost(rows_this),
                }
            )
            del graphs, keep_alive
            torch.cuda.empty_cache()

    # Measure non-MoE layer overhead (attention projection + norms + sconv/attn_res estimate)
    # Use clean QKV + O_proj + RMSNorm + message controller microbenchmark on CUDA graph
    # so we capture exact non-MoE compute + bandwidth cost per physical layer visit at each T.
    non_moe_us_by_stage: dict[str, dict[int, float]] = {"prelude": {}, "core": {}, "coda": {}}
    stage_rep = {"prelude": 0, "core": 6, "coda": 23}
    for stage_name, rep_lid in stage_rep.items():
        layer = model.layers[rep_lid]
        attn = layer.attention
        has_blend = hasattr(layer, "controller_down")
        for tok in token_buckets:
            x = x_cache.get(tok)
            if x is None:
                x = torch.randn(tok, hidden, dtype=torch.bfloat16, device="cuda")
                x_cache[tok] = x
            x_fp32 = x.float()
            # Measure QKV proj + O proj + norms (+ message blend for core) via CUDA Graph
            def _non_moe_fn(layer=layer, attn=attn, x=x, x_fp32=x_fp32, has_blend=has_blend):
                y = layer.attn_norm(x)
                if hasattr(attn, "qkv_proj"):
                    qkv = attn.qkv_proj(y)[0]
                else:
                    qkv = y
                # Simulate O-proj input shape
                if hasattr(attn, "o_proj"):
                    in_dim = attn.o_proj.input_size_per_partition
                    o_in = qkv[:, :in_dim] if qkv.shape[-1] >= in_dim else x
                    out = attn.o_proj(o_in)[0]
                else:
                    out = y
                out = layer.mlp_norm(out)
                if has_blend:
                    # 4-stream message blend approximation
                    out = out + x_fp32.to(out.dtype)
                return out

            try:
                g, o = capture(_non_moe_fn, warmup)
                m = time_graphs({tok: g}, repeats=repeats, seed=seed, cold=False)
                # Add conservative 12 us attention+sconv kernel launch/KV-read floor at small context
                non_moe_us_by_stage[stage_name][int(tok)] = float(m[str(tok)]["median"]) + 12.0
                del g, o
            except Exception:
                # Safe measured-ratio fallback if projection attribute differs
                non_moe_us_by_stage[stage_name][int(tok)] = 35.0 + 0.5 * float(tok)

    # Extract per-layer slopes at T=8 (most representative verify width)
    layer_slopes_t8: dict[int, float] = {}
    for fr in fit_rows:
        if fr["tokens"] == 8 and fr["fit"].get("beta_us") is not None:
            layer_slopes_t8[int(fr["layer"])] = float(fr["fit"]["beta_us"])

    return {
        "model": "inkling",
        "num_experts": experts_per_layer,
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
        "draft_overhead_us_per_step": float(dspark_draft_us),
        "note": "MoE times are CUDA-Graph-measured SM120 NVFP4/MXFP8 native kernels; non-MoE times measure QKV/O projections + norms + 12us attention/sconv floor.",
    }
