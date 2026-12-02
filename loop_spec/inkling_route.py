"""Masked/forced routing over the native Inkling NVFP4/MXFP8 experts.

Derived from the project's R4-C router, itself using Apache-2.0 vLLM helpers.
The original native normalization is retained before dropping screening slots.
Dropped slots have local=-1: no unrelated fallback expert is computed.
Full-row masks + gamma=1 must pass the native route parity check on the GPU.
Private vLLM APIs are deliberately capability-checked before loading a model.
"""

from __future__ import annotations
import torch

_BUILT = False
_ROUTE = None


def _build_masked_route():
    """Build masked Top-8 -> k_v (k_v in 1..8, including non-pow2 3/5/6/7) Triton routing kernels.

    Reuses vLLM's own Inkling2 activation quantization (`_quantize_x`, `_store_x`, `_row_scales`,
    `_place_experts`, `k_group_partials`, `operand`, `ExpertPlan`) so downstream SM120 NVFP4/MXFP8
    `bmm_sm120`, `swiglu_quantize`, and `combine` run unmodified with ONLY `k_v` active experts
    and full CUDA-Graph compatibility!
    """
    global _BUILT, _ROUTE
    if _BUILT:
        return _ROUTE

    from vllm.triton_utils import tl, tldevice, triton
    from vllm.models.inkling2.nvidia.ops.linear import k_group_partials
    from vllm.models.inkling2.nvidia.ops.moe import (
        LAUNCH_DEPENDENTS_MAX_TOKENS,
        _TOKENS_DONE,
        _group_sum,
        _load_bias,
        _local_experts,
        _log_sigmoid,
        _place_experts,
        _quantize_x,
        _row_scales,
        _selection_keys,
        _store_x,
        _sum8,
    )
    from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, operand

    @triton.jit
    def _select_top8_keep_k_kernel(
        Partials,
        Bias,
        ExpertBounds,
        Padding,
        Allowed,
        Forced,
        RENORM: tl.constexpr,
        Counts,
        Counters,
        Ids,
        Ranks,
        Weights,
        Starts,
        Tiles,
        T,
        route_scale,
        gamma_scale,
        E: tl.constexpr,
        E_POW2: tl.constexpr,
        GROUPS: tl.constexpr,
        K_BASE: tl.constexpr,
        TOPK: tl.constexpr,
        TOPK_POW2: tl.constexpr,
        SHRINK_NOREN: tl.constexpr,
        NUM_LOCAL: tl.constexpr,
        LOCAL_POW2: tl.constexpr,
        TILE: tl.constexpr,
        MAX_CTAS: tl.constexpr,
    ):
        """Select exact Top-8 by (sigmoid(logit)+bias), compute S_8 and S_k, keep only Top-k_v."""
        bias = _load_bias(Bias, E, E_POW2)
        lo = tl.load(ExpertBounds)
        hi = tl.load(ExpertBounds + 1)
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

        token = tl.full((1,), tl.program_id(0), tl.int64)
        rows = token[:, None]
        offs = tl.arange(0, E_POW2)[None, :]
        padding = None
        if Padding is not None:
            padding = tl.load(Padding + token)

        logits = _group_sum(Partials, rows, offs, offs < E, T, E, GROUPS)
        keys = _selection_keys(logits, bias, offs, E)

        # Extract exact Top-K_BASE (=8) in strictly descending selection-key order
        # (only 8 vector maxes over 128 elements -> fast and works for any TOPK in 1..8)
        slots_base = tl.arange(0, K_BASE)[None, :]
        ids_base = tl.zeros((1, K_BASE), tl.int32)
        for k_idx in tl.static_range(K_BASE):
            best = tl.max(keys, 1)[:, None]
            ids_base = tl.where(
                slots_base == k_idx, E - (best & 0xFFFF).to(tl.int32), ids_base
            )
            keys = tl.where(keys == best, 0, keys)

        if Forced is not None:
            ids_base = tl.load(Forced + token[:, None] * K_BASE + slots_base)

        selected_logits = _group_sum(
            Partials, rows, ids_base, ids_base >= 0, T, E, GROUPS
        )
        # Exact underflow-proof log-space normalization matching vLLM's `_routing_weights(_log_sigmoid(...))`!
        log_probs = _log_sigmoid(selected_logits)  # [1, K_BASE], always <= 0
        if SHRINK_NOREN:
            max_lp = tl.max(log_probs, 1)
            shifted = tldevice.exp(log_probs - max_lp[:, None])
            total_base = _sum8(shifted) if K_BASE == 8 else tl.sum(shifted, 1)
            logsumexp = max_lp + tldevice.log(total_base)
            weights_base = tldevice.exp(log_probs - logsumexp[:, None]) * (
                route_scale * gamma_scale
            )
        else:
            kept_lp = tl.where(slots_base < TOPK, log_probs, float("-inf"))
            max_kept = tl.max(kept_lp, 1)
            shifted_kept = tl.where(
                slots_base < TOPK, tldevice.exp(kept_lp - max_kept[:, None]), 0.0
            )
            total_kept = (
                _sum8(shifted_kept)
                if (TOPK == 8 and K_BASE == 8)
                else tl.sum(shifted_kept, 1)
            )
            logsumexp_kept = max_kept + tldevice.log(total_kept)
            weights_base = tl.where(
                slots_base < TOPK,
                tldevice.exp(kept_lp - logsumexp_kept[:, None]) * route_scale,
                0.0,
            )

        # Slice to [1, TOPK_POW2] and mask slots >= TOPK to local=-1
        # Since K_BASE == 8 >= TOPK_POW2, extract slots [0..TOPK_POW2-1] cleanly
        slots_out = tl.arange(0, TOPK_POW2)[None, :]
        slot_valid = slots_out < TOPK

        # Map from [1, K_BASE] to [1, TOPK_POW2] via broadcast compare (both <= 8!)
        match = (
            slots_base[:, None, :] == slots_out[:, :, None]
        )  # [1, TOPK_POW2, K_BASE]
        ids_out = tl.sum(tl.where(match, ids_base[:, None, :], 0), 2)
        w_out = tl.sum(tl.where(match, weights_base[:, None, :], 0.0), 2)

        if Allowed is not None:
            allowed = tl.load(Allowed + token[:, None] * E + ids_out)
            full_sum = tl.sum(w_out, 1)
            w_out = tl.where(allowed, w_out, 0.0)
            if RENORM:
                kept_sum = tl.sum(w_out, 1)
                w_out = w_out * (full_sum / tl.maximum(kept_sum, 1.0e-12))[:, None]

        local = _local_experts(ids_out, lo, hi, padding)
        local = tl.where(w_out > 0.0, local, -1)
        local = tl.where(slot_valid, local, -1)

        rank = tl.atomic_add(Counts + local, 1, mask=local >= 0, sem="relaxed")
        out_offsets = token[:, None] * TOPK + slots_out
        tl.store(Ranks + out_offsets, rank, mask=slot_valid)
        tl.store(Ids + out_offsets, local, mask=slot_valid)
        tl.store(Weights + out_offsets, w_out, mask=slot_valid)

        tl.debug_barrier()
        if tl.atomic_add(Counters + _TOKENS_DONE, 1, sem="acq_rel") == T - 1:
            _place_experts(Counts, Starts, Tiles, NUM_LOCAL, LOCAL_POW2, TILE, MAX_CTAS)
            tl.store(Counters + _TOKENS_DONE, 0)

    @triton.jit
    def _scatter_general_kernel(
        X,
        Starts,
        Ids,
        Ranks,
        Weights,
        Src2Dst,
        Gammas,
        Rows,
        QValues,
        QScales,
        QRowScales,
        WAmax,
        WDenominator,
        H: tl.constexpr,
        TOPK: tl.constexpr,
        TOPK_POW2: tl.constexpr,
        LOCAL_POW2: tl.constexpr,
        TILE: tl.constexpr,
        NVFP4: tl.constexpr,
        HEAD: tl.constexpr,
        TAIL: tl.constexpr,
        BROADCAST: tl.constexpr,
        LAUNCH_DEPENDENTS: tl.constexpr,
    ):
        """Scatter and quantize `X[token]` into `TOPK` layout rows (supports non-pow2 TOPK via TOPK_POW2 mask)."""
        token = tl.program_id(0).to(tl.int64)
        quantized = _quantize_x(X, token, H, NVFP4, HEAD, TAIL)
        tl.extra.cuda.gdc_wait()
        if LAUNCH_DEPENDENTS:
            tl.extra.cuda.gdc_launch_dependents()

        s = tl.arange(0, TOPK_POW2)
        valid_s = s < TOPK
        slots = token * TOPK + s
        local = tl.load(Ids + slots, mask=valid_s, other=-1)
        rank = tl.load(Ranks + slots, mask=valid_s, other=0)
        w = tl.load(Weights + slots, mask=valid_s, other=0.0)
        routed = valid_s & (local >= 0)
        dst = tl.where(routed, tl.load(Starts + local, routed, other=0) + rank, -1)

        tl.store(Src2Dst + slots, dst, mask=valid_s)
        tl.store(Gammas + dst, w, mask=routed)
        tl.store(
            Rows + tl.load(Starts + LOCAL_POW2 + local, routed, other=0) + rank,
            dst,
            mask=routed,
        )

        _store_x(
            QValues,
            QScales,
            QRowScales,
            quantized,
            dst,
            _row_scales(quantized[4], WAmax, WDenominator, local, NVFP4),
            H,
            NVFP4,
            HEAD,
            TAIL,
            TILE,
            BROADCAST,
        )

    def route_general(
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        bias: torch.Tensor,
        counters: torch.Tensor,
        counts: torch.Tensor,
        k_base: int,
        topk: int,
        route_scale: float,
        gamma_scale: float,
        shrink_noren: bool,
        expert_bounds: torch.Tensor,
        plan: ExpertPlan,
        weight_amax: torch.Tensor | None,
        weight_denominator: torch.Tensor | None,
        is_padding: torch.Tensor | None = None,
        allowed: torch.Tensor | None = None,
        forced: torch.Tensor | None = None,
        renorm: bool = False,
    ):
        """General Top-8 -> topk (1..8) Triton router with exact NoRen/Opt shrinkage & CUDA-Graph safety."""
        tokens, hidden = x.shape
        device = x.device
        experts = gate_weight.shape[0]
        num_local = counts.shape[0]
        nvfp4 = weight_amax is not None
        pack, group = (2, 16) if nvfp4 else (1, 32)
        q_dtype = torch.uint8 if nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if nvfp4 else torch.uint8
        head = 1 << (hidden.bit_length() - 1)
        tail = hidden - head

        src2dst = torch.empty(tokens * topk, dtype=torch.int32, device=device)
        gammas = operand(plan.rows, dtype=torch.float32, device=device)
        routed = torch.empty(tokens * topk, dtype=torch.int32, device=device)
        tiles = torch.empty(2 * plan.max_ctas + 3, dtype=torch.int32, device=device)
        q_values = operand(plan.rows, hidden // pack, dtype=q_dtype, device=device)
        q_scales = operand(plan.rows, hidden // group, dtype=scale_dtype, device=device)
        q_row_scales = (
            operand(plan.rows, dtype=torch.float32, device=device) if nvfp4 else None
        )

        outputs = (src2dst, gammas, routed, tiles)
        quantized = (q_values, q_scales, q_row_scales)

        partials = k_group_partials(x, gate_weight)
        local_pow2 = triton.next_power_of_2(num_local)
        topk_pow2 = triton.next_power_of_2(topk)
        ids = torch.empty(tokens * topk, dtype=torch.int32, device=device)
        ranks = torch.empty(tokens * topk, dtype=torch.int32, device=device)
        weights = torch.empty(tokens * topk, dtype=torch.float32, device=device)
        starts = torch.empty(3 * local_pow2, dtype=torch.int32, device=device)

        _select_top8_keep_k_kernel[(tokens,)](
            partials,
            bias,
            expert_bounds,
            is_padding,
            allowed,
            forced,
            renorm,
            counts,
            counters,
            ids,
            ranks,
            weights,
            starts,
            tiles,
            tokens,
            route_scale,
            gamma_scale,
            E=experts,
            E_POW2=triton.next_power_of_2(experts),
            GROUPS=partials.shape[0],
            K_BASE=k_base,
            TOPK=topk,
            TOPK_POW2=topk_pow2,
            SHRINK_NOREN=shrink_noren,
            NUM_LOCAL=num_local,
            LOCAL_POW2=local_pow2,
            TILE=plan.tile,
            MAX_CTAS=plan.max_ctas,
            num_warps=4 if tokens <= 128 else 1,
            launch_pdl=True,
        )
        _scatter_general_kernel[(tokens,)](
            x,
            starts,
            ids,
            ranks,
            weights,
            src2dst,
            gammas,
            routed,
            *quantized,
            weight_amax,
            weight_denominator,
            H=hidden,
            TOPK=topk,
            TOPK_POW2=topk_pow2,
            LOCAL_POW2=local_pow2,
            TILE=plan.tile,
            NVFP4=nvfp4,
            HEAD=head,
            TAIL=tail,
            BROADCAST=tokens < (4096 if nvfp4 else 512),
            LAUNCH_DEPENDENTS=tokens <= LAUNCH_DEPENDENTS_MAX_TOKENS,
            num_warps=2,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        return outputs, quantized

    _BUILT = True
    _ROUTE = route_general
    return _ROUTE
