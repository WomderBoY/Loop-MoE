"""CUDA-Graph-Safe Fused Triton Kernels for Phase 3 Static-KV Decoding & Draft Rollout.

Eliminates two critical GPU attention & norm bottlenecks identified in Step 2.1 (`55bc0d09`):
  1. `triton_static_kv_causal_gqa`:
     - Replaces `F.scaled_dot_product_attention(..., attn_mask=(k_arange <= pos), enable_gqa=True)`
       which falls back to unfused Math SDPA scanning all `max_seq_len` (1024/2048) KV slots.
     - Reads `q_pos = tl.load(pos_ids_ptr + pid_q)` directly from GPU memory inside the kernel
       (zero host sync, 100% CUDA-Graph safe), loops ONLY over `0 .. q_pos` (`BLOCK_N = 64`),
       and computes exact online FP32 FlashAttention softmax with GQA head mapping.
     - Supports writing directly into a caller-supplied strided `out` buffer (e.g. `out_bqh.transpose(1, 2)`)
       so xLLM's `[1, q_len, n_heads, head_dim]` layout needs ZERO `.transpose().contiguous()` copy kernels.
  2. `triton_rms_norm_lastdim`:
     - Single-launch fused FP32-accumulated RMSNorm replacing 4-kernel eager PyTorch RMSNorm in
       `IFMLightweightDraftHead` (`h_norm`, `e_norm`, `attn_norm`, `mlp_norm`).

Both helpers fall back seamlessly to exact FP32-accumulated PyTorch ops on CPU or under autograd.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:

    @triton.jit
    def _triton_rms_norm_lastdim_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_ym,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        xf = tl.load(x_ptr + pid_m * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        wf = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(xf * xf, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        yf = xf * rstd * wf
        tl.store(y_ptr + pid_m * stride_ym + cols, yf.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_static_kv_causal_gqa_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pos_ptr,
        out_ptr,
        stride_qh,
        stride_qq,
        stride_qd,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_pos,
        stride_oh,
        stride_oq,
        stride_od,
        scale,
        max_seq_len: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """CUDA-Graph-safe online FlashAttention GQA over static KV buffers (`B=1`).

        Grid: `(n_heads, q_len)`. Each program loads `q_pos` directly from GPU `pos_ptr`,
        loops only over `0 .. min(q_pos + 1, max_seq_len)` in tiles of `BLOCK_N`, and writes
        exact FP32-accumulated attention output into `out_ptr`.
        """
        pid_h = tl.program_id(0).to(tl.int64)
        pid_q = tl.program_id(1).to(tl.int64)
        kv_h = pid_h // GQA_GROUP

        q_pos = tl.load(pos_ptr + pid_q * stride_pos).to(tl.int32)
        k_end = tl.maximum(tl.minimum(q_pos + 1, max_seq_len), 0)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        d_offs_64 = d_offs.to(tl.int64)

        q_row = q_ptr + pid_h * stride_qh + pid_q * stride_qq + d_offs_64 * stride_qd
        q_vec = tl.load(q_row, mask=d_mask, other=0.0).to(tl.float32) * scale

        k_base = k_ptr + kv_h * stride_kh
        v_base = v_ptr + kv_h * stride_vh

        m_i = tl.full((), float("-inf"), dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        n_offs_base = tl.arange(0, BLOCK_N)
        for k_start in range(0, k_end, BLOCK_N):
            k_offs = k_start + n_offs_base
            k_mask = k_offs < k_end
            kv_mask = k_mask[:, None] & d_mask[None, :]
            k_offs_64 = k_offs.to(tl.int64)

            k_ptrs = k_base + k_offs_64[:, None] * stride_kn + d_offs_64[None, :] * stride_kd
            k_tile = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

            qk = tl.sum(k_tile * q_vec[None, :], axis=1)
            qk = tl.where(k_mask, qk, float("-inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new > float("-inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(k_mask, tl.exp(qk - m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_base + k_offs_64[:, None] * stride_vn + d_offs_64[None, :] * stride_vd
            v_tile = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_vec = acc * inv_l
        out_row = out_ptr + pid_h * stride_oh + pid_q * stride_oq + d_offs_64 * stride_od
        tl.store(out_row, out_vec.to(out_ptr.dtype.element_ty), mask=d_mask)


def pytorch_rms_norm_lastdim(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference FP32-accumulated RMSNorm along the last dimension."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (y * weight.float()).to(x.dtype)


def triton_rms_norm_lastdim(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-launch fused Triton RMSNorm on CUDA (inference), with exact PyTorch fallback on CPU/autograd."""
    dim = int(x.shape[-1])
    if (
        HAS_TRITON
        and x.is_cuda
        and weight.is_cuda
        and (not torch.is_grad_enabled())
        and (not x.requires_grad)
        and (not weight.requires_grad)
        and dim <= 8192
    ):
        x_2d = x.reshape(-1, dim)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        m_rows = int(x_2d.shape[0])
        y_2d = torch.empty_like(x_2d)
        block_d = max(64, _next_power_of_2(dim))
        num_warps = 4 if block_d <= 1024 else 8
        _triton_rms_norm_lastdim_kernel[(m_rows,)](
            x_2d,
            w_c,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            D=dim,
            eps=float(eps),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return y_2d.view_as(x)
    return pytorch_rms_norm_lastdim(x, weight, eps=eps)


def pytorch_static_kv_causal_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference PyTorch SDPA static-KV causal GQA (`q: [1, H, Q, D]`, `kv: [1, H_kv, S, D]`)."""
    n_heads = int(q.shape[1])
    q_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    n_kv_heads = int(k_cache.shape[1])
    max_seq_len = int(k_cache.shape[2])
    if attn_mask is None:
        k_arange = torch.arange(max_seq_len, dtype=pos_ids.dtype, device=pos_ids.device).view(1, 1, 1, max_seq_len)
        attn_mask = k_arange <= pos_ids.view(1, 1, q_len, 1)
    sm_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))
    res = F.scaled_dot_product_attention(
        q,
        k_cache,
        v_cache,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=sm_scale,
        enable_gqa=(n_heads != n_kv_heads),
    )
    if out is not None:
        out.copy_(res)
        return out
    return res


def triton_static_kv_causal_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_n: int = 64,
) -> torch.Tensor:
    """Fused CUDA-Graph-safe Triton Static-KV Causal GQA FlashAttention (with exact CPU/fallback SDPA).

    Shapes:
      - `q`: `[1, n_heads, q_len, head_dim]`
      - `k_cache`, `v_cache`: `[1, n_kv_heads, max_seq_len, head_dim]`
      - `pos_ids`: `[q_len]` (`int64` or `int32` tensor on same device; zero host sync!)
      - `out` (optional): `[1, n_heads, q_len, head_dim]` view/buffer (arbitrary strides supported!)
    """
    bsz, n_heads, q_len, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    n_kv_heads = int(k_cache.shape[1])
    max_seq_len = int(k_cache.shape[2])
    sm_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))

    if (
        HAS_TRITON
        and q.is_cuda
        and k_cache.is_cuda
        and v_cache.is_cuda
        and pos_ids.is_cuda
        and bsz == 1
        and head_dim <= 256
        and n_kv_heads > 0
        and (n_heads % n_kv_heads == 0)
        and (not torch.is_grad_enabled())
    ):
        gqa_group = n_heads // n_kv_heads
        block_d = max(16, _next_power_of_2(head_dim))
        if out is None:
            out_buf = torch.empty((1, n_heads, q_len, head_dim), dtype=q.dtype, device=q.device)
        else:
            out_buf = out
        num_warps = 4 if block_d <= 128 else 8
        _triton_static_kv_causal_gqa_kernel[(n_heads, q_len)](
            q,
            k_cache,
            v_cache,
            pos_ids,
            out_buf,
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            pos_ids.stride(0),
            out_buf.stride(1),
            out_buf.stride(2),
            out_buf.stride(3),
            sm_scale,
            max_seq_len=max_seq_len,
            GQA_GROUP=gqa_group,
            HEAD_DIM=head_dim,
            BLOCK_N=int(block_n),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out_buf

    return pytorch_static_kv_causal_gqa(
        q,
        k_cache,
        v_cache,
        pos_ids,
        scale=sm_scale,
        attn_mask=attn_mask,
        out=out,
    )


@torch.inference_mode()
def verify_triton_static_kv_gqa_parity(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    max_seq_len: int = 256,
    n_heads: int = 24,
    n_kv_heads: int = 6,
    head_dim: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Startup numerical parity check for multi-tile (`seq_len=137 > 2*BLOCK_N`) GQA attention & RMSNorm."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k_cache = torch.randn((1, n_kv_heads, max_seq_len, head_dim), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=dtype
    )
    v_cache = torch.randn((1, n_kv_heads, max_seq_len, head_dim), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=dtype
    )

    diffs: dict[str, float] = {}
    for q_len, start_pos in ((1, 136), (8, 130)):
        q_bqh = torch.randn((1, q_len, n_heads, head_dim), generator=gen, dtype=torch.float32).to(
            device=dev, dtype=dtype
        )
        qt = q_bqh.transpose(1, 2)  # non-contiguous [1, H, Q, D]
        pos_ids = torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=dev)
        ref = pytorch_static_kv_causal_gqa(qt, k_cache, v_cache, pos_ids)

        # Standard output layout
        got = triton_static_kv_causal_gqa(qt, k_cache, v_cache, pos_ids)
        diffs[f"gqa_q{q_len}_max_abs_diff"] = float((got.float() - ref.float()).abs().max().item())

        # Direct strided [1, Q, H, D] output layout (zero extra transpose/contiguous copy)
        out_bqh = torch.empty((1, q_len, n_heads, head_dim), dtype=dtype, device=dev)
        triton_static_kv_causal_gqa(qt, k_cache, v_cache, pos_ids, out=out_bqh.transpose(1, 2))
        diffs[f"gqa_bqh_q{q_len}_max_abs_diff"] = float(
            (out_bqh.transpose(1, 2).float() - ref.float()).abs().max().item()
        )

    # Also verify fused RMSNorm
    x_norm = torch.randn((4, 1536), generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
    w_norm = torch.randn((1536,), generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
    rn_ref = pytorch_rms_norm_lastdim(x_norm, w_norm, eps=1e-6)
    rn_got = triton_rms_norm_lastdim(x_norm, w_norm, eps=1e-6)
    diffs["rms_norm_max_abs_diff"] = float((rn_got.float() - rn_ref.float()).abs().max().item())

    tol = 2e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
    max_diff = max(diffs.values())
    passed = max_diff < tol
    res = {
        "passed": bool(passed),
        "triton_active": bool(HAS_TRITON and dev.type == "cuda"),
        "tol": float(tol),
        "max_abs_diff": float(max_diff),
        **diffs,
    }
    if not passed:
        raise RuntimeError(f"Triton Static-KV GQA / RMSNorm parity check FAILED: {res}")
    return res
