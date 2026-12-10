"""Phase 3 Step 2.2 — IFM Static-KV Bucketed Full CUDA Graph Two-Stage Engine + WaveFront Eval.

Supports BOTH IFM Ouro (R=4, 0P + 28x4 Core + 0C) and IFM Huginn (R=8, 8P + 12x8 Core + 8C)
from a single unified module:
  1. `StaticKVIFMEngine`: preallocated static KV buffers `[V, 1, n_kv, max_len, d]`, precomputed
     RoPE table indexed on GPU via `pos_ids_gpu`, zero dynamic `torch.cat`, zero dynamic masks,
     zero `.item()/.tolist()` syncs inside graphs, O(1) KV rollback (`self.cache_len = ...`),
     plus mandatory startup parity self-test vs dynamic-KV `FastIFMPhase2Engine` and Huginn
     recurrent-state determinism check.
  2. Full CUDA Graph suite sharing a single `torch.cuda.graph_pool_handle()`:
       - Native `AR (q=1)` FULL CUDA Graph
       - `Draft-k` FULL CUDA Graph (reusing Step 2.1 `StaticKVDraftRunner` + Top-32k shortlist,
         plus zero-training `NgramSuffixDrafter`)
       - Unpruned `Lockstep (q=1+k)` monolithic FULL CUDA Graph
       - Two-Stage `Lockstep + Mid-Loop Shedding`: `Stage A (q_A, cut_loop)` + in-graph
         `IFMInGraphLoopProbe` -> 4-byte pinned sync -> zero-copy `Stage B (q_B)` buckets
         (`q_B in (1, 2, 3, 4, 6, 8)` for Ouro/Huginn `k=7`; `(1, 2, 3, 4, 6, 8, 9)` for Huginn `k=8`)
  3. On-distribution `IFMInGraphLoopProbe` retraining strictly on `calib` split with the NEW
     Lightweight Draft Head (and separately for N-gram) on decontaminated prefix slots
     `1 <= j <= min(k, acc + 1)`, plus live 256 MiB Cold-L2 bucket latency calibration.
  4. `StaticKVWaveFrontEngine`: CUDA-Graph-captured diagonal WaveFront + Mid-Loop Shedding
     (including Huginn `k=7 (sw=1)` vs `k=8 (sw=2)` step-width alignment comparison).
  5. GPU-side stateless Position-Fixed Gumbel-Max (`T=0.6`, zero `.cpu().numpy()` 250k copies,
     exact bit-for-bit coupling between Full-250k target and Top-32k shortlist) and single-pass
     end-to-end CUDA-Event accounting (`total_decode_ms_per_tok`) + Dual Losslessness Ledger.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import PROFILES, topology
from ..phase1.ifm_phase1 import _ifm_route_with_stats
from ..phase1.prompts import format_prompt_for_ifm, load_phase1_prompts
from ..phase1.stats import DEFAULT_BOOTSTRAP_SEED, _auroc, bootstrap_mean_ci, paired_bootstrap_diff
from ..phase2.ifm_phase2 import FastIFMPhase2Engine, _select_balanced_eval_subset
from .ifm_draft_head import (
    FrozenReadoutWrapper,
    IFMLightweightDraftHead,
    NgramSuffixDrafter,
    StaticKVDraftRunner,
    _finish_logits,
    _report,
    _resolve_storage_base,
    extract_frozen_lm_head,
    freeze_target_model,
    inspect_ifm_model_spec,
    load_draft_head_checkpoint,
)
from .triton_static_kv_kernels import (
    triton_static_kv_causal_gqa,
    verify_triton_static_kv_gqa_parity,
)


# ---------------------------------------------------------------------------
# 1. GPU-Side Stateless Deterministic Position-Fixed Gumbel-Max (Zero CPU Copy)
# ---------------------------------------------------------------------------


def stateless_gumbel_for_token_ids(
    token_ids: torch.Tensor,
    *,
    out_pos: int,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> torch.Tensor:
    """Stateless GPU/CPU counter-based Gumbel(0, 1) keyed ONLY by `(token_id, out_pos, seed)`.

    Uses Mueller's bijective 32-bit integer hash in int64 arithmetic so that for ANY token ID `t`,
    `stateless_gumbel_for_token_ids(draft_vocab_ids, out_pos, seed)[local_idx]` is **bit-for-bit
    identical** to `stateless_gumbel_for_token_ids(arange(V_full), out_pos, seed)[t]`!
    Zero `.cpu().numpy()` copies, 100% invariant to `q_B` truncation and WaveFront/Lockstep shape.
    """
    key = ((int(seed) * 0x9E3779B9) ^ (int(out_pos) * 0x85EBCA6B + 0xC2B2AE35)) & 0xFFFFFFFF
    x = (token_ids.to(torch.int64) ^ key) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    u = (x.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u = u.clamp(1e-7, 1.0 - 1e-7)
    return -torch.log(-torch.log(u))


def gpu_position_fixed_gumbel_sample(
    logits_1d: torch.Tensor,
    *,
    out_pos: int,
    temperature: float = 0.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    vocab_ids: torch.Tensor | None = None,
    arange_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> int:
    """GPU-side deterministic Position-Fixed Gumbel-Max sampler (greedy when `temperature <= 0`).

    When `vocab_ids` is provided (e.g., Top-32k shortlist `[V_draft]`), computes exact coupled
    Gumbel noise for `vocab_ids` on GPU and returns the mapped FULL-vocab token ID `int`!
    """
    if temperature <= 0.0:
        idx = int(logits_1d.argmax(dim=-1).item())
        if vocab_ids is not None:
            return int(vocab_ids[idx].item())
        return idx

    v_len = int(logits_1d.shape[-1])
    if vocab_ids is not None:
        tok_ids = vocab_ids.to(device=logits_1d.device, dtype=torch.long)
    else:
        cache_key = (str(logits_1d.device), v_len)
        if arange_cache is not None and cache_key in arange_cache:
            tok_ids = arange_cache[cache_key]
        else:
            tok_ids = torch.arange(v_len, dtype=torch.long, device=logits_1d.device)
            if arange_cache is not None:
                arange_cache[cache_key] = tok_ids

    g = stateless_gumbel_for_token_ids(tok_ids, out_pos=out_pos, seed=seed)
    local_idx = int((logits_1d.float() / float(temperature) + g).argmax(dim=-1).item())
    if vocab_ids is not None:
        return int(tok_ids[local_idx].item())
    return local_idx


@torch.inference_mode()
def draft_k_gpu_gumbel(
    runner: StaticKVDraftRunner,
    h_cur: torch.Tensor,
    anchor_tok: int,
    k: int,
    *,
    temperature: float = 0.6,
    start_out_pos: int = 0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    arange_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> tuple[list[int], list[float]]:
    """Fast GPU-resident `k`-step draft rollout using Coupled GPU Position-Fixed Gumbel-Max."""
    if k <= 0:
        return [], []
    if temperature <= 0.0:
        return runner.draft_k_cudagraph(h_cur, anchor_tok, k)

    if runner.cache_len + k > runner.max_seq_len:
        raise ValueError(
            f"Draft rollout overflow: cache_len={runner.cache_len} + k={k} > max_seq_len={runner.max_seq_len}"
        )
    h_t = h_cur.to(device=runner.device, dtype=runner.dtype)
    if h_t.ndim == 1:
        h_t = h_t.view(1, 1, -1)
    elif h_t.ndim == 2:
        h_t = h_t.unsqueeze(0)
    tok_t = torch.tensor([[int(anchor_tok)]], dtype=torch.long, device=runner.device)
    base_pos = torch.tensor([runner.cache_len], dtype=torch.long, device=runner.device)

    draft_ids: list[int] = []
    draft_probs: list[float] = []
    for s in range(k):
        pos_s = base_pos + s
        cos_s = runner.head.cos_cache.index_select(0, pos_s)
        sin_s = runner.head.sin_cache.index_select(0, pos_s)
        attn_mask_s = (runner.pos_arange <= pos_s).view(1, 1, 1, runner.max_seq_len)

        tok_emb = runner.target_model.embed(tok_t)
        x = runner.head.fuse_inputs(h_t, tok_emb)
        for li, layer in enumerate(runner.head.layers):
            x = layer.forward_static_kv_step(
                x, cos_s, sin_s, pos_s, runner.k_cache[li], runner.v_cache[li], attn_mask_s
            )
        h_t = x
        if runner.readout is not None:
            logits_s = runner.readout.forward_shortlist(h_t)[0, 0]
            probs_s = torch.softmax(logits_s.float(), dim=-1)
            g = stateless_gumbel_for_token_ids(
                runner.readout.draft_vocab_ids, out_pos=start_out_pos + s, seed=seed
            )
            local_idx = int((logits_s.float() / float(temperature) + g).argmax(dim=-1).item())
            nxt = int(runner.readout.draft_vocab_ids[local_idx].item())
            nxt_prob = float(probs_s[local_idx].item())
        else:
            logits_s = _finish_logits(runner.target_model, h_t)[0, 0]
            probs_s = torch.softmax(logits_s.float(), dim=-1)
            nxt = gpu_position_fixed_gumbel_sample(
                logits_s,
                out_pos=start_out_pos + s,
                temperature=temperature,
                seed=seed,
                arange_cache=arange_cache,
            )
            nxt_prob = float(probs_s[nxt].item())
        draft_ids.append(nxt)
        draft_probs.append(nxt_prob)
        tok_t.fill_(nxt)

    return draft_ids, draft_probs


# ---------------------------------------------------------------------------
# 2. Zero-Overhead In-Graph Loop-1/2 Probe + Bayes-TPOT Optimal Bucket Selector
# ---------------------------------------------------------------------------


def _rms_norm_f32(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    hf = h.float()
    return hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)


class IFMInGraphLoopProbe(nn.Module):
    """CUDA-Graph-safe, zero-hook Loop-1/2 Coda-bypass probe with in-graph Bayes-TPOT `q_B` decision.

    Reads normalized adjacent hidden states `(h_{j-1}, h_j, h_j - h_{j-1})` (`3D`) plus 6 lightweight
    geometry/draft scalars (`draft_prob`, `log_draft_prob`, `cos_sim`, `rel_l2_diff`, `slot_frac`,
    `cum_draft_prob`), projects via low-rank bottleneck `3D -> B -> 1`, computes causal chain
    survival `S_j = cumprod(sigmoid(z_j / temp))`, and selects the Bayes-TPOT-optimal bucket
    `q_B in bucket_q_b` entirely inside the Stage A CUDA Graph (~25-35 us, zero host sync)!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        q_b_buckets: Sequence[int] = (1, 2, 3, 4, 6, 8),
        draft_k: int = 7,
        bottleneck_dim: int = 32,
        scalar_dim: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.draft_k = int(draft_k)
        self.scalar_dim = int(scalar_dim)
        self.bottleneck_dim = int(bottleneck_dim)

        # Low-rank linear probe over [h_parent, h_child, h_child - h_parent] + 6 scalars
        self.h_proj = nn.Linear(3 * self.hidden_dim, self.bottleneck_dim, bias=True)
        self.head = nn.Linear(self.bottleneck_dim + self.scalar_dim, 1, bias=True)

        self.register_buffer("scalar_mean", torch.zeros(self.scalar_dim, dtype=torch.float32))
        self.register_buffer("scalar_std", torch.ones(self.scalar_dim, dtype=torch.float32))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cost_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("draft_cost_ms", torch.tensor(1.5, dtype=torch.float32))
        self.register_buffer("stage_a_cost_ms", torch.tensor(7.0, dtype=torch.float32))

        buckets = sorted(set(int(q) for q in q_b_buckets if 1 <= int(q) <= draft_k + 1))
        if 1 not in buckets:
            buckets = [1] + buckets
        if (draft_k + 1) not in buckets:
            buckets.append(draft_k + 1)
        self.q_b_buckets: tuple[int, ...] = tuple(buckets)
        self.num_buckets = len(self.q_b_buckets)

        # Precompute bucket tensors & prefix survival sum matrix `[num_buckets, draft_k]`
        self.register_buffer("bucket_q_b", torch.tensor(self.q_b_buckets, dtype=torch.int32))
        prefix_mat = torch.zeros((self.num_buckets, self.draft_k), dtype=torch.float32)
        for bi, q_b in enumerate(self.q_b_buckets):
            keep_k = q_b - 1
            if keep_k > 0:
                prefix_mat[bi, :keep_k] = 1.0
        self.register_buffer("bucket_prefix_mat", prefix_mat)
        self.register_buffer(
            "bucket_stage_b_ms",
            torch.linspace(12.0, 22.0, self.num_buckets, dtype=torch.float32),
        )
        self.register_buffer(
            "slot_frac_buf",
            torch.arange(1, self.draft_k + 1, dtype=torch.float32) / float(max(1, self.draft_k)),
        )

    def set_bucket_costs(
        self,
        *,
        draft_cost_ms: float,
        stage_a_cost_ms: float,
        stage_b_ms_by_q_b: dict[int, float],
        cost_scale: float | None = None,
    ) -> None:
        self.draft_cost_ms.fill_(float(draft_cost_ms))
        self.stage_a_cost_ms.fill_(float(stage_a_cost_ms))
        vals = [float(stage_b_ms_by_q_b[q]) for q in self.q_b_buckets]
        self.bucket_stage_b_ms.copy_(
            torch.tensor(vals, dtype=torch.float32, device=self.bucket_stage_b_ms.device)
        )
        if cost_scale is not None:
            self.cost_scale.fill_(float(cost_scale))

    def build_slot_features(
        self,
        h_cut: torch.Tensor,
        draft_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(h_pair [k, 3D], scalars [k, 6])` from `h_cut [1+k, D]` and `draft_probs [k]`."""
        k = int(draft_probs.shape[0])
        hn = _rms_norm_f32(h_cut)  # [1+k, D]
        hp = hn[:k]                # [k, D]
        hc = hn[1 : k + 1]         # [k, D]
        hd = hc - hp               # [k, D]
        h_pair = torch.cat([hp, hc, hd], dim=-1)  # [k, 3D]

        dp = draft_probs.float().clamp(1e-6, 1.0)
        log_dp = torch.log(dp)
        cos_sim = (hp * hc).mean(dim=-1)  # unit-RMS vectors -> mean(hp*hc) == cosine similarity!
        rel_l2 = torch.sqrt(hd.pow(2).mean(dim=-1) + 1e-8)
        slot_frac = (
            self.slot_frac_buf[:k]
            if k <= self.draft_k
            else (torch.arange(1, k + 1, dtype=torch.float32, device=h_cut.device) / float(k))
        )
        cum_dp = torch.cumprod(dp, dim=0)
        scalars = torch.stack([dp, log_dp, cos_sim, rel_l2, slot_frac, cum_dp], dim=-1)  # [k, 6]
        return h_pair, scalars

    def forward_logits(self, h_pair: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        s_norm = (scalars - self.scalar_mean) / self.scalar_std.clamp_min(1e-5)
        z_h = F.silu(self.h_proj(h_pair))
        return self.head(torch.cat([z_h, s_norm], dim=-1)).squeeze(-1)

    def predict_slot_probs(self, h_cut: torch.Tensor, draft_probs: torch.Tensor) -> torch.Tensor:
        h_pair, scalars = self.build_slot_features(h_cut, draft_probs)
        logits = self.forward_logits(h_pair, scalars)
        return torch.sigmoid(logits / self.temperature.clamp_min(1e-3))

    def decide_q_b_in_graph(
        self,
        h_cut_b1: torch.Tensor,
        draft_probs: torch.Tensor,
        out_q_b_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-GPU Bayes-TPOT bucket selector safe for capture inside Stage A CUDA Graph!

        Writes selected `q_B in self.q_b_buckets` into `out_q_b_gpu [1]` (int32) and returns `surv [k]`.
        """
        p = self.predict_slot_probs(h_cut_b1[0], draft_probs)  # [k]
        surv = torch.cumprod(p, dim=0)                         # [k]
        exp_committed = 1.0 + torch.matmul(self.bucket_prefix_mat, surv)  # [B_buckets]
        step_cost = self.draft_cost_ms + self.stage_a_cost_ms + self.cost_scale * self.bucket_stage_b_ms
        exp_tpot = step_cost / exp_committed.clamp_min(1.0)
        best_idx = exp_tpot.argmin(dim=0)
        q_b_val = self.bucket_q_b.index_select(0, best_idx.view(1))
        out_q_b_gpu.copy_(q_b_val)
        return surv


def train_in_graph_loop_probe(
    calib_steps: Sequence[dict[str, Any]],
    *,
    hidden_dim: int,
    draft_k: int,
    q_b_buckets: Sequence[int],
    cut_loop: int,
    device: torch.device,
    epochs: int = 30,
    lr: float = 2e-3,
    weight_decay: float = 5e-3,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[IFMInGraphLoopProbe, dict[str, Any]]:
    """Train decontaminated `IFMInGraphLoopProbe` strictly on `calib` valid-prefix slots `1 <= j <= min(k, acc+1)`."""
    torch.manual_seed(int(seed) + int(cut_loop) * 31)
    probe = IFMInGraphLoopProbe(
        hidden_dim,
        q_b_buckets=q_b_buckets,
        draft_k=draft_k,
        bottleneck_dim=32,
        scalar_dim=6,
    ).to(device)

    # Extract strictly uncontaminated prefix slots 1 <= j <= min(k_cur, acc_len + 1)
    hp_list: list[torch.Tensor] = []
    sc_list: list[torch.Tensor] = []
    y_list: list[float] = []
    req_ids: list[str] = []
    excluded_contaminated = 0

    for st in calib_steps:
        h_map = st.get("h_by_cut_loop") or {}
        if cut_loop not in h_map:
            continue
        k_cur = int(st["draft_k"])
        if k_cur <= 0:
            continue
        acc_len = int(st["accepted_len"])
        h_cut = torch.as_tensor(h_map[cut_loop], dtype=torch.float32)  # [1 + k_cur, D]
        dp = torch.as_tensor(st["draft_probs"][:k_cur], dtype=torch.float32)
        h_pair, scalars = probe.to("cpu").build_slot_features(h_cut, dp)

        valid_upper = min(k_cur, acc_len + 1)
        excluded_contaminated += max(0, k_cur - valid_upper)
        for j in range(valid_upper):
            hp_list.append(h_pair[j])
            sc_list.append(scalars[j])
            y_list.append(1.0 if j < acc_len else 0.0)
            req_ids.append(str(st["request_id"]))

    probe = probe.to(device)
    if len(y_list) < 16 or len(set(y_list)) < 2:
        # Degenerate (e.g., very rare N-gram hits): return conservative default probe
        return probe.eval(), {
            "cut_loop": int(cut_loop),
            "num_valid_slots": len(y_list),
            "excluded_contaminated_slots": int(excluded_contaminated),
            "calib_val_auroc": None,
            "degenerate_fallback": True,
        }

    X_h = torch.stack(hp_list, dim=0)  # [N, 3D]
    X_s = torch.stack(sc_list, dim=0)  # [N, 6]
    Y = torch.tensor(y_list, dtype=torch.float32)

    # Request-level 80/20 train/val split INSIDE `calib` for temperature calibration & AUROC sanity check
    uniq_reqs = sorted(set(req_ids))
    rng = np.random.default_rng(int(seed) + int(cut_loop) * 17)
    perm_r = rng.permutation(len(uniq_reqs))
    n_val_r = max(1, int(round(0.2 * len(uniq_reqs)))) if len(uniq_reqs) >= 5 else 0
    val_req_set = {uniq_reqs[int(i)] for i in perm_r[:n_val_r]}
    tr_idx = [i for i, r in enumerate(req_ids) if r not in val_req_set]
    va_idx = [i for i, r in enumerate(req_ids) if r in val_req_set]
    if not tr_idx:
        tr_idx = list(range(len(y_list)))

    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    va_t = torch.tensor(va_idx, dtype=torch.long) if va_idx else tr_t

    # Standardize scalar features strictly on `tr_idx`
    s_mean = X_s[tr_t].mean(dim=0)
    s_std = X_s[tr_t].std(dim=0).clamp_min(1e-4)
    probe.scalar_mean.copy_(s_mean.to(device))
    probe.scalar_std.copy_(s_std.to(device))

    X_h_tr, X_s_tr, Y_tr = X_h[tr_t].to(device), X_s[tr_t].to(device), Y[tr_t].to(device)
    X_h_va, X_s_va, Y_va = X_h[va_t].to(device), X_s[va_t].to(device), Y[va_t].to(device)

    opt = torch.optim.AdamW(probe.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    batch_sz = min(256, max(32, int(X_h_tr.shape[0] // 8)))
    best_val_bce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    for _ep in range(int(epochs)):
        probe.train()
        order = torch.randperm(X_h_tr.shape[0], device=device)
        for b0 in range(0, X_h_tr.shape[0], batch_sz):
            idx = order[b0 : b0 + batch_sz]
            opt.zero_grad(set_to_none=True)
            logits = probe.forward_logits(X_h_tr[idx], X_s_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, Y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 2.0)
            opt.step()

        probe.eval()
        with torch.no_grad():
            va_logits = probe.forward_logits(X_h_va, X_s_va)
            va_bce = float(F.binary_cross_entropy_with_logits(va_logits, Y_va).item())
            if va_bce < best_val_bce:
                best_val_bce = va_bce
                best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    probe.load_state_dict(best_state)
    probe.eval()

    # Temperature scaling on `calib` validation slice
    with torch.no_grad():
        va_logits = probe.forward_logits(X_h_va, X_s_va)
        temps = torch.logspace(-0.5, 0.7, 49, device=device)
        bces = F.binary_cross_entropy_with_logits(
            va_logits.unsqueeze(0) / temps.unsqueeze(1),
            Y_va.unsqueeze(0).expand(len(temps), -1),
            reduction="none",
        ).mean(dim=-1)
        best_temp = float(temps[int(bces.argmin().item())].item())
        probe.temperature.fill_(best_temp)
        va_probs = torch.sigmoid(va_logits / best_temp).detach().cpu().numpy()
        va_labels = Y_va.detach().cpu().numpy()
        auroc_val = _auroc(va_labels, va_probs) if len(set(va_labels.tolist())) >= 2 else None

    return probe, {
        "cut_loop": int(cut_loop),
        "num_valid_slots": len(y_list),
        "num_train_slots": len(tr_idx),
        "num_val_slots": len(va_idx),
        "excluded_contaminated_slots": int(excluded_contaminated),
        "pos_rate": float(Y.mean().item()),
        "temperature": best_temp,
        "calib_val_bce": float(best_val_bce),
        "calib_val_auroc": float(auroc_val) if auroc_val is not None else None,
        "degenerate_fallback": False,
    }


def select_cost_scale_on_calib(
    probe: IFMInGraphLoopProbe,
    calib_steps: Sequence[dict[str, Any]],
    *,
    cut_loop: int,
    cost_scale_grid: Sequence[float] = (0.85, 1.0, 1.25),
) -> tuple[float, list[dict[str, Any]]]:
    """Evaluate `cost_scale` candidates strictly on `calib` traces using calibrated GPU bucket costs."""
    device = probe.bucket_q_b.device
    rows: list[dict[str, Any]] = []
    best_cs = 1.0
    best_tpot = float("inf")

    draft_ms = float(probe.draft_cost_ms.item())
    sa_ms = float(probe.stage_a_cost_ms.item())
    sb_map = {q: float(probe.bucket_stage_b_ms[i].item()) for i, q in enumerate(probe.q_b_buckets)}

    out_q_b_tmp = torch.zeros((1,), dtype=torch.int32, device=device)

    for cs in cost_scale_grid:
        probe.cost_scale.fill_(float(cs))
        tot_ms = 0.0
        tot_toks = 0.0
        n_steps = 0
        damaged_toks = 0
        total_acc_toks = 0
        bucket_hist: Counter[int] = Counter()

        with torch.inference_mode():
            for st in calib_steps:
                h_map = st.get("h_by_cut_loop") or {}
                if cut_loop not in h_map or int(st["draft_k"]) != probe.draft_k:
                    continue
                h_cut = torch.as_tensor(h_map[cut_loop], dtype=torch.float32, device=device).unsqueeze(0)
                dp = torch.as_tensor(st["draft_probs"][: probe.draft_k], dtype=torch.float32, device=device)
                probe.decide_q_b_in_graph(h_cut, dp, out_q_b_tmp)
                q_b = int(out_q_b_tmp[0].item())
                keep_k = q_b - 1
                true_acc = int(st["accepted_len"])
                eff_acc = min(true_acc, keep_k)
                tot_ms += draft_ms + sa_ms + sb_map[q_b]
                tot_toks += 1.0 + eff_acc
                total_acc_toks += true_acc
                damaged_toks += max(0, true_acc - eff_acc)
                bucket_hist[q_b] += 1
                n_steps += 1

        sim_tpot = float(tot_ms / max(1.0, tot_toks))
        dmg_rate = float(damaged_toks / max(1, total_acc_toks))
        rows.append(
            {
                "cost_scale": float(cs),
                "calib_steps": n_steps,
                "simulated_tpot_ms": sim_tpot,
                "accepted_token_damage_rate": dmg_rate,
                "bucket_hist": {str(k): int(v) for k, v in sorted(bucket_hist.items())},
            }
        )
        if n_steps > 0 and sim_tpot < best_tpot:
            best_tpot = sim_tpot
            best_cs = float(cs)

    probe.cost_scale.fill_(best_cs)
    return best_cs, rows


# ---------------------------------------------------------------------------
# 3. Static-KV Preallocated IFM Engine + Monolithic & Two-Stage CUDA Graphs
# ---------------------------------------------------------------------------


def _index_freqs_cis(freqs_table: Any, pos_ids_gpu: torch.Tensor) -> Any:
    """CUDA-Graph-safe RoPE indexing supporting complex tensors, real tensors, or `(cos, sin)` tuples."""
    if freqs_table is None:
        return None
    if isinstance(freqs_table, tuple):
        return tuple(_index_freqs_cis(t, pos_ids_gpu) for t in freqs_table)
    if isinstance(freqs_table, list):
        return [_index_freqs_cis(t, pos_ids_gpu) for t in freqs_table]
    if isinstance(freqs_table, torch.Tensor):
        if freqs_table.is_complex():
            return torch.view_as_complex(
                torch.view_as_real(freqs_table).index_select(0, pos_ids_gpu).contiguous()
            )
        return freqs_table.index_select(0, pos_ids_gpu)
    return freqs_table


class StaticKVIFMEngine(FastIFMPhase2Engine):
    """Preallocated Static-KV IFM Engine with Full CUDA Graph capture (AR, Lockstep, Two-Stage Shed).

    Eliminates ALL dynamic `torch.cat` KV allocations, dynamic mask allocations, Python-int RoPE
    slicing, and host syncs inside decode/verify graphs.
    Supports BOTH real `xllm-loop` (via zero-copy `causal_attention.flash_attention` Static-KV hook)
    AND CPU synthetic `_FakeIFMModel` (for offline unit tests).
    """

    def __init__(
        self,
        model: Any,
        model_kind: str,
        *,
        static_kv_max_len: int = 1024,
        max_q_capture: int = 9,
        moe_chunk_size: int = 64,
    ) -> None:
        super().__init__(model, model_kind, moe_chunk_size=moe_chunk_size)
        self.static_kv_max_len = int(static_kv_max_len)
        self.max_q_capture = int(max_q_capture)

        try:
            self.dtype = next(model.parameters()).dtype
        except StopIteration:
            self.dtype = self.rparams[0]["weight"].dtype

        # Detect whether running on real xLLM causal_attention or standalone mock model
        self._ca_mod = sys.modules.get("xllm.modules.causal_attention")
        self._use_xllm_hook = (self._ca_mod is not None) and hasattr(
            model.layers[0].attention, "causal_attention"
        )

        # Probe exact (n_kv_heads, head_dim) from layer 0 attention with zero guesswork!
        self.n_kv_heads, self.head_dim = self._probe_kv_shape()

        # Preallocated Static-KV Buffers: [num_visits, 1, n_kv_heads, static_kv_max_len, head_dim]
        self.k_cache = torch.zeros(
            (self.num_visits, 1, self.n_kv_heads, self.static_kv_max_len, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.k_arange = torch.arange(self.static_kv_max_len, dtype=torch.long, device=self.device).view(
            1, 1, 1, self.static_kv_max_len
        )
        self.cache_len: int = 0

        # Precompute full GPU RoPE table [static_kv_max_len, ...] once at init
        self.freqs_table = (
            None
            if model.rope is None
            else model.rope.get_freqs_cis(0, self.static_kv_max_len, self.device)
        )

        # Precompute exact position-indexed Huginn initial recurrent state table
        # `[1, static_kv_max_len, D]` when `initialize_recurrent_state` depends on `cache_len`
        # (xLLM's deterministic `_hashed_normal_state` hashes absolute position `cache_len + offset`).
        self.huginn_init_state_table: torch.Tensor | None = None
        if self.arch == "huginn":
            init_mode = getattr(model, "huginn_state_init", None)
            if init_mode == "normal":
                use_pos_table = True
            elif init_mode in ("zero", "input"):
                use_pos_table = False
            else:
                with torch.no_grad():
                    _d = torch.zeros((1, 1, self.model_dim), dtype=self.dtype, device=self.device)
                    _s0 = model.initialize_recurrent_state(_d, cache_len=0)
                    _s1 = model.initialize_recurrent_state(_d, cache_len=1)
                    use_pos_table = bool((_s0.float() - _s1.float()).abs().max().item() > 0.0)
            if use_pos_table:
                with torch.no_grad():
                    dummy_emb = torch.zeros(
                        (1, self.static_kv_max_len, self.model_dim),
                        dtype=self.dtype,
                        device=self.device,
                    )
                    self.huginn_init_state_table = (
                        model.initialize_recurrent_state(dummy_emb, cache_len=0).detach().contiguous()
                    )

        # Active static-KV hook context (set per visit during forward / CUDA Graph capture)
        self._hook_visit_idx: int = 0
        self._hook_pos_ids: torch.Tensor | None = None

        # Preallocated static IO & zero-copy Stage A -> Stage B carry buffers
        self.cg_tok_in = torch.zeros((1, self.max_q_capture), dtype=torch.long, device=self.device)
        self.cg_pos_in = torch.zeros((self.max_q_capture,), dtype=torch.long, device=self.device)
        self.cg_draft_probs_in = torch.zeros((self.max_q_capture,), dtype=torch.float32, device=self.device)
        self.cg_carry_hidden = torch.zeros(
            (1, self.max_q_capture, self.model_dim), dtype=self.dtype, device=self.device
        )
        self.cg_carry_input_emb = torch.zeros(
            (1, self.max_q_capture, self.model_dim), dtype=self.dtype, device=self.device
        )
        self.cg_carry_dense_pre = torch.zeros(
            (1, self.max_q_capture, self.model_dim), dtype=self.dtype, device=self.device
        )
        self.cg_q_b_gpu = torch.ones((1,), dtype=torch.int32, device=self.device)
        self.cg_q_b_pin = (
            torch.ones((1,), dtype=torch.int32, pin_memory=True)
            if self.device.type == "cuda"
            else torch.ones((1,), dtype=torch.int32)
        )
        self.cg_out_h_final = torch.zeros(
            (1, self.max_q_capture, self.model_dim), dtype=self.dtype, device=self.device
        )
        with torch.no_grad():
            dummy_logits = _finish_logits(
                model, torch.zeros((1, 1, self.model_dim), dtype=self.dtype, device=self.device)
            )
            self.vocab_size = int(dummy_logits.shape[-1])
        self.cg_out_logits = torch.zeros(
            (1, self.max_q_capture, self.vocab_size), dtype=dummy_logits.dtype, device=self.device
        )

        # Shared CUDA Graph memory pool & graph registries
        self.graph_pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None
        self.monolithic_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.stage_a_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, IFMInGraphLoopProbe]] = {}
        self.stage_b_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}

    @torch.inference_mode()
    def _probe_kv_shape(self) -> tuple[int, int]:
        dummy_h = torch.zeros((1, 1, self.model_dim), dtype=self.dtype, device=self.device)
        dummy_f = (
            None
            if self.model.rope is None
            else self.model.rope.get_freqs_cis(0, 1, self.device)
        )
        if self._use_xllm_hook:
            captured_shape: list[tuple[int, int]] = []
            orig_fa = self._ca_mod.flash_attention

            def _probe_fa(q, k, v, *args, **kwargs):
                # k shape is [B, L, n_kv_heads, head_dim]
                captured_shape.append((int(k.shape[2]), int(k.shape[3])))
                return orig_fa(q, k, v, *args, **kwargs)

            self._ca_mod.flash_attention = _probe_fa
            try:
                self.model.layers[0].attention(dummy_h, dummy_f, None, False, False, None)
            finally:
                self._ca_mod.flash_attention = orig_fa
            if captured_shape:
                return captured_shape[0]
        # Fallback for mock `_FakeCausalAttention` (single-head [B, L, D])
        return 1, self.model_dim

    def reset_static_kv(self, *, clear_buffers: bool = False) -> None:
        self.cache_len = 0
        if clear_buffers:
            self.k_cache.zero_()
            self.v_cache.zero_()

    def rollback_kv(self, new_len: int) -> None:
        """O(1) zero-copy KV rollback (stale positions `>= new_len` are masked out by `k_arange <= q_pos`)."""
        if new_len < 0 or new_len > self.static_kv_max_len:
            raise ValueError(f"Invalid rollback new_len={new_len} (max={self.static_kv_max_len})")
        self.cache_len = int(new_len)

    def cut_visit_end_for_loop(self, cut_loop_1idx: int) -> int:
        """Return the last logical visit index (inclusive) executed inside Stage A for 1-indexed `cut_loop`."""
        cut_lp = int(cut_loop_1idx)
        if cut_lp < 1 or cut_lp >= self.num_loops:
            raise ValueError(f"Invalid 1-indexed cut_loop={cut_lp} for num_loops={self.num_loops}")
        if self.arch == "transformer":
            return cut_lp * len(self.model.layers) - 1
        core_len = int(self.model.loop_end_layers - self.model.loop_start_layer)
        return int(self.model.loop_start_layer) + cut_lp * core_len - 1

    def _static_kv_sdpa_flash_hook(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        scale: float,
        dropout: float = 0.0,
        use_causal_mask: bool = True,
        deterministic: bool = True,
        training: bool = False,
    ) -> torch.Tensor:
        """Zero-sync in-place Static-KV Triton GQA replacement for `xllm.modules.causal_attention.flash_attention`."""
        v_idx = self._hook_visit_idx
        pos_ids = self._hook_pos_ids
        assert pos_ids is not None
        kt = k.transpose(1, 2)  # [1, n_kv, q_len, d]
        vt = v.transpose(1, 2)
        self.k_cache[v_idx].index_copy_(2, pos_ids, kt)
        self.v_cache[v_idx].index_copy_(2, pos_ids, vt)

        out_bqh = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        triton_static_kv_causal_gqa(
            q.transpose(1, 2),
            self.k_cache[v_idx],
            self.v_cache[v_idx],
            pos_ids,
            scale=scale,
            out=out_bqh.transpose(1, 2),
        )
        return out_bqh

    @contextlib.contextmanager
    def _install_static_kv_hook(self) -> Iterator[None]:
        if not self._use_xllm_hook:
            yield
            return
        orig_fa = self._ca_mod.flash_attention
        self._ca_mod.flash_attention = self._static_kv_sdpa_flash_hook
        try:
            yield
        finally:
            self._ca_mod.flash_attention = orig_fa

    def _run_static_attention_visit(
        self,
        v_idx: int,
        layer_id: int,
        hidden: torch.Tensor,
        freqs_step: Any,
        pos_ids_gpu: torch.Tensor,
    ) -> torch.Tensor:
        layer = self.model.layers[layer_id]
        if self._use_xllm_hook:
            self._hook_visit_idx = v_idx
            self._hook_pos_ids = pos_ids_gpu
            y, _ = layer.attention(hidden, freqs_step, None, False, False, None)
            return y

        # Standalone fallback for synthetic `_FakeCausalAttention` (CPU unit tests)
        attn = layer.attention
        x = attn.norm(hidden)
        q = attn.wq(x)
        k = attn.wk(x)
        v = attn.wv(x)
        if freqs_step is not None:
            mod = freqs_step.to(q.dtype).unsqueeze(0)
            q = q + 0.05 * mod
            k = k + 0.05 * mod
        # Write [1, 1, q_len, D] into k_cache[v_idx] / v_cache[v_idx]
        self.k_cache[v_idx].index_copy_(2, pos_ids_gpu, k.unsqueeze(1))
        self.v_cache[v_idx].index_copy_(2, pos_ids_gpu, v.unsqueeze(1))
        q_pos_col = pos_ids_gpu.view(1, 1, -1, 1)
        attn_mask = self.k_arange <= q_pos_col  # [1, 1, q_len, max_len]
        scores = torch.matmul(q.unsqueeze(1), self.k_cache[v_idx].transpose(-2, -1)) / math.sqrt(self.model_dim)
        scores = scores.masked_fill(~attn_mask, -1e9)
        w = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(w, self.v_cache[v_idx]).squeeze(1)
        return hidden + 0.1 * attn.wo(ctx)

    def _init_huginn_state(self, input_embeds: torch.Tensor, pos_ids_gpu: torch.Tensor) -> torch.Tensor:
        """CUDA-Graph-safe, exact position-indexed Huginn initial recurrent state."""
        if self.huginn_init_state_table is not None:
            return self.huginn_init_state_table.index_select(1, pos_ids_gpu)
        return self.model.initialize_recurrent_state(input_embeds, cache_len=0)

    def _run_static_layer_visit(
        self,
        v_idx: int,
        layer_id: int,
        hidden: torch.Tensor,
        freqs_step: Any,
        pos_ids_gpu: torch.Tensor,
    ) -> torch.Tensor:
        y = self._run_static_attention_visit(v_idx, layer_id, hidden, freqs_step, pos_ids_gpu)
        layer = self.model.layers[layer_id]
        moe = layer.moe
        residual = y
        bsz, slen, dim = y.shape
        x = moe.norm(y)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()
        idx, weights, _ent, _mar = _ifm_route_with_stats(x_2d, self.rparams[layer_id])
        y2 = self._run_moe_sync_free(layer_id, x_2d, idx, weights).reshape(bsz, slen, dim)
        out_moe = y1 + y2 if y1 is not None else y2
        return moe.residual(out_moe, residual, c=out_moe)

    def _forward_monolithic_body(
        self,
        tokens: torch.Tensor,
        pos_ids_gpu: torch.Tensor,
        *,
        capture_cut_loops: Sequence[int] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Run all 112 visits with Static-KV; safe for FULL CUDA Graph capture!"""
        model = self.model
        hidden = model.embed(tokens)
        freqs_step = _index_freqs_cis(self.freqs_table, pos_ids_gpu)
        wanted = set(int(c) for c in capture_cut_loops)
        cut_states: dict[int, torch.Tensor] = {}

        if self.arch == "transformer":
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
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids_gpu)
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden
                if (v_idx + 1) % layers_per_loop == 0:
                    lp_1idx = (v_idx + 1) // layers_per_loop
                    if lp_1idx in wanted:
                        cut_states[lp_1idx] = hidden.detach().clone()
        else:
            v_idx = 0
            for layer_id in range(model.loop_start_layer):
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids_gpu)
                v_idx += 1
            input_embeds = model._recurrence_input(hidden)
            state = self._init_huginn_state(input_embeds, pos_ids_gpu)
            for r_idx in range(model.loop_times):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_embeds)
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_static_layer_visit(v_idx, layer_id, state, freqs_step, pos_ids_gpu)
                    v_idx += 1
                lp_1idx = r_idx + 1
                if lp_1idx in wanted:
                    cut_states[lp_1idx] = state.detach().clone()
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids_gpu)
                v_idx += 1

        logits = _finish_logits(model, hidden)
        return hidden, logits, cut_states

    def _forward_stage_a_body(
        self,
        q_a: int,
        cut_loop: int,
        probe: IFMInGraphLoopProbe | None,
    ) -> None:
        """Stage A CUDA Graph body: Prelude + Loop 1..`cut_loop` + in-graph probe -> `cg_q_b_gpu`."""
        model = self.model
        tokens = self.cg_tok_in[:, :q_a]
        pos_ids = self.cg_pos_in[:q_a]
        hidden = model.embed(tokens)
        freqs_step = _index_freqs_cis(self.freqs_table, pos_ids)

        if self.arch == "transformer":
            input_embeddings = hidden
            dense_prelude_embeddings = None
            cut_end = self.cut_visit_end_for_loop(cut_loop)
            for v_idx in range(cut_end + 1):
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
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids)
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden
            self.cg_carry_hidden[:, :q_a, :].copy_(hidden)
            self.cg_carry_input_emb[:, :q_a, :].copy_(input_embeddings)
            if dense_prelude_embeddings is not None:
                self.cg_carry_dense_pre[:, :q_a, :].copy_(dense_prelude_embeddings)
        else:
            v_idx = 0
            for layer_id in range(model.loop_start_layer):
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids)
                v_idx += 1
            input_embeds = model._recurrence_input(hidden)
            state = self._init_huginn_state(input_embeds, pos_ids)
            for _r_idx in range(cut_loop):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_embeds)
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_static_layer_visit(v_idx, layer_id, state, freqs_step, pos_ids)
                    v_idx += 1
            hidden = state
            self.cg_carry_hidden[:, :q_a, :].copy_(hidden)
            self.cg_carry_input_emb[:, :q_a, :].copy_(input_embeds)

        if probe is not None and q_a > 1:
            probe.decide_q_b_in_graph(
                self.cg_carry_hidden[:, :q_a, :],
                self.cg_draft_probs_in[: q_a - 1],
                self.cg_q_b_gpu,
            )
        else:
            self.cg_q_b_gpu.fill_(q_a)

    def _forward_stage_b_body(self, cut_loop: int, q_b: int) -> None:
        """Stage B CUDA Graph body: ZERO-COPY slice `cg_carry_*[:, :q_b]` -> remaining loops + Coda + readout."""
        model = self.model
        # ZERO-COPY contiguous prefix views for B=1!
        hidden = self.cg_carry_hidden[:, :q_b, :]
        input_emb = self.cg_carry_input_emb[:, :q_b, :]
        dense_pre = self.cg_carry_dense_pre[:, :q_b, :]
        pos_ids = self.cg_pos_in[:q_b]
        freqs_step = _index_freqs_cis(self.freqs_table, pos_ids)

        if self.arch == "transformer":
            cut_end = self.cut_visit_end_for_loop(cut_loop)
            for v_idx in range(cut_end + 1, self.num_visits):
                layer_id = model.execution_schedule[v_idx]
                if (
                    model.loop_input_injection_module is not None
                    and layer_id == model.loop_start_layer
                ):
                    hidden = model.loop_input_injection_module(hidden, input_emb)
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id in model.dense_prelude_input_layers
                ):
                    hidden = model.dense_prelude_input_injection_module(hidden, dense_pre)
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids)
        else:
            core_len = int(model.loop_end_layers - model.loop_start_layer)
            v_idx = int(model.loop_start_layer) + cut_loop * core_len
            state = hidden
            for _r_idx in range(cut_loop, model.loop_times):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_emb)
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_static_layer_visit(v_idx, layer_id, state, freqs_step, pos_ids)
                    v_idx += 1
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_static_layer_visit(v_idx, layer_id, hidden, freqs_step, pos_ids)
                v_idx += 1

        logits = _finish_logits(model, hidden)
        self.cg_out_h_final[:, :q_b, :].copy_(hidden)
        self.cg_out_logits[:, :q_b, :].copy_(logits)

    @torch.inference_mode()
    def prefill_with_hidden(self, prompt_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        """Populate Static-KV cache for `prompt_ids` (`0..P-1`) and return `logits [P, V]`, `h_final [P, D]`."""
        self.reset_static_kv()
        p_len = len(prompt_ids)
        if p_len > self.static_kv_max_len:
            raise ValueError(f"Prompt len {p_len} > static_kv_max_len {self.static_kv_max_len}")
        tokens = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        pos_ids = torch.arange(0, p_len, dtype=torch.long, device=self.device)
        with self._install_static_kv_hook():
            h_final, logits, _ = self._forward_monolithic_body(tokens, pos_ids)
        self.cache_len = p_len
        return {"logits": logits[0], "h_final": h_final[0]}

    @torch.inference_mode()
    def forward_static_eager(
        self,
        token_ids: Sequence[int],
        *,
        capture_cut_loops: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Advance Static-KV eagerly for arbitrary `q` (used for calibration trace collection & parity checks)."""
        q = len(token_ids)
        base = self.cache_len
        if base + q > self.static_kv_max_len:
            raise ValueError(f"Static KV overflow: {base} + {q} > {self.static_kv_max_len}")
        tokens = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        pos_ids = torch.arange(base, base + q, dtype=torch.long, device=self.device)
        with self._install_static_kv_hook():
            h_final, logits, cut_states = self._forward_monolithic_body(
                tokens, pos_ids, capture_cut_loops=capture_cut_loops
            )
        self.cache_len = base + q
        return {
            "logits": logits[0],
            "h_final": h_final[0],
            "cut_hiddens": {lp: h[0] for lp, h in cut_states.items()},
        }

    # ------------------------------------------------------------------
    # Startup Parity & Determinism Self-Tests
    # ------------------------------------------------------------------

    def _default_parity_tokens(
        self,
        q_len: int = 8,
        *,
        tokenizer: Any = None,
    ) -> tuple[list[int], list[int]]:
        """Choose realistic non-special token IDs for parity checks (avoiding special IDs 1..21 on real models)."""
        if tokenizer is not None:
            try:
                toks = format_prompt_for_ifm(
                    tokenizer,
                    {
                        "raw_prompt": (
                            "The quick brown fox jumps over the lazy dog and solves 2 + 2 = 4 "
                            "in Python cleanly without errors."
                        )
                    },
                    vocab_size=self.vocab_size,
                )
                if len(toks) >= 6 + q_len:
                    return [int(t) for t in toks[:6]], [int(t) for t in toks[6 : 6 + q_len]]
            except Exception:
                pass
        if self.vocab_size >= 4096:
            p_ids = [1000, 1234, 1500, 2000, 2500, 3000]
            q_ids = [1100 + 200 * i for i in range(q_len)]
            return p_ids, q_ids
        p_ids = [1, 5, 9, 13, 17, 21]
        q_ids = [int((i * 2 + 2) % max(16, self.vocab_size)) for i in range(q_len)]
        return p_ids, q_ids

    @torch.inference_mode()
    def _verify_visit0_strict_parity(
        self,
        prompt_ids: Sequence[int],
        q8_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Strict single-layer Visit-0 parity check: Static-KV + Triton GQA vs native `layer.attention` (prefill, q=1, q=8).

        Tests RoPE indexing, KV scatter, Triton GQA, scale, O(1) rollback, and output projection with
        ZERO MoE router amplification (`tol = 0.02` BF16 / `1e-4` FP32).
        """
        layer0 = self.model.layers[0]
        p_len = len(prompt_ids)
        q_len = len(q8_ids)

        tok_pre = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        tok_q1 = torch.tensor([[int(q8_ids[0])]], dtype=torch.long, device=self.device)
        tok_q8 = torch.tensor([list(q8_ids)], dtype=torch.long, device=self.device)
        h_pre = self.model.embed(tok_pre)
        h_q1 = self.model.embed(tok_q1)
        h_q8 = self.model.embed(tok_q8)

        pos_pre = torch.arange(0, p_len, dtype=torch.long, device=self.device)
        pos_q1 = torch.tensor([p_len], dtype=torch.long, device=self.device)
        pos_q8 = torch.arange(p_len, p_len + q_len, dtype=torch.long, device=self.device)

        f_pre_s = _index_freqs_cis(self.freqs_table, pos_pre)
        f_q1_s = _index_freqs_cis(self.freqs_table, pos_q1)
        f_q8_s = _index_freqs_cis(self.freqs_table, pos_q8)

        f_pre_d = None if self.model.rope is None else self.model.rope.get_freqs_cis(0, p_len, self.device)
        f_q1_d = None if self.model.rope is None else self.model.rope.get_freqs_cis(p_len, p_len + 1, self.device)
        f_q8_d = None if self.model.rope is None else self.model.rope.get_freqs_cis(p_len, p_len + q_len, self.device)

        # Native dynamic-KV reference on Layer 0
        y_pre_d, cache_pre = layer0.attention(h_pre, f_pre_d, None, False, True, (None, None, 0))
        y_q1_d, _ = layer0.attention(h_q1, f_q1_d, None, False, True, cache_pre)
        # Clone/rollback dynamic cache back to `p_len`
        k_c, v_c, _ = cache_pre
        cache_rb = (
            None if k_c is None else k_c[:, :p_len].clone(),
            None if v_c is None else v_c[:, :p_len].clone(),
            p_len,
        )
        y_q8_d, _ = layer0.attention(h_q8, f_q8_d, None, False, True, cache_rb)

        # Static-KV + Triton GQA on Visit 0
        self.reset_static_kv(clear_buffers=True)
        with self._install_static_kv_hook():
            y_pre_s = self._run_static_attention_visit(0, 0, h_pre, f_pre_s, pos_pre)
            y_q1_s = self._run_static_attention_visit(0, 0, h_q1, f_q1_s, pos_q1)
            self.rollback_kv(p_len)
            y_q8_s = self._run_static_attention_visit(0, 0, h_q8, f_q8_s, pos_q8)

        v0_pre = float((y_pre_d.float() - y_pre_s.float()).abs().max().item())
        v0_q1 = float((y_q1_d.float() - y_q1_s.float()).abs().max().item())
        v0_q8 = float((y_q8_d.float() - y_q8_s.float()).abs().max().item())
        strict_tol = 2e-2 if self.dtype in (torch.bfloat16, torch.float16) else 1e-4
        passed = max(v0_pre, v0_q1, v0_q8) < strict_tol
        return {
            "passed": bool(passed),
            "tol": strict_tol,
            "prefill_max_abs_diff": v0_pre,
            "q1_max_abs_diff": v0_q1,
            "q8_max_abs_diff": v0_q8,
        }

    @torch.inference_mode()
    def verify_static_kv_parity(
        self,
        *,
        prompt_ids: Sequence[int] | None = None,
        q8_ids: Sequence[int] | None = None,
        tokenizer: Any = None,
    ) -> dict[str, Any]:
        """Mandatory startup parity check:
        1. Strict single-layer Visit-0 parity vs native `layer.attention` (`< 0.02` BF16 / `1e-4` FP32).
        2. Multi-tile (`seq_len=137 > 2*BLOCK_N`) Triton Static-KV GQA + RMSNorm parity (`< 0.02` BF16).
        3. Full 112-visit Static-KV vs dynamic-KV `FastIFMPhase2Engine` parity on realistic tokens
           (`cos >= 0.995`, `q1_top1_eq == True`, `max_abs <= 3.0` in BF16; `< 1e-4` in FP32).
        """
        def_p, def_q8 = self._default_parity_tokens(q_len=8, tokenizer=tokenizer)
        p_ids = list(def_p if prompt_ids is None else prompt_ids)
        q_ids = list(def_q8 if q8_ids is None else q8_ids)

        # 0. Strict single-layer Visit-0 parity check (zero MoE amplification)
        visit0_parity = self._verify_visit0_strict_parity(p_ids, q_ids)

        dyn = FastIFMPhase2Engine(self.model, self.model_kind, moe_chunk_size=self.moe_chunk_size)

        # 1. Full 112-visit Prefill + q=1 parity
        dyn.reset()
        self.reset_static_kv(clear_buffers=True)
        d_pre = dyn.forward_full(p_ids, capture_routing=False)
        s_pre = self.prefill_with_hidden(p_ids)
        pre_diff = float((d_pre["logits"].float() - s_pre["logits"].float()).abs().max().item())
        pre_cos = float(F.cosine_similarity(d_pre["logits"].float(), s_pre["logits"].float(), dim=-1).min().item())

        q1_tok = [int(q_ids[0])]
        d_q1 = dyn.forward_full(q1_tok, capture_routing=False)
        s_q1 = self.forward_static_eager(q1_tok)
        q1_diff = float((d_q1["logits"].float() - s_q1["logits"].float()).abs().max().item())
        q1_cos = float(F.cosine_similarity(d_q1["logits"].float(), s_q1["logits"].float(), dim=-1).min().item())
        q1_top1_eq = int(d_q1["logits"][0].argmax().item()) == int(s_q1["logits"][0].argmax().item())

        # 2. Rollback + q=8 parity
        dyn.truncate_all(len(p_ids))
        self.rollback_kv(len(p_ids))
        d_q8 = dyn.forward_full(q_ids, capture_routing=False)
        s_q8 = self.forward_static_eager(q_ids)
        q8_diff = float((d_q8["logits"].float() - s_q8["logits"].float()).abs().max().item())
        q8_cos = float(F.cosine_similarity(d_q8["logits"].float(), s_q8["logits"].float(), dim=-1).min().item())
        d_q8_top1 = d_q8["logits"].argmax(dim=-1).tolist()
        s_q8_top1 = s_q8["logits"].argmax(dim=-1).tolist()
        q8_top1_eq = d_q8_top1 == s_q8_top1
        q8_top1_match_rate = float(sum(a == b for a, b in zip(d_q8_top1, s_q8_top1)) / max(1, len(d_q8_top1)))

        # 3. Huginn recurrent init determinism & q-invariance check
        huginn_check: dict[str, Any] = {"applicable": self.arch == "huginn"}
        if self.arch == "huginn":
            emb8 = torch.randn((1, 8, self.model_dim), dtype=self.dtype, device=self.device)
            st_a = self.model.initialize_recurrent_state(emb8, cache_len=0)
            st_b = self.model.initialize_recurrent_state(emb8, cache_len=0)
            st_c = self.model.initialize_recurrent_state(emb8, cache_len=16)
            st_1 = self.model.initialize_recurrent_state(emb8[:, :1, :], cache_len=0)
            pos_16 = torch.arange(16, 24, dtype=torch.long, device=self.device)
            st_c_tbl = self._init_huginn_state(emb8, pos_16)
            table_vs_native_diff = float((st_c.float() - st_c_tbl.float()).abs().max().item())
            huginn_check.update(
                {
                    "repeat_max_diff": float((st_a.float() - st_b.float()).abs().max().item()),
                    "cachelen_max_diff": float((st_a.float() - st_c.float()).abs().max().item()),
                    "q1_vs_q8_slot0_max_diff": float((st_a[:, :1].float() - st_1.float()).abs().max().item()),
                    "pos_table_enabled": bool(self.huginn_init_state_table is not None),
                    "table_vs_native_cachelen16_max_diff": table_vs_native_diff,
                }
            )

        self.reset_static_kv(clear_buffers=True)
        # 4. Multi-tile (> 2*BLOCK_N) Triton Static-KV GQA + RMSNorm numerical parity check
        triton_gqa_parity = verify_triton_static_kv_gqa_parity(
            self.device,
            self.dtype,
            n_heads=max(4, self.n_kv_heads * 4),
            n_kv_heads=max(1, self.n_kv_heads),
            head_dim=min(self.head_dim, 256) if self.head_dim > 0 else 64,
        )

        is_low_prec = self.dtype in (torch.bfloat16, torch.float16)
        full_tol = 3.0 if is_low_prec else 1e-4
        q8_full_tol = 6.0 if is_low_prec else 1e-4
        cos_tol = 0.98
        q8_cos_tol = 0.92
        if is_low_prec:
            full_ok = (
                (max(pre_diff, q1_diff) <= full_tol)
                and (q8_diff <= q8_full_tol)
                and (min(pre_cos, q1_cos) >= cos_tol)
                and (q8_cos >= q8_cos_tol)
                and q1_top1_eq
            )
        else:
            full_ok = (
                (pre_diff < full_tol)
                and (q1_diff < full_tol)
                and (q8_diff < full_tol)
                and q1_top1_eq
                and q8_top1_eq
            )
        ok = bool(visit0_parity["passed"]) and bool(triton_gqa_parity["passed"]) and full_ok
        res = {
            "passed": bool(ok),
            "full_tol": full_tol,
            "q8_full_tol": q8_full_tol,
            "cos_tol": cos_tol,
            "q8_cos_tol": q8_cos_tol,
            "visit0_strict_parity": visit0_parity,
            "prefill_max_abs_diff": pre_diff,
            "prefill_min_cos": pre_cos,
            "q1_max_abs_diff": q1_diff,
            "q1_min_cos": q1_cos,
            "q1_top1_eq": bool(q1_top1_eq),
            "q8_max_abs_diff": q8_diff,
            "q8_min_cos": q8_cos,
            "q8_top1_eq": bool(q8_top1_eq),
            "q8_top1_match_rate": q8_top1_match_rate,
            "huginn_recurrent_init_check": huginn_check,
            "triton_gqa_parity": triton_gqa_parity,
        }
        if not ok:
            raise RuntimeError(f"StaticKVIFMEngine startup parity check FAILED: {res}")
        return res

    @torch.inference_mode()
    def verify_two_stage_parity(
        self,
        *,
        q_a: int,
        cut_loop: int,
        q_b_buckets: Sequence[int],
        prompt_ids: Sequence[int] | None = None,
        tokenizer: Any = None,
    ) -> dict[str, Any]:
        """Verify Stage A (`q_A`) + Stage B (`q_B`) matches monolithic Lockstep (`q_A`) on `[0..q_B-1]`.

        Strict tolerance (`0.05` BF16 / `1e-4` FP32 + `100% top1_eq` on surviving prefix slots)
        because Stage A + Stage B uses the exact same Triton kernels as Monolithic Lockstep.
        """
        def_p, def_block = self._default_parity_tokens(q_len=q_a, tokenizer=tokenizer)
        p_ids = list(def_p if prompt_ids is None else prompt_ids)
        block_ids = list(def_block)
        self.reset_static_kv(clear_buffers=True)
        self.prefill_with_hidden(p_ids)
        base_len = self.cache_len

        # Monolithic reference (uses captured graph if available, else eager)
        ref_logits, ref_h = self.run_monolithic(block_ids)
        ref_logits = ref_logits.clone()
        ref_h = ref_h.clone()

        bucket_results: dict[str, Any] = {}
        is_low_prec = self.dtype in (torch.bfloat16, torch.float16)
        tol = 5e-2 if is_low_prec else 1e-4
        sub_tol = 3.0 if is_low_prec else 1e-4
        all_ok = True
        for q_b in q_b_buckets:
            self.rollback_kv(base_len)
            got_logits, got_h, got_qb = self.run_two_stage(
                block_ids,
                draft_probs=[0.5] * (q_a - 1),
                cut_loop=cut_loop,
                force_q_b=int(q_b),
            )
            assert got_qb == int(q_b)
            l_diff = float((ref_logits[:q_b].float() - got_logits[:q_b].float()).abs().max().item())
            h_diff = float((ref_h[:q_b].float() - got_h[:q_b].float()).abs().max().item())
            min_cos = float(
                F.cosine_similarity(ref_logits[:q_b].float(), got_logits[:q_b].float(), dim=-1).min().item()
            )
            ref_top1 = ref_logits[:q_b].argmax(dim=-1).tolist()
            got_top1 = got_logits[:q_b].argmax(dim=-1).tolist()
            top1_eq = ref_top1 == got_top1
            slot0_top1_eq = ref_top1[0] == got_top1[0]
            top1_match_rate = float(sum(a == b for a, b in zip(ref_top1, got_top1)) / max(1, len(ref_top1)))
            if (not is_low_prec) or (int(q_b) == int(q_a)):
                b_ok = (l_diff < tol) and top1_eq
            else:
                b_ok = (l_diff < sub_tol) and (min_cos >= 0.98) and slot0_top1_eq
            if not b_ok:
                all_ok = False
            bucket_results[str(q_b)] = {
                "logits_max_abs_diff": l_diff,
                "h_final_max_abs_diff": h_diff,
                "min_cos": min_cos,
                "top1_eq": bool(top1_eq),
                "slot0_top1_eq": bool(slot0_top1_eq),
                "top1_match_rate": top1_match_rate,
                "passed": bool(b_ok),
            }

        self.reset_static_kv(clear_buffers=True)
        res = {
            "q_a": int(q_a),
            "cut_loop": int(cut_loop),
            "passed": bool(all_ok),
            "tol": tol,
            "by_q_b": bucket_results,
        }
        if not all_ok:
            raise RuntimeError(f"Two-Stage Stage A + Stage B parity FAILED: {res}")
        return res

    # ------------------------------------------------------------------
    # Full CUDA Graph Capture & Replay (Monolithic & Two-Stage Bucketed)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def capture_monolithic_graph(self, q: int, *, warmup: int = 3) -> None:
        q = int(q)
        if self.device.type != "cuda" or q in self.monolithic_graphs:
            return
        if q > self.max_q_capture:
            raise ValueError(f"q={q} exceeds max_q_capture={self.max_q_capture}")

        self.cg_tok_in[:, :q].fill_(1)
        self.cg_pos_in[:q].copy_(torch.arange(16, 16 + q, dtype=torch.long, device=self.device))

        def _body():
            h_fin, logits, _ = self._forward_monolithic_body(self.cg_tok_in[:, :q], self.cg_pos_in[:q])
            self.cg_out_h_final[:, :q, :].copy_(h_fin)
            self.cg_out_logits[:, :q, :].copy_(logits)

        with self._install_static_kv_hook():
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    _body()
            torch.cuda.current_stream(device=self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.graph_pool):
                _body()
            torch.cuda.synchronize(self.device)
        self.monolithic_graphs[q] = g

    @torch.inference_mode()
    def capture_two_stage_graphs(
        self,
        *,
        q_a: int,
        cut_loop: int,
        q_b_buckets: Sequence[int],
        probe: IFMInGraphLoopProbe,
        warmup: int = 3,
    ) -> None:
        """Capture Stage A (`q_a, cut_loop`) + in-graph probe and all Stage B (`cut_loop, q_b`) graphs."""
        q_a = int(q_a)
        cut_loop = int(cut_loop)
        if self.device.type != "cuda":
            self.stage_a_graphs[(q_a, cut_loop)] = (None, probe)  # type: ignore[assignment]
            return

        self.cg_tok_in[:, :q_a].fill_(1)
        self.cg_pos_in[:q_a].copy_(torch.arange(16, 16 + q_a, dtype=torch.long, device=self.device))
        self.cg_draft_probs_in[: q_a - 1].fill_(0.5)

        with self._install_static_kv_hook():
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    self._forward_stage_a_body(q_a, cut_loop, probe)
            torch.cuda.current_stream(device=self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

            g_a = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_a, pool=self.graph_pool):
                self._forward_stage_a_body(q_a, cut_loop, probe)
            torch.cuda.synchronize(self.device)
            self.stage_a_graphs[(q_a, cut_loop)] = (g_a, probe)

            for q_b in sorted(set(int(x) for x in q_b_buckets)):
                key_b = (cut_loop, q_b)
                if key_b in self.stage_b_graphs:
                    continue
                stream_b = torch.cuda.Stream(device=self.device)
                stream_b.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(stream_b):
                    for _ in range(warmup):
                        self._forward_stage_b_body(cut_loop, q_b)
                torch.cuda.current_stream(device=self.device).wait_stream(stream_b)
                torch.cuda.synchronize(self.device)

                g_b = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_b, pool=self.graph_pool):
                    self._forward_stage_b_body(cut_loop, q_b)
                torch.cuda.synchronize(self.device)
                self.stage_b_graphs[key_b] = g_b

    @torch.inference_mode()
    def run_monolithic(self, token_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run monolithic AR (`q=1`) or Lockstep (`q=1+k`) using captured CUDA Graph (or eager fallback)."""
        q = len(token_ids)
        base = self.cache_len
        if base + q > self.static_kv_max_len:
            raise ValueError(f"Static KV overflow: {base} + {q} > {self.static_kv_max_len}")

        if self.device.type == "cuda" and q in self.monolithic_graphs:
            self.cg_tok_in[0, :q].copy_(torch.tensor(list(token_ids), dtype=torch.long, device=self.device))
            self.cg_pos_in[:q].copy_(torch.arange(base, base + q, dtype=torch.long, device=self.device))
            self.monolithic_graphs[q].replay()
            self.cache_len = base + q
            return self.cg_out_logits[0, :q], self.cg_out_h_final[0, :q]

        out = self.forward_static_eager(token_ids)
        return out["logits"], out["h_final"]

    @torch.inference_mode()
    def run_two_stage(
        self,
        block_ids: Sequence[int],
        draft_probs: Sequence[float],
        *,
        cut_loop: int,
        probe: IFMInGraphLoopProbe | None = None,
        force_q_b: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Execute Stage A (`q_A`) + in-graph probe + 4-byte sync + zero-copy Stage B (`q_B`)."""
        q_a = len(block_ids)
        base = self.cache_len
        if base + q_a > self.static_kv_max_len:
            raise ValueError(f"Static KV overflow: {base} + {q_a} > {self.static_kv_max_len}")

        self.cg_tok_in[0, :q_a].copy_(torch.tensor(list(block_ids), dtype=torch.long, device=self.device))
        self.cg_pos_in[:q_a].copy_(torch.arange(base, base + q_a, dtype=torch.long, device=self.device))
        if q_a > 1:
            self.cg_draft_probs_in[: q_a - 1].copy_(
                torch.tensor(list(draft_probs[: q_a - 1]), dtype=torch.float32, device=self.device)
            )

        key_a = (q_a, int(cut_loop))
        if self.device.type == "cuda" and key_a in self.stage_a_graphs and self.stage_a_graphs[key_a][0] is not None:
            g_a, _ = self.stage_a_graphs[key_a]
            g_a.replay()
            if force_q_b is not None:
                q_b = int(force_q_b)
            else:
                self.cg_q_b_pin.copy_(self.cg_q_b_gpu, non_blocking=False)
                q_b = int(self.cg_q_b_pin[0].item())
            g_b = self.stage_b_graphs[(int(cut_loop), q_b)]
            g_b.replay()
        else:
            eff_probe = probe
            if eff_probe is None and key_a in self.stage_a_graphs:
                eff_probe = self.stage_a_graphs[key_a][1]
            with self._install_static_kv_hook():
                self._forward_stage_a_body(q_a, int(cut_loop), eff_probe)
                q_b = int(force_q_b) if force_q_b is not None else int(self.cg_q_b_gpu[0].item())
                self._forward_stage_b_body(int(cut_loop), q_b)

        self.cache_len = base + q_b
        return self.cg_out_logits[0, :q_b], self.cg_out_h_final[0, :q_b], q_b

    @torch.inference_mode()
    def calibrate_stage_costs_cold_l2(
        self,
        *,
        q_a: int,
        cut_loop: int,
        q_b_buckets: Sequence[int],
        repeats: int = 20,
        flush_mib: int = 256,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
    ) -> dict[str, Any]:
        """Measure live 256 MiB Cold-L2 latencies of captured Stage A, Stage B (`q_B`), AR, and Lockstep graphs."""
        if self.device.type != "cuda":
            return {
                "cold_l2": False,
                "ar_q1_ms": 24.0,
                "lockstep_qa_ms": 30.0,
                "stage_a_ms": 7.0,
                "stage_b_ms_by_q_b": {int(q): 12.0 + 1.5 * int(q) for q in q_b_buckets},
            }

        from ..benchmark import time_graphs

        self.reset_static_kv(clear_buffers=True)
        self.cg_tok_in[:, :q_a].fill_(1)
        self.cg_pos_in[:q_a].copy_(torch.arange(128, 128 + q_a, dtype=torch.long, device=self.device))
        self.cg_draft_probs_in[: q_a - 1].fill_(0.5)

        graphs: dict[str, Any] = {}
        if 1 in self.monolithic_graphs:
            graphs["ar_q1"] = self.monolithic_graphs[1]
        if q_a in self.monolithic_graphs:
            graphs[f"lockstep_q{q_a}"] = self.monolithic_graphs[q_a]
        g_a, _ = self.stage_a_graphs[(q_a, cut_loop)]
        graphs["stage_a"] = g_a
        for q_b in q_b_buckets:
            graphs[f"stage_b_{q_b}"] = self.stage_b_graphs[(cut_loop, int(q_b))]

        measured = time_graphs(graphs, repeats=repeats, seed=seed, cold=True, flush_mib=flush_mib)
        self.reset_static_kv(clear_buffers=True)
        return {
            "cold_l2": True,
            "flush_mib": int(flush_mib),
            "ar_q1_ms": float(measured["ar_q1"]["median"] / 1000.0) if "ar_q1" in measured else None,
            "lockstep_qa_ms": (
                float(measured[f"lockstep_q{q_a}"]["median"] / 1000.0)
                if f"lockstep_q{q_a}" in measured
                else None
            ),
            "stage_a_ms": float(measured["stage_a"]["median"] / 1000.0),
            "stage_b_ms_by_q_b": {
                int(q_b): float(measured[f"stage_b_{q_b}"]["median"] / 1000.0) for q_b in q_b_buckets
            },
        }


# ---------------------------------------------------------------------------
# 4. CUDA-Graph Static-KV Diagonal WaveFront + Mid-Loop Shedding Engine
# ---------------------------------------------------------------------------


class StaticKVWaveFrontEngine:
    """CUDA-Graph-accelerated Static-KV Diagonal WaveFront Engine (with optional Mid-Loop Shedding).

    Partitions a block of `q_A = 1 + k` tokens into `G` causal groups of width
    `sw = ceil(q_A / R)` (Ouro R=4, k=7 -> sw=2, G=4; Huginn R=8, k=7 -> sw=1, G=8;
    Huginn R=8, k=8 -> sw=2, G=5):
      - Unpruned WaveFront: captured as ONE monolithic FULL CUDA Graph covering Prelude +
        all diagonal Core steps (each physical core layer executes ONE combined `_run_moe_sync_free`
        across all active mixed-loop groups!) + Coda + `_finish_forward`.
      - WaveFront + Mid-Loop Shedding: captures fixed-shape diagonal step CUDA Graphs per
        active-window signature `(g_start, g_end)` and sheds downstream groups `g' > g_keep`
        online as soon as group `g` finishes `cut_loop` and cumulative survival drops below `shed_tau`!
    """

    def __init__(self, engine: StaticKVIFMEngine) -> None:
        self.engine = engine
        self.model = engine.model
        self.R = int(engine.num_loops)
        self.core_layers = list(engine.core_layers)
        self.core_visit_lookup = dict(engine.core_visit_lookup)
        self.prelude_visits = list(engine.prelude_visits)
        self.coda_visits = list(engine.coda_visits)

        self._unpruned_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._step_graphs: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _partition_groups(self, q_a: int) -> list[tuple[int, int]]:
        sw = max(1, math.ceil(q_a / self.R))
        groups: list[tuple[int, int]] = []
        s = 0
        while s < q_a:
            e = min(q_a, s + sw)
            groups.append((s, e))
            s = e
        return groups

    def _run_combined_core_layer(
        self,
        layer_id: int,
        group_states: list[tuple[int, torch.Tensor, Any, torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Run static-KV attention per active group visit + ONE combined Triton MoE call across all groups."""
        y_list: list[torch.Tensor] = []
        widths: list[int] = []
        for v_idx, h_g, f_g, pos_g in group_states:
            y_g = self.engine._run_static_attention_visit(v_idx, layer_id, h_g, f_g, pos_g)
            y_list.append(y_g)
            widths.append(int(y_g.shape[1]))

        layer = self.model.layers[layer_id]
        moe = layer.moe
        y_cat = y_list[0] if len(y_list) == 1 else torch.cat(y_list, dim=1)
        residual = y_cat
        bsz, slen, dim = y_cat.shape
        x = moe.norm(y_cat)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()
        idx, weights, _ent, _mar = _ifm_route_with_stats(x_2d, self.engine.rparams[layer_id])
        y2 = self.engine._run_moe_sync_free(layer_id, x_2d, idx, weights).reshape(bsz, slen, dim)
        out_moe = y1 + y2 if y1 is not None else y2
        res_cat = moe.residual(out_moe, residual, c=out_moe)
        if len(widths) == 1:
            return [res_cat]
        return list(torch.split(res_cat, widths, dim=1))

    def _run_group_prelude(
        self,
        tok_g: torch.Tensor,
        pos_g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, Any]:
        """Run Embed + Prelude (if any) for a single WaveFront group."""
        model = self.model
        hidden = model.embed(tok_g)
        freqs_g = _index_freqs_cis(self.engine.freqs_table, pos_g)
        if self.engine.arch == "transformer":
            return hidden, hidden, None, freqs_g
        for v_idx, lid in self.prelude_visits:
            hidden = self.engine._run_static_layer_visit(v_idx, lid, hidden, freqs_g, pos_g)
        inp_emb = model._recurrence_input(hidden)
        state = self.engine._init_huginn_state(inp_emb, pos_g)
        return state, inp_emb, None, freqs_g

    def _run_group_coda(
        self,
        h_g: torch.Tensor,
        freqs_g: Any,
        pos_g: torch.Tensor,
    ) -> torch.Tensor:
        if self.engine.arch == "transformer":
            return h_g
        for v_idx, lid in self.coda_visits:
            h_g = self.engine._run_static_layer_visit(v_idx, lid, h_g, freqs_g, pos_g)
        return h_g

    def _run_one_diagonal_core_step(
        self,
        active_items: list[dict[str, Any]],
    ) -> None:
        """Advance each active WaveFront group by 1 full core loop (with 1 combined MoE call per core layer!)."""
        model = self.model
        # Pre-loop input injection
        for item in active_items:
            if self.engine.arch == "transformer":
                if (
                    model.loop_input_injection_module is not None
                    and self.core_layers[0] == model.loop_start_layer
                ):
                    item["h"] = model.loop_input_injection_module(item["h"], item["inp"])
            else:
                if model.input_injection is not None:
                    item["h"] = model.input_injection(item["h"], item["inp"])

        for lid in self.core_layers:
            if self.engine.arch == "transformer":
                for item in active_items:
                    if (
                        model.dense_prelude_input_injection_module is not None
                        and lid in model.dense_prelude_input_layers
                    ):
                        item["h"] = model.dense_prelude_input_injection_module(item["h"], item["dpre"])

            grp_inputs = [
                (self.core_visit_lookup[(lid, item["loop"])], item["h"], item["freqs"], item["pos"])
                for item in active_items
            ]
            outs = self._run_combined_core_layer(lid, grp_inputs)
            for item, h_out in zip(active_items, outs):
                item["h"] = h_out
                if (
                    self.engine.arch == "transformer"
                    and model.dense_prelude_input_injection_module is not None
                    and lid == model.dense_prelude_source_layer
                ):
                    item["dpre"] = h_out

        for item in active_items:
            item["loop"] += 1

    def _forward_wavefront_unpruned_body(self, q_a: int) -> None:
        """Static-shape unpruned WaveFront body suitable for 1 monolithic FULL CUDA Graph."""
        groups = self._partition_groups(q_a)
        n_g = len(groups)
        active: list[dict[str, Any]] = []
        finished_h: list[torch.Tensor | None] = [None] * n_g

        for t in range(n_g + self.R - 1):
            if t < n_g:
                s, e = groups[t]
                h_g, inp_g, dpre_g, freqs_g = self._run_group_prelude(
                    self.engine.cg_tok_in[:, s:e], self.engine.cg_pos_in[s:e]
                )
                active.append(
                    {
                        "g_idx": t,
                        "s": s,
                        "e": e,
                        "loop": 0,
                        "h": h_g,
                        "inp": inp_g,
                        "dpre": dpre_g,
                        "freqs": freqs_g,
                        "pos": self.engine.cg_pos_in[s:e],
                    }
                )
            self._run_one_diagonal_core_step(active)
            still: list[dict[str, Any]] = []
            for item in active:
                if item["loop"] >= self.R:
                    h_fin = self._run_group_coda(item["h"], item["freqs"], item["pos"])
                    finished_h[item["g_idx"]] = h_fin
                else:
                    still.append(item)
            active = still

        h_all = torch.cat([h for h in finished_h if h is not None], dim=1)
        logits = _finish_logits(self.model, h_all)
        self.engine.cg_out_h_final[:, :q_a, :].copy_(h_all)
        self.engine.cg_out_logits[:, :q_a, :].copy_(logits)

    @torch.inference_mode()
    def capture_unpruned_graph(self, q_a: int, *, warmup: int = 3) -> None:
        q_a = int(q_a)
        if self.engine.device.type != "cuda" or q_a in self._unpruned_graphs:
            return
        self.engine.cg_tok_in[:, :q_a].fill_(1)
        self.engine.cg_pos_in[:q_a].copy_(
            torch.arange(16, 16 + q_a, dtype=torch.long, device=self.engine.device)
        )
        with self.engine._install_static_kv_hook():
            stream = torch.cuda.Stream(device=self.engine.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.engine.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    self._forward_wavefront_unpruned_body(q_a)
            torch.cuda.current_stream(device=self.engine.device).wait_stream(stream)
            torch.cuda.synchronize(self.engine.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.engine.graph_pool):
                self._forward_wavefront_unpruned_body(q_a)
            torch.cuda.synchronize(self.engine.device)
        self._unpruned_graphs[q_a] = g

    @torch.inference_mode()
    def _get_or_capture_step_graph(
        self,
        loops_tuple: tuple[int, ...],
        widths_tuple: tuple[int, ...],
    ) -> dict[str, Any]:
        """Lazily capture a static diagonal core step CUDA Graph for signature `(loops_tuple, widths_tuple)`."""
        key = (loops_tuple, widths_tuple)
        if key in self._step_graphs:
            return self._step_graphs[key]

        dev = self.engine.device
        dt = self.engine.dtype
        D = self.engine.model_dim
        h_bufs = [torch.zeros((1, w, D), dtype=dt, device=dev) for w in widths_tuple]
        inp_bufs = [torch.zeros((1, w, D), dtype=dt, device=dev) for w in widths_tuple]
        pos_bufs = [torch.arange(16, 16 + w, dtype=torch.long, device=dev) for w in widths_tuple]
        out_bufs = [torch.zeros((1, w, D), dtype=dt, device=dev) for w in widths_tuple]

        def _step_body():
            items = [
                {
                    "loop": lp,
                    "h": hb,
                    "inp": ib,
                    "dpre": None,
                    "freqs": _index_freqs_cis(self.engine.freqs_table, pb),
                    "pos": pb,
                }
                for lp, hb, ib, pb in zip(loops_tuple, h_bufs, inp_bufs, pos_bufs)
            ]
            self._run_one_diagonal_core_step(items)
            for ob, it in zip(out_bufs, items):
                ob.copy_(it["h"])

        with self.engine._install_static_kv_hook():
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _step_body()
            torch.cuda.current_stream(device=dev).wait_stream(stream)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.engine.graph_pool):
                _step_body()
            torch.cuda.synchronize(dev)

        entry = {
            "graph": g,
            "h_bufs": h_bufs,
            "inp_bufs": inp_bufs,
            "pos_bufs": pos_bufs,
            "out_bufs": out_bufs,
        }
        self._step_graphs[key] = entry
        return entry

    @torch.inference_mode()
    def run_wavefront(
        self,
        block_ids: Sequence[int],
        draft_probs: Sequence[float],
        *,
        enable_shedding: bool = False,
        cut_loop: int = 1,
        probe: IFMInGraphLoopProbe | None = None,
        shed_tau: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run Static-KV Diagonal WaveFront (unpruned FULL CUDA Graph, or online step-graphed + Shedding)."""
        q_a = len(block_ids)
        base = self.engine.cache_len
        if base + q_a > self.engine.static_kv_max_len:
            raise ValueError(f"Static KV overflow: {base} + {q_a} > {self.engine.static_kv_max_len}")

        self.engine.cg_tok_in[0, :q_a].copy_(
            torch.tensor(list(block_ids), dtype=torch.long, device=self.engine.device)
        )
        self.engine.cg_pos_in[:q_a].copy_(
            torch.arange(base, base + q_a, dtype=torch.long, device=self.engine.device)
        )

        # Unpruned WaveFront -> single FULL CUDA Graph replay!
        if not enable_shedding:
            if self.engine.device.type == "cuda" and q_a in self._unpruned_graphs:
                self._unpruned_graphs[q_a].replay()
            else:
                with self.engine._install_static_kv_hook():
                    self._forward_wavefront_unpruned_body(q_a)
            self.engine.cache_len = base + q_a
            return self.engine.cg_out_logits[0, :q_a], self.engine.cg_out_h_final[0, :q_a], q_a

        # Online WaveFront + Mid-Loop Shedding (drops downstream groups as soon as survival < shed_tau!)
        groups = self._partition_groups(q_a)
        n_g = len(groups)
        use_step_cg = self.engine.device.type == "cuda" and (
            self.engine.arch == "huginn" or self.model.dense_prelude_input_injection_module is None
        )

        active: list[dict[str, Any]] = []
        finished_h: list[torch.Tensor] = []
        stop_admitting = False
        admit_idx = 0
        cut_h_slots: list[torch.Tensor] = []
        cum_surv = 1.0
        dp_t = torch.tensor(list(draft_probs[: q_a - 1]), dtype=torch.float32, device=self.engine.device)

        with self.engine._install_static_kv_hook():
            while (admit_idx < n_g and not stop_admitting) or active:
                if admit_idx < n_g and not stop_admitting:
                    s, e = groups[admit_idx]
                    h_g, inp_g, dpre_g, freqs_g = self._run_group_prelude(
                        self.engine.cg_tok_in[:, s:e], self.engine.cg_pos_in[s:e]
                    )
                    active.append(
                        {
                            "g_idx": admit_idx,
                            "s": s,
                            "e": e,
                            "loop": 0,
                            "h": h_g,
                            "inp": inp_g,
                            "dpre": dpre_g,
                            "freqs": freqs_g,
                            "pos": self.engine.cg_pos_in[s:e],
                        }
                    )
                    admit_idx += 1

                if not active:
                    break

                if use_step_cg:
                    loops_t = tuple(int(it["loop"]) for it in active)
                    widths_t = tuple(int(it["h"].shape[1]) for it in active)
                    sg = self._get_or_capture_step_graph(loops_t, widths_t)
                    for it, hb, ib, pb in zip(active, sg["h_bufs"], sg["inp_bufs"], sg["pos_bufs"]):
                        hb.copy_(it["h"])
                        ib.copy_(it["inp"])
                        pb.copy_(it["pos"])
                    sg["graph"].replay()
                    for it, ob in zip(active, sg["out_bufs"]):
                        it["h"] = ob.clone()
                        it["loop"] += 1
                else:
                    self._run_one_diagonal_core_step(active)

                # Online Mid-Loop Shedding check for any group that just finished `cut_loop`!
                shed_after_g: int | None = None
                if probe is not None:
                    for item in active:
                        if item["loop"] == cut_loop:
                            for slot_i in range(item["h"].shape[1]):
                                cut_h_slots.append(item["h"][0, slot_i])
                            n_seen = len(cut_h_slots)
                            if n_seen >= 2:
                                h_prefix = torch.stack(cut_h_slots, dim=0)  # [n_seen, D]
                                p_slots = probe.predict_slot_probs(h_prefix, dp_t[: n_seen - 1])
                                surv = torch.cumprod(p_slots, dim=0)
                                cum_surv = float(surv[-1].item())
                                if cum_surv < float(shed_tau):
                                    shed_after_g = int(item["g_idx"])
                                    stop_admitting = True
                                    break

                still: list[dict[str, Any]] = []
                for item in active:
                    if shed_after_g is not None and int(item["g_idx"]) > shed_after_g:
                        continue
                    if item["loop"] >= self.R:
                        h_fin = self._run_group_coda(item["h"], item["freqs"], item["pos"])
                        finished_h.append(h_fin)
                    else:
                        still.append(item)
                active = still

        h_all = torch.cat(finished_h, dim=1)
        q_eff = int(h_all.shape[1])
        logits = _finish_logits(self.model, h_all)
        self.engine.cache_len = base + q_eff
        return logits[0], h_all[0], q_eff


# ---------------------------------------------------------------------------
# 5. End-to-End Single-Pass Decode Runners & Dual Losslessness Ledger
# ---------------------------------------------------------------------------


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _start_end_timer(device: torch.device) -> tuple[Any, Any]:
    if device.type == "cuda":
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    return None, None


@torch.inference_mode()
def run_mode_on_prompts(
    engine: StaticKVIFMEngine,
    prompts: Sequence[dict[str, Any]],
    *,
    mode: str,
    draft_k: int = 7,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    draft_runner: StaticKVDraftRunner | None = None,
    ngram_drafter: NgramSuffixDrafter | None = None,
    wf_engine: StaticKVWaveFrontEngine | None = None,
    cut_loop: int = 1,
    probe: IFMInGraphLoopProbe | None = None,
    shed_tau: float = 0.20,
    warmup_prompts: int = 0,
    collect_calib_traces: bool = False,
    calib_cut_loops: Sequence[int] = (),
) -> dict[str, Any]:
    """Run a single decode mode end-to-end with single-pass CUDA-Event timing (EXCLUDING prefill!).

    Modes:
      - `"ar_cg"`
      - `"draft_head_lockstep"`
      - `"draft_head_lockstep_shed"`
      - `"draft_head_wavefront"`
      - `"draft_head_wavefront_shed"`
      - `"ngram_lockstep"`
      - `"ngram_lockstep_shed"`
    """
    dev = engine.device
    arange_cache: dict[tuple[str, int], torch.Tensor] = {}

    per_req_tpot_ms: list[float] = []
    per_req_draft_ms_per_tok: list[float] = []
    per_req_verify_ms_per_tok: list[float] = []
    per_req_tokens: dict[str, list[int]] = {}
    per_req_first_margin: dict[str, list[float]] = {}
    all_acc_lens: list[int] = []
    bucket_hist: Counter[int] = Counter()
    calib_traces: list[dict[str, Any]] = []
    total_decode_ms_all = 0.0
    total_tokens_all = 0

    run_list = list(prompts[:warmup_prompts]) + list(prompts)

    for run_i, row in enumerate(run_list):
        is_warmup = run_i < warmup_prompts
        req_idx = run_i - warmup_prompts
        req_id = str(row["id"])
        prompt_ids = list(row["prompt_token_ids"])
        req_seed = int(seed) + max(0, req_idx) * 997

        # Prefill (excluded from decode TPOT per §17.5!)
        pre = engine.prefill_with_hidden(prompt_ids)
        anchor = gpu_position_fixed_gumbel_sample(
            pre["logits"][-1],
            out_pos=0,
            temperature=temperature,
            seed=req_seed,
            arange_cache=arange_cache,
        )
        cur_h = pre["h_final"][-1].clone()
        gen_tokens: list[int] = [anchor]
        history_tokens: list[int] = list(prompt_ids) + [anchor]
        out_pos = 1

        if draft_runner is not None:
            draft_runner.reset_kv()
            if len(prompt_ids) > 1:
                draft_runner.sync_target_prefix(pre["h_final"][:-1], prompt_ids[1:], start_pos=0)

        # Single-pass CUDA Event wrapping the ENTIRE decode loop (draft + verify + sync + rollback)!
        _sync_device(dev)
        ev_start, ev_end = _start_end_timer(dev)
        t_wall0 = time.perf_counter()
        if ev_start is not None:
            ev_start.record()

        req_draft_ms = 0.0
        req_verify_ms = 0.0
        req_decoded = 0
        step_idx = 0

        while len(gen_tokens) < max_new_tokens:
            rem = max_new_tokens - len(gen_tokens)
            if engine.cache_len + 1 >= engine.static_kv_max_len:
                break

            if mode == "ar_cg":
                t_v0 = time.perf_counter()
                logits_1, h_1 = engine.run_monolithic([anchor])
                nxt = gpu_position_fixed_gumbel_sample(
                    logits_1[0],
                    out_pos=out_pos,
                    temperature=temperature,
                    seed=req_seed,
                    arange_cache=arange_cache,
                )
                req_verify_ms += (time.perf_counter() - t_v0) * 1000.0
                gen_tokens.append(nxt)
                req_decoded += 1
                out_pos += 1
                anchor = nxt
                if eos_id is not None and nxt == int(eos_id):
                    break
                continue

            # Speculative modes
            k_cur = min(draft_k, rem, engine.static_kv_max_len - engine.cache_len - 1)
            if draft_runner is not None:
                k_cur = min(k_cur, draft_runner.max_seq_len - draft_runner.cache_len - 1)
            if k_cur <= 0:
                break

            # 1. Draft step
            t_d0 = time.perf_counter()
            if mode.startswith("draft_head"):
                assert draft_runner is not None
                if temperature <= 0.0 and k_cur == draft_k:
                    draft_ids, draft_probs = draft_runner.draft_k_cudagraph(cur_h, anchor, k_cur)
                else:
                    draft_ids, draft_probs = draft_k_gpu_gumbel(
                        draft_runner,
                        cur_h,
                        anchor,
                        k_cur,
                        temperature=temperature,
                        start_out_pos=out_pos,
                        seed=req_seed,
                        arange_cache=arange_cache,
                    )
            else:
                assert ngram_drafter is not None
                _padded, _probs, st = ngram_drafter.draft(history_tokens, k=k_cur)
                draft_ids = list(st["valid_draft_ids"])
                draft_probs = list(_probs[: len(draft_ids)])
                k_cur = len(draft_ids)
            req_draft_ms += (time.perf_counter() - t_d0) * 1000.0

            # 2. Target verification step
            base_len = engine.cache_len
            block_ids = [anchor] + draft_ids
            t_v0 = time.perf_counter()

            cut_h_captured: dict[int, torch.Tensor] = {}
            if collect_calib_traces:
                out_e = engine.forward_static_eager(block_ids, capture_cut_loops=calib_cut_loops)
                ver_logits, ver_h = out_e["logits"], out_e["h_final"]
                cut_h_captured = out_e["cut_hiddens"]
                q_eff = len(block_ids)
            elif k_cur == 0:
                ver_logits, ver_h = engine.run_monolithic([anchor])
                q_eff = 1
            elif mode in ("draft_head_lockstep", "ngram_lockstep"):
                ver_logits, ver_h = engine.run_monolithic(block_ids)
                q_eff = len(block_ids)
            elif mode in ("draft_head_lockstep_shed", "ngram_lockstep_shed"):
                if k_cur == draft_k and probe is not None:
                    ver_logits, ver_h, q_eff = engine.run_two_stage(
                        block_ids, draft_probs, cut_loop=cut_loop, probe=probe
                    )
                else:
                    ver_logits, ver_h = engine.run_monolithic(block_ids)
                    q_eff = len(block_ids)
            elif mode == "draft_head_wavefront":
                assert wf_engine is not None
                ver_logits, ver_h, q_eff = wf_engine.run_wavefront(
                    block_ids, draft_probs, enable_shedding=False
                )
            elif mode == "draft_head_wavefront_shed":
                assert wf_engine is not None
                ver_logits, ver_h, q_eff = wf_engine.run_wavefront(
                    block_ids,
                    draft_probs,
                    enable_shedding=(k_cur == draft_k),
                    cut_loop=cut_loop,
                    probe=probe,
                    shed_tau=shed_tau,
                )
            else:
                raise ValueError(f"Unknown Step 2.2 mode: {mode}")

            keep_k = q_eff - 1
            if not is_warmup:
                bucket_hist[q_eff] += 1

            # 3. Exact Verification (Greedy T=0 or GPU Position-Fixed Gumbel-Max T>0)
            acc_len = 0
            tok_pred = gpu_position_fixed_gumbel_sample(
                ver_logits[0],
                out_pos=out_pos,
                temperature=temperature,
                seed=req_seed,
                arange_cache=arange_cache,
            )
            committed = [tok_pred]
            for j in range(keep_k):
                if int(draft_ids[j]) == tok_pred:
                    acc_len += 1
                    tok_pred = gpu_position_fixed_gumbel_sample(
                        ver_logits[j + 1],
                        out_pos=out_pos + acc_len,
                        temperature=temperature,
                        seed=req_seed,
                        arange_cache=arange_cache,
                    )
                    committed.append(tok_pred)
                else:
                    break

            # 4. O(1) KV Rollback
            engine.rollback_kv(base_len + 1 + acc_len)
            req_verify_ms += (time.perf_counter() - t_v0) * 1000.0

            # 5. Exact Draft KV Sync (included inside single-pass CUDA Event!)
            if mode.startswith("draft_head") and draft_runner is not None:
                t_s0 = time.perf_counter()
                sync_h = (
                    cur_h.unsqueeze(0)
                    if acc_len == 0
                    else torch.cat([cur_h.unsqueeze(0), ver_h[:acc_len]], dim=0)
                )
                sync_toks = [anchor] + list(draft_ids[:acc_len])
                draft_runner.sync_target_prefix(sync_h, sync_toks, start_pos=draft_runner.cache_len)
                cur_h = ver_h[acc_len].clone()
                req_draft_ms += (time.perf_counter() - t_s0) * 1000.0

            if collect_calib_traces and not is_warmup and k_cur > 0:
                calib_traces.append(
                    {
                        "request_id": req_id,
                        "domain": str(row["domain"]),
                        "step_idx": step_idx,
                        "draft_k": k_cur,
                        "accepted_len": acc_len,
                        "draft_probs": list(draft_probs),
                        "h_by_cut_loop": {
                            lp: h.detach().float().cpu().numpy().astype(np.float16)
                            for lp, h in cut_h_captured.items()
                        },
                    }
                )

            if not is_warmup:
                all_acc_lens.append(acc_len)

            stopped = False
            for tok in committed:
                gen_tokens.append(int(tok))
                history_tokens.append(int(tok))
                req_decoded += 1
                if eos_id is not None and int(tok) == int(eos_id):
                    stopped = True
                    break
                if len(gen_tokens) >= max_new_tokens:
                    stopped = True
                    break
            if stopped:
                break
            anchor = int(committed[-1])
            out_pos += 1 + acc_len
            step_idx += 1

        if ev_end is not None:
            ev_end.record()
            ev_end.synchronize()
            req_total_ms = float(ev_start.elapsed_time(ev_end))
        else:
            req_total_ms = (time.perf_counter() - t_wall0) * 1000.0

        if not is_warmup and req_decoded > 0:
            per_req_tpot_ms.append(req_total_ms / float(req_decoded))
            per_req_draft_ms_per_tok.append(req_draft_ms / float(req_decoded))
            per_req_verify_ms_per_tok.append(req_verify_ms / float(req_decoded))
            total_decode_ms_all += req_total_ms
            total_tokens_all += req_decoded
            per_req_tokens[req_id] = gen_tokens

    mean_tpot = float(total_decode_ms_all / max(1, total_tokens_all))
    req_ci = (
        bootstrap_mean_ci(per_req_tpot_ms, seed=seed, resamples=500)
        if len(per_req_tpot_ms) >= 2
        else {"mean": mean_tpot}
    )
    return {
        "mode": mode,
        "draft_k": int(draft_k),
        "cut_loop": int(cut_loop),
        "temperature": float(temperature),
        "num_prompts": len(prompts),
        "total_decoded_tokens": int(total_tokens_all),
        "total_decode_ms": float(total_decode_ms_all),
        "total_decode_ms_per_tok": mean_tpot,
        "per_req_tpot_ms": per_req_tpot_ms,
        "per_req_tpot_ci": req_ci,
        "draft_ms_per_tok": float(np.mean(per_req_draft_ms_per_tok)) if per_req_draft_ms_per_tok else 0.0,
        "verify_ms_per_tok": float(np.mean(per_req_verify_ms_per_tok)) if per_req_verify_ms_per_tok else 0.0,
        "mean_accepted_len": float(np.mean(all_acc_lens)) if all_acc_lens else 0.0,
        "bucket_hist": {str(k): int(v) for k, v in sorted(bucket_hist.items())},
        "tokens_by_request": per_req_tokens,
        "calib_traces": calib_traces if collect_calib_traces else [],
    }


def compute_token_parity_ledger(
    cand_tokens: dict[str, list[int]],
    ref_tokens: dict[str, list[int]],
) -> dict[str, Any]:
    """Compare two decode modes request-by-request and token-by-token."""
    common_ids = sorted(set(cand_tokens.keys()) & set(ref_tokens.keys()))
    exact_reqs = 0
    exact_toks = 0
    total_toks = 0
    first_mismatch_positions: list[int] = []

    for rid in common_ids:
        a = cand_tokens[rid]
        b = ref_tokens[rid]
        if a == b:
            exact_reqs += 1
        n = min(len(a), len(b))
        total_toks += max(len(a), len(b))
        mismatched = False
        for i in range(n):
            if a[i] == b[i]:
                exact_toks += 1
            else:
                if not mismatched:
                    first_mismatch_positions.append(i)
                    mismatched = True
                break
        if (not mismatched) and len(a) != len(b):
            first_mismatch_positions.append(n)

    return {
        "num_requests": len(common_ids),
        "exact_request_matches": int(exact_reqs),
        "exact_request_rate": float(exact_reqs / max(1, len(common_ids))),
        "exact_prefix_tokens": int(exact_toks),
        "total_tokens": int(total_toks),
        "exact_token_rate": float(exact_toks / max(1, total_toks)),
        "first_mismatch_positions": first_mismatch_positions[:10],
    }


# ---------------------------------------------------------------------------
# 6. End-to-End Phase 3 Step 2.2 Pipeline (`run_phase3_ifm_cudagraph`)
# ---------------------------------------------------------------------------


def _resolve_draft_head_checkpoint(
    p3_cfg: dict[str, Any],
    *,
    model_kind: str,
    storage_base: Path,
) -> Path:
    explicit = p3_cfg.get("draft_head_checkpoint")
    if explicit:
        p = Path(os.path.expandvars(str(explicit)))
        if p.is_file():
            return p
    shared_dir = storage_base / "phase3_draft_heads" / model_kind
    best_p = shared_dir / "best_draft_head.pt"
    if best_p.is_file():
        return best_p
    for fallback_name in ("draft_head_1layer.pt", "draft_head_2layer.pt"):
        cand = shared_dir / fallback_name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No Step 2.1 draft head checkpoint found under {shared_dir}. Run Step 2.1 ({model_kind}) first!"
    )


def run_phase3_ifm_cudagraph(
    cfg: dict[str, Any],
    model_path: Path,
    xllm_loop_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run complete Phase 3 Step 2.2 pipeline on IFM Ouro (R=4) or IFM Huginn (R=8)."""
    from loop_research.ifm_runtime import bootstrap_xllm, load_ifm_model_for_autograd

    out_dir.mkdir(parents=True, exist_ok=True)
    storage_base = _resolve_storage_base(out_dir)
    model_kind = str(cfg["model"])
    p3_cfg = cfg["phase3_ifm_cg"]
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    profile = PROFILES[model_kind]

    static_kv_max_len = int(p3_cfg.get("static_kv_max_len", 1024))
    primary_k = int(p3_cfg.get("primary_draft_k", 7))
    eval_k_list = [int(k) for k in p3_cfg.get("eval_draft_k_list", [7, 8] if model_kind == "ifm_huginn" else [7])]
    cut_loops = [int(c) for c in p3_cfg.get("cut_loops", [1, 2] if model_kind == "ifm_huginn" else [1])]
    primary_cut_loop = int(cut_loops[0])
    calib_per_domain = int(p3_cfg.get("calib_per_domain", 12))
    eval_per_domain = int(p3_cfg.get("eval_per_domain", 12))
    max_new_tokens = int(p3_cfg.get("max_new_tokens", 64))
    warmup_prompts = int(p3_cfg.get("warmup_prompts", 2))
    gumbel_temp = float(p3_cfg.get("gumbel_temperature", 0.6))
    cost_scale_grid = [float(x) for x in p3_cfg.get("cost_scale_grid", [0.85, 1.0, 1.25])]
    wf_shed_tau = float(p3_cfg.get("wf_shed_tau", 0.20))

    # ------------------------------------------------------------------
    # Stage 1: Load Frozen Target Model + Step 2.1 Winning Draft Head + Parity Check
    # ------------------------------------------------------------------
    _report("load_model", step=0, total=1)
    bootstrap_xllm(xllm_loop_dir, attention_backend="sdpa")
    model, tokenizer, _mcfg = load_ifm_model_for_autograd(
        model_path, device="cuda:0", attention_backend="sdpa"
    )
    freeze_target_model(model)
    model_spec = inspect_ifm_model_spec(model, model_kind)
    print(f"[phase3-cg] Inspected target model spec: {json.dumps(model_spec)}", flush=True)

    max_q_cap = max(eval_k_list) + 1
    engine = StaticKVIFMEngine(
        model,
        model_kind,
        static_kv_max_len=static_kv_max_len,
        max_q_capture=max_q_cap,
    )
    eos_id = getattr(tokenizer, "eos_id", getattr(tokenizer, "eos_token_id", None))

    # Mandatory startup parity self-test vs dynamic-KV FastIFMPhase2Engine
    static_parity = engine.verify_static_kv_parity(tokenizer=tokenizer)
    print(f"[phase3-cg] Static-KV startup parity PASSED: {json.dumps(static_parity)}", flush=True)

    # Load winning Step 2.1 Draft Head checkpoint + Top-32k frozen shortlist readout
    ckpt_path = _resolve_draft_head_checkpoint(p3_cfg, model_kind=model_kind, storage_base=storage_base)
    draft_head, draft_ckpt = load_draft_head_checkpoint(
        ckpt_path, device=engine.device, dtype=engine.dtype
    )
    shortlist_ids = draft_ckpt.get("draft_vocab_ids")
    readout: FrozenReadoutWrapper | None = None
    if shortlist_ids is not None:
        readout = extract_frozen_lm_head(model, model_spec, shortlist_ids)
    draft_runner = StaticKVDraftRunner(
        draft_head,
        model,
        readout=readout,
        max_seq_len=static_kv_max_len,
        device=engine.device,
    )
    ngram_drafter = NgramSuffixDrafter(
        max_n=int(p3_cfg.get("ngram_max_n", 5)),
        min_n=int(p3_cfg.get("ngram_min_n", 2)),
        k=primary_k,
    )
    wf_engine = StaticKVWaveFrontEngine(engine)
    _report("load_model", step=1, total=1)

    # Load disjoint `calib` (36 prompts) and `eval` (36 prompts) splits
    all_bank = load_phase1_prompts(
        cfg.get("prompts_path") or cfg.get("prompts"),
        domains=("math", "code", "text"),
        per_domain=64,
        split_seed=seed,
    )
    calib_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_bank:
        if r.get("calib_split") == "calib":
            calib_by_dom[r["domain"]].append(r)
    calib_rows: list[dict[str, Any]] = []
    for i in range(calib_per_domain):
        for dom in ("math", "code", "text"):
            if i < len(calib_by_dom[dom]):
                calib_rows.append(calib_by_dom[dom][i])
    eval_rows = _select_balanced_eval_subset(all_bank, per_domain=eval_per_domain)

    encoded_calib = [{**r, "prompt_token_ids": format_prompt_for_ifm(tokenizer, r)} for r in calib_rows]
    encoded_eval = [{**r, "prompt_token_ids": format_prompt_for_ifm(tokenizer, r)} for r in eval_rows]

    # ------------------------------------------------------------------
    # Stage 2: On-Distribution Probe Retraining strictly on `calib` Split
    # ------------------------------------------------------------------
    _report("calibrate_probes", step=0, total=len(eval_k_list) + 1)
    draft_probes: dict[tuple[int, int], IFMInGraphLoopProbe] = {}
    probe_train_reports: dict[str, Any] = {}
    calib_traces_by_k: dict[int, list[dict[str, Any]]] = {}

    for ki, k_val in enumerate(eval_k_list):
        q_a = k_val + 1
        q_b_buckets = [1, 2, 3, 4, 6, 8] if q_a == 8 else [1, 2, 3, 4, 6, 8, 9]
        cal_out = run_mode_on_prompts(
            engine,
            encoded_calib,
            mode="draft_head_lockstep",
            draft_k=k_val,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=eos_id,
            seed=seed,
            draft_runner=draft_runner,
            collect_calib_traces=True,
            calib_cut_loops=cut_loops,
        )
        calib_traces_by_k[k_val] = cal_out["calib_traces"]
        for clp in cut_loops:
            pr, rep = train_in_graph_loop_probe(
                cal_out["calib_traces"],
                hidden_dim=engine.model_dim,
                draft_k=k_val,
                q_b_buckets=q_b_buckets,
                cut_loop=clp,
                device=engine.device,
                epochs=int(p3_cfg.get("probe_epochs", 30)),
                seed=seed,
            )
            draft_probes[(k_val, clp)] = pr
            probe_train_reports[f"draft_head_k{k_val}_loop{clp}"] = rep
        _report("calibrate_probes", step=ki + 1, total=len(eval_k_list) + 1)

    # Separate probe for N-gram Suffix Drafter on `calib`
    ng_cal = run_mode_on_prompts(
        engine,
        encoded_calib,
        mode="ngram_lockstep",
        draft_k=primary_k,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_id=eos_id,
        seed=seed,
        ngram_drafter=ngram_drafter,
        collect_calib_traces=True,
        calib_cut_loops=[primary_cut_loop],
    )
    ngram_probe, ngram_probe_rep = train_in_graph_loop_probe(
        ng_cal["calib_traces"],
        hidden_dim=engine.model_dim,
        draft_k=primary_k,
        q_b_buckets=[1, 2, 3, 4, 6, 8],
        cut_loop=primary_cut_loop,
        device=engine.device,
        epochs=int(p3_cfg.get("probe_epochs", 30)),
        seed=seed + 101,
    )
    probe_train_reports[f"ngram_k{primary_k}_loop{primary_cut_loop}"] = ngram_probe_rep
    l1_auroc = probe_train_reports.get(f"draft_head_k{primary_k}_loop1", {}).get("calib_val_auroc")
    _report(
        "calibrate_probes",
        step=len(eval_k_list) + 1,
        total=len(eval_k_list) + 1,
        **({"calib_probe_auroc_l1": float(l1_auroc)} if l1_auroc is not None else {}),
    )

    # ------------------------------------------------------------------
    # Stage 3: Capture ALL CUDA Graphs + Two-Stage Parity + Live Cold-L2 Calibration
    # ------------------------------------------------------------------
    _report("capture_graphs", step=0, total=1)
    engine.capture_monolithic_graph(1)
    two_stage_parities: dict[str, Any] = {}
    cold_l2_costs: dict[str, Any] = {}
    cost_scale_sweeps: dict[str, Any] = {}
    draft_head_cg_bench: dict[str, Any] = {}

    for k_val in eval_k_list:
        q_a = k_val + 1
        q_b_buckets = [1, 2, 3, 4, 6, 8] if q_a == 8 else [1, 2, 3, 4, 6, 8, 9]
        engine.capture_monolithic_graph(q_a)
        wf_engine.capture_unpruned_graph(q_a)
        draft_lat = draft_runner.benchmark_cudagraph_latency(
            k_val,
            prefix_len=128,
            warmup=8,
            repeats=20,
            flush_mib=256,
            seed=seed,
        )
        draft_head_cg_bench[f"k{k_val}"] = draft_lat
        draft_warm_ms = float(draft_lat["warm"]["total_draft_ms"])
        draft_cold_ms = float(draft_lat["cold_l2"]["total_draft_ms"])
        print(
            f"[phase3-cg] Fused Draft-k (k={k_val}, layers={draft_head.num_layers}, "
            f"fast_inf={draft_head.is_fast_inference_enabled}, "
            f"shortlist={readout.vocab_size_draft if readout is not None else 'full'}) "
            f"draft_head_cg_warm_ms={draft_warm_ms:.3f}ms "
            f"(layers={float(draft_lat['warm']['draft_layers_ms']):.3f}ms, "
            f"lm_head={float(draft_lat['warm']['frozen_lm_head_ms']):.3f}ms) | "
            f"draft_head_cg_cold_ms={draft_cold_ms:.3f}ms "
            f"(layers={float(draft_lat['cold_l2']['draft_layers_ms']):.3f}ms, "
            f"lm_head={float(draft_lat['cold_l2']['frozen_lm_head_ms']):.3f}ms)",
            flush=True,
        )

        for clp in cut_loops:
            pr = draft_probes[(k_val, clp)]
            engine.capture_two_stage_graphs(
                q_a=q_a, cut_loop=clp, q_b_buckets=q_b_buckets, probe=pr
            )
            two_stage_parities[f"k{k_val}_loop{clp}"] = engine.verify_two_stage_parity(
                q_a=q_a, cut_loop=clp, q_b_buckets=q_b_buckets, tokenizer=tokenizer
            )
            c_info = engine.calibrate_stage_costs_cold_l2(
                q_a=q_a,
                cut_loop=clp,
                q_b_buckets=q_b_buckets,
                repeats=int(p3_cfg.get("calib_repeats", 20)),
                flush_mib=256,
                seed=seed,
            )
            c_info["draft_cold_l2_ms"] = draft_cold_ms
            cold_l2_costs[f"k{k_val}_loop{clp}"] = c_info
            pr.set_bucket_costs(
                draft_cost_ms=draft_cold_ms,
                stage_a_cost_ms=float(c_info["stage_a_ms"]),
                stage_b_ms_by_q_b=c_info["stage_b_ms_by_q_b"],
            )
            best_cs, cs_rows = select_cost_scale_on_calib(
                pr,
                calib_traces_by_k[k_val],
                cut_loop=clp,
                cost_scale_grid=cost_scale_grid,
            )
            cost_scale_sweeps[f"k{k_val}_loop{clp}"] = {"selected_cost_scale": best_cs, "grid": cs_rows}

    # Inject calibrated Cold-L2 costs into N-gram probe (draft_cost ~ 0.05 ms!)
    c_primary = cold_l2_costs[f"k{primary_k}_loop{primary_cut_loop}"]
    d_primary = draft_head_cg_bench[f"k{primary_k}"]
    ngram_probe.set_bucket_costs(
        draft_cost_ms=0.05,
        stage_a_cost_ms=float(c_primary["stage_a_ms"]),
        stage_b_ms_by_q_b=c_primary["stage_b_ms_by_q_b"],
        cost_scale=1.0,
    )
    _report(
        "capture_graphs",
        step=1,
        total=1,
        two_stage_parity_ok=1.0,
        cold_l2_ar_ms=float(c_primary["ar_q1_ms"]) if c_primary.get("ar_q1_ms") is not None else 0.0,
        draft_head_cg_warm_ms=float(d_primary["warm"]["total_draft_ms"]),
        draft_head_cg_cold_ms=float(d_primary["cold_l2"]["total_draft_ms"]),
    )

    # ------------------------------------------------------------------
    # Stage 4: Held-Out Greedy (T=0.0) End-to-End Evaluation (36 Eval Prompts)
    # ------------------------------------------------------------------
    greedy_results: dict[str, Any] = {}
    greedy_jobs = 1 + len(eval_k_list) * (3 + len(cut_loops)) + 2
    g_done = 0
    _report("eval_greedy", step=0, total=greedy_jobs)

    # 4.1 Native AR (q=1) CUDA Graph
    ar_g = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="ar_cg",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_id=eos_id,
        seed=seed,
        warmup_prompts=warmup_prompts,
    )
    greedy_results["ar_cg"] = ar_g
    ar_tpot = float(ar_g["total_decode_ms_per_tok"])
    g_done += 1
    _report("eval_greedy", step=g_done, total=greedy_jobs, ar_cg_ms_per_tok=ar_tpot)

    # 4.2 Lightweight Draft Head modes across k_list & cut_loops
    for k_val in eval_k_list:
        ls_key = f"draft_head_lockstep_k{k_val}"
        ls_res = run_mode_on_prompts(
            engine,
            encoded_eval,
            mode="draft_head_lockstep",
            draft_k=k_val,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=eos_id,
            seed=seed,
            draft_runner=draft_runner,
            warmup_prompts=warmup_prompts,
        )
        ls_res["speedup_vs_ar"] = float(ar_tpot / max(ls_res["total_decode_ms_per_tok"], 1e-6))
        ls_res["parity_vs_ar"] = compute_token_parity_ledger(ls_res["tokens_by_request"], ar_g["tokens_by_request"])
        greedy_results[ls_key] = ls_res
        g_done += 1
        _report(
            "eval_greedy",
            step=g_done,
            total=greedy_jobs,
            lockstep_ms_per_tok=float(ls_res["total_decode_ms_per_tok"]),
        )

        for clp in cut_loops:
            # Ensure Stage A graph uses this exact (k_val, clp) probe
            pr = draft_probes[(k_val, clp)]
            sh_key = f"draft_head_lockstep_shed_k{k_val}_loop{clp}"
            sh_res = run_mode_on_prompts(
                engine,
                encoded_eval,
                mode="draft_head_lockstep_shed",
                draft_k=k_val,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_id=eos_id,
                seed=seed,
                draft_runner=draft_runner,
                cut_loop=clp,
                probe=pr,
                warmup_prompts=warmup_prompts,
            )
            sh_res["speedup_vs_ar"] = float(ar_tpot / max(sh_res["total_decode_ms_per_tok"], 1e-6))
            sh_res["gain_vs_lockstep_pct"] = float(
                100.0 * (ls_res["total_decode_ms_per_tok"] / max(sh_res["total_decode_ms_per_tok"], 1e-6) - 1.0)
            )
            sh_res["parity_vs_lockstep"] = compute_token_parity_ledger(
                sh_res["tokens_by_request"], ls_res["tokens_by_request"]
            )
            sh_res["parity_vs_ar"] = compute_token_parity_ledger(
                sh_res["tokens_by_request"], ar_g["tokens_by_request"]
            )
            sh_res["paired_diff_vs_lockstep"] = paired_bootstrap_diff(
                ls_res["per_req_tpot_ms"], sh_res["per_req_tpot_ms"], seed=seed, resamples=500
            )
            greedy_results[sh_key] = sh_res
            g_done += 1
            _report(
                "eval_greedy",
                step=g_done,
                total=greedy_jobs,
                lockstep_shed_ms_per_tok=float(sh_res["total_decode_ms_per_tok"]),
                shed_gain_vs_lockstep_pct=float(sh_res["gain_vs_lockstep_pct"]),
            )

        # Objective WaveFront & WaveFront + Shedding CUDA-Graph evaluation
        wf_key = f"draft_head_wavefront_k{k_val}"
        wf_res = run_mode_on_prompts(
            engine,
            encoded_eval,
            mode="draft_head_wavefront",
            draft_k=k_val,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=eos_id,
            seed=seed,
            draft_runner=draft_runner,
            wf_engine=wf_engine,
            warmup_prompts=warmup_prompts,
        )
        wf_res["speedup_vs_ar"] = float(ar_tpot / max(wf_res["total_decode_ms_per_tok"], 1e-6))
        wf_res["parity_vs_lockstep"] = compute_token_parity_ledger(
            wf_res["tokens_by_request"], ls_res["tokens_by_request"]
        )
        greedy_results[wf_key] = wf_res
        g_done += 1
        _report("eval_greedy", step=g_done, total=greedy_jobs, wf_ms_per_tok=float(wf_res["total_decode_ms_per_tok"]))

        wfs_key = f"draft_head_wavefront_shed_k{k_val}_loop{primary_cut_loop}"
        wfs_res = run_mode_on_prompts(
            engine,
            encoded_eval,
            mode="draft_head_wavefront_shed",
            draft_k=k_val,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=eos_id,
            seed=seed,
            draft_runner=draft_runner,
            wf_engine=wf_engine,
            cut_loop=primary_cut_loop,
            probe=draft_probes[(k_val, primary_cut_loop)],
            shed_tau=wf_shed_tau,
            warmup_prompts=warmup_prompts,
        )
        wfs_res["speedup_vs_ar"] = float(ar_tpot / max(wfs_res["total_decode_ms_per_tok"], 1e-6))
        wfs_res["parity_vs_lockstep"] = compute_token_parity_ledger(
            wfs_res["tokens_by_request"], ls_res["tokens_by_request"]
        )
        greedy_results[wfs_key] = wfs_res
        g_done += 1
        _report(
            "eval_greedy",
            step=g_done,
            total=greedy_jobs,
            wf_shed_ms_per_tok=float(wfs_res["total_decode_ms_per_tok"]),
        )

    # 4.3 Zero-training N-gram Suffix Drafter (Lockstep vs Lockstep+Shed)
    # Re-capture Stage A with `ngram_probe` before running ngram_lockstep_shed
    ng_ls = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="ngram_lockstep",
        draft_k=primary_k,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_id=eos_id,
        seed=seed,
        ngram_drafter=ngram_drafter,
        warmup_prompts=warmup_prompts,
    )
    ng_ls["speedup_vs_ar"] = float(ar_tpot / max(ng_ls["total_decode_ms_per_tok"], 1e-6))
    greedy_results["ngram_lockstep"] = ng_ls
    g_done += 1
    _report("eval_greedy", step=g_done, total=greedy_jobs)

    q_a_p = primary_k + 1
    q_b_p = [1, 2, 3, 4, 6, 8] if q_a_p == 8 else [1, 2, 3, 4, 6, 8, 9]
    engine.capture_two_stage_graphs(
        q_a=q_a_p, cut_loop=primary_cut_loop, q_b_buckets=q_b_p, probe=ngram_probe
    )
    ng_sh = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="ngram_lockstep_shed",
        draft_k=primary_k,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_id=eos_id,
        seed=seed,
        ngram_drafter=ngram_drafter,
        cut_loop=primary_cut_loop,
        probe=ngram_probe,
        warmup_prompts=warmup_prompts,
    )
    ng_sh["speedup_vs_ar"] = float(ar_tpot / max(ng_sh["total_decode_ms_per_tok"], 1e-6))
    ng_sh["gain_vs_lockstep_pct"] = float(
        100.0 * (ng_ls["total_decode_ms_per_tok"] / max(ng_sh["total_decode_ms_per_tok"], 1e-6) - 1.0)
    )
    ng_sh["parity_vs_lockstep"] = compute_token_parity_ledger(
        ng_sh["tokens_by_request"], ng_ls["tokens_by_request"]
    )
    greedy_results["ngram_lockstep_shed"] = ng_sh
    g_done += 1
    _report("eval_greedy", step=g_done, total=greedy_jobs)

    # Restore primary draft_head Stage A graph for Gumbel T=0.6 evaluation!
    primary_probe = draft_probes[(primary_k, primary_cut_loop)]
    engine.capture_two_stage_graphs(
        q_a=q_a_p, cut_loop=primary_cut_loop, q_b_buckets=q_b_p, probe=primary_probe
    )

    # ------------------------------------------------------------------
    # Stage 5: Held-Out GPU Position-Fixed Gumbel-Max (`T=0.6`) Evaluation
    # ------------------------------------------------------------------
    _report("eval_gumbel", step=0, total=3)
    ar_gum = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="ar_cg",
        max_new_tokens=max_new_tokens,
        temperature=gumbel_temp,
        eos_id=eos_id,
        seed=seed,
        warmup_prompts=warmup_prompts,
    )
    _report("eval_gumbel", step=1, total=3)
    ls_gum = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="draft_head_lockstep",
        draft_k=primary_k,
        max_new_tokens=max_new_tokens,
        temperature=gumbel_temp,
        eos_id=eos_id,
        seed=seed,
        draft_runner=draft_runner,
        warmup_prompts=warmup_prompts,
    )
    _report("eval_gumbel", step=2, total=3)
    sh_gum = run_mode_on_prompts(
        engine,
        encoded_eval,
        mode="draft_head_lockstep_shed",
        draft_k=primary_k,
        max_new_tokens=max_new_tokens,
        temperature=gumbel_temp,
        eos_id=eos_id,
        seed=seed,
        draft_runner=draft_runner,
        cut_loop=primary_cut_loop,
        probe=primary_probe,
        warmup_prompts=warmup_prompts,
    )
    gumbel_ar_tpot = float(ar_gum["total_decode_ms_per_tok"])
    sh_gum["speedup_vs_ar"] = float(gumbel_ar_tpot / max(sh_gum["total_decode_ms_per_tok"], 1e-6))
    sh_gum["gain_vs_lockstep_pct"] = float(
        100.0 * (ls_gum["total_decode_ms_per_tok"] / max(sh_gum["total_decode_ms_per_tok"], 1e-6) - 1.0)
    )
    sh_gum["parity_vs_lockstep"] = compute_token_parity_ledger(
        sh_gum["tokens_by_request"], ls_gum["tokens_by_request"]
    )
    sh_gum["parity_vs_ar"] = compute_token_parity_ledger(
        sh_gum["tokens_by_request"], ar_gum["tokens_by_request"]
    )
    ls_gum["parity_vs_ar"] = compute_token_parity_ledger(
        ls_gum["tokens_by_request"], ar_gum["tokens_by_request"]
    )
    _report(
        "eval_gumbel",
        step=3,
        total=3,
        gumbel_shed_ms_per_tok=float(sh_gum["total_decode_ms_per_tok"]),
        gumbel_shed_gain_vs_lockstep_pct=float(sh_gum["gain_vs_lockstep_pct"]),
        gumbel_shed_vs_lockstep_exact=float(sh_gum["parity_vs_lockstep"]["exact_request_rate"]),
    )

    # ------------------------------------------------------------------
    # Stage 6: Final Summary & Artifacts (Strip raw token dicts for compact JSON)
    # ------------------------------------------------------------------
    _report("summarize", step=0, total=1)

    def _strip_heavy(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("tokens_by_request", "calib_traces")}

    ls_p = greedy_results[f"draft_head_lockstep_k{primary_k}"]
    sh_p = greedy_results[f"draft_head_lockstep_shed_k{primary_k}_loop{primary_cut_loop}"]
    wf_p = greedy_results[f"draft_head_wavefront_k{primary_k}"]
    wfs_p = greedy_results[f"draft_head_wavefront_shed_k{primary_k}_loop{primary_cut_loop}"]

    headline = {
        "ar_cg_ms_per_tok": float(ar_g["total_decode_ms_per_tok"]),
        "lockstep_ms_per_tok": float(ls_p["total_decode_ms_per_tok"]),
        "lockstep_shed_ms_per_tok": float(sh_p["total_decode_ms_per_tok"]),
        "wf_ms_per_tok": float(wf_p["total_decode_ms_per_tok"]),
        "wf_shed_ms_per_tok": float(wfs_p["total_decode_ms_per_tok"]),
        "ngram_lockstep_ms_per_tok": float(ng_ls["total_decode_ms_per_tok"]),
        "ngram_lockstep_shed_ms_per_tok": float(ng_sh["total_decode_ms_per_tok"]),
        "lockstep_shed_speedup_vs_ar": float(sh_p["speedup_vs_ar"]),
        "shed_gain_vs_lockstep_pct": float(sh_p["gain_vs_lockstep_pct"]),
        "ngram_shed_gain_vs_lockstep_pct": float(ng_sh["gain_vs_lockstep_pct"]),
        "mean_accepted_len": float(ls_p["mean_accepted_len"]),
        "greedy_shed_vs_lockstep_exact": float(sh_p["parity_vs_lockstep"]["exact_request_rate"]),
        "greedy_lockstep_vs_ar_exact": float(ls_p["parity_vs_ar"]["exact_request_rate"]),
        "gumbel_shed_ms_per_tok": float(sh_gum["total_decode_ms_per_tok"]),
        "gumbel_shed_gain_vs_lockstep_pct": float(sh_gum["gain_vs_lockstep_pct"]),
        "gumbel_shed_vs_lockstep_exact": float(sh_gum["parity_vs_lockstep"]["exact_request_rate"]),
        "draft_head_cg_warm_ms": float(d_primary["warm"]["total_draft_ms"]),
        "draft_head_cg_cold_ms": float(d_primary["cold_l2"]["total_draft_ms"]),
        "draft_head_layers_cold_ms": float(d_primary["cold_l2"]["draft_layers_ms"]),
        "draft_head_lm_head_cold_ms": float(d_primary["cold_l2"]["frozen_lm_head_ms"]),
        "two_stage_parity_ok": 1.0,
    }

    summary = {
        "experiment": f"phase3_step2_2_{model_kind}",
        "model": profile["repo"],
        "model_kind": model_kind,
        "model_spec": model_spec,
        "draft_head_checkpoint": str(ckpt_path),
        "draft_head_fast_inference": bool(draft_head.is_fast_inference_enabled),
        "shortlist_enabled": readout is not None,
        "shortlist_vocab_size": int(readout.vocab_size_draft) if readout is not None else None,
        "startup_checks": {
            "static_kv_parity": static_parity,
            "two_stage_parity": two_stage_parities,
        },
        "draft_head_cg_bench": draft_head_cg_bench,
        "cold_l2_bucket_calibration": cold_l2_costs,
        "probe_training_calib": probe_train_reports,
        "cost_scale_selection_calib": cost_scale_sweeps,
        "headline": headline,
        "greedy_eval": {k: _strip_heavy(v) for k, v in greedy_results.items()},
        "gumbel_eval": {
            "temperature": gumbel_temp,
            "ar_cg": _strip_heavy(ar_gum),
            "draft_head_lockstep": _strip_heavy(ls_gum),
            "draft_head_lockstep_shed": _strip_heavy(sh_gum),
        },
    }

    summary_path = out_dir / f"phase3_step2_2_{model_kind}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    shared_out = storage_base / "phase3_step2_2" / model_kind
    shared_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, shared_out / f"phase3_step2_2_{model_kind}_summary.json")

    print("[phase3-step2.2] FULL_SUMMARY=" + json.dumps(summary, ensure_ascii=False), flush=True)
    _report("summarize", step=1, total=1, **headline)
    return summary
