"""Phase 3 Step 2.1 — Frozen-Backbone Lightweight Draft Head Distillation & N-gram Quality Gate for IFM Models.

Supports BOTH IFM Ouro (R=4, 0P + 28x4 Core + 0C) and IFM Huginn (R=8, 8P + 12x8 Core + 8C)
from a single unified module configured via JSON:
  1. IFMLightweightDraftHead (EAGLE-2/3 style): 1-layer & 2-layer causal dense Transformer head
     taking fused `(RMSNorm(h_final_prev), frozen_embed(y_cur))` and directly reusing the frozen
     target `model._finish_forward(h_hat, None, None)` readout (zero new vocab parameters).
  2. StaticKVDraftRunner: preallocated static KV cache + FULL CUDA Graph `k`-step autoregressive
     draft rollout with exact prefix sync (`sync_target_prefix`, zero stale draft contamination)
     and warm + 256 MiB Cold-L2 latency breakdown (`draft_layers_ms` vs `frozen_lm_head_ms`).
  3. Zero-leakage train-only corpus builder & cryptographic audit (`build_zero_leakage_audit`):
     enforces 0 exact matches and 0 8-word n-gram overlaps against ALL 192 held-out prompts
     (both `calib` and `eval` splits of `prompts_expanded.jsonl`) and forbids test splits.
  4. Fast batched teacher collector (`IFMTeacherAndVerifyEngine`): right-padded batched prefill
     plus equal-length batched greedy AR on-policy generation with `B=1` parity verification
     and disk caching keyed by leakage audit SHA-256.
  5. Exact EAGLE-3 multi-step unrolled distillation trainer (Forward KL + RMS-normalized SmoothL1
     + hard top-1 CE) with autograd-safe GroupRMSNorm shim and VRAM-bounded chunked readout loss.
  6. Zero-training `NgramSuffixDrafter` (longest suffix match, most-recent preference, calibrated
     confidence, microsecond CPU timing).
  7. Held-out quality gate evaluation across 36 balanced eval prompts (12 math / 12 code / 12 text)
     at `T=0.0` (k=7, plus k=8 for Huginn) and `T=0.6` Coupled Position-Fixed Gumbel-Max.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..config import PROFILES, topology
from ..phase1.prompts import format_prompt_for_ifm, load_phase1_prompts, resolve_prompt_file
from ..phase1.stats import DEFAULT_BOOTSTRAP_SEED, bootstrap_mean_ci
from ..phase2.ifm_phase2 import (
    FastIFMPhase2Engine,
    _select_balanced_eval_subset,
    position_fixed_gumbel_sample,
)
from .triton_static_kv_kernels import (
    triton_rms_norm_lastdim,
    triton_static_kv_causal_gqa,
)


# ---------------------------------------------------------------------------
# Pinned Train-Only Distillation Corpus Sources (NEVER test splits!)
# ---------------------------------------------------------------------------

DISTILL_TRAIN_SOURCES: dict[str, dict[str, Any]] = {
    "math": {
        "repo": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
    },
    "code": {
        "repo": "google-research-datasets/mbpp",
        "config": "full",
        "split": "train",
        "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    },
    "text": {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "config": None,
        "split": "train_sft",
        "revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
    },
}

FORBIDDEN_SPLITS = frozenset({"test", "test_sft", "eval", "evaluation", "humaneval"})


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def _resolve_storage_base(out_dir: Path) -> Path:
    env_base = os.environ.get("STORAGE_BASE")
    if env_base:
        return Path(env_base)
    return out_dir.parent


# ---------------------------------------------------------------------------
# 1. Target Model Inspection, Freezing & Autograd-Safe GroupRMSNorm Shim
# ---------------------------------------------------------------------------


def _finish_logits(model: Any, hidden: torch.Tensor) -> torch.Tensor:
    """Invoke frozen `model._finish_forward(hidden, None, None)` returning `[B, L, V]`."""
    out = model._finish_forward(hidden, None, None)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out


def freeze_target_model(model: nn.Module) -> None:
    """Freeze 100% of target model parameters and set `eval()` mode."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


@contextlib.contextmanager
def autograd_safe_rms_norm_shim() -> Iterator[None]:
    """Temporarily restore autograd-safe pure-PyTorch GroupRMSNorm forward in `xllm_extension.ops`.

    `FastIFMIncrementalEngine` installs `triton_group_rms_norm_fwd_affine`, which returns an
    uninitialized `new_empty` placeholder for `rstd` (safe only under `no_grad()`). When
    backpropagating through frozen `model._finish_forward(h_hat, None, None)` during draft
    distillation, `group_rms_norm_bwd_affine` reads `rstd`, so we MUST use the exact pure-PyTorch
    forward that computes true `rstd`!
    """
    ops = sys.modules.get("xllm_extension.ops")
    if ops is None:
        yield
        return
    from loop_research.ifm_runtime import _group_rms_norm_fwd, _group_rms_norm_fwd_affine

    prev_affine = getattr(ops, "group_rms_norm_fwd_affine", None)
    prev_plain = getattr(ops, "group_rms_norm_fwd", None)
    ops.group_rms_norm_fwd_affine = _group_rms_norm_fwd_affine
    ops.group_rms_norm_fwd = _group_rms_norm_fwd
    try:
        yield
    finally:
        if prev_affine is not None:
            ops.group_rms_norm_fwd_affine = prev_affine
        if prev_plain is not None:
            ops.group_rms_norm_fwd = prev_plain


def inspect_ifm_model_spec(model: Any, model_kind: str) -> dict[str, Any]:
    """Dynamically inspect target IFM model geometry (works for Ouro, Huginn, and test models)."""
    try:
        first_param = next(model.parameters())
        device = first_param.device
        dtype = first_param.dtype
    except StopIteration:
        device = torch.device("cpu")
        dtype = torch.float32

    model_dim = None
    if hasattr(model, "layers") and len(model.layers) > 0:
        layer0 = model.layers[0]
        if hasattr(layer0, "moe") and hasattr(layer0.moe, "experts") and hasattr(layer0.moe.experts, "model_dim"):
            model_dim = int(layer0.moe.experts.model_dim)
        elif hasattr(layer0, "moe") and hasattr(layer0.moe, "router") and hasattr(layer0.moe.router, "weight"):
            model_dim = int(layer0.moe.router.weight.shape[1])
    if model_dim is None:
        with torch.no_grad():
            dummy_e = model.embed(torch.zeros((1, 1), dtype=torch.long, device=device))
            model_dim = int(dummy_e.shape[-1])

    vocab_size = None
    if hasattr(model, "output") and hasattr(model.output, "weight") and model.output.weight is not None:
        vocab_size = int(model.output.weight.shape[0])
    elif hasattr(model, "lm_head") and hasattr(model.lm_head, "weight") and model.lm_head.weight is not None:
        vocab_size = int(model.lm_head.weight.shape[0])
    if vocab_size is None:
        with torch.no_grad():
            dummy_h = torch.zeros((1, 1, model_dim), dtype=dtype, device=device)
            vocab_size = int(_finish_logits(model, dummy_h).shape[-1])

    # Inspect target attention geometry if available
    target_n_heads = None
    target_n_kv_heads = None
    target_head_dim = None
    if hasattr(model, "layers") and len(model.layers) > 0:
        attn0 = getattr(model.layers[0], "attention", None)
        if attn0 is not None:
            for attr in ("n_heads", "num_heads", "n_local_heads"):
                if hasattr(attn0, attr) and getattr(attn0, attr) is not None:
                    target_n_heads = int(getattr(attn0, attr))
                    break
            for attr in ("n_kv_heads", "num_kv_heads", "n_local_kv_heads"):
                if hasattr(attn0, attr) and getattr(attn0, attr) is not None:
                    target_n_kv_heads = int(getattr(attn0, attr))
                    break
            for attr in ("head_dim", "dim_head"):
                if hasattr(attn0, attr) and getattr(attn0, attr) is not None:
                    target_head_dim = int(getattr(attn0, attr))
                    break
            if target_head_dim is None and target_n_heads:
                target_head_dim = model_dim // target_n_heads

    rope_theta = 10000.0
    rope_mod = getattr(model, "rope", None)
    if rope_mod is not None:
        for attr in ("theta", "rope_theta", "base"):
            val = getattr(rope_mod, attr, None)
            if isinstance(val, (int, float)) and val > 0:
                rope_theta = float(val)
                break

    return {
        "model_kind": model_kind,
        "model_dim": int(model_dim),
        "vocab_size": int(vocab_size),
        "num_layers": int(len(getattr(model, "layers", []))),
        "num_loops": int(getattr(model, "loop_times", PROFILES[model_kind]["loops"])),
        "target_n_heads": target_n_heads,
        "target_n_kv_heads": target_n_kv_heads,
        "target_head_dim": target_head_dim,
        "rope_theta": rope_theta,
        "dtype": str(dtype),
        "device": str(device),
    }


def default_draft_head_config(
    model_dim: int,
    *,
    num_layers: int = 1,
    max_seq_len: int = 2048,
    rope_theta: float = 10000.0,
    n_heads: int | None = None,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    mlp_dim: int | None = None,
    target_n_heads: int | None = None,
    target_n_kv_heads: int | None = None,
    target_head_dim: int | None = None,
) -> dict[str, Any]:
    """Derive clean draft-head dimensions targeting ~34-44M 1L params across `D=1536` / `D=2048` / any `D`.

    Examples:
      - `D=1536` (live IFM Ouro/Huginn): `n_heads=24, n_kv_heads=6, head_dim=64, mlp_dim=5120`
        -> 1L = 34,214,400 params (~68.4 MB BF16), 2L = 63,708,672 params (~127.4 MB BF16).
      - `D=2048`: `n_heads=16, n_kv_heads=4, head_dim=128, mlp_dim=4096`
        -> 1L = 44,046,336 params (~88.1 MB BF16), 2L = 79,702,016 params (~159.4 MB BF16).
    """
    d = int(model_dim)
    if (
        head_dim is None
        and n_heads is None
        and target_n_heads is not None
        and target_head_dim is not None
        and int(target_n_heads) * int(target_head_dim) == d
        and int(target_head_dim) % 2 == 0
    ):
        head_dim = int(target_head_dim)
        n_heads = int(target_n_heads)
        if n_kv_heads is None and target_n_kv_heads is not None and n_heads % int(target_n_kv_heads) == 0:
            n_kv_heads = int(target_n_kv_heads)

    if head_dim is None:
        if d == 1536:
            head_dim = 64
        elif d >= 512 and d % 128 == 0:
            head_dim = 128
        elif d >= 256 and d % 64 == 0:
            head_dim = 64
        elif d >= 64 and d % 32 == 0:
            head_dim = 32
        else:
            cand = 4
            for h in (32, 16, 8, 4, 2):
                if d % h == 0 and (d // h) >= 2:
                    cand = h
                    break
            head_dim = cand
    head_dim = int(head_dim)
    if head_dim % 2 != 0:
        raise ValueError(f"Draft head_dim must be even for RoPE, got {head_dim}")

    if n_heads is None:
        if d % head_dim != 0:
            raise ValueError(f"model_dim={d} is not divisible by head_dim={head_dim}")
        n_heads = d // head_dim
    n_heads = int(n_heads)

    if n_kv_heads is None:
        if n_heads >= 4 and n_heads % 4 == 0:
            n_kv_heads = n_heads // 4
        elif n_heads >= 2 and n_heads % 2 == 0:
            n_kv_heads = n_heads // 2
        else:
            n_kv_heads = n_heads
    n_kv_heads = int(n_kv_heads)
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")

    if mlp_dim is None:
        if d == 1536:
            mlp_dim = 5120  # 1L total = 34.21M params (~68.4 MB BF16)
        elif 512 <= d < 2048:
            mlp_dim = max(256, int(round((3.3333 * d) / 256.0)) * 256)
        else:
            mlp_dim = 2 * d  # 4096 for D=2048 -> 1L total = 44.05M params (~88.1 MB BF16)
    mlp_dim = int(mlp_dim)

    return {
        "model_dim": d,
        "num_layers": int(num_layers),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "mlp_dim": mlp_dim,
        "max_seq_len": int(max_seq_len),
        "rope_theta": float(rope_theta),
        "rms_norm_eps": 1e-6,
    }


def build_draft_vocab_shortlist(
    trajectories: Sequence[dict[str, Any]],
    *,
    vocab_size: int,
    shortlist_size: int = 32768,
    special_ids: Sequence[int | None] = (),
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build deterministic Top-`shortlist_size` draft vocab IDs strictly from zero-leakage training trajectories.

    NEVER inspects any eval prompt! Ranks token IDs by descending frequency in `trajectories`
    (with deterministic tie-breaking by ascending token ID), guarantees valid `special_ids`
    (e.g., `bos_id`, `eos_id`) are included, and pads with lowest unused token IDs if fewer than
    `shortlist_size` unique tokens appear in the training trajectories.
    """
    v_full = int(vocab_size)
    v_draft = min(int(shortlist_size), v_full)
    if v_draft <= 0:
        raise ValueError(f"Invalid shortlist_size={shortlist_size} for vocab_size={vocab_size}")

    counts = np.zeros(v_full, dtype=np.int64)
    total_tokens = 0
    for item in trajectories:
        t = item["token_ids"]
        arr = t.detach().cpu().numpy().reshape(-1) if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.int64).reshape(-1)
        valid_arr = arr[(arr >= 0) & (arr < v_full)]
        if valid_arr.size > 0:
            counts += np.bincount(valid_arr.astype(np.int64), minlength=v_full)
            total_tokens += int(valid_arr.size)

    # Pin valid special tokens to guaranteed inclusion
    pinned: list[int] = []
    seen: set[int] = set()
    for sid in special_ids:
        if sid is not None:
            s_int = int(sid)
            if 0 <= s_int < v_full and s_int not in seen:
                pinned.append(s_int)
                seen.add(s_int)

    # Sort all token IDs by (-count, token_id) deterministically
    nz_ids = np.flatnonzero(counts > 0)
    nz_order = sorted(nz_ids.tolist(), key=lambda tid: (-int(counts[tid]), int(tid)))

    chosen: list[int] = list(pinned)
    for tid in nz_order:
        if len(chosen) >= v_draft:
            break
        if tid not in seen:
            chosen.append(int(tid))
            seen.add(int(tid))

    # Pad with lowest unused IDs if training corpus had fewer than `v_draft` unique tokens
    if len(chosen) < v_draft:
        for tid in range(v_full):
            if tid not in seen:
                chosen.append(tid)
                seen.add(tid)
                if len(chosen) >= v_draft:
                    break

    chosen = chosen[:v_draft]
    covered_tokens = int(counts[chosen].sum())
    coverage_rate = float(covered_tokens / max(1, total_tokens))
    vocab_ids = torch.tensor(chosen, dtype=torch.long)
    meta = {
        "vocab_size_full": v_full,
        "vocab_size_draft": v_draft,
        "compression_ratio": float(v_full / max(1, v_draft)),
        "unique_train_tokens": int(nz_ids.size),
        "total_train_tokens": int(total_tokens),
        "train_token_coverage": coverage_rate,
        "shortlist_sha256": hashlib.sha256(vocab_ids.numpy().tobytes()).hexdigest(),
    }
    return vocab_ids, meta


class FrozenReadoutWrapper:
    """Frozen target LM-head readout with EAGLE-3 Top-K shortlist slicing (`W_lm[draft_vocab_ids]`).

    Uses 0 trainable parameters and slices the frozen target LM head weight `[V_full, D]` down to
    `[V_draft, D]` (e.g., `32768 x 1536` BF16 = `100.6 MB` vs `770 MB` full 250k -> `7.65x` smaller!).
    Verified at construction against exact `target_model._finish_forward(h, None, None)`!
    """

    def __init__(
        self,
        target_model: Any,
        *,
        norm_fn: Any,
        weight_full: torch.Tensor,
        bias_full: torch.Tensor | None,
        draft_vocab_ids: torch.Tensor,
        vocab_size_full: int,
        logit_scale: float = 1.0,
        parity_max_abs_diff: float = 0.0,
        source_desc: str = "",
    ) -> None:
        self.target_model = target_model
        self.norm_fn = norm_fn
        self.vocab_size_full = int(vocab_size_full)
        self.logit_scale = float(logit_scale)
        self.parity_max_abs_diff = float(parity_max_abs_diff)
        self.source_desc = source_desc

        self.device = weight_full.device
        self.dtype = weight_full.dtype
        self.draft_vocab_ids = draft_vocab_ids.to(device=self.device, dtype=torch.long).contiguous()
        self.draft_vocab_ids_np = self.draft_vocab_ids.detach().cpu().numpy().astype(np.int64)
        self.vocab_size_draft = int(self.draft_vocab_ids.shape[0])

        # Slice frozen weights once (zero grad, contiguous for fast GEMM!)
        with torch.no_grad():
            self.weight_short = weight_full.index_select(0, self.draft_vocab_ids).detach().clone().contiguous()
            self.weight_short.requires_grad_(False)
            if bias_full is not None:
                self.bias_short: torch.Tensor | None = (
                    bias_full.index_select(0, self.draft_vocab_ids).detach().clone().contiguous()
                )
                self.bias_short.requires_grad_(False)
            else:
                self.bias_short = None

            full_to_local = torch.full((self.vocab_size_full,), -1, dtype=torch.long, device=self.device)
            full_to_local[self.draft_vocab_ids] = torch.arange(
                self.vocab_size_draft, dtype=torch.long, device=self.device
            )
            self.full_to_local = full_to_local

    @property
    def shortlist_weight_mb(self) -> float:
        return float(self.weight_short.numel() * self.weight_short.element_size() / (1024 * 1024))

    def forward_shortlist(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute `[B, L, V_draft]` logits using frozen final norm + frozen sliced `W_draft_lm`."""
        h = hidden.to(self.dtype)
        h_n = self.norm_fn(h) if self.norm_fn is not None else h
        logits = F.linear(h_n, self.weight_short, self.bias_short)
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        return logits


def extract_frozen_lm_head(
    target_model: Any,
    model_spec: dict[str, Any],
    draft_vocab_ids: torch.Tensor,
    *,
    parity_tol: float = 0.15,
    rel_tol: float = 0.02,
) -> FrozenReadoutWrapper | None:
    """Dynamically extract frozen `(final_norm, W_lm, b_lm)` and verify exact parity vs `_finish_forward`.

    Always prefers exact `scale=1.0` when `diff_unscaled <= parity_tol` or `rel_err <= rel_tol`
    (avoiding noisy BF16 scalar fits). Falls back to full `_finish_forward` only if no candidate
    matches within tolerance.
    """
    vocab_size = int(model_spec["vocab_size"])
    model_dim = int(model_spec["model_dim"])
    try:
        first_p = next(target_model.parameters())
        device, dtype = first_p.device, first_p.dtype
    except StopIteration:
        return None

    # 1. Collect candidate linear output weight matrices of shape (vocab_size, model_dim)
    weight_cands: list[tuple[str, torch.Tensor, torch.Tensor | None]] = []
    seen_ptrs: set[int] = set()

    def _add_weight_cand(name: str, mod: Any) -> None:
        if mod is None:
            return
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2 and tuple(w.shape) == (vocab_size, model_dim):
            if w.data_ptr() not in seen_ptrs:
                seen_ptrs.add(w.data_ptr())
                b = getattr(mod, "bias", None)
                if not (isinstance(b, torch.Tensor) and b.ndim == 1 and int(b.shape[0]) == vocab_size):
                    b = None
                weight_cands.append((name, w, b))

    out_mod = getattr(target_model, "output", None)
    if out_mod is not None:
        _add_weight_cand("model.output", out_mod)
        for sub_name in ("output", "linear", "proj", "lm_head", "out_proj", "head"):
            _add_weight_cand(f"model.output.{sub_name}", getattr(out_mod, sub_name, None))
        for n, m in out_mod.named_modules():
            if n:
                _add_weight_cand(f"model.output.{n}", m)
    _add_weight_cand("model.lm_head", getattr(target_model, "lm_head", None))
    embed_mod = getattr(target_model, "embed", None)
    embed_ptr = getattr(getattr(embed_mod, "weight", None), "data_ptr", lambda: -1)()
    for n, m in target_model.named_modules():
        if "embed" in n.lower():
            continue
        w = getattr(m, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2 and tuple(w.shape) == (vocab_size, model_dim):
            if w.data_ptr() != embed_ptr:
                _add_weight_cand(f"model.{n}", m)

    if not weight_cands:
        print("[phase3-readout] No frozen LM-head weight tensor matching (V, D) found; falling back to full _finish_forward.", flush=True)
        return None

    # 2. Collect candidate final norm callables
    norm_cands: list[tuple[str, Any]] = []
    seen_norms: set[int] = set()

    def _add_norm(name: str, fn: Any) -> None:
        if fn is None or not callable(fn):
            return
        oid = id(fn)
        if oid not in seen_norms:
            seen_norms.add(oid)
            norm_cands.append((name, fn))

    if out_mod is not None:
        for attr in ("final_norm", "norm", "rms_norm", "out_norm", "ln_f", "input_norm"):
            _add_norm(f"model.output.{attr}", getattr(out_mod, attr, None))
    for attr in ("final_norm", "norm", "out_norm", "output_norm", "ln_f", "model_norm"):
        _add_norm(f"model.{attr}", getattr(target_model, attr, None))
    norm_cands.append(("identity", None))

    # 3. Verify exact numerical parity against `model._finish_forward(h_test, None, None)`!
    gen = torch.Generator(device="cpu").manual_seed(20261209)
    h_test = torch.randn((1, 4, model_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    probe_ids = sorted({0, 1, min(7, vocab_size - 1), min(42, vocab_size - 1), vocab_size // 2, vocab_size - 1})
    probe_t = torch.tensor(probe_ids, dtype=torch.long, device=device)

    with torch.no_grad():
        z_ref_full = _finish_logits(target_model, h_test)
        z_ref = z_ref_full.index_select(-1, probe_t).float()
        ref_scale = max(float(z_ref.abs().max().item()), 1.0)

        best_match: tuple[float, float, str, Any, torch.Tensor, torch.Tensor | None, float] | None = None
        for w_name, w_full, b_full in weight_cands:
            w_p = w_full.index_select(0, probe_t)
            b_p = b_full.index_select(0, probe_t) if b_full is not None else None
            for n_name, n_fn in norm_cands:
                try:
                    h_n = n_fn(h_test) if n_fn is not None else h_test
                    if isinstance(h_n, (tuple, list)):
                        h_n = h_n[0]
                    if not isinstance(h_n, torch.Tensor) or h_n.shape != h_test.shape:
                        continue
                    z_c = F.linear(h_n.to(w_p.dtype), w_p, b_p).float()
                    diff_unscaled = float((z_c - z_ref).abs().max().item())
                    rel_unscaled = diff_unscaled / ref_scale
                    diff = diff_unscaled
                    rel_err = rel_unscaled
                    scale = 1.0
                    # ALWAYS keep exact scale=1.0 when unscaled already matches within tolerance!
                    if diff_unscaled > parity_tol and rel_unscaled > rel_tol:
                        denom = float((z_c * z_c).sum().item())
                        if denom > 1e-8:
                            s_est = float((z_c * z_ref).sum().item() / denom)
                            if math.isfinite(s_est) and abs(s_est) > 1e-4:
                                diff_scaled = float((z_c * s_est - z_ref).abs().max().item())
                                if diff_scaled < diff:
                                    diff = diff_scaled
                                    rel_err = diff_scaled / ref_scale
                                    scale = s_est
                    if best_match is None or diff < best_match[0]:
                        best_match = (
                            diff,
                            rel_err,
                            f"{n_name} -> {w_name} (scale={scale:.6g})",
                            n_fn,
                            w_full,
                            b_full,
                            scale,
                        )
                except Exception:
                    continue

    if best_match is None or (best_match[0] > parity_tol and best_match[1] > rel_tol):
        best_d = best_match[0] if best_match is not None else float("inf")
        best_r = best_match[1] if best_match is not None else float("inf")
        best_s = best_match[2] if best_match is not None else "none"
        print(
            f"[phase3-readout] WARNING: Could not parity-match frozen LM head "
            f"(best={best_s}, max_diff={best_d:.5f} > {parity_tol}, rel_err={best_r:.5f} > {rel_tol}); "
            f"falling back to full _finish_forward.",
            flush=True,
        )
        return None

    diff, rel_err, desc, n_fn, w_full, b_full, scale = best_match
    wrapper = FrozenReadoutWrapper(
        target_model,
        norm_fn=n_fn,
        weight_full=w_full,
        bias_full=b_full,
        draft_vocab_ids=draft_vocab_ids,
        vocab_size_full=vocab_size,
        logit_scale=scale,
        parity_max_abs_diff=diff,
        source_desc=desc,
    )
    print(
        f"[phase3-readout] Extracted verified frozen Top-{wrapper.vocab_size_draft} LM-head shortlist: "
        f"{desc} | parity_max_abs_diff={diff:.6f} | rel_err={rel_err:.6f} | weight_size={wrapper.shortlist_weight_mb:.1f} MiB",
        flush=True,
    )
    return wrapper


# ---------------------------------------------------------------------------
# 2. Frozen-Backbone Lightweight Dense Draft Head (EAGLE-2/3 Style)
# ---------------------------------------------------------------------------


class DraftRMSNorm(nn.Module):
    """CUDA-Graph-safe and autograd-safe FP32-accumulated RMSNorm (1-kernel Triton fast path on CUDA inference)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_fused_triton: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_triton and x.is_cuda and not torch.is_grad_enabled():
            return triton_rms_norm_lastdim(x, self.weight, eps=self.eps)
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute half-rotation RoPE cos/sin tables `[max_seq_len, head_dim]` in fp32."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, half]
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, head_dim]
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-rotation RoPE to `x [B, H, L, head_dim]` using `cos/sin [L, head_dim]`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    x_rot = torch.cat([-x2, x1], dim=-1)
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return x * c + x_rot * s


class DraftDecoderLayer(nn.Module):
    """Single causal dense Transformer decoder layer (RMSNorm + RoPE GQA/MHA + SwiGLU)."""

    def __init__(
        self,
        model_dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        mlp_dim: int,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.model_dim = int(model_dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.mlp_dim = int(mlp_dim)
        self.dropout = float(dropout)
        self.use_gqa = self.n_heads != self.n_kv_heads

        self.attn_norm = DraftRMSNorm(model_dim, eps=rms_norm_eps)
        self.wq = nn.Linear(model_dim, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(model_dim, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(model_dim, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, model_dim, bias=False)

        self.mlp_norm = DraftRMSNorm(model_dim, eps=rms_norm_eps)
        self.w_gate = nn.Linear(model_dim, mlp_dim, bias=False)
        self.w_up = nn.Linear(model_dim, mlp_dim, bias=False)
        self.w_down = nn.Linear(mlp_dim, model_dim, bias=False)

        # Optional zero-retraining inference fusion buffers (non-persistent: checkpoint-compatible!)
        self._fused_inference: bool = False
        self.register_buffer("_wqkv_weight", None, persistent=False)
        self.register_buffer("_w_gate_up_weight", None, persistent=False)

    def prepare_fast_inference(self) -> None:
        """Fuse `(wq, wk, wv) -> _wqkv_weight`, `(w_gate, w_up) -> _w_gate_up_weight`, and enable Triton RMSNorm."""
        with torch.no_grad():
            self._wqkv_weight = torch.cat(
                [self.wq.weight.detach(), self.wk.weight.detach(), self.wv.weight.detach()],
                dim=0,
            ).contiguous()
            self._w_gate_up_weight = torch.cat(
                [self.w_gate.weight.detach(), self.w_up.weight.detach()],
                dim=0,
            ).contiguous()
        self._fused_inference = True
        self.attn_norm.use_fused_triton = True
        self.mlp_norm.use_fused_triton = True

    def disable_fast_inference(self) -> None:
        self._fused_inference = False
        self._wqkv_weight = None
        self._w_gate_up_weight = None
        self.attn_norm.use_fused_triton = False
        self.mlp_norm.use_fused_triton = False

    def _project_qkv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, slen, _ = x.shape
        xn = self.attn_norm(x)
        if (
            self._fused_inference
            and (not self.training)
            and (not torch.is_grad_enabled())
            and self._wqkv_weight is not None
        ):
            qkv = F.linear(xn, self._wqkv_weight)
            q_dim = self.n_heads * self.head_dim
            kv_dim = self.n_kv_heads * self.head_dim
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(bsz, slen, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, slen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, slen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.wq(xn).view(bsz, slen, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.wk(xn).view(bsz, slen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.wv(xn).view(bsz, slen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        return q, k, v

    def _finish_block(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        bsz, _, slen, _ = attn_out.shape
        y = self.wo(attn_out.transpose(1, 2).contiguous().view(bsz, slen, self.n_heads * self.head_dim))
        if self.dropout > 0.0 and self.training:
            y = F.dropout(y, p=self.dropout, training=True)
        x = x + y
        xm = self.mlp_norm(x)
        if (
            self._fused_inference
            and (not self.training)
            and (not torch.is_grad_enabled())
            and self._w_gate_up_weight is not None
        ):
            gu = F.linear(xm, self._w_gate_up_weight)
            gate, up = gu.chunk(2, dim=-1)
            m = self.w_down(F.silu(gate) * up)
        else:
            m = self.w_down(F.silu(self.w_gate(xm)) * self.w_up(xm))
        if self.dropout > 0.0 and self.training:
            m = F.dropout(m, p=self.dropout, training=True)
        return x + m

    def forward_causal(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard causal self-attention over `[B, L, D]`, returning `(out, k, v)`."""
        q, k, v = self._project_qkv(x, cos, sin)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            enable_gqa=self.use_gqa,
        )
        return self._finish_block(x, attn_out), k, v

    def forward_with_kv_and_mask(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend to `[k_prefix, k_new]` using explicit boolean `attn_mask`, returning `(out, k_new, v_new)`."""
        q, k_new, v_new = self._project_qkv(x, cos, sin)
        k_all = torch.cat([k_prefix, k_new], dim=2)
        v_all = torch.cat([v_prefix, v_new], dim=2)
        attn_out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            enable_gqa=self.use_gqa,
        )
        return self._finish_block(x, attn_out), k_new, v_new

    def forward_static_kv_step(
        self,
        x: torch.Tensor,
        cos_s: torch.Tensor,
        sin_s: torch.Tensor,
        pos_tensor: torch.Tensor,
        k_cache_layer: torch.Tensor,
        v_cache_layer: torch.Tensor,
        attn_mask_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-token CUDA-Graph-safe decode step writing into static KV buffer in-place.

        Uses fused `triton_static_kv_causal_gqa` on CUDA (zero mask allocation, zero scanning
        beyond `pos_tensor`) with exact PyTorch SDPA fallback on CPU.
        """
        q, k_new, v_new = self._project_qkv(x, cos_s, sin_s)
        k_cache_layer.index_copy_(2, pos_tensor, k_new)
        v_cache_layer.index_copy_(2, pos_tensor, v_new)
        attn_out = triton_static_kv_causal_gqa(
            q,
            k_cache_layer,
            v_cache_layer,
            pos_tensor,
            attn_mask=attn_mask_s,
        )
        return self._finish_block(x, attn_out)


class IFMLightweightDraftHead(nn.Module):
    """EAGLE-2/3 style frozen-backbone lightweight dense draft head for IFM Ouro & Huginn.

    Architecture:
      - Input fusion: `fc_fuse(concat([RMSNorm(h_final_prev), frozen_embed(y_cur)]))` (`2D -> D`).
      - Body: `num_layers` (`1` or `2`) standard causal dense Transformer decoder layers
        (RMSNorm + RoPE GQA/MHA + SwiGLU, zero MoE, zero looping).
      - Output: predicts next target pre-`_finish_forward` hidden state `h_hat` in native target
        space; logits are obtained directly via frozen `target_model._finish_forward(h_hat, None, None)`!
    """

    def __init__(self, head_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(head_cfg)
        self.model_dim = int(head_cfg["model_dim"])
        self.num_layers = int(head_cfg["num_layers"])
        self.n_heads = int(head_cfg["n_heads"])
        self.n_kv_heads = int(head_cfg["n_kv_heads"])
        self.head_dim = int(head_cfg["head_dim"])
        self.mlp_dim = int(head_cfg["mlp_dim"])
        self.max_seq_len = int(head_cfg.get("max_seq_len", 2048))
        self.rope_theta = float(head_cfg.get("rope_theta", 10000.0))
        self.dropout = float(head_cfg.get("dropout", 0.0))
        eps = float(head_cfg.get("rms_norm_eps", 1e-6))

        self.h_norm = DraftRMSNorm(self.model_dim, eps=eps)
        self.e_norm = DraftRMSNorm(self.model_dim, eps=eps)
        self.fc_fuse = nn.Linear(2 * self.model_dim, self.model_dim, bias=False)
        self.layers = nn.ModuleList(
            [
                DraftDecoderLayer(
                    model_dim=self.model_dim,
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    mlp_dim=self.mlp_dim,
                    rms_norm_eps=eps,
                    dropout=self.dropout,
                )
                for _ in range(self.num_layers)
            ]
        )

        cos_c, sin_c = _build_rope_cache(self.max_seq_len, self.head_dim, theta=self.rope_theta)
        self.register_buffer("cos_cache", cos_c, persistent=False)
        self.register_buffer("sin_cache", sin_c, persistent=False)
        self._fast_inference_enabled: bool = False
        self.register_buffer("_cos_inf", None, persistent=False)
        self.register_buffer("_sin_inf", None, persistent=False)
        self._init_weights()

    @property
    def is_fast_inference_enabled(self) -> bool:
        return bool(self._fast_inference_enabled)

    def prepare_fast_inference(self) -> IFMLightweightDraftHead:
        """Zero-retraining inference fusion: fused QKV, fused Gate+Up, Triton RMSNorm, pre-cast RoPE tables."""
        self.eval()
        self.h_norm.use_fused_triton = True
        self.e_norm.use_fused_triton = True
        for layer in self.layers:
            layer.prepare_fast_inference()
        param_dtype = next(self.parameters()).dtype
        with torch.no_grad():
            self._cos_inf = self.cos_cache.to(dtype=param_dtype).contiguous()
            self._sin_inf = self.sin_cache.to(dtype=param_dtype).contiguous()
        self._fast_inference_enabled = True
        return self

    def disable_fast_inference(self) -> IFMLightweightDraftHead:
        self.h_norm.use_fused_triton = False
        self.e_norm.use_fused_triton = False
        for layer in self.layers:
            layer.disable_fast_inference()
        self._cos_inf = None
        self._sin_inf = None
        self._fast_inference_enabled = False
        return self

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        # Identity-preserving fusion init: [0.5 * I_D, 0.5 * I_D] + N(0, 0.01)
        if not self.fc_fuse.weight.is_meta:
            with torch.no_grad():
                d = self.model_dim
                eye = torch.eye(d, dtype=self.fc_fuse.weight.dtype, device=self.fc_fuse.weight.device)
                noise = torch.randn_like(self.fc_fuse.weight) * 0.01
                self.fc_fuse.weight.copy_(torch.cat([0.5 * eye, 0.5 * eye], dim=1) + noise)
        # Mild residual output scaling for stable multi-layer convergence
        scale = 1.0 / math.sqrt(2.0 * max(1, self.num_layers))
        for layer in self.layers:
            if not layer.wo.weight.is_meta:
                layer.wo.weight.data.mul_(scale)
                layer.w_down.weight.data.mul_(scale)

    def parameter_count_breakdown(self) -> dict[str, Any]:
        h_norm_p = sum(p.numel() for p in self.h_norm.parameters())
        e_norm_p = sum(p.numel() for p in self.e_norm.parameters())
        fc_fuse_p = sum(p.numel() for p in self.fc_fuse.parameters())
        per_layer_p = [sum(p.numel() for p in lyr.parameters()) for lyr in self.layers]
        total_p = sum(p.numel() for p in self.parameters())
        return {
            "num_layers": self.num_layers,
            "model_dim": self.model_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "mlp_dim": self.mlp_dim,
            "h_norm_params": int(h_norm_p),
            "e_norm_params": int(e_norm_p),
            "fc_fuse_params": int(fc_fuse_p),
            "per_layer_params": [int(x) for x in per_layer_p],
            "total_params": int(total_p),
            "bf16_mb": float(total_p * 2 / (1024 * 1024)),
        }

    def fuse_inputs(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        return self.fc_fuse(torch.cat([self.h_norm(h_prev), self.e_norm(tok_emb.to(h_prev.dtype))], dim=-1))

    def forward_causal(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        *,
        pos_ids: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Causal forward over `[B, L, D]` (used for `m=0` training and exact causal verification)."""
        slen = int(h_prev.shape[1])
        if pos_ids is None:
            cos = self.cos_cache[:slen]
            sin = self.sin_cache[:slen]
        else:
            cos = self.cos_cache.index_select(0, pos_ids)
            sin = self.sin_cache.index_select(0, pos_ids)

        x = self.fuse_inputs(h_prev, tok_emb)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            x, k, v = layer.forward_causal(x, cos, sin)
            if return_kv:
                kvs.append((k, v))
        if return_kv:
            return x, kvs
        return x

    def forward_unrolled_step(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_history_by_layer: list[list[tuple[torch.Tensor, torch.Tensor]]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Exact EAGLE-3 multi-step unrolled forward matching inference-time Static-KV rollout 100%.

        For unroll step `m >= 1` (`L_m = h_prev.shape[1]`):
          - `kv_history_by_layer[li]` holds `[(k^{(0)}, v^{(0)}), ..., (k^{(m-1)}, v^{(m-1)})]`.
          - Query at index `t` (`0 <= t < L_m`) corresponds to inference position `t + m`, so it
            attends to `k^{(0)}[0..t]` (causal prefix + step 0), `k^{(1)}[t]`, ..., `k^{(m-1)}[t]`,
            and `k^{(m)}[t]` (itself)!
        """
        slen = int(h_prev.shape[1])
        device = h_prev.device
        m_prev = len(kv_history_by_layer[0])
        # Build exact mask [1, 1, slen, (m_prev + 1) * slen]:
        # Block 0: causal lower-triangular; Blocks 1..m_prev: diagonal identity!
        tril_block = torch.tril(torch.ones((slen, slen), dtype=torch.bool, device=device))
        eye_block = torch.eye(slen, dtype=torch.bool, device=device)
        mask_2d = torch.cat([tril_block] + [eye_block] * m_prev, dim=1)
        attn_mask = mask_2d.unsqueeze(0).unsqueeze(0)

        cos = self.cos_cache.index_select(0, pos_ids)
        sin = self.sin_cache.index_select(0, pos_ids)

        x = self.fuse_inputs(h_prev, tok_emb)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, layer in enumerate(self.layers):
            k_pref = torch.cat([kv[0][:, :, :slen, :] for kv in kv_history_by_layer[li]], dim=2)
            v_pref = torch.cat([kv[1][:, :, :slen, :] for kv in kv_history_by_layer[li]], dim=2)
            x, k_m, v_m = layer.forward_with_kv_and_mask(x, cos, sin, k_pref, v_pref, attn_mask)
            new_kvs.append((k_m, v_m))
        return x, new_kvs


def init_draft_head_from_target_layer(
    draft_head: IFMLightweightDraftHead,
    target_model: Any,
) -> dict[str, Any]:
    """Warm-start `draft_head.layers[-1]` attention from detached clones of `target_model.layers[-1].attention`.

    Target model stays 100% frozen and untouched (strictly detached `.clone()`). Supports both
    separate `(wq/wk/wv)` and fused `(wqkv/qkv_proj)` xLLM attention modules.
    """
    info: dict[str, Any] = {"matched": False, "copied": []}
    if not hasattr(target_model, "layers") or len(target_model.layers) == 0:
        return info
    src_layer = target_model.layers[-1]
    src_attn = getattr(src_layer, "attention", None)
    if src_attn is None:
        return info

    dst_layer = draft_head.layers[-1]
    q_dim = dst_layer.n_heads * dst_layer.head_dim
    kv_dim = dst_layer.n_kv_heads * dst_layer.head_dim
    d = dst_layer.model_dim
    copied: list[str] = []

    def _find_weight(mod: Any, names: Sequence[str], shape: tuple[int, ...]) -> tuple[str, torch.Tensor] | None:
        for nm in names:
            sub = getattr(mod, nm, None)
            if sub is None:
                continue
            w = sub if isinstance(sub, torch.Tensor) else getattr(sub, "weight", None)
            if isinstance(w, torch.Tensor) and tuple(w.shape) == shape:
                return nm, w
        for nm, sub in mod.named_modules():
            w = getattr(sub, "weight", None)
            if isinstance(w, torch.Tensor) and tuple(w.shape) == shape:
                if any(tok in nm.lower() for tok in names):
                    return nm, w
        return None

    with torch.no_grad():
        # 1. Q/K/V weights: try separate first, then fused QKV
        found_q = _find_weight(src_attn, ("wq", "q_proj", "query"), (q_dim, d))
        found_k = _find_weight(src_attn, ("wk", "k_proj", "key"), (kv_dim, d))
        found_v = _find_weight(src_attn, ("wv", "v_proj", "value"), (kv_dim, d))
        if found_q and found_k and found_v:
            dst_layer.wq.weight.copy_(found_q[1].detach().clone().to(device=dst_layer.wq.weight.device, dtype=dst_layer.wq.weight.dtype))
            dst_layer.wk.weight.copy_(found_k[1].detach().clone().to(device=dst_layer.wk.weight.device, dtype=dst_layer.wk.weight.dtype))
            dst_layer.wv.weight.copy_(found_v[1].detach().clone().to(device=dst_layer.wv.weight.device, dtype=dst_layer.wv.weight.dtype))
            copied.extend([f"wq<-{found_q[0]}", f"wk<-{found_k[0]}", f"wv<-{found_v[0]}"])
        else:
            fused = _find_weight(src_attn, ("wqkv", "qkv_proj", "qkv", "in_proj"), (q_dim + 2 * kv_dim, d))
            if fused is None:
                # Fallback: any 2D weight inside src_attn with exact fused QKV shape
                for nm, sub in src_attn.named_modules():
                    w = getattr(sub, "weight", None)
                    if isinstance(w, torch.Tensor) and tuple(w.shape) == (q_dim + 2 * kv_dim, d):
                        fused = (nm or "qkv", w)
                        break
            if fused is not None:
                wq_src, wk_src, wv_src = torch.split(fused[1].detach(), [q_dim, kv_dim, kv_dim], dim=0)
                dst_layer.wq.weight.copy_(wq_src.clone().to(device=dst_layer.wq.weight.device, dtype=dst_layer.wq.weight.dtype))
                dst_layer.wk.weight.copy_(wk_src.clone().to(device=dst_layer.wk.weight.device, dtype=dst_layer.wk.weight.dtype))
                dst_layer.wv.weight.copy_(wv_src.clone().to(device=dst_layer.wv.weight.device, dtype=dst_layer.wv.weight.dtype))
                copied.append(f"wq/wk/wv<-{fused[0]}")

        # 2. Output projection wo
        found_o = _find_weight(src_attn, ("wo", "o_proj", "out_proj", "proj"), (d, q_dim))
        if found_o is not None:
            dst_layer.wo.weight.copy_(found_o[1].detach().clone().to(device=dst_layer.wo.weight.device, dtype=dst_layer.wo.weight.dtype))
            copied.append(f"wo<-{found_o[0]}")

        # 3. Pre-attention norm weight (optional)
        found_n = _find_weight(src_attn, ("norm", "attn_norm", "input_norm"), (d,))
        if found_n is None:
            found_n = _find_weight(src_layer, ("attention_norm", "input_layernorm", "attn_norm"), (d,))
        if found_n is not None:
            dst_layer.attn_norm.weight.copy_(
                found_n[1].detach().clone().to(device=dst_layer.attn_norm.weight.device, dtype=dst_layer.attn_norm.weight.dtype)
            )
            copied.append(f"attn_norm<-{found_n[0]}")

    info["matched"] = len(copied) >= 2
    info["copied"] = copied
    if info["matched"]:
        print(f"[phase3-init] Warm-started draft_head.layers[-1] attention from target_model.layers[-1]: {copied}", flush=True)
    else:
        print(
            f"[phase3-init] Target layer attention shapes did not match DraftDecoderLayer "
            f"(q_dim={q_dim}, kv_dim={kv_dim}, d={d}); using identity-fusion + Gaussian init.",
            flush=True,
        )
    return info


# ---------------------------------------------------------------------------
# 3. Static-KV Preallocated Buffer & Full CUDA Graph Draft Rollout
# ---------------------------------------------------------------------------


class StaticKVDraftRunner:
    """Static-KV draft rollout runner with exact prefix sync and FULL CUDA Graph capture.

    KV storage layout: `[num_layers, 1, n_kv_heads, max_seq_len, head_dim]` so SDPA reads
    directly from the contiguous static buffer with zero per-step transpose or allocation.
    """

    def __init__(
        self,
        draft_head: IFMLightweightDraftHead,
        target_model: Any,
        *,
        readout: FrozenReadoutWrapper | None = None,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        enable_fast_inference: bool | None = None,
    ) -> None:
        self.head = draft_head
        self.target_model = target_model
        self.readout = readout
        self.max_seq_len = int(max_seq_len or draft_head.max_seq_len)
        if self.max_seq_len > draft_head.max_seq_len:
            raise ValueError(
                f"StaticKVDraftRunner max_seq_len={self.max_seq_len} > head.max_seq_len={draft_head.max_seq_len}"
            )
        first_p = next(draft_head.parameters())
        self.device = device or first_p.device
        self.dtype = dtype or first_p.dtype

        if enable_fast_inference is None:
            enable_fast_inference = self.device.type == "cuda"
        if enable_fast_inference:
            self.head.prepare_fast_inference()

        self.k_cache = torch.zeros(
            (draft_head.num_layers, 1, draft_head.n_kv_heads, self.max_seq_len, draft_head.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.pos_arange = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device)
        self.cache_len: int = 0

        # CUDA Graph cache keyed by draft horizon `k`
        self._graphs: dict[int, dict[str, Any]] = {}

    def _rope_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.head._cos_inf is not None
            and self.head._sin_inf is not None
            and self.head._cos_inf.device == self.device
            and self.head._cos_inf.dtype == self.dtype
        ):
            return self.head._cos_inf, self.head._sin_inf
        return self.head.cos_cache, self.head.sin_cache

    def reset_kv(self, *, clear_buffers: bool = False) -> None:
        self.cache_len = 0
        if clear_buffers:
            self.k_cache.zero_()
            self.v_cache.zero_()

    @torch.inference_mode()
    def sync_target_prefix(
        self,
        h_seq: torch.Tensor,
        tok_seq: torch.Tensor | Sequence[int],
        start_pos: int,
    ) -> torch.Tensor:
        """Write exact accepted target `(h_seq, tok_seq)` pairs into draft KV cache at `[start_pos : start_pos + L]`.

        Overwrites any stale draft slots from the previous speculative step so draft KV cache is
        100% contaminated-free before the next rollout.
        Returns the draft head's output hidden states `[1, L, D]` for the synced segment.
        """
        if h_seq.ndim == 2:
            h_in = h_seq.unsqueeze(0)
        else:
            h_in = h_seq
        h_in = h_in.to(device=self.device, dtype=self.dtype)

        if not isinstance(tok_seq, torch.Tensor):
            tok_t = torch.tensor(list(tok_seq), dtype=torch.long, device=self.device)
        else:
            tok_t = tok_seq.to(device=self.device, dtype=torch.long)
        if tok_t.ndim == 1:
            tok_t = tok_t.unsqueeze(0)

        slen = int(h_in.shape[1])
        if slen == 0:
            self.cache_len = int(start_pos)
            return h_in
        end_pos = int(start_pos) + slen
        if end_pos > self.max_seq_len:
            raise ValueError(f"Draft KV overflow: end_pos={end_pos} > max_seq_len={self.max_seq_len}")

        pos_ids = torch.arange(start_pos, end_pos, dtype=torch.long, device=self.device)
        cos = self.head.cos_cache.index_select(0, pos_ids)
        sin = self.head.sin_cache.index_select(0, pos_ids)
        tok_emb = self.target_model.embed(tok_t)
        x = self.head.fuse_inputs(h_in, tok_emb)

        if start_pos == 0:
            for li, layer in enumerate(self.head.layers):
                x, k_new, v_new = layer.forward_causal(x, cos, sin)
                self.k_cache[li, :, :, 0:end_pos, :].copy_(k_new)
                self.v_cache[li, :, :, 0:end_pos, :].copy_(v_new)
        else:
            # Query i (at abs pos start_pos + i) attends to 0 .. start_pos + i
            q_pos = pos_ids.unsqueeze(1)  # [slen, 1]
            k_pos = torch.arange(0, end_pos, dtype=torch.long, device=self.device).unsqueeze(0)  # [1, end_pos]
            attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, slen, end_pos]
            for li, layer in enumerate(self.head.layers):
                k_pref = self.k_cache[li, :, :, :start_pos, :]
                v_pref = self.v_cache[li, :, :, :start_pos, :]
                x, k_new, v_new = layer.forward_with_kv_and_mask(x, cos, sin, k_pref, v_pref, attn_mask)
                self.k_cache[li, :, :, start_pos:end_pos, :].copy_(k_new)
                self.v_cache[li, :, :, start_pos:end_pos, :].copy_(v_new)

        self.cache_len = end_pos
        return x

    def _run_k_steps_static_graph_body(
        self,
        h_in: torch.Tensor,
        tok_in: torch.Tensor,
        base_pos: torch.Tensor,
        k: int,
        out_draft_ids: torch.Tensor,
        out_draft_probs: torch.Tensor,
        out_h_last: torch.Tensor,
    ) -> None:
        """Pure-GPU `k`-step rollout body safe for FULL CUDA Graph capture (zero Python ints!)."""
        cos_tbl, sin_tbl = self._rope_tables()
        use_mask = self.device.type != "cuda"
        h_cur = h_in
        tok_cur = tok_in
        for s in range(k):
            pos_s = base_pos + s  # [1] LongTensor on GPU
            cos_s = cos_tbl.index_select(0, pos_s)  # [1, head_dim]
            sin_s = sin_tbl.index_select(0, pos_s)  # [1, head_dim]
            attn_mask_s = (self.pos_arange <= pos_s).view(1, 1, 1, self.max_seq_len) if use_mask else None

            tok_emb = self.target_model.embed(tok_cur)
            x = self.head.fuse_inputs(h_cur, tok_emb)
            for li, layer in enumerate(self.head.layers):
                x = layer.forward_static_kv_step(
                    x, cos_s, sin_s, pos_s, self.k_cache[li], self.v_cache[li], attn_mask_s
                )
            h_cur = x
            if self.readout is not None:
                logits_s = self.readout.forward_shortlist(h_cur)[0, 0]  # [V_draft]
                probs_s = torch.softmax(logits_s.float(), dim=-1)
                max_prob_s, local_tok_s = probs_s.max(dim=-1)
                next_tok_s = self.readout.draft_vocab_ids.index_select(0, local_tok_s.view(1)).squeeze(0)
            else:
                logits_s = _finish_logits(self.target_model, h_cur)[0, 0]  # [V_full]
                probs_s = torch.softmax(logits_s.float(), dim=-1)
                max_prob_s, next_tok_s = probs_s.max(dim=-1)
            out_draft_ids[s].copy_(next_tok_s)
            out_draft_probs[s].copy_(max_prob_s)
            tok_cur = next_tok_s.view(1, 1)
        out_h_last.copy_(h_cur)

    @torch.inference_mode()
    def draft_k_eager(
        self,
        h_cur: torch.Tensor,
        anchor_tok: int,
        k: int,
        *,
        temperature: float = 0.0,
        start_out_pos: int = 0,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
        return_hiddens: bool = False,
    ) -> tuple[list[int], list[float]] | tuple[list[int], list[float], list[torch.Tensor]]:
        """Eager static-KV `k`-step rollout (works on CPU & GPU; supports `T=0` and Coupled Gumbel `T>0`).

        Does NOT mutate `self.cache_len` (temporary draft KV entries at `cache_len .. cache_len + k - 1`
        are overwritten cleanly on the next `sync_target_prefix`).
        """
        if k <= 0:
            return ([], [], []) if return_hiddens else ([], [])
        if self.cache_len + k > self.max_seq_len:
            raise ValueError(
                f"Draft rollout overflow: cache_len={self.cache_len} + k={k} > max_seq_len={self.max_seq_len}"
            )
        h_t = h_cur.to(device=self.device, dtype=self.dtype)
        if h_t.ndim == 1:
            h_t = h_t.view(1, 1, -1)
        elif h_t.ndim == 2:
            h_t = h_t.unsqueeze(0)
        tok_t = torch.tensor([[int(anchor_tok)]], dtype=torch.long, device=self.device)
        base_pos = torch.tensor([self.cache_len], dtype=torch.long, device=self.device)

        draft_ids: list[int] = []
        draft_probs: list[float] = []
        h_outs: list[torch.Tensor] = []

        cos_tbl, sin_tbl = self._rope_tables()
        use_mask = self.device.type != "cuda"
        for s in range(k):
            pos_s = base_pos + s
            cos_s = cos_tbl.index_select(0, pos_s)
            sin_s = sin_tbl.index_select(0, pos_s)
            attn_mask_s = (self.pos_arange <= pos_s).view(1, 1, 1, self.max_seq_len) if use_mask else None

            tok_emb = self.target_model.embed(tok_t)
            x = self.head.fuse_inputs(h_t, tok_emb)
            for li, layer in enumerate(self.head.layers):
                x = layer.forward_static_kv_step(
                    x, cos_s, sin_s, pos_s, self.k_cache[li], self.v_cache[li], attn_mask_s
                )
            h_t = x
            if return_hiddens:
                h_outs.append(h_t[0, 0].detach().clone())
            if self.readout is not None:
                logits_s = self.readout.forward_shortlist(h_t)[0, 0]  # [V_draft]
                probs_s = torch.softmax(logits_s.float(), dim=-1)
                if temperature <= 0.0:
                    local_idx = int(logits_s.argmax(dim=-1).item())
                else:
                    # Coupled Position-Fixed Gumbel-Max: slice the EXACT target position-fixed Gumbel vector!
                    rng = np.random.default_rng(int(seed) + int(start_out_pos + s) * 1000003)
                    u = rng.uniform(1e-12, 1.0 - 1e-12, size=self.readout.vocab_size_full)
                    g_short = -np.log(-np.log(u[self.readout.draft_vocab_ids_np]))
                    logits_np = logits_s.detach().float().cpu().numpy()
                    local_idx = int(np.argmax(logits_np / float(temperature) + g_short))
                nxt = int(self.readout.draft_vocab_ids_np[local_idx])
                nxt_prob = float(probs_s[local_idx].item())
            else:
                logits_s = _finish_logits(self.target_model, h_t)[0, 0]
                probs_s = torch.softmax(logits_s.float(), dim=-1)
                if temperature <= 0.0:
                    nxt = int(logits_s.argmax(dim=-1).item())
                else:
                    # Coupled Position-Fixed Gumbel-Max matching target verification `out_pos`!
                    nxt = position_fixed_gumbel_sample(
                        logits_s,
                        out_pos=start_out_pos + s,
                        temperature=temperature,
                        seed=seed,
                    )
                nxt_prob = float(probs_s[nxt].item())
            draft_ids.append(nxt)
            draft_probs.append(nxt_prob)
            tok_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)

        if return_hiddens:
            return draft_ids, draft_probs, h_outs
        return draft_ids, draft_probs

    @torch.inference_mode()
    def capture_draft_graph(self, k: int, *, warmup: int = 5) -> dict[str, Any]:
        """Capture the entire `k`-step greedy draft rollout into a SINGLE FULL CUDA Graph."""
        k = int(k)
        if not 1 <= k < self.max_seq_len:
            raise ValueError(f"Capture k={k} must satisfy 1 <= k < max_seq_len={self.max_seq_len}")
        if self.device.type != "cuda":
            raise RuntimeError("capture_draft_graph requires a CUDA device")
        if k in self._graphs:
            return self._graphs[k]

        cg_h_in = torch.zeros((1, 1, self.head.model_dim), dtype=self.dtype, device=self.device)
        cg_tok_in = torch.ones((1, 1), dtype=torch.long, device=self.device)
        cg_base_pos = torch.tensor([min(16, self.max_seq_len - k - 1)], dtype=torch.long, device=self.device)
        cg_draft_ids = torch.zeros((k,), dtype=torch.long, device=self.device)
        cg_draft_probs = torch.zeros((k,), dtype=torch.float32, device=self.device)
        cg_h_last = torch.zeros((1, 1, self.head.model_dim), dtype=self.dtype, device=self.device)

        # Capture can be requested lazily while a live accepted prefix already
        # occupies these slots. Restoring cache_len alone does NOT restore KV.
        # Save the actual touched rows and restore them even if capture fails.
        saved_len = self.cache_len
        capture_start = min(16, self.max_seq_len - k - 1)
        capture_end = capture_start + k
        saved_k = self.k_cache[:, :, :, capture_start:capture_end, :].clone()
        saved_v = self.v_cache[:, :, :, capture_start:capture_end, :].clone()
        stream = None
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    self._run_k_steps_static_graph_body(
                        cg_h_in, cg_tok_in, cg_base_pos, k, cg_draft_ids, cg_draft_probs, cg_h_last
                    )
            torch.cuda.current_stream(device=self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_k_steps_static_graph_body(
                    cg_h_in, cg_tok_in, cg_base_pos, k, cg_draft_ids, cg_draft_probs, cg_h_last
                )
            torch.cuda.synchronize(self.device)
        finally:
            # A Python failure during warmup can occur after kernels were
            # queued on the side stream; restore only after those writes finish.
            if stream is not None:
                torch.cuda.current_stream(device=self.device).wait_stream(stream)
            self.k_cache[:, :, :, capture_start:capture_end, :].copy_(saved_k)
            self.v_cache[:, :, :, capture_start:capture_end, :].copy_(saved_v)
            self.cache_len = saved_len

        entry = {
            "k": k,
            "graph": graph,
            "h_in": cg_h_in,
            "tok_in": cg_tok_in,
            "base_pos": cg_base_pos,
            "draft_ids": cg_draft_ids,
            "draft_probs": cg_draft_probs,
            "h_last": cg_h_last,
        }
        self._graphs[k] = entry
        return entry

    @torch.inference_mode()
    def draft_k_cudagraph(
        self,
        h_cur: torch.Tensor,
        anchor_tok: int,
        k: int,
    ) -> tuple[list[int], list[float]]:
        """Execute greedy `k`-step rollout via captured FULL CUDA Graph (falls back to eager on CPU)."""
        if self.device.type != "cuda":
            return self.draft_k_eager(h_cur, anchor_tok, k, temperature=0.0)
        if k <= 0:
            return [], []
        if self.cache_len + k > self.max_seq_len:
            raise ValueError(
                f"Draft rollout overflow: cache_len={self.cache_len} + k={k} > max_seq_len={self.max_seq_len}"
            )
        entry = self.capture_draft_graph(k)
        h_t = h_cur.to(device=self.device, dtype=self.dtype)
        if h_t.ndim == 1:
            h_t = h_t.view(1, 1, -1)
        elif h_t.ndim == 2:
            h_t = h_t.unsqueeze(0)
        entry["h_in"].copy_(h_t)
        entry["tok_in"].fill_(int(anchor_tok))
        entry["base_pos"].fill_(int(self.cache_len))
        entry["graph"].replay()
        return (
            [int(x) for x in entry["draft_ids"].detach().cpu().tolist()],
            [float(x) for x in entry["draft_probs"].detach().cpu().tolist()],
        )

    @torch.inference_mode()
    def benchmark_cudagraph_latency(
        self,
        k: int,
        *,
        prefix_len: int = 128,
        warmup: int = 10,
        repeats: int = 30,
        flush_mib: int = 256,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
    ) -> dict[str, Any]:
        """Benchmark exact CUDA-Graph `draft_k` latency (warm + 256 MiB Cold-L2) with component breakdown."""
        k = int(k)
        if self.device.type != "cuda":
            # CPU timing fallback for unit tests
            self.reset_kv(clear_buffers=True)
            h_dummy = torch.randn((1, 1, self.head.model_dim), dtype=self.dtype, device=self.device)
            t0 = time.perf_counter()
            self.draft_k_eager(h_dummy, 1, k)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "k": k,
                "device": str(self.device),
                "cudagraph_captured": False,
                "warm": {
                    "total_draft_ms": dt_ms,
                    "draft_layers_ms": dt_ms * 0.5,
                    "frozen_lm_head_ms": dt_ms * 0.5,
                },
                "cold_l2": {
                    "total_draft_ms": dt_ms,
                    "draft_layers_ms": dt_ms * 0.5,
                    "frozen_lm_head_ms": dt_ms * 0.5,
                },
            }

        from ..benchmark import capture, time_graphs

        self.reset_kv(clear_buffers=True)
        # Populate realistic prefix KV cache of length `prefix_len`
        p_len = min(int(prefix_len), self.max_seq_len - k - 2)
        h_pref = torch.randn((1, p_len, self.head.model_dim), dtype=self.dtype, device=self.device)
        tok_pref = torch.randint(1, 100, (1, p_len), dtype=torch.long, device=self.device)
        self.sync_target_prefix(h_pref, tok_pref, start_pos=0)

        # Verify CUDA-Graph vs eager parity before timing
        h_test = torch.randn((1, 1, self.head.model_dim), dtype=self.dtype, device=self.device)
        eager_ids, eager_probs = self.draft_k_eager(h_test, 5, k)
        cg_ids, cg_probs = self.draft_k_cudagraph(h_test, 5, k)
        cg_parity_exact = (eager_ids == cg_ids)
        cg_prob_max_diff = float(max((abs(a - b) for a, b in zip(eager_probs, cg_probs)), default=0.0))

        # 1. Full k-step graph
        full_entry = self.capture_draft_graph(k)
        full_entry["h_in"].copy_(h_test)
        full_entry["tok_in"].fill_(5)
        full_entry["base_pos"].fill_(p_len)

        # 2. Draft layers ONLY (k steps, zero _finish_forward)
        h_buf_l = h_test.clone()
        tok_buf_l = torch.tensor([[5]], dtype=torch.long, device=self.device)
        pos_buf_l = torch.tensor([p_len], dtype=torch.long, device=self.device)

        cos_tbl_l, sin_tbl_l = self._rope_tables()

        def _layers_only_fn():
            h_c = h_buf_l
            for s in range(k):
                pos_s = pos_buf_l + s
                cos_s = cos_tbl_l.index_select(0, pos_s)
                sin_s = sin_tbl_l.index_select(0, pos_s)
                tok_emb = self.target_model.embed(tok_buf_l)
                x = self.head.fuse_inputs(h_c, tok_emb)
                for li, layer in enumerate(self.head.layers):
                    x = layer.forward_static_kv_step(
                        x, cos_s, sin_s, pos_s, self.k_cache[li], self.v_cache[li], None
                    )
                h_c = x
            return h_c

        g_layers, keep_l = capture(_layers_only_fn, warmup=warmup)

        # 3. Frozen LM head ONLY (k calls to shortlist or full _finish_forward + softmax/max)
        h_buf_lm = h_test.clone()
        ids_buf_lm = torch.zeros((k,), dtype=torch.long, device=self.device)
        probs_buf_lm = torch.zeros((k,), dtype=torch.float32, device=self.device)

        def _lm_head_only_fn():
            for s in range(k):
                if self.readout is not None:
                    logits_s = self.readout.forward_shortlist(h_buf_lm)[0, 0]
                    probs_s = torch.softmax(logits_s.float(), dim=-1)
                    mp, local_nt = probs_s.max(dim=-1)
                    nt = self.readout.draft_vocab_ids.index_select(0, local_nt.view(1)).squeeze(0)
                else:
                    logits_s = _finish_logits(self.target_model, h_buf_lm)[0, 0]
                    probs_s = torch.softmax(logits_s.float(), dim=-1)
                    mp, nt = probs_s.max(dim=-1)
                ids_buf_lm[s].copy_(nt)
                probs_buf_lm[s].copy_(mp)
            return ids_buf_lm

        g_lm, keep_lm = capture(_lm_head_only_fn, warmup=warmup)

        graphs = {
            "total": full_entry["graph"],
            "layers": g_layers,
            "lm_head": g_lm,
        }
        warm_raw = time_graphs(graphs, repeats=repeats, seed=seed, cold=False)
        cold_raw = time_graphs(graphs, repeats=repeats, seed=seed + 1, cold=True, flush_mib=flush_mib)

        del g_layers, keep_l, g_lm, keep_lm
        self.reset_kv()

        def _fmt(raw: dict[str, Any]) -> dict[str, Any]:
            return {
                "total_draft_ms": float(raw["total"]["median"] / 1000.0),
                "total_draft_iqr_ms": float(raw["total"]["iqr"] / 1000.0),
                "draft_layers_ms": float(raw["layers"]["median"] / 1000.0),
                "frozen_lm_head_ms": float(raw["lm_head"]["median"] / 1000.0),
                "per_draft_token_ms": float(raw["total"]["median"] / (1000.0 * max(1, k))),
            }

        return {
            "k": k,
            "prefix_len": p_len,
            "flush_mib": int(flush_mib),
            "cudagraph_captured": True,
            "fast_inference_enabled": bool(self.head.is_fast_inference_enabled),
            "cudagraph_parity_exact": bool(cg_parity_exact),
            "cudagraph_prob_max_diff": cg_prob_max_diff,
            "warm": _fmt(warm_raw),
            "cold_l2": _fmt(cold_raw),
        }


# ---------------------------------------------------------------------------
# 4. Zero-Training Prompt-Lookup / Suffix N-gram Drafter
# ---------------------------------------------------------------------------


class NgramSuffixDrafter:
    """Zero-training prompt-lookup / suffix n-gram drafter (CPU lookup < 0.1 ms/step).

    Searches the longest matching suffix `n` from `max_n` down to `min_n` inside
    `history_tokens = [prompt_tokens + committed_tokens]`, prefers the MOST RECENT match
    in the history, extracts up to `k` continuation tokens (padding unfilled slots with `-1`),
    and outputs empirical confidence `draft_probs` calibrated by match length `n` and hit count.
    """

    def __init__(self, *, max_n: int = 5, min_n: int = 2, k: int = 7, pad_id: int = -1) -> None:
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"Invalid n-gram range: min_n={min_n}, max_n={max_n}")
        self.max_n = int(max_n)
        self.min_n = int(min_n)
        self.k = int(k)
        self.pad_id = int(pad_id)

    def draft(
        self,
        history_tokens: Sequence[int],
        *,
        k: int | None = None,
    ) -> tuple[list[int], list[float], dict[str, Any]]:
        t0_ns = time.perf_counter_ns()
        k_req = self.k if k is None else int(k)
        seq = list(history_tokens)
        seq_len = len(seq)

        best_pos = -1
        matched_n = 0
        hit_count = 0

        if k_req > 0 and seq_len > self.min_n:
            upper_n = min(self.max_n, seq_len - 1)
            for n in range(upper_n, self.min_n - 1, -1):
                suffix = seq[seq_len - n :]
                # Search from most recent valid start position backwards so first hit is most recent!
                # A match at `pos` must satisfy `pos + n < seq_len` so at least 1 continuation token exists.
                last_valid_start = seq_len - n - 1
                hits_this_n = 0
                recent_pos = -1
                s0 = suffix[0]
                for pos in range(last_valid_start, -1, -1):
                    if seq[pos] == s0 and seq[pos : pos + n] == suffix:
                        if recent_pos == -1:
                            recent_pos = pos
                        hits_this_n += 1
                if recent_pos != -1:
                    best_pos = recent_pos
                    matched_n = n
                    hit_count = hits_this_n
                    break

        if best_pos != -1:
            cont_start = best_pos + matched_n
            cont_end = min(cont_start + k_req, seq_len)
            valid_drafts = [int(x) for x in seq[cont_start:cont_end]]
            actual_k = len(valid_drafts)
            base_conf = min(0.95, 0.35 + 0.12 * matched_n + 0.05 * min(hit_count, 5))
            probs = [float(base_conf * (0.92**j)) for j in range(actual_k)]
            draft_ids = valid_drafts + [self.pad_id] * (k_req - actual_k)
            draft_probs = probs + [0.0] * (k_req - actual_k)
        else:
            valid_drafts = []
            actual_k = 0
            draft_ids = [self.pad_id] * k_req
            draft_probs = [0.0] * k_req

        lookup_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        stats = {
            "actual_k": actual_k,
            "requested_k": k_req,
            "matched_n": matched_n,
            "hit_count": hit_count,
            "match_pos": best_pos,
            "valid_draft_ids": valid_drafts,
            "lookup_us": float(lookup_us),
        }
        return draft_ids, draft_probs, stats


# ---------------------------------------------------------------------------
# 5. Strict Zero-Leakage Distillation Dataset & Cryptographic Audit
# ---------------------------------------------------------------------------


_BOILERPLATE_TAIL_RE = re.compile(
    r"(?:\s*(?:show your work\.?|solution in python:|solution:|answer:))+\s*$",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase and collapse all whitespace to single spaces."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _clean_words(norm_text: str) -> list[str]:
    words: list[str] = []
    for raw in norm_text.split():
        w = raw.strip(".,;:!?\"'()[]{}`")
        if w:
            words.append(w)
    return words


def word_shingles(norm_text: str, n: int = 8) -> set[str]:
    """Build set of contiguous `n`-word shingles from normalized text."""
    words = _clean_words(norm_text)
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _strip_prompt_boilerplate(norm_text: str) -> str:
    return _BOILERPLATE_TAIL_RE.sub("", norm_text).strip()


def load_all_heldout_prompts(prompts_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load ALL prompts (all 192 rows, both `calib` and `eval`) from `prompts_expanded.jsonl`."""
    src = resolve_prompt_file(prompts_path)
    rows: list[dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = item.get("prompt") or item.get("text")
            if not text or not isinstance(text, str):
                continue
            rows.append(
                {
                    "id": str(item.get("id") or f"heldout-{idx:04d}"),
                    "domain": str(item.get("domain") or item.get("category") or "text"),
                    "text": text,
                    "source": str(item.get("source", "committed")),
                    "source_id": str(item.get("source_id", idx)),
                }
            )
    if not rows:
        raise ValueError(f"No held-out prompts loaded from {src}")
    return rows


def build_zero_leakage_audit(
    train_examples: Sequence[dict[str, Any]],
    heldout_prompts: Sequence[dict[str, Any]],
    sources_meta: dict[str, dict[str, Any]],
    *,
    shingle_n: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter and cryptographically verify ZERO overlap between training examples and held-out prompts.

    Enforces:
      1. Zero forbidden splits (`test`, `test_sft`, `eval`, etc.) in `sources_meta`.
      2. Drops any training example matching any held-out prompt by exact normalized hash,
         ANY `shingle_n`-word (8-word) shingle, OR short-prompt (`4..shingle_n-1` words) core containment.
      3. Deduplicates training examples by normalized text SHA-256.
      4. Independently re-verifies final kept set against all held-out prompts and asserts
         `exact_overlap_count == 0` AND `ngram8_overlap_count == 0`.
    """
    # 1. Verify train-only splits
    for dom, meta in sources_meta.items():
        split_name = str(meta.get("split", "")).lower().strip()
        if split_name in FORBIDDEN_SPLITS or "test" in split_name:
            raise ValueError(
                f"Zero-leakage violation: forbidden split '{split_name}' requested for domain '{dom}'!"
            )

    # 2. Index ALL held-out prompts (exact hashes + 8-word shingles + short-prompt cores)
    heldout_exact_hashes: set[str] = set()
    heldout_shingles: set[str] = set()
    heldout_short_cores: set[str] = set()
    heldout_hash_list: list[str] = []

    for row in heldout_prompts:
        raw_t = row.get("text") or row.get("prompt") or ""
        norm_full = normalize_text(raw_t)
        norm_core = _strip_prompt_boilerplate(norm_full)
        h_full = hashlib.sha256(norm_full.encode("utf-8")).hexdigest()
        heldout_exact_hashes.add(h_full)
        heldout_hash_list.append(h_full)
        if norm_core:
            heldout_exact_hashes.add(hashlib.sha256(norm_core.encode("utf-8")).hexdigest())
        sh_full = word_shingles(norm_full, n=shingle_n)
        sh_core = word_shingles(norm_core, n=shingle_n)
        heldout_shingles.update(sh_full)
        heldout_shingles.update(sh_core)
        core_words = _clean_words(norm_core)
        if 4 <= len(core_words) < shingle_n:
            heldout_short_cores.add(" ".join(core_words))

    heldout_sha256 = hashlib.sha256("\n".join(sorted(heldout_hash_list)).encode("utf-8")).hexdigest()

    # 3. Filter training candidates
    raw_counts_by_domain: dict[str, int] = defaultdict(int)
    dropped_exact_by_domain: dict[str, int] = defaultdict(int)
    dropped_ngram8_by_domain: dict[str, int] = defaultdict(int)
    dropped_short_by_domain: dict[str, int] = defaultdict(int)
    dropped_dup_by_domain: dict[str, int] = defaultdict(int)
    final_counts_by_domain: dict[str, int] = defaultdict(int)

    seen_train_hashes: set[str] = set()
    kept_examples: list[dict[str, Any]] = []

    for ex in train_examples:
        dom = str(ex.get("domain", "unknown"))
        raw_counts_by_domain[dom] += 1
        text_full = str(ex.get("text", ""))
        prompt_only = str(ex.get("prompt", ""))
        norm_t = normalize_text(text_full)
        norm_p = normalize_text(prompt_only) if prompt_only else ""
        if not norm_t:
            continue

        h_t = hashlib.sha256(norm_t.encode("utf-8")).hexdigest()
        h_p = hashlib.sha256(norm_p.encode("utf-8")).hexdigest() if norm_p else ""
        norm_p_core = _strip_prompt_boilerplate(norm_p) if norm_p else ""
        h_pc = hashlib.sha256(norm_p_core.encode("utf-8")).hexdigest() if norm_p_core else ""

        if h_t in heldout_exact_hashes or (h_p and h_p in heldout_exact_hashes) or (h_pc and h_pc in heldout_exact_hashes):
            dropped_exact_by_domain[dom] += 1
            continue

        sh_t = word_shingles(norm_t, n=shingle_n)
        sh_p = word_shingles(norm_p, n=shingle_n) if norm_p else set()
        if (sh_t & heldout_shingles) or (sh_p & heldout_shingles):
            dropped_ngram8_by_domain[dom] += 1
            continue

        if heldout_short_cores:
            clean_joined = " ".join(_clean_words(norm_t))
            if any(sc in clean_joined for sc in heldout_short_cores):
                dropped_short_by_domain[dom] += 1
                continue

        if h_t in seen_train_hashes:
            dropped_dup_by_domain[dom] += 1
            continue
        seen_train_hashes.add(h_t)
        kept_examples.append(dict(ex))
        final_counts_by_domain[dom] += 1

    # 4. Independent post-filter re-verification (hard assertion!)
    exact_overlap_count = 0
    ngram8_overlap_count = 0
    short_overlap_count = 0
    final_hashes: list[str] = []
    for ex in kept_examples:
        norm_t = normalize_text(str(ex.get("text", "")))
        norm_p = normalize_text(str(ex.get("prompt", ""))) if ex.get("prompt") else ""
        h_t = hashlib.sha256(norm_t.encode("utf-8")).hexdigest()
        final_hashes.append(h_t)
        if h_t in heldout_exact_hashes or (norm_p and hashlib.sha256(norm_p.encode("utf-8")).hexdigest() in heldout_exact_hashes):
            exact_overlap_count += 1
        if (word_shingles(norm_t, n=shingle_n) & heldout_shingles) or (
            norm_p and (word_shingles(norm_p, n=shingle_n) & heldout_shingles)
        ):
            ngram8_overlap_count += 1
        if heldout_short_cores:
            clean_joined = " ".join(_clean_words(norm_t))
            if any(sc in clean_joined for sc in heldout_short_cores):
                short_overlap_count += 1

    assert exact_overlap_count == 0, f"Leakage audit FAILED: exact_overlap_count={exact_overlap_count}"
    assert ngram8_overlap_count == 0, f"Leakage audit FAILED: ngram8_overlap_count={ngram8_overlap_count}"
    assert short_overlap_count == 0, f"Leakage audit FAILED: short_overlap_count={short_overlap_count}"

    final_train_sha256 = hashlib.sha256("\n".join(sorted(final_hashes)).encode("utf-8")).hexdigest()

    audit = {
        "zero_leakage_verified": True,
        "shingle_n": int(shingle_n),
        "heldout_prompt_count": len(heldout_prompts),
        "heldout_unique_shingles": len(heldout_shingles),
        "heldout_prompts_sha256": heldout_sha256,
        "final_train_set_sha256": final_train_sha256,
        "sources": sources_meta,
        "raw_count_total": int(sum(raw_counts_by_domain.values())),
        "raw_counts_by_domain": dict(raw_counts_by_domain),
        "dropped_exact_overlap_total": int(sum(dropped_exact_by_domain.values())),
        "dropped_ngram8_overlap_total": int(sum(dropped_ngram8_by_domain.values())),
        "dropped_short_core_overlap_total": int(sum(dropped_short_by_domain.values())),
        "dropped_duplicate_total": int(sum(dropped_dup_by_domain.values())),
        "dropped_by_domain": {
            dom: {
                "exact": int(dropped_exact_by_domain.get(dom, 0)),
                "ngram8": int(dropped_ngram8_by_domain.get(dom, 0)),
                "short_core": int(dropped_short_by_domain.get(dom, 0)),
                "duplicate": int(dropped_dup_by_domain.get(dom, 0)),
            }
            for dom in sorted(raw_counts_by_domain)
        },
        "final_count_total": len(kept_examples),
        "final_counts_by_domain": dict(final_counts_by_domain),
        "exact_overlap_count": int(exact_overlap_count),
        "ngram8_overlap_count": int(ngram8_overlap_count),
        "short_overlap_count": int(short_overlap_count),
    }
    return kept_examples, audit


def select_train_parquet_files(all_files: Sequence[str], domain: str) -> list[str]:
    """Select ONLY train-split parquet shard(s) for `domain` (strictly forbidding test splits!).

    - `math` (`openai/gsm8k`): `main/train-*.parquet`
    - `code` (`google-research-datasets/mbpp`): `full/train-*.parquet`
    - `text` (`HuggingFaceH4/ultrachat_200k`): ONLY the first shard `*train_sft*00000*.parquet` (~69k rows)
    """
    pqs = sorted(
        f
        for f in all_files
        if f.endswith(".parquet") and ("test" not in f.lower()) and ("eval" not in f.lower())
    )
    if domain == "math":
        chosen = [f for f in pqs if "main/train" in f.lower()]
        if not chosen:
            chosen = [f for f in pqs if "train" in f.lower()]
        return chosen
    if domain == "code":
        chosen = [f for f in pqs if "full/train" in f.lower()]
        if not chosen:
            chosen = [f for f in pqs if "train" in f.lower()]
        return chosen
    if domain == "text":
        # Download ONLY shard 00000 of train_sft (~250MB, ~69k rows -> plenty for 400+ rows!)
        chosen = [f for f in pqs if ("train_sft" in f.lower()) and ("00000" in f)]
        if not chosen:
            chosen = [f for f in pqs if "train_sft" in f.lower()]
        if not chosen:
            chosen = [f for f in pqs if "train" in f.lower()]
        return chosen[:1]
    return [f for f in pqs if "train" in f.lower()][:1]


def extract_rows_from_parquet_records(
    records: Sequence[dict[str, Any]],
    *,
    domain: str,
    repo: str,
    split: str,
    revision: str | None,
    limit: int,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Extract normalized training records for `math` / `code` / `text` from raw parquet/dataset dicts."""
    out: list[dict[str, Any]] = []
    for offset, item in enumerate(records):
        idx = start_index + offset
        if domain == "math":
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            if not q or not a:
                continue
            full_text = f"{q}\n{a}"
            prompt_text = f"{q}\nShow your work.\nSolution:"
        elif domain == "code":
            desc = str(item.get("text", "")).strip()
            code = str(item.get("code", "")).strip()
            if not desc or not code:
                continue
            full_text = f"{desc}\n```python\n{code}\n```"
            prompt_text = f"{desc}\n\nSolution in Python:\n"
        else:
            msgs = item.get("messages") or []
            user_msg = None
            asst_msg = None
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                content = str(m.get("content", "")).strip()
                if not content:
                    continue
                if role == "user" and user_msg is None:
                    user_msg = content
                elif role == "assistant" and user_msg is not None and asst_msg is None:
                    asst_msg = content
                    break
            if not user_msg or not asst_msg:
                continue
            full_text = f"{user_msg}\n\n{asst_msg}"
            prompt_text = f"{user_msg}\n\nAnswer:"
        out.append(
            {
                "id": f"train-{domain}-{idx:06d}",
                "domain": domain,
                "text": full_text,
                "prompt": prompt_text,
                "source_repo": repo,
                "source_split": split,
                "source_revision": revision,
            }
        )
        if len(out) >= limit:
            break
    return out


def _read_train_parquet_paths(
    parquet_paths: Sequence[Path],
    *,
    domain: str,
    repo: str,
    split: str,
    revision: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Stream row groups from local parquet shard(s) via `pyarrow.parquet` until `limit` rows are collected."""
    import pyarrow.parquet as pq

    want_cols = (
        ["question", "answer"]
        if domain == "math"
        else ["text", "code"]
        if domain == "code"
        else ["messages"]
    )
    out: list[dict[str, Any]] = []
    global_idx = 0
    for pq_path in parquet_paths:
        pf = pq.ParquetFile(pq_path)
        avail_cols = [c for c in want_cols if c in pf.schema_arrow.names]
        read_cols = avail_cols if avail_cols else None
        for rg_i in range(pf.num_row_groups):
            table = pf.read_row_group(rg_i, columns=read_cols)
            rows_rg = table.to_pylist()
            extracted = extract_rows_from_parquet_records(
                rows_rg,
                domain=domain,
                repo=repo,
                split=split,
                revision=revision,
                limit=limit - len(out),
                start_index=global_idx,
            )
            global_idx += len(rows_rg)
            out.extend(extracted)
            if len(out) >= limit:
                return out
    return out


def _find_cached_train_parquets(domain: str, storage_base: Path) -> list[Path]:
    """Check existing local caches (`$DATASET_DIR/gsm8k`, `$STORAGE_BASE/phase3_distill_data/parquet/`)."""
    cand_dirs: list[Path] = [storage_base / "phase3_distill_data" / "parquet" / domain]
    env_ds = os.environ.get("DATASET_DIR")
    if domain == "math":
        if env_ds:
            cand_dirs.insert(0, Path(env_ds) / "gsm8k")
        cand_dirs.append(storage_base / "datasets" / "gsm8k")
    elif domain == "code":
        if env_ds:
            cand_dirs.insert(0, Path(env_ds) / "mbpp")
        cand_dirs.append(storage_base / "datasets" / "mbpp")
    elif domain == "text":
        if env_ds:
            cand_dirs.insert(0, Path(env_ds) / "ultrachat_200k")
        cand_dirs.append(storage_base / "datasets" / "ultrachat_200k")

    for d in cand_dirs:
        if not d.is_dir():
            continue
        rel_map = {str(p.relative_to(d)): p for p in d.rglob("*.parquet") if p.is_file() and p.stat().st_size > 0}
        if not rel_map:
            continue
        selected_rel = select_train_parquet_files(list(rel_map.keys()), domain)
        if selected_rel:
            return [rel_map[r] for r in selected_rel]
    return []


def _fetch_train_domain_examples(
    domain: str,
    meta: dict[str, Any],
    *,
    limit: int,
    storage_base: Path,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Fetch train-only examples via `huggingface_hub` + `pyarrow.parquet` (zero `datasets` dependency!).

    Falls back to `datasets.load_dataset` ONLY if `pyarrow` is unavailable.
    """
    repo = meta["repo"]
    config = meta.get("config")
    split = meta["split"]
    revision = meta.get("revision")
    if str(split).lower() in FORBIDDEN_SPLITS or "test" in str(split).lower():
        raise ValueError(f"Refusing to load non-train split {split} from {repo}")

    has_pyarrow = True
    try:
        import pyarrow.parquet as _pq  # noqa: F401
    except ImportError:
        has_pyarrow = False

    if has_pyarrow:
        # 1. Reuse already-cached local train parquet shard(s) if available
        cached_pqs = _find_cached_train_parquets(domain, storage_base)
        if cached_pqs:
            print(
                f"[phase3-data] Reading cached train parquet(s) for domain={domain}: {[str(p) for p in cached_pqs]}",
                flush=True,
            )
            rows = _read_train_parquet_paths(
                cached_pqs, domain=domain, repo=repo, split=split, revision=revision, limit=limit
            )
            if rows:
                return rows

        # 2. Download ONLY the needed train-split parquet shard(s) via huggingface_hub (from HF_ENDPOINT)
        from huggingface_hub import HfApi, hf_hub_download

        pq_cache_dir = storage_base / "phase3_distill_data" / "parquet" / domain
        pq_cache_dir.mkdir(parents=True, exist_ok=True)
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                api = HfApi()
                revs_to_try = [r for r in (revision, "refs/convert/parquet", "main") if r]
                chosen_rev: str | None = None
                chosen_files: list[str] = []
                for rev in revs_to_try:
                    try:
                        all_files = api.list_repo_files(repo_id=repo, repo_type="dataset", revision=rev)
                        cand = select_train_parquet_files(all_files, domain)
                        if cand:
                            chosen_rev = rev
                            chosen_files = cand
                            break
                    except Exception as rev_exc:
                        last_exc = rev_exc
                        continue
                if not chosen_files or chosen_rev is None:
                    raise RuntimeError(f"No train parquet shards found for {repo} (revs tried: {revs_to_try})")

                local_paths: list[Path] = []
                for rel_file in chosen_files:
                    print(
                        f"[phase3-data] Downloading {repo}@{chosen_rev}:{rel_file} -> {pq_cache_dir} "
                        f"(HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')})",
                        flush=True,
                    )
                    dl_path = hf_hub_download(
                        repo_id=repo,
                        filename=rel_file,
                        repo_type="dataset",
                        revision=chosen_rev,
                        local_dir=str(pq_cache_dir),
                    )
                    local_paths.append(Path(dl_path))

                rows = _read_train_parquet_paths(
                    local_paths, domain=domain, repo=repo, split=split, revision=chosen_rev, limit=limit
                )
                if rows:
                    return rows
            except Exception as exc:
                last_exc = exc
                print(
                    f"[phase3-data] parquet attempt {attempt + 1}/{max_retries} ({repo} split={split}) failed: {exc}",
                    flush=True,
                )
                time.sleep(min(15.0, 2.0 * (attempt + 1)))

        raise RuntimeError(
            f"Failed to load train parquet dataset {repo} ({split}) after {max_retries} retries: {last_exc}"
        )

    # Fallback ONLY when pyarrow is unavailable
    from datasets import load_dataset

    last_exc = None
    for attempt in range(max_retries):
        for streaming in (True, False):
            try:
                ds = load_dataset(
                    repo,
                    config,
                    split=split,
                    revision=revision,
                    streaming=streaming,
                )
                collected: list[dict[str, Any]] = []
                for item in ds:
                    collected.append(item)
                    if len(collected) >= limit * 2:
                        break
                rows = extract_rows_from_parquet_records(
                    collected, domain=domain, repo=repo, split=split, revision=revision, limit=limit
                )
                if rows:
                    return rows
            except Exception as exc:
                last_exc = exc
                print(
                    f"[phase3-data] datasets fallback attempt {attempt + 1}/{max_retries} ({repo} split={split}) failed: {exc}",
                    flush=True,
                )
        time.sleep(min(15.0, 2.0 * (attempt + 1)))

    raise RuntimeError(f"Failed to load train dataset {repo} ({split}) after {max_retries} retries: {last_exc}")


def prepare_zero_leakage_distill_corpus(
    *,
    prompts_path: str | Path | None,
    storage_base: Path,
    target_prefill_per_domain: int = 400,
    target_onpolicy_per_domain: int = 80,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load/cache train-only corpus across math/code/text and enforce cryptographic zero-leakage audit.

    Returns `(prefill_examples, onpolicy_examples, zero_leakage_audit)`.
    """
    heldout_prompts = load_all_heldout_prompts(prompts_path)
    data_dir = storage_base / "phase3_distill_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file = data_dir / f"train_raw_p{target_prefill_per_domain}_o{target_onpolicy_per_domain}.jsonl"

    # Fetch extra headroom per domain so after leakage/dup filtering and MBPP's 374-row ceiling
    # we still top up cleanly to full `3 * target_prefill_per_domain` and `3 * target_onpolicy_per_domain`!
    want_raw_default = int(target_prefill_per_domain + target_onpolicy_per_domain + 200)
    want_raw_topup = int(math.ceil(1.6 * target_prefill_per_domain) + target_onpolicy_per_domain + 300)
    raw_examples: list[dict[str, Any]] = []
    sources_used: dict[str, dict[str, Any]] = {}

    if cache_file.exists() and cache_file.stat().st_size > 0:
        print(f"[phase3-data] Reusing cached train-only corpus: {cache_file}", flush=True)
        with cache_file.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    raw_examples.append(json.loads(line))
        for dom, meta in DISTILL_TRAIN_SOURCES.items():
            if any(ex.get("domain") == dom for ex in raw_examples):
                sources_used[dom] = dict(meta)
    else:
        failed_domains: dict[str, str] = {}
        for dom, meta in DISTILL_TRAIN_SOURCES.items():
            dom_limit = want_raw_topup if dom in ("math", "text") else want_raw_default
            try:
                rows = _fetch_train_domain_examples(
                    dom, meta, limit=dom_limit, storage_base=storage_base
                )
                raw_examples.extend(rows)
                sources_used[dom] = dict(meta)
                print(
                    f"[phase3-data] Loaded {len(rows)} train-only rows for domain={dom} ({meta['repo']}:{meta['split']})",
                    flush=True,
                )
            except Exception as exc:
                failed_domains[dom] = str(exc)
                print(f"[phase3-data] WARNING: domain={dom} unavailable ({exc})", flush=True)

        if len(sources_used) < 2:
            raise RuntimeError(
                f"Insufficient distillation domains loaded ({list(sources_used.keys())}); failures={failed_domains}"
            )
        tmp_path = cache_file.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fp:
            for ex in raw_examples:
                fp.write(json.dumps(ex, ensure_ascii=False) + "\n")
        tmp_path.replace(cache_file)

    kept_examples, audit = build_zero_leakage_audit(
        raw_examples,
        heldout_prompts,
        sources_used,
        shingle_n=8,
    )

    # Deterministic balanced selection of prefill & on-policy subsets from leak-free kept_examples
    rng = np.random.default_rng(int(seed))
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in kept_examples:
        by_dom[ex["domain"]].append(ex)

    prefill_examples: list[dict[str, Any]] = []
    onpolicy_examples: list[dict[str, Any]] = []
    leftover_pool: list[dict[str, Any]] = []

    target_prefill_total = int(target_prefill_per_domain * 3)
    target_onpolicy_total = int(target_onpolicy_per_domain * 3)

    for dom in ("math", "code", "text"):
        dom_rows = list(by_dom.get(dom, []))
        if not dom_rows:
            continue
        perm = rng.permutation(len(dom_rows))
        dom_rows = [dom_rows[int(i)] for i in perm]
        n_pref = min(target_prefill_per_domain, len(dom_rows))
        prefill_examples.extend(dom_rows[:n_pref])
        # Use disjoint examples for on-policy prompts when available; if MBPP train has 374 rows
        # total, take the first `target_onpolicy_per_domain` prompts from `dom_rows` cleanly (their
        # prompt-only prefix is still 100% leak-free train split!).
        rem_rows = dom_rows[n_pref:]
        if len(rem_rows) >= target_onpolicy_per_domain:
            onpolicy_examples.extend(rem_rows[:target_onpolicy_per_domain])
            leftover_pool.extend(rem_rows[target_onpolicy_per_domain:])
        else:
            onpolicy_examples.extend(rem_rows)
            need = target_onpolicy_per_domain - len(rem_rows)
            onpolicy_examples.extend(dom_rows[: min(need, len(dom_rows))])

    # Top up prefill_examples and onpolicy_examples to target totals using remaining leak-free train rows
    if leftover_pool:
        perm_lo = rng.permutation(len(leftover_pool))
        cursor_lo = 0
        if len(prefill_examples) < target_prefill_total:
            take_p = min(target_prefill_total - len(prefill_examples), len(perm_lo) - cursor_lo)
            for idx in perm_lo[cursor_lo : cursor_lo + take_p]:
                prefill_examples.append(leftover_pool[int(idx)])
            cursor_lo += take_p
        if len(onpolicy_examples) < target_onpolicy_total and cursor_lo < len(perm_lo):
            take_o = min(target_onpolicy_total - len(onpolicy_examples), len(perm_lo) - cursor_lo)
            for idx in perm_lo[cursor_lo : cursor_lo + take_o]:
                onpolicy_examples.append(leftover_pool[int(idx)])

    if len(onpolicy_examples) > target_onpolicy_total:
        onpolicy_examples = onpolicy_examples[:target_onpolicy_total]

    audit["selected_prefill_count"] = len(prefill_examples)
    audit["selected_onpolicy_count"] = len(onpolicy_examples)
    audit["selected_prefill_by_domain"] = {
        d: sum(1 for x in prefill_examples if x["domain"] == d) for d in ("math", "code", "text")
    }
    audit["selected_onpolicy_by_domain"] = {
        d: sum(1 for x in onpolicy_examples if x["domain"] == d) for d in ("math", "code", "text")
    }
    return prefill_examples, onpolicy_examples, audit


# ---------------------------------------------------------------------------
# 6. Fast Batched Teacher Trajectory Collector & Exact Verification Engine
# ---------------------------------------------------------------------------


class IFMTeacherAndVerifyEngine(FastIFMPhase2Engine):
    """Extends `FastIFMPhase2Engine` with post-Coda `h_final` tapping and fast batched teacher collection."""

    def _run_layer_visit_teacher(
        self,
        v_idx: int,
        layer_id: int,
        hidden: torch.Tensor,
        freqs_cis: Any,
        caches: list[tuple[Any, Any, int]] | None,
        *,
        use_grouped_gemm_prefill: bool = False,
    ) -> torch.Tensor:
        layer = self.model.layers[layer_id]
        cur_cache = caches[v_idx] if caches is not None else (None, None, 0)
        y, new_cache = layer.attention(hidden, freqs_cis, None, False, True, cur_cache)
        if caches is not None:
            caches[v_idx] = new_cache

        moe = layer.moe
        residual = y
        bsz, slen, dim = y.shape
        x = moe.norm(y)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()

        from ..phase1.ifm_phase1 import _ifm_route_with_stats

        idx, weights, _ent, _mar = _ifm_route_with_stats(x_2d, self.rparams[layer_id])
        n_tok = int(x_2d.shape[0])
        if use_grouped_gemm_prefill and x_2d.is_cuda and n_tok > self.moe_chunk_size:
            # Fast offline prefill path (single expert-weight read across large n_tok!)
            tok_ids = (
                torch.arange(n_tok, device=x_2d.device)
                .unsqueeze(1)
                .expand(n_tok, self.k_experts)
                .reshape(-1)
            )
            e_flat = idx.reshape(-1)
            w_flat = weights.reshape(-1).to(x_2d.dtype)
            order = torch.argsort(e_flat, stable=False)
            tok_s = tok_ids.index_select(0, order)
            exp_s = e_flat.index_select(0, order)
            w_s = w_flat.index_select(0, order)
            gs = torch.bincount(exp_s, minlength=self.num_experts).tolist()
            y_perm = moe.experts(x_2d.index_select(0, tok_s), gs)
            y2 = torch.zeros_like(x_2d).index_add_(0, tok_s, y_perm * w_s.unsqueeze(-1)).reshape(bsz, slen, dim)
        else:
            y2 = self._run_moe_sync_free(layer_id, x_2d, idx, weights).reshape(bsz, slen, dim)

        out_moe = y1 + y2 if y1 is not None else y2
        return moe.residual(out_moe, residual, c=out_moe)

    def _forward_backbone_batch(
        self,
        tokens: torch.Tensor,
        *,
        cache_len: int,
        caches: list[tuple[Any, Any, int]] | None,
        use_grouped_gemm_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run all logical visits for `[B, L]` tokens, returning `(h_final [B, L, D], logits [B, L, V])`."""
        model = self.model
        _, seq_len = tokens.shape
        hidden = model.embed(tokens)
        freqs_cis = (
            None
            if model.rope is None
            else model.rope.get_freqs_cis(cache_len, cache_len + seq_len, hidden.device)
        )

        if self.arch == "transformer":
            input_embeddings = hidden
            dense_prelude_embeddings = None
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
                hidden = self._run_layer_visit_teacher(
                    v_idx,
                    layer_id,
                    hidden,
                    freqs_cis,
                    caches,
                    use_grouped_gemm_prefill=use_grouped_gemm_prefill,
                )
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden
        else:
            v_idx = 0
            for layer_id in range(model.loop_start_layer):
                hidden = self._run_layer_visit_teacher(
                    v_idx,
                    layer_id,
                    hidden,
                    freqs_cis,
                    caches,
                    use_grouped_gemm_prefill=use_grouped_gemm_prefill,
                )
                v_idx += 1
            input_embeds = model._recurrence_input(hidden)
            state = model.initialize_recurrent_state(input_embeds, cache_len=cache_len)
            for _r_idx in range(model.loop_times):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_embeds)
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_layer_visit_teacher(
                        v_idx,
                        layer_id,
                        state,
                        freqs_cis,
                        caches,
                        use_grouped_gemm_prefill=use_grouped_gemm_prefill,
                    )
                    v_idx += 1
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_layer_visit_teacher(
                    v_idx,
                    layer_id,
                    hidden,
                    freqs_cis,
                    caches,
                    use_grouped_gemm_prefill=use_grouped_gemm_prefill,
                )
                v_idx += 1

        logits = _finish_logits(model, hidden)
        return hidden, logits

    @torch.inference_mode()
    def forward_full_with_hidden(self, token_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        """Exact `B=1` incremental step advancing `self.visit_caches` and returning `(logits, h_final)`."""
        tokens = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        cache_len = self.cache_len
        h_final, logits = self._forward_backbone_batch(
            tokens,
            cache_len=cache_len,
            caches=self.visit_caches,
            use_grouped_gemm_prefill=False,
        )
        self.cache_len = cache_len + int(tokens.shape[1])
        return {
            "logits": logits[0],      # [seq_len, V]
            "h_final": h_final[0],    # [seq_len, D]
        }

    @torch.inference_mode()
    def prefill_batch_hidden(
        self,
        batch_token_ids: Sequence[Sequence[int]],
        *,
        pad_id: int = 0,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Right-padded causal batched prefill extracting exact `(token_ids [L_i], h_final [L_i, D])` on CPU.

        Because attention is strictly causal, right-padding NEVER contaminates positions `0 .. L_i - 1`.
        """
        if not batch_token_ids:
            return []
        lengths = [len(seq) for seq in batch_token_ids]
        max_len = max(lengths)
        bsz = len(batch_token_ids)
        tokens = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=self.device)
        for i, seq in enumerate(batch_token_ids):
            tokens[i, : len(seq)] = torch.tensor(list(seq), dtype=torch.long, device=self.device)

        h_final, _logits = self._forward_backbone_batch(
            tokens,
            cache_len=0,
            caches=None,  # Pure prefill: discard per-layer KV immediately to save VRAM!
            use_grouped_gemm_prefill=True,
        )
        store_dtype = torch.bfloat16 if h_final.is_cuda else h_final.dtype
        results: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, seq_len in enumerate(lengths):
            results.append(
                (
                    tokens[i, :seq_len].detach().cpu().to(torch.int32),
                    h_final[i, :seq_len].detach().to(store_dtype).cpu(),
                )
            )
        return results

    @torch.inference_mode()
    def generate_onpolicy_batch(
        self,
        batch_prompt_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 96,
        eos_id: int | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Equal-length batched greedy AR self-generation collecting `(token_ids, h_final)` trajectories.

        Requires all prompts in `batch_prompt_ids` to share the exact same length `L_p` (zero padding
        in KV cache, guaranteeing 100% parity with `B=1` generation!).
        """
        if not batch_prompt_ids:
            return []
        prompt_len = len(batch_prompt_ids[0])
        if any(len(p) != prompt_len for p in batch_prompt_ids):
            raise ValueError("generate_onpolicy_batch requires equal-length prompts (bucket/trim before calling)")
        bsz = len(batch_prompt_ids)
        tokens = torch.tensor([list(p) for p in batch_prompt_ids], dtype=torch.long, device=self.device)
        batch_caches: list[tuple[Any, Any, int]] = [(None, None, 0) for _ in range(self.num_visits)]

        # 1. Batched prefill
        h_pre, logits_pre = self._forward_backbone_batch(
            tokens,
            cache_len=0,
            caches=batch_caches,
            use_grouped_gemm_prefill=True,
        )
        store_dtype = torch.bfloat16 if h_pre.is_cuda else h_pre.dtype
        all_tokens: list[torch.Tensor] = [tokens.detach().cpu().to(torch.int32)]
        all_h: list[torch.Tensor] = [h_pre.detach().to(store_dtype).cpu()]

        next_tok = logits_pre[:, -1, :].argmax(dim=-1)  # [B]
        finished = [False] * bsz
        end_total_len = [prompt_len + max_new_tokens] * bsz
        cur_cache_len = prompt_len

        for step in range(max_new_tokens):
            step_toks = next_tok.detach().cpu().tolist()
            all_tokens.append(next_tok.unsqueeze(1).detach().cpu().to(torch.int32))
            for b in range(bsz):
                if (not finished[b]) and eos_id is not None and int(step_toks[b]) == int(eos_id):
                    finished[b] = True
                    end_total_len[b] = prompt_len + step + 1

            # Feed the generated token to obtain its `h_final` and sample the next token
            h_step, logits_step = self._forward_backbone_batch(
                next_tok.unsqueeze(1),
                cache_len=cur_cache_len,
                caches=batch_caches,
                use_grouped_gemm_prefill=False,
            )
            all_h.append(h_step.detach().to(store_dtype).cpu())
            cur_cache_len += 1
            if all(finished):
                break
            next_tok = logits_step[:, 0, :].argmax(dim=-1)

        del batch_caches
        full_tokens = torch.cat(all_tokens, dim=1)  # [B, L_tot]
        full_h = torch.cat(all_h, dim=1)            # [B, L_tot, D]
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for b in range(bsz):
            L_b = min(int(end_total_len[b]), int(full_tokens.shape[1]))
            out.append((full_tokens[b, :L_b].contiguous(), full_h[b, :L_b].contiguous()))
        return out


@torch.inference_mode()
def verify_batched_collector_parity(
    engine: IFMTeacherAndVerifyEngine,
    sample_prompts: Sequence[Sequence[int]],
    *,
    gen_steps: int = 4,
) -> dict[str, Any]:
    """Verify `prefill_batch_hidden` and `generate_onpolicy_batch` match `B=1` `forward_full_with_hidden`."""
    if len(sample_prompts) < 2:
        raise ValueError("verify_batched_collector_parity requires at least 2 prompts")

    # 1. Right-padded variable-length prefill parity
    batched_pre = engine.prefill_batch_hidden(sample_prompts[:2])
    pre_diffs: list[float] = []
    for i, seq in enumerate(sample_prompts[:2]):
        engine.reset()
        ref = engine.forward_full_with_hidden(seq)
        h_ref = ref["h_final"].float().cpu()
        h_got = batched_pre[i][1].float()
        pre_diffs.append(float((h_ref - h_got).abs().max().item()))

    # 2. Equal-length batched greedy AR parity
    min_len = min(len(p) for p in sample_prompts[:2])
    eq_prompts = [list(p[:min_len]) for p in sample_prompts[:2]]
    batched_gen = engine.generate_onpolicy_batch(eq_prompts, max_new_tokens=gen_steps, eos_id=None)

    gen_token_exact = True
    gen_h_diffs: list[float] = []
    for i, p in enumerate(eq_prompts):
        engine.reset()
        ref_pre = engine.forward_full_with_hidden(p)
        ref_toks = list(p)
        ref_hs = [ref_pre["h_final"].float().cpu()]
        nxt = int(ref_pre["logits"][-1].argmax().item())
        for _ in range(gen_steps):
            ref_toks.append(nxt)
            step_out = engine.forward_full_with_hidden([nxt])
            ref_hs.append(step_out["h_final"].float().cpu())
            nxt = int(step_out["logits"][-1].argmax().item())
        got_toks = [int(x) for x in batched_gen[i][0].tolist()]
        if got_toks != ref_toks:
            gen_token_exact = False
        h_ref_all = torch.cat(ref_hs, dim=0)
        gen_h_diffs.append(float((h_ref_all - batched_gen[i][1].float()).abs().max().item()))

    engine.reset()
    return {
        "prefill_max_abs_diff": float(max(pre_diffs)),
        "onpolicy_token_exact": bool(gen_token_exact),
        "onpolicy_h_max_abs_diff": float(max(gen_h_diffs)),
    }


def _encode_text_for_ifm(tokenizer: Any, text: str, *, max_len: int | None = None) -> list[int]:
    try:
        ids = tokenizer.encode(text, bos=True, eos=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    ids_list = [int(x) for x in ids]
    if max_len is not None and len(ids_list) > max_len:
        ids_list = ids_list[:max_len]
    return ids_list


def collect_or_load_teacher_trajectories(
    engine: IFMTeacherAndVerifyEngine,
    tokenizer: Any,
    prefill_examples: Sequence[dict[str, Any]],
    onpolicy_examples: Sequence[dict[str, Any]],
    *,
    model_kind: str,
    audit_sha256: str,
    storage_base: Path,
    max_seq_len: int = 256,
    prefill_batch_size: int = 8,
    onpolicy_batch_size: int = 16,
    onpolicy_max_new_tokens: int = 96,
    onpolicy_max_prompt_len: int = 128,
    eos_id: int | None = None,
    progress_cb: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect (or load from disk cache) frozen target `(token_ids, h_final)` teacher trajectories."""
    cache_dir = storage_base / "phase3_distill_cache" / model_kind
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = (
        f"trajs_{audit_sha256[:16]}_p{len(prefill_examples)}_o{len(onpolicy_examples)}"
        f"_L{max_seq_len}_new{onpolicy_max_new_tokens}.pt"
    )
    cache_path = cache_dir / cache_key

    if cache_path.exists():
        print(f"[phase3-collect] Loading cached teacher trajectories from {cache_path}", flush=True)
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        trajs = blob["trajectories"]
        meta = dict(blob.get("meta", {}))
        meta["loaded_from_cache"] = True
        meta["cache_path"] = str(cache_path)
        return trajs, meta

    t_start = time.perf_counter()
    # 1. Tokenize prefill sequences
    prefill_toks: list[tuple[str, list[int]]] = []
    for ex in prefill_examples:
        ids = _encode_text_for_ifm(tokenizer, ex["text"], max_len=max_seq_len)
        if len(ids) >= 8:
            prefill_toks.append((str(ex["domain"]), ids))
    # Sort by length to minimize right-padding waste!
    prefill_toks.sort(key=lambda pair: len(pair[1]))

    # 2. Tokenize on-policy prompts and sort by length for equal-length batching (zero KV padding!)
    onpolicy_toks: list[tuple[str, list[int]]] = []
    for ex in onpolicy_examples:
        ids = _encode_text_for_ifm(tokenizer, ex["prompt"], max_len=onpolicy_max_prompt_len)
        if len(ids) >= 8:
            onpolicy_toks.append((str(ex["domain"]), ids))
    onpolicy_toks.sort(key=lambda pair: len(pair[1]))

    # Run startup B=1 parity check on first 2 prefill sequences
    parity = verify_batched_collector_parity(
        engine,
        [prefill_toks[0][1][:24], prefill_toks[1][1][:32]],
        gen_steps=4,
    )
    print(f"[phase3-collect] Batched collector B=1 parity: {parity}", flush=True)

    total_items = len(prefill_toks) + len(onpolicy_toks)
    done_items = 0
    trajectories: list[dict[str, Any]] = []

    # 3. Collect teacher prefills in batches (periodic empty_cache prevents allocator fragmentation OOM)
    t_pre0 = time.perf_counter()
    for batch_i, start in enumerate(range(0, len(prefill_toks), prefill_batch_size)):
        chunk = prefill_toks[start : start + prefill_batch_size]
        res = engine.prefill_batch_hidden([ids for _, ids in chunk])
        for (dom, _), (tok_t, h_t) in zip(chunk, res):
            trajectories.append(
                {
                    "kind": "prefill",
                    "domain": dom,
                    "token_ids": tok_t,
                    "h_final": h_t,
                }
            )
        done_items += len(chunk)
        if engine.device.type == "cuda" and (batch_i + 1) % 128 == 0:
            torch.cuda.empty_cache()
        if progress_cb is not None:
            progress_cb(done_items, total_items)
    t_pre_sec = time.perf_counter() - t_pre0

    # 4. Collect on-policy batched greedy AR generations
    t_onp0 = time.perf_counter()
    for batch_i, start in enumerate(range(0, len(onpolicy_toks), onpolicy_batch_size)):
        chunk = onpolicy_toks[start : start + onpolicy_batch_size]
        # Equalize length within sorted batch to exact min_len (no padding in KV cache -> 100% B=1 exact!)
        batch_min_len = min(len(ids) for _, ids in chunk)
        eq_batch = [ids[:batch_min_len] for _, ids in chunk]
        gen_cap = min(onpolicy_max_new_tokens, max(8, max_seq_len - batch_min_len))
        res = engine.generate_onpolicy_batch(eq_batch, max_new_tokens=gen_cap, eos_id=eos_id)
        for (dom, _), (tok_t, h_t) in zip(chunk, res):
            if int(tok_t.shape[0]) >= 8:
                trajectories.append(
                    {
                        "kind": "onpolicy",
                        "domain": dom,
                        "token_ids": tok_t,
                        "h_final": h_t,
                    }
                )
        done_items += len(chunk)
        if engine.device.type == "cuda" and (batch_i + 1) % 16 == 0:
            torch.cuda.empty_cache()
        if progress_cb is not None:
            progress_cb(done_items, total_items)
    t_onp_sec = time.perf_counter() - t_onp0

    total_tokens = int(sum(int(t["token_ids"].shape[0]) for t in trajectories))
    meta = {
        "loaded_from_cache": False,
        "cache_path": str(cache_path),
        "model_kind": model_kind,
        "audit_sha256": audit_sha256,
        "num_prefill_trajs": int(sum(1 for t in trajectories if t["kind"] == "prefill")),
        "num_onpolicy_trajs": int(sum(1 for t in trajectories if t["kind"] == "onpolicy")),
        "total_trajs": len(trajectories),
        "total_tokens": total_tokens,
        "prefill_collect_sec": float(t_pre_sec),
        "onpolicy_collect_sec": float(t_onp_sec),
        "total_collect_sec": float(time.perf_counter() - t_start),
        "batched_parity": parity,
    }
    tmp_cache = cache_path.with_suffix(".pt.tmp")
    torch.save({"trajectories": trajectories, "meta": meta}, tmp_cache)
    tmp_cache.replace(cache_path)
    return trajectories, meta


# ---------------------------------------------------------------------------
# 7. Multi-Step Unrolled EAGLE Distillation Trainer
# ---------------------------------------------------------------------------


def _collate_trajectory_batch(
    batch: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch of `(token_ids [L_i], h_final [L_i, D])` to `[B, max_L]` + bool `valid_mask`."""
    bsz = len(batch)
    lens = [min(int(item["token_ids"].shape[0]), max_seq_len) for item in batch]
    max_l = max(lens)
    dim = int(batch[0]["h_final"].shape[-1])

    tok_ids = torch.zeros((bsz, max_l), dtype=torch.long)
    h_tgt = torch.zeros((bsz, max_l, dim), dtype=dtype)
    valid = torch.zeros((bsz, max_l), dtype=torch.bool)
    for i, (item, slen) in enumerate(zip(batch, lens)):
        tok_ids[i, :slen] = item["token_ids"][:slen].to(torch.long)
        h_tgt[i, :slen] = item["h_final"][:slen].to(dtype)
        valid[i, :slen] = True

    return (
        tok_ids.to(device, non_blocking=True),
        h_tgt.to(device, non_blocking=True),
        valid.to(device, non_blocking=True),
    )


def compute_unrolled_eagle_loss(
    draft_head: IFMLightweightDraftHead,
    target_model: Any,
    tok_ids: torch.Tensor,
    h_target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    readout: FrozenReadoutWrapper | None = None,
    unroll_steps: int = 3,
    step_weights: Sequence[float] = (1.0, 0.7, 0.5),
    kl_temperature: float = 1.0,
    feat_loss_weight: float = 0.5,
    ce_loss_weight: float = 0.15,
    vocab_chunk_tokens: int = 512,
    use_grad_checkpoint: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact EAGLE-3 multi-step unrolled distillation loss (KL + RMS SmoothL1 + Top-1 CE).

    Target model stays 100% frozen (`requires_grad=False`); gradients flow cleanly through either
    `readout.forward_shortlist(h_hat)` (fast Top-32k frozen LM-head shortlist) or full
    `target_model._finish_forward(h_hat, None, None)` into `draft_head` ONLY!
    When `readout` is provided, positions whose next ground-truth token lies outside the shortlist
    are masked out for hard CE while keeping RMS-normalized `SmoothL1` feature regression on ALL positions.
    """
    bsz, seq_len = tok_ids.shape
    max_steps = min(int(unroll_steps), seq_len - 2)
    if max_steps < 1:
        raise ValueError(f"Sequence length {seq_len} too short for EAGLE unrolling")

    weights = list(step_weights[:max_steps])
    if len(weights) < max_steps:
        weights.extend([weights[-1]] * (max_steps - len(weights)))
    w_norm_denom = float(sum(weights))

    # Frozen target token embeddings (no grad into target embed!)
    with torch.no_grad():
        all_tok_emb = target_model.embed(tok_ids).detach()

    kv_hist_by_layer: list[list[tuple[torch.Tensor, torch.Tensor]]] = [
        [] for _ in range(draft_head.num_layers)
    ]

    total_loss = h_target.new_zeros((), dtype=torch.float32)
    total_kl = 0.0
    total_feat = 0.0
    total_ce = 0.0
    acc_by_step: dict[int, float] = {}

    h_prev_pred: torch.Tensor | None = None
    inv_t = 1.0 / float(kl_temperature)
    t_sq = float(kl_temperature) * float(kl_temperature)

    for m in range(max_steps):
        l_m = seq_len - 1 - m
        tok_emb_m = all_tok_emb[:, m + 1 : m + 1 + l_m, :]
        h_tgt_m = h_target[:, m + 1 : m + 1 + l_m, :]
        valid_m = valid_mask[:, m + 1 : m + 1 + l_m]
        pos_ids_m = torch.arange(m, m + l_m, dtype=torch.long, device=tok_ids.device)

        if m == 0:
            h_in_m = h_target[:, :l_m, :]
            h_hat_m, kvs_m = draft_head.forward_causal(
                h_in_m, tok_emb_m, pos_ids=pos_ids_m, return_kv=True
            )
        else:
            assert h_prev_pred is not None
            h_in_m = h_prev_pred[:, :-1, :]
            h_hat_m, kvs_m = draft_head.forward_unrolled_step(
                h_in_m, tok_emb_m, pos_ids_m, kv_hist_by_layer
            )

        for li, kv in enumerate(kvs_m):
            kv_hist_by_layer[li].append(kv)
        h_prev_pred = h_hat_m

        # Select only valid (non-pad) positions
        flat_valid = valid_m.reshape(-1)
        n_valid = int(flat_valid.sum().item())
        if n_valid == 0:
            continue
        h_hat_v = h_hat_m.reshape(-1, draft_head.model_dim)[flat_valid]
        h_tgt_v = h_tgt_m.reshape(-1, draft_head.model_dim)[flat_valid].detach()

        # When using Top-K shortlist, build per-position CE mask excluding out-of-shortlist next tokens
        ce_valid_v: torch.Tensor | None = None
        if readout is not None:
            ce_mask_2d = torch.ones((bsz, l_m), dtype=torch.bool, device=tok_ids.device)
            if l_m > 1:
                next_gt = tok_ids[:, m + 2 : m + 1 + l_m].clamp(0, readout.vocab_size_full - 1)
                next_gt_valid = valid_mask[:, m + 2 : m + 1 + l_m]
                in_short = readout.full_to_local.index_select(0, next_gt.reshape(-1)).view_as(next_gt) >= 0
                ce_mask_2d[:, :-1] = (~next_gt_valid) | in_short
            ce_valid_v = ce_mask_2d.reshape(-1)[flat_valid]

        # 1. Strictly scale-invariant unit-RMS SmoothL1 feature regression on ALL valid positions!
        # Both h_hat and h_tgt are normalized by their OWN RMS (aligned with scale-invariant final_norm).
        h_hat_f = h_hat_v.float()
        h_tgt_f = h_tgt_v.float()
        h_hat_u = h_hat_f * torch.rsqrt(h_hat_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_tgt_u = h_tgt_f * torch.rsqrt(h_tgt_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        feat_loss_m = F.smooth_l1_loss(h_hat_u, h_tgt_u, beta=0.5)

        # 2. Chunked vocab readout Forward KL + Hard Top-1 CE
        kl_sum = h_target.new_zeros((), dtype=torch.float32)
        ce_sum = h_target.new_zeros((), dtype=torch.float32)
        n_ce_total = 0
        correct_top1 = 0

        for c0 in range(0, n_valid, vocab_chunk_tokens):
            c1 = min(c0 + vocab_chunk_tokens, n_valid)
            h_hat_c = h_hat_v[c0:c1]
            h_tgt_c = h_tgt_v[c0:c1]
            ce_mask_c = ce_valid_v[c0:c1] if ce_valid_v is not None else None
            target_dtype = h_tgt_c.dtype

            with torch.no_grad():
                if readout is not None:
                    z_t = readout.forward_shortlist(h_tgt_c.unsqueeze(0))[0].float()
                else:
                    z_t = _finish_logits(target_model, h_tgt_c.unsqueeze(0))[0].float()
                p_t = F.softmax(z_t * inv_t, dim=-1)
                top1_t = z_t.argmax(dim=-1)
                if ce_mask_c is not None:
                    top1_ce = torch.where(ce_mask_c, top1_t, torch.full_like(top1_t, -100))
                    n_ce_c = int(ce_mask_c.sum().item())
                else:
                    top1_ce = top1_t
                    n_ce_c = int(c1 - c0)

            def _readout_chunk_loss(
                hc: torch.Tensor, pt: torch.Tensor, t1: torch.Tensor, t1_ce: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                if readout is not None:
                    z_s = readout.forward_shortlist(hc.to(target_dtype).unsqueeze(0))[0].float()
                else:
                    z_s = _finish_logits(target_model, hc.to(target_dtype).unsqueeze(0))[0].float()
                log_p_s = F.log_softmax(z_s * inv_t, dim=-1)
                kl_c = F.kl_div(log_p_s, pt, reduction="sum") * t_sq
                ce_c = F.cross_entropy(z_s, t1_ce, ignore_index=-100, reduction="sum")
                corr_c = (z_s.argmax(dim=-1) == t1).sum()
                return kl_c, ce_c, corr_c

            if use_grad_checkpoint and torch.is_grad_enabled() and h_hat_c.requires_grad:
                kl_c, ce_c, corr_c = grad_checkpoint(
                    _readout_chunk_loss, h_hat_c, p_t, top1_t, top1_ce, use_reentrant=False
                )
            else:
                kl_c, ce_c, corr_c = _readout_chunk_loss(h_hat_c, p_t, top1_t, top1_ce)

            kl_sum = kl_sum + kl_c
            ce_sum = ce_sum + ce_c
            n_ce_total += n_ce_c
            correct_top1 += int(corr_c.detach().item())

        kl_loss_m = kl_sum / float(n_valid)
        ce_loss_m = ce_sum / float(max(1, n_ce_total)) if n_ce_total > 0 else h_target.new_zeros((), dtype=torch.float32)
        step_loss_m = kl_loss_m + float(feat_loss_weight) * feat_loss_m + float(ce_loss_weight) * ce_loss_m

        w_m = float(weights[m]) / w_norm_denom
        total_loss = total_loss + w_m * step_loss_m
        total_kl += w_m * float(kl_loss_m.detach().item())
        total_feat += w_m * float(feat_loss_m.detach().item())
        total_ce += w_m * float(ce_loss_m.detach().item())
        acc_by_step[m] = float(correct_top1 / float(n_valid))

    metrics = {
        "loss": float(total_loss.detach().item()),
        "kl_loss": float(total_kl),
        "feat_loss": float(total_feat),
        "ce_loss": float(total_ce),
        "top1_acc_s0": float(acc_by_step.get(0, 0.0)),
        "top1_acc_s1": float(acc_by_step.get(1, 0.0)),
        "top1_acc_s2": float(acc_by_step.get(max_steps - 1, 0.0)),
    }
    return total_loss, metrics


def train_draft_head_distill(
    target_model: Any,
    trajectories: Sequence[dict[str, Any]],
    *,
    head_cfg: dict[str, Any],
    model_kind: str,
    phase_name: str,
    readout: FrozenReadoutWrapper | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 4e-4,
    weight_decay: float = 0.03,
    unroll_steps: int = 3,
    step_weights: Sequence[float] = (1.0, 0.7, 0.5),
    kl_temperature: float = 1.0,
    feat_loss_weight: float = 0.5,
    ce_loss_weight: float = 0.15,
    vocab_chunk_tokens: int = 512,
    max_seq_len: int = 256,
    val_frac: float = 0.08,
    onpolicy_upsample: int = 1,
    warm_start_from_target: bool = True,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    device: torch.device | None = None,
) -> tuple[IFMLightweightDraftHead, dict[str, Any]]:
    """Train `IFMLightweightDraftHead` on frozen target trajectories with multi-step EAGLE unrolling."""
    freeze_target_model(target_model)
    first_p = next(target_model.parameters())
    dev = device or first_p.device
    target_dtype = first_p.dtype
    use_amp_bf16 = (dev.type == "cuda") and (target_dtype == torch.bfloat16)

    torch.manual_seed(int(seed) + int(head_cfg["num_layers"]) * 1009)
    draft_head = IFMLightweightDraftHead(head_cfg).to(device=dev, dtype=torch.float32)
    warm_start_info = (
        init_draft_head_from_target_layer(draft_head, target_model)
        if warm_start_from_target
        else {"matched": False, "copied": []}
    )

    # Deterministic train/val split strictly inside leak-free training trajectories
    rng = np.random.default_rng(int(seed))
    n_tot = len(trajectories)
    perm = rng.permutation(n_tot)
    n_val = max(1, int(round(n_tot * val_frac))) if n_tot >= 4 else 0
    val_trajs = [trajectories[int(i)] for i in perm[:n_val]]
    base_train_trajs = [trajectories[int(i)] for i in perm[n_val:]]
    if not base_train_trajs:
        base_train_trajs = list(trajectories)

    # Upsample on-policy trajectories strictly inside train_trajs (NEVER val_trajs!)
    upsample_factor = max(1, int(onpolicy_upsample))
    train_trajs: list[dict[str, Any]] = []
    for item in base_train_trajs:
        reps = upsample_factor if item.get("kind") == "onpolicy" else 1
        for _ in range(reps):
            train_trajs.append(item)

    optimizer = torch.optim.AdamW(
        draft_head.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
        betas=(0.9, 0.95),
    )
    steps_per_epoch = max(1, math.ceil(len(train_trajs) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(0.05 * total_steps)))
    min_lr_ratio = 0.02

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t_train0 = time.perf_counter()

    with autograd_safe_rms_norm_shim():
        for ep in range(1, epochs + 1):
            draft_head.train()
            ep_perm = rng.permutation(len(train_trajs))
            ep_losses: list[float] = []
            ep_kls: list[float] = []
            ep_feats: list[float] = []
            ep_ces: list[float] = []
            ep_s0: list[float] = []
            ep_s2: list[float] = []

            for b0 in range(0, len(train_trajs), batch_size):
                b_idx = ep_perm[b0 : b0 + batch_size]
                batch = [train_trajs[int(i)] for i in b_idx]
                tok_ids, h_tgt, valid = _collate_trajectory_batch(
                    batch, device=dev, dtype=target_dtype, max_seq_len=max_seq_len
                )
                optimizer.zero_grad(set_to_none=True)
                if use_amp_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss, m = compute_unrolled_eagle_loss(
                            draft_head,
                            target_model,
                            tok_ids,
                            h_tgt,
                            valid,
                            readout=readout,
                            unroll_steps=unroll_steps,
                            step_weights=step_weights,
                            kl_temperature=kl_temperature,
                            feat_loss_weight=feat_loss_weight,
                            ce_loss_weight=ce_loss_weight,
                            vocab_chunk_tokens=vocab_chunk_tokens,
                            use_grad_checkpoint=True,
                        )
                else:
                    loss, m = compute_unrolled_eagle_loss(
                        draft_head,
                        target_model,
                        tok_ids,
                        h_tgt,
                        valid,
                        readout=readout,
                        unroll_steps=unroll_steps,
                        step_weights=step_weights,
                        kl_temperature=kl_temperature,
                        feat_loss_weight=feat_loss_weight,
                        ce_loss_weight=ce_loss_weight,
                        vocab_chunk_tokens=vocab_chunk_tokens,
                        use_grad_checkpoint=False,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(draft_head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                ep_losses.append(m["loss"])
                ep_kls.append(m["kl_loss"])
                ep_feats.append(m["feat_loss"])
                ep_ces.append(m["ce_loss"])
                ep_s0.append(m["top1_acc_s0"])
                ep_s2.append(m["top1_acc_s2"])

            # Validation pass
            draft_head.eval()
            val_s0_list: list[float] = []
            val_s2_list: list[float] = []
            val_loss_list: list[float] = []
            if val_trajs:
                with torch.no_grad():
                    for b0 in range(0, len(val_trajs), batch_size):
                        batch = val_trajs[b0 : b0 + batch_size]
                        tok_ids, h_tgt, valid = _collate_trajectory_batch(
                            batch, device=dev, dtype=target_dtype, max_seq_len=max_seq_len
                        )
                        if use_amp_bf16:
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                                _, vm = compute_unrolled_eagle_loss(
                                    draft_head,
                                    target_model,
                                    tok_ids,
                                    h_tgt,
                                    valid,
                                    readout=readout,
                                    unroll_steps=unroll_steps,
                                    step_weights=step_weights,
                                    kl_temperature=kl_temperature,
                                    feat_loss_weight=feat_loss_weight,
                                    ce_loss_weight=ce_loss_weight,
                                    vocab_chunk_tokens=vocab_chunk_tokens,
                                    use_grad_checkpoint=False,
                                )
                        else:
                            _, vm = compute_unrolled_eagle_loss(
                                draft_head,
                                target_model,
                                tok_ids,
                                h_tgt,
                                valid,
                                readout=readout,
                                unroll_steps=unroll_steps,
                                step_weights=step_weights,
                                kl_temperature=kl_temperature,
                                feat_loss_weight=feat_loss_weight,
                                ce_loss_weight=ce_loss_weight,
                                vocab_chunk_tokens=vocab_chunk_tokens,
                                use_grad_checkpoint=False,
                            )
                        val_loss_list.append(vm["loss"])
                        val_s0_list.append(vm["top1_acc_s0"])
                        val_s2_list.append(vm["top1_acc_s2"])

            row = {
                "epoch": ep,
                "train_loss": float(np.mean(ep_losses)),
                "kl_loss": float(np.mean(ep_kls)),
                "feat_loss": float(np.mean(ep_feats)),
                "ce_loss": float(np.mean(ep_ces)),
                "top1_acc_s0": float(np.mean(ep_s0)),
                "top1_acc_s2": float(np.mean(ep_s2)),
                "val_loss": float(np.mean(val_loss_list)) if val_loss_list else float(np.mean(ep_losses)),
                "val_top1_acc": float(np.mean(val_s0_list)) if val_s0_list else float(np.mean(ep_s0)),
                "val_top1_acc_s2": float(np.mean(val_s2_list)) if val_s2_list else float(np.mean(ep_s2)),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            if row["val_top1_acc"] >= best_val_acc:
                best_val_acc = row["val_top1_acc"]
                best_state = {k: v.detach().cpu().clone() for k, v in draft_head.state_dict().items()}

            _report(
                phase_name,
                step=ep,
                total=epochs,
                epoch=ep,
                train_loss=row["train_loss"],
                kl_loss=row["kl_loss"],
                top1_acc_s0=row["top1_acc_s0"],
                top1_acc_s2=row["top1_acc_s2"],
                val_top1_acc=row["val_top1_acc"],
            )

    if best_state is not None:
        draft_head.load_state_dict(best_state)
    draft_head = draft_head.to(device=dev, dtype=target_dtype).eval()

    train_info = {
        "model_kind": model_kind,
        "head_cfg": head_cfg,
        "param_breakdown": draft_head.parameter_count_breakdown(),
        "warm_start": warm_start_info,
        "shortlist_vocab_size": int(readout.vocab_size_draft) if readout is not None else None,
        "onpolicy_upsample": upsample_factor,
        "train_trajs": len(train_trajs),
        "val_trajs": len(val_trajs),
        "epochs": epochs,
        "batch_size": batch_size,
        "unroll_steps": unroll_steps,
        "step_weights": [float(w) for w in step_weights],
        "kl_temperature": float(kl_temperature),
        "best_val_top1_acc": float(best_val_acc),
        "train_wall_sec": float(time.perf_counter() - t_train0),
        "history": history,
    }
    return draft_head, train_info


def save_draft_head_checkpoint(
    path: Path,
    draft_head: IFMLightweightDraftHead,
    *,
    model_kind: str,
    train_info: dict[str, Any],
    audit_sha256: str,
    draft_vocab_ids: torch.Tensor | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_kind": model_kind,
            "head_cfg": draft_head.cfg,
            "param_breakdown": draft_head.parameter_count_breakdown(),
            "state_dict": {k: v.detach().cpu() for k, v in draft_head.state_dict().items()},
            "draft_vocab_ids": draft_vocab_ids.detach().cpu().to(torch.long) if draft_vocab_ids is not None else None,
            "train_info": train_info,
            "audit_sha256": audit_sha256,
        },
        path,
    )


def load_draft_head_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[IFMLightweightDraftHead, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    head = IFMLightweightDraftHead(ckpt["head_cfg"])
    sd = dict(ckpt["state_dict"])
    # Backward compatibility with pre-e_norm checkpoints
    if "e_norm.weight" not in sd:
        sd["e_norm.weight"] = torch.ones(head.model_dim, dtype=next(iter(sd.values())).dtype)
    head.load_state_dict(sd)
    if dtype is not None:
        head = head.to(device=device, dtype=dtype)
    else:
        head = head.to(device=device)
    head.eval()
    return head, ckpt


# ---------------------------------------------------------------------------
# 8. Held-Out Quality Gate Evaluation (Draft Head 1L/2L & N-gram, T=0 & T=0.6)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_draft_head_on_prompts(
    engine: IFMTeacherAndVerifyEngine,
    runner: StaticKVDraftRunner,
    eval_prompts: Sequence[dict[str, Any]],
    *,
    draft_k: int = 7,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    """Run live speculative verification of `StaticKVDraftRunner` on held-out eval prompts."""
    all_acc: list[int] = []
    by_domain_acc: dict[str, list[int]] = defaultdict(list)
    slot_hits = np.zeros(draft_k, dtype=np.int64)
    slot_trials = np.zeros(draft_k, dtype=np.int64)
    total_committed_tokens = 0
    total_steps = 0

    use_cg_here = bool(use_cudagraph and temperature <= 0.0 and runner.device.type == "cuda")

    for req_idx, row in enumerate(eval_prompts):
        engine.reset()
        runner.reset_kv()
        prompt_ids = list(row["prompt_token_ids"])
        dom = str(row["domain"])
        req_seed = int(seed) + req_idx * 997

        pre = engine.forward_full_with_hidden(prompt_ids)
        h_pre = pre["h_final"]  # [P, D]
        if len(prompt_ids) > 1:
            runner.sync_target_prefix(h_pre[:-1], prompt_ids[1:], start_pos=0)
        cur_h = h_pre[-1]  # h_{P-1}
        anchor = position_fixed_gumbel_sample(
            pre["logits"][-1], out_pos=0, temperature=temperature, seed=req_seed
        )
        gen_count = 1
        out_pos = 1

        while gen_count < max_new_tokens:
            rem = max_new_tokens - gen_count
            k_cur = min(draft_k, rem)
            if k_cur <= 0:
                break
            if runner.cache_len + k_cur >= runner.max_seq_len:
                break

            if use_cg_here and k_cur == draft_k:
                draft_ids, _dprobs = runner.draft_k_cudagraph(cur_h, anchor, k_cur)
            else:
                draft_ids, _dprobs = runner.draft_k_eager(
                    cur_h,
                    anchor,
                    k_cur,
                    temperature=temperature,
                    start_out_pos=out_pos,
                    seed=req_seed,
                )

            base_len = engine.snapshot_len()
            ver = engine.forward_full_with_hidden([anchor] + draft_ids)
            ver_logits = ver["logits"]  # [1 + k_cur, V]
            ver_h = ver["h_final"]      # [1 + k_cur, D]

            acc_len = 0
            tok_pred = position_fixed_gumbel_sample(
                ver_logits[0], out_pos=out_pos, temperature=temperature, seed=req_seed
            )
            committed = [tok_pred]
            for j in range(k_cur):
                slot_trials[j] += 1
                if int(draft_ids[j]) == tok_pred:
                    acc_len += 1
                    slot_hits[j] += 1
                    tok_pred = position_fixed_gumbel_sample(
                        ver_logits[j + 1],
                        out_pos=out_pos + acc_len,
                        temperature=temperature,
                        seed=req_seed,
                    )
                    committed.append(tok_pred)
                else:
                    # Remaining slots j+1..k_cur-1 are unaccepted after first rejection
                    for j_rem in range(j + 1, k_cur):
                        slot_trials[j_rem] += 1
                    break

            engine.truncate_all(base_len + 1 + acc_len)

            # Exact draft KV sync: overwrite positions `draft_base .. draft_base + acc_len`
            # with exact target hidden states `[cur_h, ver_h[0], ..., ver_h[acc_len - 1]]`
            # and committed tokens `[anchor, draft_ids[0], ..., draft_ids[acc_len - 1]]`!
            sync_h = (
                cur_h.unsqueeze(0)
                if acc_len == 0
                else torch.cat([cur_h.unsqueeze(0), ver_h[:acc_len]], dim=0)
            )
            sync_toks = [anchor] + list(draft_ids[:acc_len])
            runner.sync_target_prefix(sync_h, sync_toks, start_pos=runner.cache_len)
            cur_h = ver_h[acc_len]

            all_acc.append(acc_len)
            by_domain_acc[dom].append(acc_len)
            total_steps += 1
            total_committed_tokens += 1 + acc_len

            stopped = False
            for tok in committed:
                gen_count += 1
                if eos_id is not None and int(tok) == int(eos_id):
                    stopped = True
                    break
                if gen_count >= max_new_tokens:
                    stopped = True
                    break
            if stopped:
                break
            anchor = int(committed[-1])
            out_pos += 1 + acc_len

    mean_acc = float(np.mean(all_acc)) if all_acc else 0.0
    ci = bootstrap_mean_ci(all_acc, seed=seed, resamples=500) if len(all_acc) >= 2 else {"mean": mean_acc}
    return {
        "draft_k": int(draft_k),
        "temperature": float(temperature),
        "num_prompts": len(eval_prompts),
        "total_verify_steps": int(total_steps),
        "total_committed_tokens": int(total_committed_tokens),
        "mean_accepted_len": mean_acc,
        "mean_accepted_len_ci": ci,
        "mean_committed_per_step": float(1.0 + mean_acc),
        "by_domain_mean_accepted_len": {
            dom: float(np.mean(vals)) if vals else 0.0 for dom, vals in sorted(by_domain_acc.items())
        },
        "slot_acc": [
            float(slot_hits[j] / max(1, slot_trials[j])) for j in range(draft_k)
        ],
    }


@torch.inference_mode()
def evaluate_ngram_on_prompts(
    engine: IFMTeacherAndVerifyEngine,
    drafter: NgramSuffixDrafter,
    eval_prompts: Sequence[dict[str, Any]],
    *,
    draft_k: int = 7,
    max_new_tokens: int = 64,
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run live speculative verification of `NgramSuffixDrafter` on held-out eval prompts."""
    all_acc: list[int] = []
    by_domain_acc: dict[str, list[int]] = defaultdict(list)
    slot_hits = np.zeros(draft_k, dtype=np.int64)
    slot_trials = np.zeros(draft_k, dtype=np.int64)
    lookup_times_us: list[float] = []
    proposed_ks: list[int] = []
    total_steps = 0

    for row in eval_prompts:
        engine.reset()
        prompt_ids = list(row["prompt_token_ids"])
        dom = str(row["domain"])

        pre = engine.forward_full_with_hidden(prompt_ids)
        anchor = int(pre["logits"][-1].argmax(dim=-1).item())
        history = list(prompt_ids) + [anchor]
        gen_count = 1

        while gen_count < max_new_tokens:
            rem = max_new_tokens - gen_count
            k_cur = min(draft_k, rem)
            if k_cur <= 0:
                break

            _padded_ids, _probs, st = drafter.draft(history, k=k_cur)
            valid_drafts = st["valid_draft_ids"]
            actual_k = int(st["actual_k"])
            lookup_times_us.append(float(st["lookup_us"]))
            proposed_ks.append(actual_k)

            base_len = engine.snapshot_len()
            ver = engine.forward_full_with_hidden([anchor] + valid_drafts)
            preds = ver["logits"].argmax(dim=-1).detach().cpu().tolist()

            acc_len = 0
            for j in range(actual_k):
                if int(valid_drafts[j]) == int(preds[j]):
                    acc_len += 1
                    slot_hits[j] += 1
                else:
                    break
            for j in range(k_cur):
                slot_trials[j] += 1

            engine.truncate_all(base_len + 1 + acc_len)
            committed = list(valid_drafts[:acc_len]) + [int(preds[acc_len])]
            all_acc.append(acc_len)
            by_domain_acc[dom].append(acc_len)
            total_steps += 1

            stopped = False
            for tok in committed:
                history.append(int(tok))
                gen_count += 1
                if eos_id is not None and int(tok) == int(eos_id):
                    stopped = True
                    break
                if gen_count >= max_new_tokens:
                    stopped = True
                    break
            if stopped:
                break
            anchor = int(committed[-1])

    mean_acc = float(np.mean(all_acc)) if all_acc else 0.0
    ci = bootstrap_mean_ci(all_acc, seed=seed, resamples=500) if len(all_acc) >= 2 else {"mean": mean_acc}
    return {
        "draft_k": int(draft_k),
        "max_n": drafter.max_n,
        "min_n": drafter.min_n,
        "num_prompts": len(eval_prompts),
        "total_verify_steps": int(total_steps),
        "mean_accepted_len": mean_acc,
        "mean_accepted_len_ci": ci,
        "mean_committed_per_step": float(1.0 + mean_acc),
        "hit_rate": float(np.mean([1.0 if pk > 0 else 0.0 for pk in proposed_ks])) if proposed_ks else 0.0,
        "mean_proposed_k": float(np.mean(proposed_ks)) if proposed_ks else 0.0,
        "lookup_us_median": float(np.median(lookup_times_us)) if lookup_times_us else 0.0,
        "lookup_us_mean": float(np.mean(lookup_times_us)) if lookup_times_us else 0.0,
        "by_domain_mean_accepted_len": {
            dom: float(np.mean(vals)) if vals else 0.0 for dom, vals in sorted(by_domain_acc.items())
        },
        "slot_acc": [
            float(slot_hits[j] / max(1, slot_trials[j])) for j in range(draft_k)
        ],
    }


# ---------------------------------------------------------------------------
# 9. End-to-End Phase 3 Step 2.1 Pipeline (`run_phase3_ifm_draft_head`)
# ---------------------------------------------------------------------------


def run_phase3_ifm_draft_head(
    cfg: dict[str, Any],
    model_path: Path,
    xllm_loop_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run complete Phase 3 Step 2.1 pipeline on IFM Ouro (R=4) or IFM Huginn (R=8)."""
    from loop_research.ifm_runtime import bootstrap_xllm, load_ifm_model_for_autograd

    out_dir.mkdir(parents=True, exist_ok=True)
    storage_base = _resolve_storage_base(out_dir)
    model_kind = str(cfg["model"])
    p3_cfg = cfg["phase3_ifm_draft"]
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    profile = PROFILES[model_kind]

    eval_k_list = [int(k) for k in p3_cfg.get("eval_draft_k_list", [7, 8] if model_kind == "ifm_huginn" else [7])]
    primary_k = int(p3_cfg.get("primary_draft_k", 7))
    eval_per_domain = int(p3_cfg.get("eval_per_domain", 12))  # 12 * 3 = 36 held-out eval prompts!
    eval_max_new_tokens = int(p3_cfg.get("eval_max_new_tokens", 64))
    gumbel_temp = float(p3_cfg.get("gumbel_temperature", 0.6))
    acc_gate_threshold = float(p3_cfg.get("acc_gate_threshold", 1.8))
    latency_gate_ms = float(p3_cfg.get("latency_gate_ms", 2.5))
    max_seq_len_draft = int(p3_cfg.get("max_seq_len", cfg.get("max_model_len", 2048)))
    train_max_seq_len = int(p3_cfg.get("train_max_seq_len", 256))

    # ------------------------------------------------------------------
    # Stage 1: Load Frozen Target Model
    # ------------------------------------------------------------------
    _report("load_model", step=0, total=1)
    bootstrap_xllm(xllm_loop_dir, attention_backend="sdpa")
    model, tokenizer, _mcfg = load_ifm_model_for_autograd(
        model_path, device="cuda:0", attention_backend="sdpa"
    )
    freeze_target_model(model)
    model_spec = inspect_ifm_model_spec(model, model_kind)
    print(f"[phase3-ifm] Inspected target model spec: {json.dumps(model_spec)}", flush=True)

    engine = IFMTeacherAndVerifyEngine(model, model_kind)
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    _report("load_model", step=1, total=1)

    # ------------------------------------------------------------------
    # Stage 2: Zero-Leakage Train-Only Dataset & Audit
    # ------------------------------------------------------------------
    _report("prepare_data", step=0, total=1)
    prefill_examples, onpolicy_examples, leakage_audit = prepare_zero_leakage_distill_corpus(
        prompts_path=cfg.get("prompts_path") or cfg.get("prompts"),
        storage_base=storage_base,
        target_prefill_per_domain=int(p3_cfg.get("prefill_per_domain", 400)),
        target_onpolicy_per_domain=int(p3_cfg.get("onpolicy_per_domain", 80)),
        seed=seed,
    )
    audit_path = out_dir / "zero_leakage_audit.json"
    audit_path.write_text(json.dumps(leakage_audit, ensure_ascii=False, indent=2) + "\n")
    print(
        f"[phase3-data] Zero-leakage audit PASSED: exact_overlap={leakage_audit['exact_overlap_count']} "
        f"ngram8_overlap={leakage_audit['ngram8_overlap_count']} "
        f"prefill={len(prefill_examples)} onpolicy={len(onpolicy_examples)}",
        flush=True,
    )
    _report(
        "prepare_data",
        step=1,
        total=1,
        zero_leakage_verified=1.0,
        train_prefill_seqs=float(len(prefill_examples)),
        train_onpolicy_seqs=float(len(onpolicy_examples)),
    )

    # ------------------------------------------------------------------
    # Stage 3: Fast Batched Teacher Trajectory Collection (or Cache Load)
    # ------------------------------------------------------------------
    _report("collect_teacher", step=0, total=len(prefill_examples) + len(onpolicy_examples))
    trajectories, collect_meta = collect_or_load_teacher_trajectories(
        engine,
        tokenizer,
        prefill_examples,
        onpolicy_examples,
        model_kind=model_kind,
        audit_sha256=leakage_audit["final_train_set_sha256"],
        storage_base=storage_base,
        max_seq_len=train_max_seq_len,
        prefill_batch_size=int(p3_cfg.get("prefill_batch_size", 8)),
        onpolicy_batch_size=int(p3_cfg.get("onpolicy_batch_size", 16)),
        onpolicy_max_new_tokens=int(p3_cfg.get("onpolicy_max_new_tokens", 96)),
        onpolicy_max_prompt_len=int(p3_cfg.get("onpolicy_max_prompt_len", 128)),
        eos_id=eos_id,
        progress_cb=lambda done, tot: _report("collect_teacher", step=done, total=tot),
    )
    _report(
        "collect_teacher",
        step=len(prefill_examples) + len(onpolicy_examples),
        total=len(prefill_examples) + len(onpolicy_examples),
        teacher_trajs=float(collect_meta["total_trajs"]),
        teacher_tokens=float(collect_meta["total_tokens"]),
    )

    # ------------------------------------------------------------------
    # Build Zero-Leakage Top-32k Frozen-LM-Head Draft Vocab Shortlist (0 extra params!)
    # ------------------------------------------------------------------
    shortlist_size = int(p3_cfg.get("draft_vocab_shortlist_size", 32768))
    bos_id = getattr(tokenizer, "bos_id", getattr(tokenizer, "bos_token_id", None))
    draft_vocab_ids: torch.Tensor | None = None
    shortlist_meta: dict[str, Any] = {"enabled": False}
    shortlist_readout: FrozenReadoutWrapper | None = None

    if shortlist_size > 0 and shortlist_size < int(model_spec["vocab_size"]):
        draft_vocab_ids, shortlist_meta = build_draft_vocab_shortlist(
            trajectories,
            vocab_size=int(model_spec["vocab_size"]),
            shortlist_size=shortlist_size,
            special_ids=(bos_id, eos_id),
        )
        shortlist_readout = extract_frozen_lm_head(model, model_spec, draft_vocab_ids)
        shortlist_meta["enabled"] = shortlist_readout is not None
        if shortlist_readout is not None:
            shortlist_meta["source_desc"] = shortlist_readout.source_desc
            shortlist_meta["parity_max_abs_diff"] = shortlist_readout.parity_max_abs_diff
            shortlist_meta["shortlist_weight_mb"] = shortlist_readout.shortlist_weight_mb
            print(
                f"[phase3-shortlist] ENABLED Top-{shortlist_readout.vocab_size_draft} frozen LM-head "
                f"({shortlist_readout.shortlist_weight_mb:.1f} MiB, parity_diff={shortlist_readout.parity_max_abs_diff:.6f}): "
                f"{json.dumps(shortlist_meta)}",
                flush=True,
            )
        else:
            print(
                f"[phase3-shortlist] WARNING: shortlist_enabled=False (fallback to full {model_spec['vocab_size']} vocab)! "
                f"{json.dumps(shortlist_meta)}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Stage 4 & 5: Train 1-Layer & 2-Layer Frozen-Backbone Draft Heads
    # ------------------------------------------------------------------
    shared_head_dir = storage_base / "phase3_draft_heads" / model_kind
    shared_head_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(audit_path, shared_head_dir / "zero_leakage_audit.json")

    trained_heads: dict[int, IFMLightweightDraftHead] = {}
    train_infos: dict[int, dict[str, Any]] = {}
    ckpt_paths: dict[int, Path] = {}

    for depth in (1, 2):
        phase_name = f"train_{depth}layer"
        epochs = int(p3_cfg.get("epochs", 5))
        _report(phase_name, step=0, total=epochs)
        head_cfg = default_draft_head_config(
            model_spec["model_dim"],
            num_layers=depth,
            max_seq_len=max_seq_len_draft,
            rope_theta=model_spec["rope_theta"],
            n_heads=p3_cfg.get("n_heads"),
            n_kv_heads=p3_cfg.get("n_kv_heads"),
            head_dim=p3_cfg.get("head_dim"),
            mlp_dim=p3_cfg.get("mlp_dim"),
            target_n_heads=model_spec.get("target_n_heads"),
            target_n_kv_heads=model_spec.get("target_n_kv_heads"),
            target_head_dim=model_spec.get("target_head_dim"),
        )
        head_cfg["dropout"] = float(p3_cfg.get("dropout", 0.05))
        head, tinfo = train_draft_head_distill(
            model,
            trajectories,
            head_cfg=head_cfg,
            model_kind=model_kind,
            phase_name=phase_name,
            readout=shortlist_readout,
            epochs=epochs,
            batch_size=int(p3_cfg.get("batch_size", 32)),
            lr=float(p3_cfg.get("lr", 4e-4)),
            weight_decay=float(p3_cfg.get("weight_decay", 0.03)),
            unroll_steps=int(p3_cfg.get("unroll_steps", 3)),
            step_weights=tuple(float(w) for w in p3_cfg.get("step_weights", [1.0, 0.7, 0.5])),
            kl_temperature=float(p3_cfg.get("kl_temperature", 1.0)),
            feat_loss_weight=float(p3_cfg.get("feat_loss_weight", 0.5)),
            ce_loss_weight=float(p3_cfg.get("ce_loss_weight", 0.15)),
            vocab_chunk_tokens=int(p3_cfg.get("vocab_chunk_tokens", 512)),
            max_seq_len=train_max_seq_len,
            onpolicy_upsample=int(p3_cfg.get("onpolicy_upsample", 3)),
            warm_start_from_target=bool(p3_cfg.get("warm_start_from_target", True)),
            seed=seed,
            device=engine.device,
        )
        out_ckpt = out_dir / f"draft_head_{depth}layer.pt"
        save_draft_head_checkpoint(
            out_ckpt,
            head,
            model_kind=model_kind,
            train_info=tinfo,
            audit_sha256=leakage_audit["final_train_set_sha256"],
            draft_vocab_ids=draft_vocab_ids if shortlist_readout is not None else None,
        )
        shutil.copy2(out_ckpt, shared_head_dir / f"draft_head_{depth}layer.pt")
        trained_heads[depth] = head
        train_infos[depth] = tinfo
        ckpt_paths[depth] = out_ckpt
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 6: Held-Out Quality Gate Evaluation (36 Eval Prompts + CUDA Graph Timing)
    # ------------------------------------------------------------------
    all_bank_prompts = load_phase1_prompts(
        cfg.get("prompts_path") or cfg.get("prompts"),
        domains=("math", "code", "text"),
        per_domain=64,
        split_seed=seed,
    )
    eval_rows = _select_balanced_eval_subset(all_bank_prompts, per_domain=eval_per_domain)
    encoded_eval = [
        {**row, "prompt_token_ids": format_prompt_for_ifm(tokenizer, row)}
        for row in eval_rows
    ]
    print(
        f"[phase3-eval] Evaluating on {len(encoded_eval)} strictly held-out eval prompts "
        f"(k_list={eval_k_list}, max_new_tokens={eval_max_new_tokens}, "
        f"shortlist={shortlist_readout.vocab_size_draft if shortlist_readout is not None else 'full'})",
        flush=True,
    )
    total_eval_jobs = len(eval_k_list) * 3 + 2  # 1L + 2L + ngram per k, plus T=0.6 Gumbel & full-vocab compare
    eval_done = 0
    _report("eval_gate", step=0, total=total_eval_jobs)

    eval_results: dict[str, Any] = {
        "draft_head_1layer": {"by_k": {}, "latency_by_k": {}},
        "draft_head_2layer": {"by_k": {}, "latency_by_k": {}},
        "ngram_suffix": {"by_k": {}},
    }

    for depth in (1, 2):
        key = f"draft_head_{depth}layer"
        runner = StaticKVDraftRunner(
            trained_heads[depth],
            model,
            readout=shortlist_readout,
            max_seq_len=max_seq_len_draft,
            device=engine.device,
        )
        for k_val in eval_k_list:
            lat = runner.benchmark_cudagraph_latency(
                k_val,
                prefix_len=128,
                warmup=int(p3_cfg.get("bench_warmup", 10)),
                repeats=int(p3_cfg.get("bench_repeats", 30)),
                flush_mib=int(p3_cfg.get("bench_flush_mib", 256)),
                seed=seed,
            )
            eval_results[key]["latency_by_k"][str(k_val)] = lat
            ev = evaluate_draft_head_on_prompts(
                engine,
                runner,
                encoded_eval,
                draft_k=k_val,
                max_new_tokens=eval_max_new_tokens,
                temperature=0.0,
                eos_id=eos_id,
                seed=seed,
                use_cudagraph=True,
            )
            ev["passes_acc_gate"] = bool(ev["mean_accepted_len"] >= acc_gate_threshold)
            ev["passes_latency_gate_warm"] = bool(lat["warm"]["total_draft_ms"] <= latency_gate_ms)
            ev["passes_latency_gate_cold_l2"] = bool(lat["cold_l2"]["total_draft_ms"] <= latency_gate_ms)
            eval_results[key]["by_k"][str(k_val)] = ev
            eval_done += 1
            _report(
                "eval_gate",
                step=eval_done,
                total=total_eval_jobs,
                **{
                    f"draft_{depth}l_acc_len": float(ev["mean_accepted_len"]),
                    f"draft_{depth}l_cg_warm_ms": float(lat["warm"]["total_draft_ms"]),
                    f"draft_{depth}l_cg_cold_ms": float(lat["cold_l2"]["total_draft_ms"]),
                },
            )
        del runner
        torch.cuda.empty_cache()

    # Zero-training N-gram suffix drafter
    ngram_drafter = NgramSuffixDrafter(
        max_n=int(p3_cfg.get("ngram_max_n", 5)),
        min_n=int(p3_cfg.get("ngram_min_n", 2)),
        k=primary_k,
    )
    for k_val in eval_k_list:
        ev_ng = evaluate_ngram_on_prompts(
            engine,
            ngram_drafter,
            encoded_eval,
            draft_k=k_val,
            max_new_tokens=eval_max_new_tokens,
            eos_id=eos_id,
            seed=seed,
        )
        eval_results["ngram_suffix"]["by_k"][str(k_val)] = ev_ng
        eval_done += 1
        _report(
            "eval_gate",
            step=eval_done,
            total=total_eval_jobs,
            ngram_acc_len=float(ev_ng["mean_accepted_len"]),
            ngram_lookup_us=float(ev_ng["lookup_us_median"]),
        )

    # Select winning draft head (preferring a head that passes BOTH gates, then higher mean_accepted_len)
    def _head_score(d: int) -> tuple[int, float, float]:
        k_str = str(primary_k)
        ev = eval_results[f"draft_head_{d}layer"]["by_k"][k_str]
        lat = eval_results[f"draft_head_{d}layer"]["latency_by_k"][k_str]
        both_ok = int(ev["passes_acc_gate"] and ev["passes_latency_gate_cold_l2"])
        return (both_ok, float(ev["mean_accepted_len"]), -float(lat["cold_l2"]["total_draft_ms"]))

    best_depth = max((1, 2), key=_head_score)
    best_key = f"draft_head_{best_depth}layer"
    best_ckpt = out_dir / "best_draft_head.pt"
    shutil.copy2(ckpt_paths[best_depth], best_ckpt)
    shutil.copy2(ckpt_paths[best_depth], shared_head_dir / "best_draft_head.pt")

    # Coupled Position-Fixed Gumbel-Max (T=0.6) evaluation for the winning draft head (shortlist)
    best_runner = StaticKVDraftRunner(
        trained_heads[best_depth],
        model,
        readout=shortlist_readout,
        max_seq_len=max_seq_len_draft,
        device=engine.device,
    )
    gumbel_eval_by_k: dict[str, Any] = {}
    for k_val in eval_k_list:
        gumbel_eval_by_k[str(k_val)] = evaluate_draft_head_on_prompts(
            engine,
            best_runner,
            encoded_eval,
            draft_k=k_val,
            max_new_tokens=eval_max_new_tokens,
            temperature=gumbel_temp,
            eos_id=eos_id,
            seed=seed,
            use_cudagraph=False,
        )
    del best_runner
    eval_done += 1
    _report(
        "eval_gate",
        step=eval_done,
        total=total_eval_jobs,
        best_draft_gumbel_acc_len=float(gumbel_eval_by_k[str(primary_k)]["mean_accepted_len"]),
    )

    # Full-250k Frozen-LM-Head comparison on the winning draft head (same weights, zero retraining!)
    full_vocab_compare: dict[str, Any] = {"enabled": shortlist_readout is not None}
    if shortlist_readout is not None:
        full_runner = StaticKVDraftRunner(
            trained_heads[best_depth],
            model,
            readout=None,
            max_seq_len=max_seq_len_draft,
            device=engine.device,
        )
        full_lat = full_runner.benchmark_cudagraph_latency(
            primary_k,
            prefix_len=128,
            warmup=int(p3_cfg.get("bench_warmup", 10)),
            repeats=int(p3_cfg.get("bench_repeats", 30)),
            flush_mib=int(p3_cfg.get("bench_flush_mib", 256)),
            seed=seed,
        )
        full_ev = evaluate_draft_head_on_prompts(
            engine,
            full_runner,
            encoded_eval,
            draft_k=primary_k,
            max_new_tokens=eval_max_new_tokens,
            temperature=0.0,
            eos_id=eos_id,
            seed=seed,
            use_cudagraph=True,
        )
        full_vocab_compare.update(
            {
                "depth": int(best_depth),
                "draft_k": int(primary_k),
                "latency": full_lat,
                "eval": full_ev,
            }
        )
        del full_runner
        torch.cuda.empty_cache()
    eval_done += 1
    _report(
        "eval_gate",
        step=eval_done,
        total=total_eval_jobs,
        **(
            {
                "best_full_vocab_acc_len": float(full_vocab_compare["eval"]["mean_accepted_len"]),
                "best_full_vocab_cg_cold_ms": float(full_vocab_compare["latency"]["cold_l2"]["total_draft_ms"]),
            }
            if full_vocab_compare.get("enabled")
            else {}
        ),
    )

    # ------------------------------------------------------------------
    # Stage 7: Final Summary & Artifacts
    # ------------------------------------------------------------------
    _report("summarize", step=0, total=1)
    k_str = str(primary_k)
    ev_1l = eval_results["draft_head_1layer"]["by_k"][k_str]
    lat_1l = eval_results["draft_head_1layer"]["latency_by_k"][k_str]
    ev_2l = eval_results["draft_head_2layer"]["by_k"][k_str]
    lat_2l = eval_results["draft_head_2layer"]["latency_by_k"][k_str]
    ev_ng = eval_results["ngram_suffix"]["by_k"][k_str]
    ev_best = eval_results[best_key]["by_k"][k_str]
    lat_best = eval_results[best_key]["latency_by_k"][k_str]
    ev_best_gumbel = gumbel_eval_by_k[k_str]

    headline = {
        "best_depth": int(best_depth),
        "primary_draft_k": int(primary_k),
        "draft_1l_acc_len": float(ev_1l["mean_accepted_len"]),
        "draft_2l_acc_len": float(ev_2l["mean_accepted_len"]),
        "ngram_acc_len": float(ev_ng["mean_accepted_len"]),
        "best_draft_acc_len": float(ev_best["mean_accepted_len"]),
        "best_draft_gumbel_acc_len": float(ev_best_gumbel["mean_accepted_len"]),
        "draft_1l_cg_warm_ms": float(lat_1l["warm"]["total_draft_ms"]),
        "draft_1l_cg_cold_ms": float(lat_1l["cold_l2"]["total_draft_ms"]),
        "draft_2l_cg_warm_ms": float(lat_2l["warm"]["total_draft_ms"]),
        "draft_2l_cg_cold_ms": float(lat_2l["cold_l2"]["total_draft_ms"]),
        "best_draft_cg_ms": float(lat_best["cold_l2"]["total_draft_ms"]),
        "best_draft_cg_warm_ms": float(lat_best["warm"]["total_draft_ms"]),
        "best_draft_layers_ms": float(lat_best["cold_l2"]["draft_layers_ms"]),
        "best_draft_lm_head_ms": float(lat_best["cold_l2"]["frozen_lm_head_ms"]),
        "ngram_lookup_us": float(ev_ng["lookup_us_median"]),
        "zero_leakage_verified": 1.0 if leakage_audit["zero_leakage_verified"] else 0.0,
        "passes_acc_gate": 1.0 if ev_best["passes_acc_gate"] else 0.0,
        "passes_latency_gate": 1.0 if ev_best["passes_latency_gate_cold_l2"] else 0.0,
        "passes_latency_gate_warm": 1.0 if ev_best["passes_latency_gate_warm"] else 0.0,
    }
    if full_vocab_compare.get("enabled"):
        headline["best_full_vocab_acc_len"] = float(full_vocab_compare["eval"]["mean_accepted_len"])
        headline["best_full_vocab_cg_cold_ms"] = float(full_vocab_compare["latency"]["cold_l2"]["total_draft_ms"])
        headline["best_full_vocab_cg_warm_ms"] = float(full_vocab_compare["latency"]["warm"]["total_draft_ms"])

    summary = {
        "experiment": f"phase3_step2_1_{model_kind}",
        "model": profile["repo"],
        "model_kind": model_kind,
        "model_spec": model_spec,
        "draft_vocab_shortlist": shortlist_meta,
        "quality_gates": {
            "acc_gate_threshold": acc_gate_threshold,
            "latency_gate_ms": latency_gate_ms,
            "best_depth": int(best_depth),
            "passes_acc_gate": bool(ev_best["passes_acc_gate"]),
            "passes_latency_gate_warm": bool(ev_best["passes_latency_gate_warm"]),
            "passes_latency_gate_cold_l2": bool(ev_best["passes_latency_gate_cold_l2"]),
        },
        "headline": headline,
        "zero_leakage_audit": leakage_audit,
        "teacher_collection": collect_meta,
        "training": {
            "draft_head_1layer": train_infos[1],
            "draft_head_2layer": train_infos[2],
        },
        "evaluation": {
            "eval_prompt_count": len(encoded_eval),
            "eval_domains": {
                d: sum(1 for r in encoded_eval if r["domain"] == d) for d in ("math", "code", "text")
            },
            "eval_max_new_tokens": eval_max_new_tokens,
            "eval_k_list": eval_k_list,
            **eval_results,
            "best_head_gumbel": {
                "depth": int(best_depth),
                "temperature": gumbel_temp,
                "by_k": gumbel_eval_by_k,
            },
            "best_head_full_vocab_compare": full_vocab_compare,
        },
        "checkpoints": {
            "draft_head_1layer": str(ckpt_paths[1]),
            "draft_head_2layer": str(ckpt_paths[2]),
            "best_draft_head": str(best_ckpt),
            "shared_dir": str(shared_head_dir),
            "zero_leakage_audit": str(audit_path),
        },
    }

    summary_path = out_dir / f"phase3_step2_1_{model_kind}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    shutil.copy2(summary_path, shared_head_dir / f"phase3_step2_1_{model_kind}_summary.json")

    print("[phase3-step2.1] FULL_SUMMARY=" + json.dumps(summary, ensure_ascii=False), flush=True)
    _report("summarize", step=1, total=1, **headline)
    return summary
