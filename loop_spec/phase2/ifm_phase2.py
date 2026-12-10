"""Phase 2 P2 — Unified IFM Ouro (R=4) & IFM Huginn (R=8) Engine, Probes, Joint WaveFront+Shedding & E8 Part 1.

Strictly enforces all Phase 1 audit invariants (§17.1, §17.2, §17.3, §17.6, §17.7):
  - §17.1: 100% exact token-by-token losslessness under Greedy (T=0.0) and Position-Fixed
    Gumbel-Max (T=0.7) comparing AR, Lockstep+Loop-1 Shedding, and WaveFront+Loop-1 Shedding.
  - §17.2: Step-aligned joint WaveFront + Mid-Loop Shedding analysis strictly for k <= draft_k_native
    (Ouro k<=7, Huginn native k=8 with exact paired k=7 slice), zero anchor-clamp extrapolation,
    real rejected-draft routes, and dual billing (pure verify draft=0 + block-amortized draft).
  - §17.3: Cold-L2 (256 MiB flush) hardware microbenchmark + real wall-clock GPU CUDA Events on
    all 5 live execution modes (excluding prefill per §17.5).
  - §17.6: Decontaminated probe training strictly on valid-prefix slots 1 <= j <= min(k, acc_len+1),
    paired (h_loop[j-1], h_loop[j]) parent-child indexing, causal chain survival P_j = prod p_hat_s.
  - §17.7: Sync-free chunked Triton MoE for arbitrary n_tok > 64 (zero .tolist()/host sync) and
    strict temporary KV isolation in shallow & parasitic self-drafting.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import PROFILES, topology
from ..phase1.ifm_phase1 import (
    FastIFMIncrementalEngine,
    _ifm_route_with_stats,
    _summarize_ifm_readout,
)
from ..phase1.prompts import format_prompt_for_ifm, load_phase1_prompts
from ..phase1.stats import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    HardwareCostModel,
    _auroc,
    _fit_logistic_l2,
    _overlap_and_jaccard,
    _predict_logistic,
    bootstrap_mean_ci,
    paired_bootstrap_diff,
)


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def _rms_norm_hidden(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unit-RMS-normalize hidden state `h [..., D]` and return fp16 tensor."""
    h_f = h.float()
    rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (h_f * rstd).to(torch.float16)


def position_fixed_gumbel_sample(
    logits_1d: torch.Tensor,
    *,
    out_pos: int,
    temperature: float = 0.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> int:
    """Exact §17.1 position-fixed Gumbel-Max sampler (greedy when temperature <= 0).

    For `temperature > 0`, generates Gumbel noise `g_t` keyed ONLY by `(seed, out_pos)`
    so target token `y_t* = argmax(logits / T + g_t)` is 100% invariant to draft length,
    mid-loop shedding, and WaveFront batching.
    """
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    logits_np = logits_1d.detach().float().cpu().numpy()
    vocab_size = int(logits_np.shape[-1])
    rng = np.random.default_rng(int(seed) + int(out_pos) * 1000003)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=vocab_size)
    gumbel = -np.log(-np.log(u))
    return int(np.argmax(logits_np / float(temperature) + gumbel))


def route_parasitic(
    x_2d: torch.Tensor,
    rparams: dict[str, Any],
    *,
    pool_mask: torch.Tensor | None = None,
    slack_remaining: int = 0,
    mode: str = "unconstrained",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """IFM Top-k router with optional Parasitic Restricted-Expert Routing + Elastic Slack.

    Modes:
      - `"unconstrained"`: native IFM Top-k routing.
      - `"noren"`: restrict to `pool_mask` (+ up to `slack_remaining` elastic admissions
        across the rollout), keeping exact original top-k weights without renormalizing;
        zero-overlap slots receive weight 0.0 (residual fallback).
      - `"renorm"`: same pool/slack restriction, renormalizing weights over surviving
        experts to sum to `rparams["scaling"]` (zero-overlap slots receive weight 0.0).

    Dropped slots have weight 0.0 AND their execution index redirected to an in-pool expert
    so the fused MoE kernel never reads out-of-pool expert weights and performs zero host sync.
    """
    if mode not in ("unconstrained", "noren", "renorm"):
        raise ValueError(f"Unsupported parasitic routing mode: {mode}")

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
    idx_nat = torch.topk(sel, k=topk, dim=-1).indices  # [N, K]
    s_top = torch.gather(orig, dim=-1, index=idx_nat)
    w_nat = s_top / s_top.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    scaling = float(rparams["scaling"])
    if scaling != 1.0:
        w_nat = w_nat * scaling

    if mode == "unconstrained" or pool_mask is None:
        active = torch.ones_like(idx_nat, dtype=torch.bool)
        return idx_nat, w_nat.to(x_2d.dtype), active, pool_mask, slack_remaining

    # Clone pool mask only when admitting elastic slack so caller's base pool is preserved
    cur_pool = pool_mask
    rem = int(slack_remaining)
    if rem > 0:
        cur_pool = cur_pool.clone()
        # Check out-of-pool native top-k experts in descending priority order
        # For N=1 sequential shallow drafting, this checks at most 2 slots.
        flat_idx = idx_nat.reshape(-1)
        flat_w = w_nat.reshape(-1)
        order = torch.argsort(flat_w, descending=True)
        for pos_i in order:
            if rem <= 0:
                break
            e_id = int(flat_idx[pos_i].item())
            if not bool(cur_pool[e_id].item()):
                cur_pool[e_id] = True
                rem -= 1

    active = cur_pool[idx_nat.long()]  # [N, K] bool
    w_masked = torch.where(active, w_nat, torch.zeros_like(w_nat))
    if mode == "renorm":
        w_sum = w_masked.sum(dim=-1, keepdim=True)
        target_sum = w_nat.sum(dim=-1, keepdim=True)
        w_eff = torch.where(
            w_sum > 1e-12,
            w_masked * (target_sum / w_sum.clamp_min(1e-12)),
            torch.zeros_like(w_masked),
        )
    else:
        # NoRen: exact original weights, no renormalization; 0.0 on dropped/zero-overlap
        w_eff = w_masked

    # Redirect dropped slots to an expert already in `cur_pool` (with weight 0.0) so MoE never touches
    # out-of-pool weights. When cur_pool is empty, fallback index 0 with weight 0.0.
    fallback_exp = cur_pool.to(torch.int32).argmax()
    idx_exec = torch.where(active, idx_nat, fallback_exp.expand_as(idx_nat))
    return idx_exec, w_eff.to(x_2d.dtype), active, cur_pool, rem


@dataclass
class _WaveFrontGroup:
    """Contiguous token group flowing through the causal diagonal WaveFront pipeline."""

    start_pos: int          # absolute KV position of first token in group
    block_slots: list[int]  # 0..k indices inside current speculative block
    loop: int               # next loop index to execute (0..R)
    hidden: torch.Tensor    # [1, w, D]
    freqs_cis: Any
    input_embeddings: torch.Tensor | None = None        # Ouro loop_input_injection
    dense_prelude_embeddings: torch.Tensor | None = None  # Ouro dense prelude
    input_embeds: torch.Tensor | None = None            # Huginn recurrence input


class FastIFMPhase2Engine(FastIFMIncrementalEngine):
    """Phase 2 IFM Engine extending `FastIFMIncrementalEngine`.

    Upgrades:
      1. §17.7 sync-free chunked Triton MoE for arbitrary `n_tok > 64` (zero `.tolist()`).
      2. Device-agnostic execution (CUDA GPU + CPU synthetic tests).
      3. Strict §17.7 KV-isolated parasitic shallow self-drafting (`NoRen`, `Renorm`, slack `delta_b`).
      4. Mid-Loop Physical Shedding (`verify_with_shedding`) with exact tensor slicing & KV rollback.
      5. Real Live Diagonal WaveFront (`verify_wavefront_block`) with single physical MoE call per
         core layer across mixed-loop batches, optional Loop-1 Mid-Loop Shedding, and exact KV rollback.
    """

    def __init__(self, model: Any, model_kind: str, *, moe_chunk_size: int = 64) -> None:
        super().__init__(model, model_kind)
        self.moe_chunk_size = int(moe_chunk_size)
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = self.rparams[0]["weight"].device

        # Build fast visit lookup tables
        self.core_layers = sorted({int(v["layer"]) for v in self.topo if v["stage"] == "core"})
        self.core_visit_lookup: dict[tuple[int, int], int] = {
            (int(v["layer"]), int(v["loop"])): idx
            for idx, v in enumerate(self.topo)
            if v["stage"] == "core"
        }
        self.prelude_visits = [
            (idx, int(v["layer"])) for idx, v in enumerate(self.topo) if v["stage"] == "prelude"
        ]
        self.coda_visits = [
            (idx, int(v["layer"])) for idx, v in enumerate(self.topo) if v["stage"] == "coda"
        ]

    def _run_moe_sync_free(
        self,
        layer_id: int,
        x_2d: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """§17.7 Sync-free Triton MoE for arbitrary `n_tok` (chunks of `moe_chunk_size`, zero `.tolist()`)."""
        n_tok = int(x_2d.shape[0])
        w1, w2, w3 = self.w_views[layer_id]
        idx_i32 = idx.to(torch.int32)
        chunk = self.moe_chunk_size
        if n_tok <= chunk:
            return self._triton_moe(x_2d, idx_i32, weights, w1, w2, w3)
        out = torch.empty_like(x_2d)
        for start in range(0, n_tok, chunk):
            end = min(start + chunk, n_tok)
            out[start:end] = self._triton_moe(
                x_2d[start:end],
                idx_i32[start:end],
                weights[start:end],
                w1,
                w2,
                w3,
            )
        return out

    def truncate_all(self, new_len: int) -> None:
        """Exact O(1) KV-cache rollback across ALL visits (supports asymmetric shallow/deep lengths)."""
        if new_len < 0:
            raise ValueError(f"Invalid KV truncate length {new_len}")
        if new_len == 0:
            self.reset()
            return
        new_caches = []
        for v_idx, (ck, cv, clen) in enumerate(self.visit_caches):
            if ck is None or cv is None:
                if new_len > 0:
                    raise ValueError(f"Visit {v_idx} cache is empty, cannot truncate to {new_len}")
                new_caches.append((None, None, 0))
            else:
                if clen < new_len:
                    raise ValueError(
                        f"Visit {v_idx} cache length {clen} < requested truncate {new_len}"
                    )
                if clen == new_len:
                    new_caches.append((ck, cv, clen))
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
        capture_gpu: dict[str, list[Any]] | None = None,
        parasitic_pool: torch.Tensor | None = None,
        parasitic_slack_rem: int = 0,
        parasitic_mode: str = "unconstrained",
        parasitic_tracker: dict[str, Any] | None = None,
    ) -> Any:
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

        moe = layer.moe
        residual = y
        bsz, slen, dim = y.shape
        x = moe.norm(y)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()

        if parasitic_mode != "unconstrained" and parasitic_pool is not None:
            idx, weights, active, new_pool, new_rem = route_parasitic(
                x_2d,
                self.rparams[layer_id],
                pool_mask=parasitic_pool,
                slack_remaining=parasitic_slack_rem,
                mode=parasitic_mode,
            )
            if parasitic_tracker is not None:
                parasitic_tracker["pool_by_layer"][layer_id] = new_pool
                parasitic_tracker["slack_by_layer"][layer_id] = new_rem
                for row_i in range(idx.shape[0]):
                    for k_i in range(idx.shape[1]):
                        if bool(active[row_i, k_i].item()):
                            parasitic_tracker["visit_experts"][v_idx].add(int(idx[row_i, k_i].item()))
                parasitic_tracker["active_slots"] += int(active.sum().item())
                parasitic_tracker["total_slots"] += int(active.numel())
        else:
            idx, weights, ent, mar = _ifm_route_with_stats(x_2d, self.rparams[layer_id])
            if capture is not None:
                capture["ids"].append(idx.detach().cpu().to(torch.int16))
                capture["weights"].append(weights.detach().cpu().to(torch.float16))
                capture["entropy"].append(ent.detach().cpu().to(torch.float16))
                capture["margin"].append(mar.detach().cpu().to(torch.float16))
            if capture_gpu is not None:
                capture_gpu["ids"].append(idx.detach())
                capture_gpu["entropy"].append(ent.detach())
            if parasitic_tracker is not None:
                for e_id in idx.reshape(-1).detach().cpu().tolist():
                    parasitic_tracker["visit_experts"][v_idx].add(int(e_id))
                parasitic_tracker["active_slots"] += int(idx.numel())
                parasitic_tracker["total_slots"] += int(idx.numel())

        # §17.7: Always sync-free chunked Triton MoE (never bincount().tolist())!
        y2 = self._run_moe_sync_free(layer_id, x_2d, idx, weights).reshape(bsz, slen, dim)
        out_moe = y1 + y2 if y1 is not None else y2
        return moe.residual(out_moe, residual, c=out_moe)

    def _run_moe_combined_batch(
        self,
        layer_id: int,
        y_list: list[torch.Tensor],
        *,
        capture_stats_gpu: bool = False,
    ) -> tuple[list[torch.Tensor], dict[str, Any] | None]:
        """Execute ONE physical MoE call across concatenated mixed-loop WaveFront groups (zero host sync!)."""
        layer = self.model.layers[layer_id]
        moe = layer.moe
        widths = [int(t.shape[1]) for t in y_list]
        y_cat = y_list[0] if len(y_list) == 1 else torch.cat(y_list, dim=1)
        residual = y_cat
        bsz, slen, dim = y_cat.shape
        x = moe.norm(y_cat)
        y1 = moe.fc2(F.silu(moe.fc1(x)) * moe.fc3(x)) if moe.fc1 is not None else None
        x_2d = x.reshape(-1, dim).contiguous()
        idx, weights, ent, _mar = _ifm_route_with_stats(x_2d, self.rparams[layer_id])
        y2 = self._run_moe_sync_free(layer_id, x_2d, idx, weights).reshape(bsz, slen, dim)
        out_moe = y1 + y2 if y1 is not None else y2
        res_cat = moe.residual(out_moe, residual, c=out_moe)
        stats = None
        if capture_stats_gpu:
            stats = {
                "ids": idx.detach(),
                "entropy": ent.detach(),
            }
        if len(widths) == 1:
            return [res_cat], stats
        return list(torch.split(res_cat, widths, dim=1)), stats

    def forward_full(
        self,
        token_ids: Sequence[int],
        *,
        capture_routing: bool = False,
        capture_loop_readouts: Sequence[int] = (),
        capture_loop_hiddens: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Advance exact KV cache by `token_ids` through ALL logical visits (sync-free MoE)."""
        tokens = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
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
        loop_states: dict[int, torch.Tensor] = {}
        wanted_readouts = set(capture_loop_readouts)
        wanted_hiddens = set(capture_loop_hiddens)
        wanted_any = wanted_readouts | wanted_hiddens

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
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture=cap
                )
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden
                if (v_idx + 1) % layers_per_loop == 0:
                    r_idx = (v_idx + 1) // layers_per_loop - 1
                    if r_idx in wanted_any:
                        loop_states[r_idx] = hidden.detach().clone()
        else:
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
                if r_idx in wanted_any:
                    loop_states[r_idx] = state.detach().clone()
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture=cap
                )
                v_idx += 1

        self.cache_len = cache_len + seq_len
        logits = model._finish_forward(hidden, None, None)[0]

        loop_readout_logits: dict[int, torch.Tensor] = {}
        loop_hiddens: dict[int, torch.Tensor] = {}
        for r_idx, h_r in loop_states.items():
            if r_idx in wanted_readouts:
                loop_readout_logits[r_idx] = model._finish_forward(h_r, None, None)[0].detach()
            if r_idx in wanted_hiddens:
                loop_hiddens[r_idx] = _rms_norm_hidden(h_r[0]).detach().cpu()

        out: dict[str, Any] = {
            "logits": logits,
            "loop_readout_logits": loop_readout_logits,
            "loop_hiddens": loop_hiddens,
        }
        if cap is not None:
            out["routes"] = torch.stack(cap["ids"], dim=1).numpy()
            out["weights"] = torch.stack(cap["weights"], dim=1).numpy()
            out["entropy"] = torch.stack(cap["entropy"], dim=1).numpy()
            out["margin"] = torch.stack(cap["margin"], dim=1).numpy()
        return out

    def build_spine_pool_by_layer(self, spine_routes: np.ndarray) -> dict[int, torch.Tensor]:
        """Build per-physical-layer boolean expert pool mask `[E]` from spine routes `[V, K]`."""
        pools: dict[int, torch.Tensor] = {}
        for lid in range(len(self.model.layers)):
            mask = torch.zeros(self.num_experts, dtype=torch.bool, device=self.device)
            pools[lid] = mask
        for v_idx, v in enumerate(self.topo):
            lid = int(v["layer"])
            for e in spine_routes[v_idx]:
                ei = int(e)
                if 0 <= ei < self.num_experts:
                    pools[lid][ei] = True
        return pools

    def draft_shallow_rollout_parasitic(
        self,
        anchor_token: int,
        draft_k: int,
        *,
        draft_loops: int = 3,
        spine_pool_by_layer: dict[int, torch.Tensor] | None = None,
        slack_delta_b: int = 0,
        mode: str = "unconstrained",
        track_stats: bool = False,
    ) -> tuple[list[int], list[float], dict[str, Any]]:
        """Propose `draft_k` shallow self-draft tokens with optional Parasitic Restricted Routing.

        STRICT §17.7 KV ISOLATION:
          Always operates on a shallow list copy `temp_caches = list(self.visit_caches)` and
          discards `temp_caches` immediately upon return. NEVER mutates `self.visit_caches`
          or `self.cache_len`!
        """
        model = self.model
        temp_caches = list(self.visit_caches)
        cur_cache_len = self.cache_len
        cur_tok = int(anchor_token)

        pool_state: dict[int, torch.Tensor] | None = None
        slack_state: dict[int, int] | None = None
        if mode != "unconstrained" and spine_pool_by_layer is not None:
            pool_state = {lid: m.clone() for lid, m in spine_pool_by_layer.items()}
            slack_state = {lid: int(slack_delta_b) for lid in spine_pool_by_layer}

        tracker: dict[str, Any] | None = None
        if track_stats or (mode != "unconstrained" and pool_state is not None):
            tracker = {
                "pool_by_layer": pool_state if pool_state is not None else {},
                "slack_by_layer": slack_state if slack_state is not None else {},
                "visit_experts": defaultdict(set),
                "active_slots": 0,
                "total_slots": 0,
            }

        draft_ids: list[int] = []
        draft_probs: list[float] = []

        for _step in range(draft_k):
            tokens = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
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
                    hidden = self._run_layer_visit(
                        v_idx,
                        layer_id,
                        hidden,
                        freqs_cis,
                        temp_caches,
                        parasitic_pool=(tracker["pool_by_layer"].get(layer_id) if (tracker and mode != "unconstrained") else None),
                        parasitic_slack_rem=(tracker["slack_by_layer"].get(layer_id, 0) if (tracker and mode != "unconstrained") else 0),
                        parasitic_mode=mode,
                        parasitic_tracker=tracker,
                    )
                    if (
                        model.dense_prelude_input_injection_module is not None
                        and layer_id == model.dense_prelude_source_layer
                    ):
                        dense_prelude_embeddings = hidden
            else:
                v_idx = 0
                for layer_id in range(model.loop_start_layer):
                    hidden = self._run_layer_visit(
                        v_idx,
                        layer_id,
                        hidden,
                        freqs_cis,
                        temp_caches,
                        parasitic_pool=(tracker["pool_by_layer"].get(layer_id) if (tracker and mode != "unconstrained") else None),
                        parasitic_slack_rem=(tracker["slack_by_layer"].get(layer_id, 0) if (tracker and mode != "unconstrained") else 0),
                        parasitic_mode=mode,
                        parasitic_tracker=tracker,
                    )
                    v_idx += 1
                input_embeds = model._recurrence_input(hidden)
                state = model.initialize_recurrent_state(input_embeds, cache_len=cur_cache_len)
                for _ in range(min(draft_loops, model.loop_times)):
                    if model.input_injection is not None:
                        state = model.input_injection(state, input_embeds)
                    for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                        state = self._run_layer_visit(
                            v_idx,
                            layer_id,
                            state,
                            freqs_cis,
                            temp_caches,
                            parasitic_pool=(tracker["pool_by_layer"].get(layer_id) if (tracker and mode != "unconstrained") else None),
                            parasitic_slack_rem=(tracker["slack_by_layer"].get(layer_id, 0) if (tracker and mode != "unconstrained") else 0),
                            parasitic_mode=mode,
                            parasitic_tracker=tracker,
                        )
                        v_idx += 1
                coda_v_start = model.loop_start_layer + model.loop_times * (
                    model.loop_end_layers - model.loop_start_layer
                )
                hidden = state
                for offset, layer_id in enumerate(range(model.loop_end_layers, model.num_layers)):
                    hidden = self._run_layer_visit(
                        coda_v_start + offset,
                        layer_id,
                        hidden,
                        freqs_cis,
                        temp_caches,
                        parasitic_pool=(tracker["pool_by_layer"].get(layer_id) if (tracker and mode != "unconstrained") else None),
                        parasitic_slack_rem=(tracker["slack_by_layer"].get(layer_id, 0) if (tracker and mode != "unconstrained") else 0),
                        parasitic_mode=mode,
                        parasitic_tracker=tracker,
                    )

            cur_cache_len += 1
            logits = model._finish_forward(hidden, None, None)[0, 0].float()
            probs = torch.softmax(logits, dim=-1)
            nxt = int(logits.argmax(dim=-1).item())
            draft_ids.append(nxt)
            draft_probs.append(float(probs[nxt].item()))
            cur_tok = nxt

        # Discard temp_caches explicitly (§17.7 isolation)
        del temp_caches
        stats: dict[str, Any] = {}
        if tracker is not None:
            vis_counts = [len(s) for s in tracker["visit_experts"].values()]
            stats["mean_unique_draft_experts_per_visit"] = float(np.mean(vis_counts)) if vis_counts else 0.0
            stats["active_slot_rate"] = float(tracker["active_slots"] / max(1, tracker["total_slots"]))
        return draft_ids, draft_probs, stats

    def verify_with_shedding(
        self,
        block_ids: Sequence[int],
        draft_probs: Sequence[float],
        *,
        cut_loop: int = 0,
        probe_fn: Callable[[torch.Tensor, Sequence[float], dict[str, Any]], int] | None = None,
        keep_k_override: int | None = None,
        temperature: float = 0.0,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
        start_out_pos: int = 0,
    ) -> dict[str, Any]:
        """Lockstep verification with Mid-Loop Physical Shedding after Loop `cut_loop` (0-indexed).

        1. Runs Prelude + Loop 0..`cut_loop` on all `1 + k` tokens.
        2. Evaluates `probe_fn(h_cut, draft_probs, loop_cut_stats)` to obtain `keep_k in 0..k`.
        3. Physically slices active tensors to `[1 + keep_k]` BEFORE Loop `cut_loop+1..R-1` + Coda.
        4. Verifies surviving prefix `[0..keep_k]` using Greedy (T=0) or Position-Fixed Gumbel-Max
           (T>0) and calls `truncate_all(base_len + 1 + acc_len)`.
        """
        model = self.model
        k_cur = len(block_ids) - 1
        base_len = self.cache_len
        tokens = torch.tensor([list(block_ids)], dtype=torch.long, device=self.device)
        hidden = model.embed(tokens)
        freqs_cis = (
            None
            if model.rope is None
            else model.rope.get_freqs_cis(base_len, base_len + 1 + k_cur, hidden.device)
        )

        # Capture routing stats ONLY on GPU during `cut_loop` visits when probe_fn is active (zero per-layer host sync!)
        need_probe = (probe_fn is not None) and (keep_k_override is None) and (k_cur > 0)
        cut_cap = {"ids": [], "entropy": []} if need_probe else None
        prev_cap = {"ids": [], "entropy": []} if (need_probe and cut_loop > 0) else None
        keep_k = k_cur if keep_k_override is None else max(0, min(k_cur, int(keep_k_override)))

        if self.arch == "transformer":
            input_embeddings = hidden
            dense_prelude_embeddings = None
            layers_per_loop = len(model.layers)
            cut_visit_end = (cut_loop + 1) * layers_per_loop - 1
            for v_idx, layer_id in enumerate(model.execution_schedule):
                r_idx = v_idx // layers_per_loop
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

                cap_here = None
                if need_probe and r_idx == cut_loop:
                    cap_here = cut_cap
                elif need_probe and cut_loop > 0 and r_idx == cut_loop - 1:
                    cap_here = prev_cap

                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches, capture_gpu=cap_here
                )
                if (
                    model.dense_prelude_input_injection_module is not None
                    and layer_id == model.dense_prelude_source_layer
                ):
                    dense_prelude_embeddings = hidden

                if v_idx == cut_visit_end and k_cur > 0:
                    if need_probe and probe_fn is not None:
                        h_cut = _rms_norm_hidden(hidden[0])
                        keep_k = max(
                            0,
                            min(
                                k_cur,
                                int(probe_fn(h_cut, draft_probs, {"cut_cap": cut_cap, "prev_cap": prev_cap})),
                            ),
                        )
                    if keep_k < k_cur:
                        active_len = 1 + keep_k
                        hidden = hidden[:, :active_len, :].contiguous()
                        input_embeddings = input_embeddings[:, :active_len, :].contiguous()
                        if dense_prelude_embeddings is not None:
                            dense_prelude_embeddings = dense_prelude_embeddings[:, :active_len, :].contiguous()
                        if model.rope is not None:
                            freqs_cis = model.rope.get_freqs_cis(
                                base_len, base_len + active_len, hidden.device
                            )
        else:
            v_idx = 0
            for layer_id in range(model.loop_start_layer):
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches
                )
                v_idx += 1
            input_embeds = model._recurrence_input(hidden)
            state = model.initialize_recurrent_state(input_embeds, cache_len=base_len)
            for r_idx in range(model.loop_times):
                if model.input_injection is not None:
                    state = model.input_injection(state, input_embeds)
                cap_here = None
                if need_probe and r_idx == cut_loop:
                    cap_here = cut_cap
                elif need_probe and cut_loop > 0 and r_idx == cut_loop - 1:
                    cap_here = prev_cap
                for layer_id in range(model.loop_start_layer, model.loop_end_layers):
                    state = self._run_layer_visit(
                        v_idx, layer_id, state, freqs_cis, self.visit_caches, capture_gpu=cap_here
                    )
                    v_idx += 1
                if r_idx == cut_loop and k_cur > 0:
                    if need_probe and probe_fn is not None:
                        h_cut = _rms_norm_hidden(state[0])
                        keep_k = max(
                            0,
                            min(
                                k_cur,
                                int(probe_fn(h_cut, draft_probs, {"cut_cap": cut_cap, "prev_cap": prev_cap})),
                            ),
                        )
                    if keep_k < k_cur:
                        active_len = 1 + keep_k
                        state = state[:, :active_len, :].contiguous()
                        input_embeds = input_embeds[:, :active_len, :].contiguous()
                        if model.rope is not None:
                            freqs_cis = model.rope.get_freqs_cis(
                                base_len, base_len + active_len, state.device
                            )
            hidden = state
            for layer_id in range(model.loop_end_layers, model.num_layers):
                hidden = self._run_layer_visit(
                    v_idx, layer_id, hidden, freqs_cis, self.visit_caches
                )
                v_idx += 1

        logits = model._finish_forward(hidden, None, None)[0]  # [1 + keep_k, V]

        # Exact verification on surviving slots 0..keep_k (Greedy or Position-Fixed Gumbel-Max §17.1)
        draft_ids = list(block_ids[1:])
        acc_len = 0
        committed_tokens: list[int] = []
        tok_pred = position_fixed_gumbel_sample(
            logits[0], out_pos=start_out_pos, temperature=temperature, seed=seed
        )
        committed_tokens.append(tok_pred)
        for j in range(keep_k):
            if int(draft_ids[j]) == tok_pred:
                acc_len += 1
                tok_pred = position_fixed_gumbel_sample(
                    logits[j + 1],
                    out_pos=start_out_pos + acc_len,
                    temperature=temperature,
                    seed=seed,
                )
                committed_tokens.append(tok_pred)
            else:
                break

        next_anchor = committed_tokens[-1]
        self.truncate_all(base_len + 1 + acc_len)
        return {
            "committed_tokens": committed_tokens,
            "next_anchor": next_anchor,
            "accepted_len": acc_len,
            "keep_k": keep_k,
            "draft_k": k_cur,
            "logits": logits,
        }

    def verify_wavefront_block(
        self,
        block_ids: Sequence[int],
        draft_probs: Sequence[float],
        *,
        stage_width: int | None = None,
        cut_loop: int = 0,
        enable_shedding: bool = False,
        slot_accept_prob_fn: Callable[[torch.Tensor, torch.Tensor, float, float, float, float, int], float] | None = None,
        shed_tau: float = 0.5,
        keep_k_override: int | None = None,
        temperature: float = 0.0,
        seed: int = DEFAULT_BOOTSTRAP_SEED,
        start_out_pos: int = 0,
    ) -> dict[str, Any]:
        """Real Live Diagonal WaveFront verification (+ optional Loop-1 Mid-Loop Shedding).

        Executes mixed-loop token groups in a SINGLE physical MoE call per physical core layer per
        WaveFront step while keeping per-loop KV caches 100% exact. When `enable_shedding=True`,
        slots whose causal survival `1 - P_j >= shed_tau` right after Loop `cut_loop` are dropped
        immediately from `in_flight` AND downstream un-admitted slots `>= j` are prevented from
        entering Prelude or Loop 0!
        """
        model = self.model
        k_cur = len(block_ids) - 1
        n_block = len(block_ids)
        base_len = self.cache_len
        num_loops = self.num_loops
        sw = (
            int(stage_width)
            if stage_width is not None
            else max(1, math.ceil(n_block / max(1, num_loops)))
        )

        # Admitting limit (can tighten dynamically upon Mid-Loop Shedding!)
        admit_limit = n_block if keep_k_override is None else min(n_block, 1 + max(0, int(keep_k_override)))
        next_slot_to_admit = 0
        in_flight: list[_WaveFrontGroup] = []

        # Per-block causal GPU state for WaveFront + Mid-Loop Shedding (zero per-layer host sync!)
        h_cut_by_slot: dict[int, torch.Tensor] = {}
        routes_cut_by_slot: dict[int, list[torch.Tensor]] = {}
        routes_prev_by_slot: dict[int, list[torch.Tensor]] = {}
        ent_cut_by_slot: dict[int, list[torch.Tensor]] = {}
        seen_union_mask: torch.Tensor | None = None  # [V_cut, E] bool on device
        p_surv_by_slot: dict[int, float] = {0: 1.0}
        effective_keep_k = k_cur if keep_k_override is None else max(0, min(k_cur, int(keep_k_override)))
        shed_triggered = False

        # Verification cursor inside this block
        draft_ids = list(block_ids[1:])
        acc_len = 0
        committed_tokens: list[int] = []
        expected_next_slot = 0  # slot index whose logits we are verifying next
        prev_sampled_tok: int | None = None
        wf_steps = 0
        core_layer_calls = 0
        tokens_processed_core = 0
        coda_tokens_processed = 0

        max_steps = n_block + num_loops + 4
        while wf_steps < max_steps:
            # 1. Admit next `sw` tokens into Prelude + Loop 0 if within `admit_limit`
            if next_slot_to_admit < admit_limit:
                end_slot = min(admit_limit, next_slot_to_admit + sw)
                admit_slots = list(range(next_slot_to_admit, end_slot))
                admit_toks = [int(block_ids[s]) for s in admit_slots]
                start_pos = base_len + next_slot_to_admit
                w_admit = len(admit_slots)
                tok_t = torch.tensor([admit_toks], dtype=torch.long, device=self.device)
                h_admit = model.embed(tok_t)
                f_admit = (
                    None
                    if model.rope is None
                    else model.rope.get_freqs_cis(start_pos, start_pos + w_admit, h_admit.device)
                )
                if self.arch == "transformer":
                    grp = _WaveFrontGroup(
                        start_pos=start_pos,
                        block_slots=admit_slots,
                        loop=0,
                        hidden=h_admit,
                        freqs_cis=f_admit,
                        input_embeddings=h_admit,
                        dense_prelude_embeddings=None,
                    )
                else:
                    for v_idx, layer_id in self.prelude_visits:
                        h_admit = self._run_layer_visit(
                            v_idx, layer_id, h_admit, f_admit, self.visit_caches
                        )
                    inp_emb = model._recurrence_input(h_admit)
                    st_init = model.initialize_recurrent_state(inp_emb, cache_len=start_pos)
                    grp = _WaveFrontGroup(
                        start_pos=start_pos,
                        block_slots=admit_slots,
                        loop=0,
                        hidden=st_init,
                        freqs_cis=f_admit,
                        input_embeds=inp_emb,
                    )
                in_flight.append(grp)
                next_slot_to_admit = end_slot

            if not in_flight:
                break

            # 2. Execute Core: ONE physical MoE call per physical core layer across ALL in-flight groups!
            need_cut_stats = enable_shedding and (slot_accept_prob_fn is not None)
            if self.arch == "huginn" and model.input_injection is not None:
                for g in in_flight:
                    g.hidden = model.input_injection(g.hidden, g.input_embeds)

            for lid in self.core_layers:
                layer = model.layers[lid]
                y_list: list[torch.Tensor] = []
                for g in in_flight:
                    if self.arch == "transformer":
                        if (
                            model.loop_input_injection_module is not None
                            and lid == model.loop_start_layer
                        ):
                            g.hidden = model.loop_input_injection_module(g.hidden, g.input_embeddings)
                        if (
                            model.dense_prelude_input_injection_module is not None
                            and lid in model.dense_prelude_input_layers
                        ):
                            g.hidden = model.dense_prelude_input_injection_module(
                                g.hidden, g.dense_prelude_embeddings
                            )
                    v_idx = self.core_visit_lookup[(lid, g.loop)]
                    y_g, new_cache = layer.attention(
                        g.hidden, g.freqs_cis, None, False, True, self.visit_caches[v_idx]
                    )
                    self.visit_caches[v_idx] = new_cache
                    y_list.append(y_g)

                # Single physical MoE execution across ALL mixed-loop groups!
                cap_now = need_cut_stats and any(
                    g.loop == cut_loop or (cut_loop > 0 and g.loop == cut_loop - 1) for g in in_flight
                )
                out_list, moe_stats = self._run_moe_combined_batch(lid, y_list, capture_stats_gpu=cap_now)
                core_layer_calls += 1
                tokens_processed_core += sum(len(g.block_slots) for g in in_flight)

                # Record cut-loop / prev-loop routing stats ON GPU (zero per-layer host sync!)
                if moe_stats is not None:
                    row_off = 0
                    for g in in_flight:
                        w_g = len(g.block_slots)
                        if g.loop == cut_loop:
                            for local_i, sl in enumerate(g.block_slots):
                                routes_cut_by_slot.setdefault(sl, []).append(moe_stats["ids"][row_off + local_i])
                                ent_cut_by_slot.setdefault(sl, []).append(moe_stats["entropy"][row_off + local_i])
                        elif cut_loop > 0 and g.loop == cut_loop - 1:
                            for local_i, sl in enumerate(g.block_slots):
                                routes_prev_by_slot.setdefault(sl, []).append(moe_stats["ids"][row_off + local_i])
                        row_off += w_g

                for g, out_g in zip(in_flight, out_list):
                    g.hidden = out_g
                    if (
                        self.arch == "transformer"
                        and model.dense_prelude_input_injection_module is not None
                        and lid == model.dense_prelude_source_layer
                    ):
                        g.dense_prelude_embeddings = g.hidden

            # 3. Advance loop counters & apply Mid-Loop Shedding for any group finishing `cut_loop`
            for g in in_flight:
                g.loop += 1

            if enable_shedding and (slot_accept_prob_fn is not None) and not shed_triggered:
                cut_slot_boundary: int | None = None
                for g in in_flight:
                    if g.loop != cut_loop + 1:
                        continue
                    h_g = _rms_norm_hidden(g.hidden[0])
                    for local_i, sl in enumerate(g.block_slots):
                        h_cut_by_slot[sl] = h_g[local_i]
                        cur_r_list = routes_cut_by_slot.get(sl, [])
                        cur_pres: torch.Tensor | None = None
                        if cur_r_list:
                            r_mat = torch.stack(cur_r_list, dim=0).long()  # [V_cut, K]
                            cur_pres = torch.zeros(
                                (r_mat.shape[0], self.num_experts), dtype=torch.bool, device=r_mat.device
                            )
                            cur_pres.scatter_(1, r_mat, True)
                        if sl == 0:
                            p_surv_by_slot[0] = 1.0
                            if cur_pres is not None:
                                seen_union_mask = cur_pres
                            continue
                        # Parent sl-1 is guaranteed causal & already recorded in h_cut_by_slot
                        h_parent = h_cut_by_slot[sl - 1]
                        h_child = h_cut_by_slot[sl]
                        dp = float(draft_probs[sl - 1]) if sl - 1 < len(draft_probs) else 0.5
                        if cur_pres is not None:
                            if seen_union_mask is None:
                                delta_c = float(cur_pres.sum(dim=-1).float().mean().item())
                                seen_union_mask = cur_pres
                            else:
                                delta_c = float((cur_pres & ~seen_union_mask).sum(dim=-1).float().mean().item())
                                seen_union_mask = seen_union_mask | cur_pres
                        else:
                            delta_c = 0.0
                        ent_list = ent_cut_by_slot.get(sl)
                        ent_c = float(torch.stack(ent_list).mean().item()) if ent_list else 0.0
                        jump_c = 0.0
                        if cut_loop > 0 and cur_pres is not None:
                            pr_prev = routes_prev_by_slot.get(sl, [])
                            if pr_prev and len(pr_prev) == len(cur_r_list):
                                p_mat = torch.stack(pr_prev, dim=0).long()
                                prev_pres = torch.zeros_like(cur_pres)
                                prev_pres.scatter_(1, p_mat, True)
                                ov = (prev_pres & cur_pres).sum(dim=-1).float() / max(1, int(p_mat.shape[1]))
                                jump_c = float((1.0 - ov).mean().item())
                        p_hat = float(
                            slot_accept_prob_fn(h_parent, h_child, dp, delta_c, ent_c, jump_c, sl)
                        )
                        p_surv = p_surv_by_slot.get(sl - 1, 1.0) * p_hat
                        p_surv_by_slot[sl] = p_surv
                        if (1.0 - p_surv) >= shed_tau:
                            cut_slot_boundary = sl
                            break
                    if cut_slot_boundary is not None:
                        break

                if cut_slot_boundary is not None:
                    shed_triggered = True
                    effective_keep_k = min(effective_keep_k, cut_slot_boundary - 1)
                    admit_limit = min(admit_limit, cut_slot_boundary)
                    # Physically drop all slots >= cut_slot_boundary from in_flight!
                    new_in_flight: list[_WaveFrontGroup] = []
                    for g in in_flight:
                        keep_indices = [i for i, sl in enumerate(g.block_slots) if sl < cut_slot_boundary]
                        if not keep_indices:
                            continue
                        if len(keep_indices) == len(g.block_slots):
                            new_in_flight.append(g)
                        else:
                            m_keep = len(keep_indices)
                            g.block_slots = g.block_slots[:m_keep]
                            g.hidden = g.hidden[:, :m_keep, :].contiguous()
                            if g.input_embeddings is not None:
                                g.input_embeddings = g.input_embeddings[:, :m_keep, :].contiguous()
                            if g.dense_prelude_embeddings is not None:
                                g.dense_prelude_embeddings = g.dense_prelude_embeddings[:, :m_keep, :].contiguous()
                            if g.input_embeds is not None:
                                g.input_embeds = g.input_embeds[:, :m_keep, :].contiguous()
                            if model.rope is not None:
                                g.freqs_cis = model.rope.get_freqs_cis(
                                    g.start_pos, g.start_pos + m_keep, g.hidden.device
                                )
                            new_in_flight.append(g)
                    in_flight = new_in_flight

            # 4. Run Coda & exact verification on any group finishing Loop R-1
            finishing = [g for g in in_flight if g.loop >= num_loops]
            still_flying = [g for g in in_flight if g.loop < num_loops]

            rejected_or_done = False
            if finishing:
                finishing.sort(key=lambda x: x.start_pos)
                for fg in finishing:
                    h_fin = fg.hidden
                    if self.arch == "huginn":
                        for v_idx, lid in self.coda_visits:
                            h_fin = self._run_layer_visit(
                                v_idx, lid, h_fin, fg.freqs_cis, self.visit_caches
                            )
                        coda_tokens_processed += len(fg.block_slots)
                    logits_g = model._finish_forward(h_fin, None, None)[0]  # [w_g, V]

                    for local_i, sl in enumerate(fg.block_slots):
                        if sl != expected_next_slot:
                            continue
                        if sl == 0:
                            # Anchor slot always commits its true target token for position +1
                            tok_pred = position_fixed_gumbel_sample(
                                logits_g[local_i],
                                out_pos=start_out_pos,
                                temperature=temperature,
                                seed=seed,
                            )
                            committed_tokens.append(tok_pred)
                            prev_sampled_tok = tok_pred
                            expected_next_slot = 1
                            if effective_keep_k == 0 or k_cur == 0:
                                rejected_or_done = True
                                break
                            # Immediately check draft 1 against anchor's target prediction!
                            if int(draft_ids[0]) != tok_pred:
                                rejected_or_done = True
                                break
                        else:
                            # Reaching sl >= 1 means draft_ids[sl-1] already matched prev_sampled_tok!
                            acc_len += 1
                            tok_pred = position_fixed_gumbel_sample(
                                logits_g[local_i],
                                out_pos=start_out_pos + acc_len,
                                temperature=temperature,
                                seed=seed,
                            )
                            committed_tokens.append(tok_pred)
                            prev_sampled_tok = tok_pred
                            expected_next_slot = sl + 1
                            if sl >= effective_keep_k or sl >= k_cur:
                                rejected_or_done = True
                                break
                            if int(draft_ids[sl]) != tok_pred:
                                rejected_or_done = True
                                break
                    if rejected_or_done:
                        break

            wf_steps += 1
            if rejected_or_done:
                in_flight = []
                break
            in_flight = still_flying

        next_anchor = committed_tokens[-1]
        self.truncate_all(base_len + 1 + acc_len)
        return {
            "committed_tokens": committed_tokens,
            "next_anchor": next_anchor,
            "accepted_len": acc_len,
            "keep_k": effective_keep_k,
            "draft_k": k_cur,
            "stage_width": sw,
            "wf_steps": wf_steps,
            "core_layer_calls": core_layer_calls,
            "tokens_processed_core": tokens_processed_core,
            "coda_tokens_processed": coda_tokens_processed,
            "shed_triggered": shed_triggered,
        }


# ---------------------------------------------------------------------------
# 2. §17.6 Uncontaminated Probe Training & `h_loop1` Coda-Bypass GPU MLP
# ---------------------------------------------------------------------------


class LoopCodaBypassProbe(nn.Module):
    """Lightweight GPU bottleneck MLP predicting P(accept_j | valid prefix) from paired (h[j-1], h[j]) + scalars.

    Zero `lm_head` cost at runtime: takes normalized Loop-1 (or Loop-2) hidden states directly
    plus causal draft/routing scalars (`scalar_dim` features).
    """

    def __init__(
        self,
        hidden_dim: int,
        scalar_dim: int,
        *,
        bottleneck_dim: int = 32,
        mlp_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.scalar_dim = int(scalar_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.parent_proj = nn.Linear(hidden_dim, bottleneck_dim)
        self.child_proj = nn.Linear(hidden_dim, bottleneck_dim)
        in_dim = bottleneck_dim * 3 + scalar_dim
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, mlp_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(mlp_dim, 1)
        self.register_buffer("scalar_mean", torch.zeros(scalar_dim, dtype=torch.float32))
        self.register_buffer("scalar_std", torch.ones(scalar_dim, dtype=torch.float32))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def set_scalar_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.scalar_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.scalar_mean.device))
        safe_std = np.where(std < 1e-6, 1.0, std)
        self.scalar_std.copy_(torch.as_tensor(safe_std, dtype=torch.float32, device=self.scalar_std.device))

    def forward_logits(
        self,
        h_parent: torch.Tensor,
        h_child: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        p = self.parent_proj(h_parent.float())
        c = self.child_proj(h_child.float())
        s_norm = (scalars.float() - self.scalar_mean) / self.scalar_std
        fused = torch.cat([p, c, p * c, s_norm], dim=-1)
        z = F.silu(self.fc1(self.norm(fused)))
        z = self.drop(z)
        return self.fc2(z).squeeze(-1)

    def predict_accept_prob(
        self,
        h_parent: torch.Tensor,
        h_child: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward_logits(h_parent, h_child, scalars)
        return torch.sigmoid(logits / self.temperature.clamp_min(0.1))


def _extract_step_slot_features(
    step: dict[str, Any],
    topo: Sequence[dict[str, Any]],
    cut_loop: int,
) -> list[dict[str, Any]]:
    """Extract strictly causal per-slot features at `cut_loop` (0-indexed) for one verify step.

    Explicitly enforces §17.6 parent-child hidden indexing:
      - `h_parent = h_cut[j - 1]` (predicts draft slot `j`)
      - `h_child  = h_cut[j]`     (draft slot `j` after completing `cut_loop`)
    """
    routes = np.asarray(step["routes"])
    k_cur = int(routes.shape[0]) - 1
    if k_cur <= 0:
        return []
    acc_len = max(0, min(k_cur, int(step["accepted_len"])))
    core_layers = sorted({int(v["layer"]) for v in topo if v["stage"] == "core"})
    visit_lookup = {(int(v["layer"]), int(v["loop"])): idx for idx, v in enumerate(topo)}
    cut_visits = [visit_lookup[(lid, cut_loop)] for lid in core_layers if (lid, cut_loop) in visit_lookup]
    prev_visits = (
        [visit_lookup[(lid, cut_loop - 1)] for lid in core_layers if (lid, cut_loop - 1) in visit_lookup]
        if cut_loop > 0
        else []
    )

    draft_probs = step.get("draft_probs") or []
    ro_map = step.get("readout_by_loop") or {}
    ro = ro_map.get(cut_loop) or ro_map.get(str(cut_loop)) or {}
    ro_probs = ro.get("draft_prob") or []
    ro_match = ro.get("top1_match") or []
    ro_ent = ro.get("readout_entropy") or []

    gate_ent = step.get("gate_entropy")
    gate_ent_arr = np.asarray(gate_ent, dtype=np.float64) if gate_ent is not None else None
    gate_mar = step.get("gate_margin")
    gate_mar_arr = np.asarray(gate_mar, dtype=np.float64) if gate_mar is not None else None

    h_map = step.get("h_by_loop") or {}
    h_cut = h_map.get(cut_loop)
    if h_cut is None:
        h_cut = h_map.get(str(cut_loop))
    if h_cut is not None and not isinstance(h_cut, np.ndarray):
        h_cut = h_cut.detach().cpu().numpy()

    out: list[dict[str, Any]] = []
    for j in range(1, k_cur + 1):
        dp = float(draft_probs[j - 1]) if j - 1 < len(draft_probs) else 0.5
        rp = float(ro_probs[j - 1]) if j - 1 < len(ro_probs) else 0.5
        rm = 1.0 if (j - 1 < len(ro_match) and ro_match[j - 1]) else 0.0
        re = float(ro_ent[j - 1]) if j - 1 < len(ro_ent) else 0.0

        d_vals = []
        for v in cut_visits:
            prev_u = {int(e) for e in routes[:j, v].reshape(-1) if int(e) >= 0}
            cur_u = {int(e) for e in routes[j, v] if int(e) >= 0}
            d_vals.append(len(cur_u - prev_u))
        delta_c = float(np.mean(d_vals)) if d_vals else 0.0
        ent_c = float(gate_ent_arr[j, cut_visits].mean()) if (gate_ent_arr is not None and cut_visits) else 0.0
        mar_c = float(gate_mar_arr[j, cut_visits].mean()) if (gate_mar_arr is not None and cut_visits) else 0.0
        jump_c = 0.0
        if prev_visits and len(prev_visits) == len(cut_visits):
            jump_c = float(
                np.mean(
                    [
                        1.0 - _overlap_and_jaccard(routes[j, vp], routes[j, vc])[0]
                        for vp, vc in zip(prev_visits, cut_visits)
                    ]
                )
            )

        # Zero-lm_head causal scalar vector (6 dims) for Coda-bypass probe
        bypass_scalars = [
            math.log(max(dp, 1e-6)),
            dp,
            delta_c,
            ent_c,
            jump_c,
            float(j) / 8.0,
        ]
        # Full scalar vector (9 dims, includes shallow readout) for scalar_clean_fusion baseline
        full_scalars = [
            math.log(max(dp, 1e-6)),
            dp,
            math.log(max(rp, 1e-6)),
            rm,
            re,
            delta_c,
            ent_c,
            mar_c,
            jump_c,
            float(j) / 8.0,
        ]

        valid_prefix = j <= min(k_cur, acc_len + 1)
        y_accept = 1.0 if j <= acc_len else 0.0

        rec: dict[str, Any] = {
            "slot": j,
            "is_accepted": j <= acc_len,
            "valid_prefix": valid_prefix,
            "y_accept": y_accept,
            "draft_prob": dp,
            "draft_vec": [math.log(max(dp, 1e-6)), dp],
            "bypass_scalars": bypass_scalars,
            "full_scalars": full_scalars,
        }
        if h_cut is not None and j < int(h_cut.shape[0]):
            rec["h_parent"] = h_cut[j - 1]  # §17.6: parent predicting slot j
            rec["h_child"] = h_cut[j]       # §17.6: child slot j after cut_loop
        out.append(rec)
    return out


def _eval_causal_pareto(
    items: Sequence[dict[str, Any]],
    score_key: str,
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    """Evaluate causal prefix survival `P_j = prod_{s=1..j} p_hat_s`, shedding at first `1 - P_j >= tau`."""
    tot_acc_orig = sum(it["acc_len"] for it in items)
    tot_waste_orig = sum(it["deep_waste_orig"] for it in items)
    tot_deep_orig = sum(it["deep_total_by_keep"][it["k_cur"]][0] for it in items)
    pts = []
    for tau in thresholds:
        acc_lost = 0
        waste_saved = 0
        deep_saved = 0
        kept_sum = 0
        total_slots = 0
        for it in items:
            keep_k = it["k_cur"]
            p_surv = 1.0
            for sf in it["slots"]:
                p_surv *= float(sf[score_key])
                if (1.0 - p_surv) >= tau:
                    keep_k = sf["slot"] - 1
                    break
            kept_sum += keep_k
            total_slots += it["k_cur"]
            acc_lost += it["acc_len"] - min(it["acc_len"], keep_k)
            t_orig, _, wa_orig = it["deep_total_by_keep"][it["k_cur"]]
            t_new, _, wa_new = it["deep_total_by_keep"][keep_k]
            deep_saved += t_orig - t_new
            waste_saved += wa_orig - wa_new
        pts.append(
            {
                "tau": float(tau),
                "accepted_prefix_damage_rate": float(acc_lost / max(1, tot_acc_orig)),
                "deep_wasted_expert_savings_rate": float(waste_saved / max(1, tot_waste_orig)),
                "deep_total_expert_savings_rate": float(deep_saved / max(1, tot_deep_orig)),
                "mean_kept_draft_slots": float(kept_sum / max(1, len(items))),
                "shed_slot_frac": float(1.0 - kept_sum / max(1, total_slots)),
            }
        )
    return pts


def _request_bootstrap_auroc(
    items: Sequence[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float],
    *,
    valid_prefix_only: bool,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute point AUROC and 1,500x request-level bootstrap 95% CI."""
    by_req: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for it in items:
        rid = str(it["request_id"])
        p_surv = 1.0
        for sf in it["slots"]:
            p_surv *= float(score_fn(sf))
            if valid_prefix_only and not sf["valid_prefix"]:
                continue
            label_rej = 0 if sf["is_accepted"] else 1
            risk = (1.0 - float(score_fn(sf))) if valid_prefix_only else (1.0 - p_surv)
            by_req[rid].append((label_rej, risk))

    rids = sorted(by_req)
    all_y = [y for r in rids for y, _ in by_req[r]]
    all_s = [s for r in rids for _, s in by_req[r]]
    point = _auroc(all_y, all_s)
    if point is None or len(rids) < 2:
        return {"point": point, "ci95_low": point, "ci95_high": point, "n_requests": len(rids), "n_slots": len(all_y)}

    rng = np.random.default_rng(seed)
    boot_vals = []
    n_r = len(rids)
    req_arrays = [
        (np.asarray([y for y, _ in by_req[r]], dtype=np.int32), np.asarray([s for _, s in by_req[r]], dtype=np.float64))
        for r in rids
    ]
    for _ in range(resamples):
        pick = rng.integers(0, n_r, size=n_r)
        by = np.concatenate([req_arrays[i][0] for i in pick])
        bs = np.concatenate([req_arrays[i][1] for i in pick])
        au = _auroc(by, bs)
        if au is not None:
            boot_vals.append(au)
    if not boot_vals:
        return {"point": point, "ci95_low": point, "ci95_high": point, "n_requests": n_r, "n_slots": len(all_y)}
    lo, hi = np.quantile(boot_vals, [0.025, 0.975]).tolist()
    return {
        "point": float(point),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_requests": n_r,
        "n_slots": len(all_y),
    }


def _train_coda_bypass_probe(
    calib_items: Sequence[dict[str, Any]],
    *,
    hidden_dim: int,
    scalar_dim: int,
    device: torch.device,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
) -> tuple[LoopCodaBypassProbe, dict[str, Any]]:
    """Train `LoopCodaBypassProbe` strictly on uncontaminated valid-prefix `calib` slots (§17.6)."""
    torch.manual_seed(seed)
    # Split calib requests 80/20 internally for temperature calibration (still zero eval leakage!)
    calib_rids = sorted({str(it["request_id"]) for it in calib_items})
    val_rids = set(calib_rids[::5]) if len(calib_rids) >= 5 else set()
    train_rids = set(calib_rids) - val_rids

    tr_hp, tr_hc, tr_sc, tr_y = [], [], [], []
    va_hp, va_hc, va_sc, va_y = [], [], [], []
    n_excluded = 0
    for it in calib_items:
        is_val = str(it["request_id"]) in val_rids
        for sf in it["slots"]:
            if not sf["valid_prefix"]:
                n_excluded += 1
                continue
            if "h_parent" not in sf or "h_child" not in sf:
                continue
            if is_val:
                va_hp.append(sf["h_parent"])
                va_hc.append(sf["h_child"])
                va_sc.append(sf["bypass_scalars"])
                va_y.append(sf["y_accept"])
            else:
                tr_hp.append(sf["h_parent"])
                tr_hc.append(sf["h_child"])
                tr_sc.append(sf["bypass_scalars"])
                tr_y.append(sf["y_accept"])

    probe = LoopCodaBypassProbe(hidden_dim, scalar_dim).to(device)
    if len(tr_y) < 4:
        return probe, {
            "train_valid_slots": len(tr_y),
            "val_valid_slots": len(va_y),
            "contaminated_slots_excluded": n_excluded,
            "temperature": 1.0,
        }

    sc_np = np.asarray(tr_sc, dtype=np.float32)
    probe.set_scalar_stats(sc_np.mean(axis=0), sc_np.std(axis=0))

    X_hp = torch.as_tensor(np.stack(tr_hp, axis=0), dtype=torch.float32, device=device)
    X_hc = torch.as_tensor(np.stack(tr_hc, axis=0), dtype=torch.float32, device=device)
    X_sc = torch.as_tensor(sc_np, dtype=torch.float32, device=device)
    Y = torch.as_tensor(np.asarray(tr_y, dtype=np.float32), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n_samples = int(Y.shape[0])
    probe.train()
    for _ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for st in range(0, n_samples, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = probe.forward_logits(X_hp[idx], X_hc[idx], X_sc[idx])
            loss = F.binary_cross_entropy_with_logits(logits, Y[idx])
            loss.backward()
            opt.step()
        sched.step()

    probe.eval()
    # Temperature scaling on inner calib validation fold (zero eval leakage!)
    best_t = 1.0
    if len(va_y) >= 8 and len(set(va_y)) == 2:
        with torch.no_grad():
            V_hp = torch.as_tensor(np.stack(va_hp, axis=0), dtype=torch.float32, device=device)
            V_hc = torch.as_tensor(np.stack(va_hc, axis=0), dtype=torch.float32, device=device)
            V_sc = torch.as_tensor(np.asarray(va_sc, dtype=np.float32), dtype=torch.float32, device=device)
            V_y = torch.as_tensor(np.asarray(va_y, dtype=np.float32), dtype=torch.float32, device=device)
            v_logits = probe.forward_logits(V_hp, V_hc, V_sc)
            best_nll = float("inf")
            for t_cand in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
                nll = float(F.binary_cross_entropy_with_logits(v_logits / t_cand, V_y).item())
                if nll < best_nll:
                    best_nll = nll
                    best_t = t_cand
    probe.temperature.fill_(best_t)
    return probe, {
        "train_valid_slots": len(tr_y),
        "val_valid_slots": len(va_y),
        "contaminated_slots_excluded": n_excluded,
        "temperature": float(best_t),
    }


def _benchmark_probe_latency_us(
    probe: LoopCodaBypassProbe,
    *,
    k_slots: int = 7,
    device: torch.device,
    warmup: int = 20,
    repeats: int = 100,
) -> dict[str, Any]:
    """Measure single-step batched probe latency (`[k_slots, D]`) with CUDA Events (or perf_counter on CPU)."""
    probe.eval()
    hp = torch.randn(k_slots, probe.hidden_dim, dtype=torch.float16, device=device)
    hc = torch.randn(k_slots, probe.hidden_dim, dtype=torch.float16, device=device)
    sc = torch.randn(k_slots, probe.scalar_dim, dtype=torch.float32, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = probe.predict_accept_prob(hp, hc, sc)
        times_us: list[float] = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(repeats):
                ev0.record()
                _ = probe.predict_accept_prob(hp, hc, sc)
                ev1.record()
                ev1.synchronize()
                times_us.append(float(ev0.elapsed_time(ev1) * 1000.0))
        else:
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = probe.predict_accept_prob(hp, hc, sc)
                times_us.append(float((time.perf_counter() - t0) * 1e6))

    arr = np.asarray(times_us, dtype=np.float64)
    return {
        "device": str(device),
        "k_slots": int(k_slots),
        "median_us": float(np.median(arr)),
        "p95_us": float(np.quantile(arr, 0.95)),
        "mean_us": float(arr.mean()),
    }


def train_and_eval_phase2_probes(
    verify_steps: Sequence[dict[str, Any]],
    topo: Sequence[dict[str, Any]],
    *,
    cut_loops: Sequence[int] = (0,),
    device: torch.device | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    target_damage_rate: float = 0.02,
    probe_epochs: int = 25,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Train & evaluate strictly decontaminated §17.6 probes at each `cut_loop`.

    Compares on held-out `eval` requests (1,500x request-level bootstrap 95% CI):
      (a) `draft_prob_only` (clean causal chain)
      (b) `scalar_clean_fusion` (decontaminated §17.6 scalar logistic)
      (c) `h_loop{c+1}_coda_bypass_probe` (GPU bottleneck MLP on paired `(h[j-1], h[j])` + zero-lm_head scalars)

    Returns `(report_dict, trained_artifacts_by_cut_loop)` where `trained_artifacts_by_cut_loop[c]`
    holds the trained `probe` nn.Module, `tau_star` (selected strictly on `calib`!), and per-step
    predicted `keep_k` map for step-aligned joint analysis.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tau_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]
    report_by_cut: dict[str, Any] = {}
    artifacts_by_cut: dict[int, dict[str, Any]] = {}
    n_visits_total = len(topo)

    for cut_loop in cut_loops:
        saved_visits = [
            idx
            for idx, v in enumerate(topo)
            if v["stage"] == "coda" or (v["stage"] == "core" and int(v["loop"]) > cut_loop)
        ]
        if not saved_visits:
            continue
        depth_left_frac = float(len(saved_visits) / max(1, n_visits_total))

        items: list[dict[str, Any]] = []
        hidden_dim: int | None = None
        for st_idx, st in enumerate(verify_steps):
            routes = np.asarray(st["routes"])
            k_cur = int(routes.shape[0]) - 1
            if k_cur <= 0:
                continue
            acc_len = max(0, min(k_cur, int(st["accepted_len"])))
            slot_feats = _extract_step_slot_features(st, topo, cut_loop)
            if not slot_feats:
                continue
            if hidden_dim is None and "h_parent" in slot_feats[0]:
                hidden_dim = int(slot_feats[0]["h_parent"].shape[-1])

            # Precompute exact deep saved-visit expert counts for every keep_k in 0..k_cur
            deep_waste_orig = 0
            deep_total_by_keep = []
            for v in saved_visits:
                s_sp = {int(e) for e in routes[0, v] if int(e) >= 0}
                s_ac = {int(e) for e in routes[1 : acc_len + 1, v].reshape(-1) if int(e) >= 0} - s_sp
                s_wa = {int(e) for e in routes[acc_len + 1 :, v].reshape(-1) if int(e) >= 0} - (s_sp | s_ac)
                deep_waste_orig += len(s_wa)
            for keep_k in range(k_cur + 1):
                tot_u = rem_ex = rem_wa = 0
                for v in saved_visits:
                    s_sp = {int(e) for e in routes[0, v] if int(e) >= 0}
                    s_kept = {int(e) for e in routes[: keep_k + 1, v].reshape(-1) if int(e) >= 0}
                    tot_u += len(s_kept)
                    rem_ex += len(s_kept - s_sp)
                    if keep_k > acc_len:
                        s_ac = {int(e) for e in routes[1 : acc_len + 1, v].reshape(-1) if int(e) >= 0} - s_sp
                        s_wa_rem = {int(e) for e in routes[acc_len + 1 : keep_k + 1, v].reshape(-1) if int(e) >= 0} - (
                            s_sp | s_ac
                        )
                        rem_wa += len(s_wa_rem)
                deep_total_by_keep.append((tot_u, rem_ex, rem_wa))

            items.append(
                {
                    "step_global_idx": st_idx,
                    "request_id": str(st["request_id"]),
                    "domain": str(st.get("domain", "all")),
                    "calib_split": str(st.get("calib_split", "eval")),
                    "k_cur": k_cur,
                    "acc_len": acc_len,
                    "slots": slot_feats,
                    "deep_waste_orig": deep_waste_orig,
                    "deep_total_by_keep": deep_total_by_keep,
                }
            )

        calib_items = [it for it in items if it["calib_split"] == "calib"]
        eval_items = [it for it in items if it["calib_split"] == "eval"]
        if not calib_items:
            calib_items = items
        if not eval_items:
            eval_items = items

        # Strictly §17.6: collect ONLY valid-prefix slots 1 <= j <= min(k_cur, acc_len+1) from `calib`
        X_draft, X_scalar, y_clean = [], [], []
        n_contaminated_excluded = 0
        for it in calib_items:
            for sf in it["slots"]:
                if sf["valid_prefix"]:
                    X_draft.append(sf["draft_vec"])
                    X_scalar.append(sf["full_scalars"])
                    y_clean.append(sf["y_accept"])
                else:
                    n_contaminated_excluded += 1

        has_two_classes = len(y_clean) >= 10 and len(set(y_clean)) == 2
        if has_two_classes:
            w_dp, b_dp, mu_dp, sd_dp = _fit_logistic_l2(
                np.asarray(X_draft, dtype=np.float64), np.asarray(y_clean, dtype=np.float64), l2=1.0
            )
            w_sc, b_sc, mu_sc, sd_sc = _fit_logistic_l2(
                np.asarray(X_scalar, dtype=np.float64), np.asarray(y_clean, dtype=np.float64), l2=2.0
            )
        else:
            w_dp = b_dp = mu_dp = sd_dp = None
            w_sc = b_sc = mu_sc = sd_sc = None

        # Train h_loop Coda-Bypass GPU MLP probe
        probe: LoopCodaBypassProbe | None = None
        probe_train_info: dict[str, Any] = {}
        probe_latency: dict[str, Any] = {}
        if hidden_dim is not None:
            scalar_dim = len(calib_items[0]["slots"][0]["bypass_scalars"])
            probe, probe_train_info = _train_coda_bypass_probe(
                calib_items,
                hidden_dim=hidden_dim,
                scalar_dim=scalar_dim,
                device=device,
                seed=seed + cut_loop * 97,
                epochs=probe_epochs,
            )
            probe_latency = _benchmark_probe_latency_us(probe, k_slots=7, device=device)

        # Score ALL items (both calib for tau* selection and eval for held-out evaluation)
        with torch.inference_mode():
            for it in items:
                hp_list, hc_list, bsc_list = [], [], []
                for sf in it["slots"]:
                    if w_dp is not None:
                        sf["p_draft_clean"] = float(
                            _predict_logistic(
                                np.asarray([sf["draft_vec"]], dtype=np.float64), w_dp, b_dp, mu_dp, sd_dp
                            )[0]
                        )
                    else:
                        sf["p_draft_clean"] = float(sf["draft_prob"])
                    if w_sc is not None:
                        sf["p_scalar_clean"] = float(
                            _predict_logistic(
                                np.asarray([sf["full_scalars"]], dtype=np.float64), w_sc, b_sc, mu_sc, sd_sc
                            )[0]
                        )
                    else:
                        sf["p_scalar_clean"] = float(sf["draft_prob"])
                    if probe is not None and "h_parent" in sf:
                        hp_list.append(sf["h_parent"])
                        hc_list.append(sf["h_child"])
                        bsc_list.append(sf["bypass_scalars"])
                if probe is not None and len(hp_list) == len(it["slots"]):
                    hp_t = torch.as_tensor(np.stack(hp_list, axis=0), dtype=torch.float32, device=device)
                    hc_t = torch.as_tensor(np.stack(hc_list, axis=0), dtype=torch.float32, device=device)
                    sc_t = torch.as_tensor(np.asarray(bsc_list, dtype=np.float32), dtype=torch.float32, device=device)
                    probs_p = probe.predict_accept_prob(hp_t, hc_t, sc_t).detach().cpu().tolist()
                    for sf, pp in zip(it["slots"], probs_p):
                        sf["p_h_bypass"] = float(pp)
                else:
                    for sf in it["slots"]:
                        sf["p_h_bypass"] = sf["p_scalar_clean"]

        # Select low-loss operating point tau* strictly on `calib_items` (zero eval leakage!)
        calib_pareto_bypass = _eval_causal_pareto(calib_items, "p_h_bypass", tau_grid)
        feasible = [pt for pt in calib_pareto_bypass if pt["accepted_prefix_damage_rate"] <= target_damage_rate]
        if feasible:
            best_pt = max(feasible, key=lambda pt: pt["deep_wasted_expert_savings_rate"])
        else:
            best_pt = min(calib_pareto_bypass, key=lambda pt: pt["accepted_prefix_damage_rate"])
        tau_star = float(best_pt["tau"])

        # Precompute step-level keep_k at tau_star for step-aligned joint analysis
        keep_k_by_step: dict[int, int] = {}
        for it in items:
            kk = it["k_cur"]
            p_surv = 1.0
            for sf in it["slots"]:
                p_surv *= float(sf["p_h_bypass"])
                if (1.0 - p_surv) >= tau_star:
                    kk = sf["slot"] - 1
                    break
            keep_k_by_step[it["step_global_idx"]] = kk

        # Held-out `eval` AUROCs (both valid-prefix conditional & full causal survival) with 1,500x bootstrap CI
        eval_metrics = {}
        for mname, skey in (
            ("draft_prob_only", "p_draft_clean"),
            ("scalar_clean_fusion", "p_scalar_clean"),
            (f"h_loop{cut_loop + 1}_coda_bypass_probe", "p_h_bypass"),
        ):
            pareto = _eval_causal_pareto(eval_items, skey, tau_grid)
            op_pt = next((pt for pt in pareto if abs(pt["tau"] - tau_star) < 1e-9), pareto[-1])
            eval_metrics[mname] = {
                "valid_prefix_auroc": _request_bootstrap_auroc(
                    eval_items, lambda sf, k=skey: sf[k], valid_prefix_only=True, seed=seed, resamples=resamples
                ),
                "causal_prefix_survival_auroc": _request_bootstrap_auroc(
                    eval_items, lambda sf, k=skey: sf[k], valid_prefix_only=False, seed=seed, resamples=resamples
                ),
                "pareto_curve": pareto,
                "at_calib_tau_star": op_pt,
            }

        # Paired delta AUROC of h_loop Coda-Bypass Probe vs draft_prob_only & scalar_clean_fusion
        cut_key = f"after_loop_{cut_loop + 1}"
        report_by_cut[cut_key] = {
            "cut_loop_0idx": int(cut_loop),
            "cut_after_loop_1idx": int(cut_loop + 1),
            "depth_remaining_frac": depth_left_frac,
            "num_saved_visits": len(saved_visits),
            "calib_valid_prefix_slots": len(y_clean),
            "calib_contaminated_slots_excluded": int(n_contaminated_excluded),
            "eval_steps": len(eval_items),
            "calib_selected_tau_star": tau_star,
            "target_damage_rate": float(target_damage_rate),
            "probe_train_info": probe_train_info,
            "probe_latency_us": probe_latency,
            "models": eval_metrics,
        }
        artifacts_by_cut[int(cut_loop)] = {
            "probe": probe,
            "tau_star": tau_star,
            "keep_k_by_step": keep_k_by_step,
            "cut_loop": int(cut_loop),
        }

    return report_by_cut, artifacts_by_cut


def make_live_probe_callbacks(
    engine: FastIFMPhase2Engine,
    probe: LoopCodaBypassProbe,
    *,
    tau_star: float,
    cut_loop: int = 0,
) -> tuple[Callable[[torch.Tensor, Sequence[float], dict[str, Any]], int], Callable[[torch.Tensor, torch.Tensor, float, float, float, float, int], float]]:
    """Build GPU-ready callbacks for `verify_with_shedding` (Lockstep) and `verify_wavefront_block` (WaveFront)."""
    probe.eval()
    device = next(probe.parameters()).device

    def lockstep_probe_fn(
        h_cut: torch.Tensor,
        draft_probs: Sequence[float],
        caps: dict[str, Any],
    ) -> int:
        k_cur = int(h_cut.shape[0]) - 1
        if k_cur <= 0:
            return 0
        cut_cap = caps.get("cut_cap")
        prev_cap = caps.get("prev_cap")
        with torch.inference_mode():
            # Pure GPU vectorized causal routing stats (ZERO per-layer host sync!)
            if cut_cap and cut_cap["ids"]:
                cut_ids = torch.stack(cut_cap["ids"], dim=1).long()  # [1+k, V_cut, K]
                cut_ent = torch.stack(cut_cap["entropy"], dim=1).float()  # [1+k, V_cut]
                n_tot, v_cut, k_exp = cut_ids.shape
                pres = torch.zeros((n_tot, v_cut, engine.num_experts), dtype=torch.bool, device=cut_ids.device)
                pres.scatter_(2, cut_ids, True)
                prev_union = pres[:-1].cumsum(dim=0) > 0  # [k, V_cut, E] union of 0..j-1
                delta_t = (pres[1:] & ~prev_union).sum(dim=-1).float().mean(dim=-1).to(device)  # [k]
                ent_t = cut_ent[1:].mean(dim=-1).to(device)  # [k]
                if prev_cap and prev_cap["ids"] and len(prev_cap["ids"]) == v_cut:
                    prev_ids = torch.stack(prev_cap["ids"], dim=1).long()
                    prev_pres = torch.zeros_like(pres)
                    prev_pres.scatter_(2, prev_ids, True)
                    ov = (prev_pres[1:] & pres[1:]).sum(dim=-1).float() / max(1, k_exp)
                    jump_t = (1.0 - ov).mean(dim=-1).to(device)
                else:
                    jump_t = torch.zeros(k_cur, dtype=torch.float32, device=device)
            else:
                delta_t = torch.zeros(k_cur, dtype=torch.float32, device=device)
                ent_t = torch.zeros(k_cur, dtype=torch.float32, device=device)
                jump_t = torch.zeros(k_cur, dtype=torch.float32, device=device)

            dp_vals = [float(draft_probs[j]) if j < len(draft_probs) else 0.5 for j in range(k_cur)]
            dp_t = torch.tensor(dp_vals, dtype=torch.float32, device=device)
            log_dp_t = dp_t.clamp_min(1e-6).log()
            slot_t = torch.arange(1, k_cur + 1, dtype=torch.float32, device=device) / 8.0
            sc = torch.stack([log_dp_t, dp_t, delta_t, ent_t, jump_t, slot_t], dim=-1)  # [k, 6]

            h_p = h_cut[:-1].to(device=device, dtype=torch.float32)
            h_c = h_cut[1:].to(device=device, dtype=torch.float32)
            probs = probe.predict_accept_prob(h_p, h_c, sc)
            p_surv = torch.cumprod(probs, dim=0)
            shed_mask = (1.0 - p_surv) >= tau_star
            # Single tiny GPU->CPU scalar check!
            if bool(shed_mask.any().item()):
                return int(shed_mask.to(torch.int32).argmax().item())
            return k_cur

    def wf_slot_prob_fn(
        h_parent: torch.Tensor,
        h_child: torch.Tensor,
        dp: float,
        delta_c: float,
        ent_c: float,
        jump_c: float,
        slot_j: int,
    ) -> float:
        with torch.inference_mode():
            hp = h_parent.unsqueeze(0).to(device=device, dtype=torch.float32)
            hc = h_child.unsqueeze(0).to(device=device, dtype=torch.float32)
            sc = torch.tensor(
                [[math.log(max(dp, 1e-6)), dp, delta_c, ent_c, jump_c, float(slot_j) / 8.0]],
                dtype=torch.float32,
                device=device,
            )
            return float(probe.predict_accept_prob(hp, hc, sc)[0].item())

    return lockstep_probe_fn, wf_slot_prob_fn


# ---------------------------------------------------------------------------
# 3. Cold-L2 Microbenchmark (§17.3) & Step-Aligned Joint WaveFront + Shedding (§17.2)
# ---------------------------------------------------------------------------


def benchmark_ifm_hw_cost_model_cold(
    engine: FastIFMPhase2Engine,
    *,
    layers: Sequence[int],
    token_buckets: Sequence[int] = (1, 2, 3, 5, 8, 9, 12, 16),
    union_grid: Sequence[int] = (2, 4, 6, 8, 12, 16, 20, 25),
    warmup: int = 8,
    repeats: int = 25,
    flush_mib: int = 256,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    draft_overhead_us_per_block: float = 0.0,
    draft_k_native: int = 7,
) -> dict[str, Any]:
    """§17.3 Cold-L2 (256 MiB flush) CUDA-Graph MoE & non-MoE layer latency microbenchmark."""
    from ..benchmark import balanced_routes, capture, fit_union_cost, time_graphs

    model = engine.model
    hidden = int(model.layers[0].moe.router.weight.shape[1])
    k_topk = engine.k_experts
    n_exp = engine.num_experts

    bytes_by_layer: dict[int, int] = {}
    for lid in range(len(model.layers)):
        w1, w2, w3 = engine.w_views[lid]
        bytes_by_layer[lid] = int(
            w1[0].numel() * w1[0].element_size()
            + w2[0].numel() * w2[0].element_size()
            + w3[0].numel() * w3[0].element_size()
        )

    moe_points: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    x_cache: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for lid in layers:
            for tok in token_buckets:
                if tok not in x_cache:
                    x_cache[tok] = torch.randn(tok, hidden, dtype=torch.bfloat16, device=engine.device)
                x = x_cache[tok]
                weights = torch.full((tok, k_topk), 1.0 / k_topk, dtype=torch.bfloat16, device=engine.device)
                graphs: dict[int, Any] = {}
                keep_alive = []
                for union in union_grid:
                    if not (k_topk <= union <= min(tok * k_topk, n_exp)):
                        continue
                    ids = torch.tensor(
                        balanced_routes(tok, k_topk, union, n_exp, seed=seed + int(lid) * 1000 + tok * 31 + union),
                        device=engine.device,
                        dtype=torch.int32,
                    )
                    fn = lambda x=x, ids=ids, weights=weights, lid=int(lid): engine._run_moe_sync_free(
                        lid, x, ids, weights
                    )
                    g, out = capture(fn, warmup)
                    graphs[int(union)] = g
                    keep_alive.append((fn, out, ids))
                if not graphs:
                    continue
                # §17.3: Explicit 256 MiB Cold-L2 cache flush!
                measured = time_graphs(graphs, repeats=repeats, seed=seed, cold=True, flush_mib=flush_mib)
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

    # Non-MoE latency with explicit 256 MiB Cold-L2 flush at realistic ctx_len=128
    non_moe_us_by_stage: dict[str, dict[int, float]] = {"prelude": {}, "core": {}, "coda": {}}
    stage_rep = (
        {"prelude": 0, "core": 8, "coda": 20}
        if engine.model_kind == "ifm_huginn"
        else {"prelude": 0, "core": 0, "coda": 27}
    )
    ctx_len = 128
    flush_buf = torch.empty(flush_mib * 1024 * 1024, dtype=torch.uint8, device=engine.device)
    with torch.no_grad():
        for stage_name, rep_lid in stage_rep.items():
            layer = model.layers[rep_lid]
            dummy_x = torch.randn(1, ctx_len, hidden, dtype=torch.bfloat16, device=engine.device)
            f_pre = (
                model.rope.get_freqs_cis(0, ctx_len, dummy_x.device).detach().clone()
                if model.rope is not None
                else None
            )
            _, base_cache = layer.attention(dummy_x, f_pre, None, False, True, (None, None, 0))
            for tok in token_buckets:
                q_x = torch.randn(1, tok, hidden, dtype=torch.bfloat16, device=engine.device)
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
                    m = time_graphs({tok: g}, repeats=repeats, seed=seed, cold=True, flush_mib=flush_mib)
                    non_moe_us_by_stage[stage_name][int(tok)] = float(m[str(tok)]["median"])
                    del g, o
                except Exception:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    for _ in range(warmup):
                        _attn_fn()
                    ts = []
                    for _ in range(repeats):
                        flush_buf.zero_()
                        ev0.record()
                        _attn_fn()
                        ev1.record()
                        torch.cuda.synchronize()
                        ts.append(ev0.elapsed_time(ev1) * 1000.0)
                    non_moe_us_by_stage[stage_name][int(tok)] = float(np.median(ts))
    del flush_buf
    torch.cuda.empty_cache()

    layer_slopes_t8: dict[int, float] = {}
    for fr in fit_rows:
        if fr["tokens"] == 8 and fr["fit"].get("beta_us") is not None:
            layer_slopes_t8[int(fr["layer"])] = float(fr["fit"]["beta_us"])

    return {
        "model": engine.model_kind,
        "cold_l2_enabled": True,
        "cold_l2_flush_mib": int(flush_mib),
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
        "draft_overhead_us_per_block": float(draft_overhead_us_per_block),
        "draft_k_native": int(draft_k_native),
        "draft_overhead_us_per_admitted_draft": float(
            draft_overhead_us_per_block / max(1, draft_k_native)
        ),
    }


def _simulate_step_lockstep(
    routes: np.ndarray,
    acc_len: int,
    keep_k: int,
    k_eff: int,
    topo: Sequence[dict[str, Any]],
    cut_loop: int,
    cost_model: HardwareCostModel | None,
    draft_us_per_token: float,
) -> dict[str, float]:
    """Step-aligned Lockstep (with optional Mid-Loop Shedding at `cut_loop`) on ONE real verify step."""
    acc_eff = min(acc_len, keep_k, k_eff)
    committed = 1 + acc_eff
    loads = 0.0
    total_bytes = 0.0
    moe_us = 0.0
    non_moe_us = 0.0
    for v_idx, v in enumerate(topo):
        stage = v["stage"]
        lid = int(v["layer"])
        is_deep = (stage == "coda") or (stage == "core" and int(v["loop"]) > cut_loop)
        m_tok = (1 + min(keep_k, k_eff)) if is_deep else (1 + k_eff)
        uniq = len({int(e) for e in routes[:m_tok, v_idx].reshape(-1) if int(e) >= 0})
        loads += uniq
        if cost_model is not None:
            total_bytes += uniq * cost_model.expert_bytes(lid)
            moe_us += cost_model.moe_us(lid, m_tok, uniq)
            non_moe_us += cost_model.non_moe_us(stage, m_tok)
    draft_us = float(k_eff) * draft_us_per_token
    return {
        "committed": float(committed),
        "loads": float(loads),
        "bytes": float(total_bytes),
        "verify_us": float(moe_us + non_moe_us),
        "draft_us": float(draft_us),
        "total_us": float(moe_us + non_moe_us + draft_us),
    }


def _simulate_step_wavefront(
    routes: np.ndarray,
    acc_len: int,
    keep_k: int,
    k_eff: int,
    topo: Sequence[dict[str, Any]],
    cut_loop: int,
    enable_shedding: bool,
    cost_model: HardwareCostModel | None,
    draft_us_per_token: float,
) -> dict[str, float]:
    """Step-aligned Diagonal WaveFront (+ optional Mid-Loop Shedding) on ONE real verify step.

    Strictly uses real routes of `[0..k_eff]` (including real rejected-draft routes for `acc_len+1..keep_k`),
    exact flush on first rejection at `acc_len+1`, and block-amortized draft billing per admitted draft!
    """
    prelude_visits = [(idx, int(v["layer"])) for idx, v in enumerate(topo) if v["stage"] == "prelude"]
    coda_visits = [(idx, int(v["layer"])) for idx, v in enumerate(topo) if v["stage"] == "coda"]
    core_visit_map = {
        (int(v["layer"]), int(v["loop"])): idx for idx, v in enumerate(topo) if v["stage"] == "core"
    }
    core_layers = sorted({int(v["layer"]) for v in topo if v["stage"] == "core"})
    num_loops = len({int(v["loop"]) for v in topo if v["stage"] == "core"})

    n_block = 1 + k_eff
    sw = max(1, math.ceil(n_block / max(1, num_loops)))
    eff_keep = min(keep_k, k_eff) if enable_shedding else k_eff
    acc_eff = min(acc_len, eff_keep)

    admit_limit = n_block
    next_admit = 0
    in_flight: list[tuple[int, int]] = []  # (slot, loop)

    loads = 0.0
    total_bytes = 0.0
    moe_us = 0.0
    non_moe_us = 0.0
    admitted_drafts = 0
    flushed = 0.0

    expected_verify_slot = 0
    for _ in range(n_block + num_loops + 4):
        # 1. Admit up to `sw` tokens into Prelude + Loop 0
        if next_admit < admit_limit:
            end_a = min(admit_limit, next_admit + sw)
            admitted_slots = list(range(next_admit, end_a))
            next_admit = end_a
            admitted_drafts += sum(1 for sl in admitted_slots if sl > 0)
            if prelude_visits:
                m_pre = len(admitted_slots)
                for v_idx, lid in prelude_visits:
                    uniq = len({int(e) for e in routes[admitted_slots, v_idx].reshape(-1) if int(e) >= 0})
                    loads += uniq
                    if cost_model is not None:
                        total_bytes += uniq * cost_model.expert_bytes(lid)
                        moe_us += cost_model.moe_us(lid, m_pre, uniq)
                        non_moe_us += cost_model.non_moe_us("prelude", m_pre)
            for sl in admitted_slots:
                in_flight.append((sl, 0))

        if not in_flight:
            break

        # 2. Core: ONE physical layer call per core layer across ALL in-flight mixed-loop tokens
        m_core = len(in_flight)
        for lid in core_layers:
            uniq_s: set[int] = set()
            for sl, lp in in_flight:
                v_idx = core_visit_map[(lid, lp)]
                for e in routes[sl, v_idx]:
                    if int(e) >= 0:
                        uniq_s.add(int(e))
            uniq = len(uniq_s)
            loads += uniq
            if cost_model is not None:
                total_bytes += uniq * cost_model.expert_bytes(lid)
                moe_us += cost_model.moe_us(lid, m_core, uniq)
                non_moe_us += cost_model.non_moe_us("core", m_core)

        # 3. Advance loop counters & apply Mid-Loop Shedding at `cut_loop`
        advanced = [(sl, lp + 1) for sl, lp in in_flight]
        if enable_shedding and eff_keep < k_eff:
            # First slot strictly > eff_keep that just finished `cut_loop` triggers cut of all >= (eff_keep + 1)
            cut_boundary = eff_keep + 1
            if any(sl >= cut_boundary and lp == cut_loop + 1 for sl, lp in advanced):
                admit_limit = min(admit_limit, cut_boundary)
                advanced = [(sl, lp) for sl, lp in advanced if sl < cut_boundary]

        # 4. Separate finishing tokens (lp == num_loops) -> Coda + Verify
        finishing = sorted([sl for sl, lp in advanced if lp >= num_loops])
        still_flying = [(sl, lp) for sl, lp in advanced if lp < num_loops]

        done = False
        if finishing:
            m_coda = len(finishing)
            if coda_visits:
                for v_idx, lid in coda_visits:
                    uniq = len({int(e) for e in routes[finishing, v_idx].reshape(-1) if int(e) >= 0})
                    loads += uniq
                    if cost_model is not None:
                        total_bytes += uniq * cost_model.expert_bytes(lid)
                        moe_us += cost_model.moe_us(lid, m_coda, uniq)
                        non_moe_us += cost_model.non_moe_us("coda", m_coda)
            for sl in finishing:
                if sl != expected_verify_slot:
                    continue
                expected_verify_slot = sl + 1
                # Slot `sl` predicts token `sl+1`; rejection happens if sl == acc_eff (or boundary eff_keep)
                if sl >= acc_eff:
                    if sl < k_eff and still_flying:
                        flushed = 1.0
                    done = True
                    break

        if done:
            break
        in_flight = still_flying

    committed = 1 + acc_eff
    draft_us = float(admitted_drafts) * draft_us_per_token
    return {
        "committed": float(committed),
        "loads": float(loads),
        "bytes": float(total_bytes),
        "verify_us": float(moe_us + non_moe_us),
        "draft_us": float(draft_us),
        "total_us": float(moe_us + non_moe_us + draft_us),
        "admitted_drafts": float(admitted_drafts),
        "flushed": flushed,
        "stage_width": float(sw),
    }


def analyze_step_aligned_joint_wavefront_shedding(
    verify_steps: Sequence[dict[str, Any]],
    topo: Sequence[dict[str, Any]],
    *,
    draft_budgets: Sequence[int],
    draft_k_native: int,
    cut_loop: int = 0,
    keep_k_by_step: dict[int, int] | None = None,
    cost_model: HardwareCostModel | None = None,
    draft_overhead_us_per_block: float = 0.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """§17.2 Step-aligned joint analysis of Lockstep, Lockstep+Shed, WaveFront, and WaveFront+Shed.

    Strictly forbids `k > draft_k_native` (zero anchor-clamp extrapolation!), operates on held-out
    `eval` steps (falling back to all steps only if no split labels exist), uses true rejected-draft
    routes, and reports BOTH pure verification (`draft=0`) AND block-amortized draft billing!
    """
    for k in draft_budgets:
        if int(k) > int(draft_k_native):
            raise ValueError(
                f"§17.2 violation: requested draft budget k={k} exceeds native draft_k={draft_k_native}"
            )

    indexed_steps = list(enumerate(verify_steps))
    eval_steps = [(i, st) for i, st in indexed_steps if st.get("calib_split", "eval") == "eval"]
    if not eval_steps:
        eval_steps = indexed_steps

    draft_us_per_tok = float(draft_overhead_us_per_block) / max(1, int(draft_k_native))
    num_loops = len({int(v["loop"]) for v in topo if v["stage"] == "core"})

    # AR baseline (k=0) on exact same eval steps
    ar_req: dict[str, list[dict[str, float]]] = defaultdict(list)
    for _idx, st in eval_steps:
        routes = np.asarray(st["routes"])
        ar_req[str(st["request_id"])].append(
            _simulate_step_lockstep(routes, 0, 0, 0, topo, cut_loop, cost_model, 0.0)
        )

    def _agg_req(req_map: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
        loads_r, mb_r, ver_r, tot_r, dr_r = {}, {}, {}, {}, {}
        for rid, rows in req_map.items():
            comm = max(1.0, sum(r["committed"] for r in rows))
            loads_r[rid] = sum(r["loads"] for r in rows) / comm
            mb_r[rid] = sum(r["bytes"] for r in rows) / comm / 1e6
            ver_r[rid] = sum(r["verify_us"] for r in rows) / comm / 1000.0
            dr_r[rid] = sum(r["draft_us"] for r in rows) / comm / 1000.0
            tot_r[rid] = sum(r["total_us"] for r in rows) / comm / 1000.0
        return {
            "loads": loads_r,
            "mbytes": mb_r,
            "verify_ms": ver_r,
            "draft_ms": dr_r,
            "total_ms": tot_r,
        }

    ar_agg = _agg_req(ar_req)
    by_budget: list[dict[str, Any]] = []
    agg_cache_by_k: dict[int, dict[str, dict[str, dict[str, float]]]] = {}

    for k in sorted(int(x) for x in draft_budgets):
        modes = ("lockstep", "lockstep_shed", "wavefront", "wavefront_shed")
        req_acc: dict[str, dict[str, list[dict[str, float]]]] = {m: defaultdict(list) for m in modes}

        for g_idx, st in eval_steps:
            routes = np.asarray(st["routes"])
            k_avail = int(routes.shape[0]) - 1
            if k_avail <= 0:
                continue
            k_eff = min(k, k_avail)
            acc_len = min(k_eff, int(st["accepted_len"]))
            kk = min(k_eff, keep_k_by_step[g_idx]) if (keep_k_by_step is not None and g_idx in keep_k_by_step) else k_eff
            rid = str(st["request_id"])

            req_acc["lockstep"][rid].append(
                _simulate_step_lockstep(routes, acc_len, k_eff, k_eff, topo, cut_loop, cost_model, draft_us_per_tok)
            )
            req_acc["lockstep_shed"][rid].append(
                _simulate_step_lockstep(routes, acc_len, kk, k_eff, topo, cut_loop, cost_model, draft_us_per_tok)
            )
            req_acc["wavefront"][rid].append(
                _simulate_step_wavefront(routes, acc_len, k_eff, k_eff, topo, cut_loop, False, cost_model, draft_us_per_tok)
            )
            req_acc["wavefront_shed"][rid].append(
                _simulate_step_wavefront(routes, acc_len, kk, k_eff, topo, cut_loop, True, cost_model, draft_us_per_tok)
            )

        aggs = {m: _agg_req(req_acc[m]) for m in modes}
        agg_cache_by_k[k] = aggs

        def _summarize_mode(m: str) -> dict[str, Any]:
            a = aggs[m]
            return {
                "expert_loads_per_tok": bootstrap_mean_ci(list(a["loads"].values()), seed=seed, resamples=resamples),
                "expert_mbytes_per_tok": bootstrap_mean_ci(list(a["mbytes"].values()), seed=seed, resamples=resamples),
                "pure_verify_ms_per_tok": bootstrap_mean_ci(list(a["verify_ms"].values()), seed=seed, resamples=resamples),
                "amortized_draft_ms_per_tok": bootstrap_mean_ci(list(a["draft_ms"].values()), seed=seed, resamples=resamples),
                "total_amortized_ms_per_tok": bootstrap_mean_ci(list(a["total_ms"].values()), seed=seed, resamples=resamples),
            }

        by_budget.append(
            {
                "draft_budget_k": k,
                "stage_width": int(max(1, math.ceil((1 + k) / max(1, num_loops)))),
                "lockstep": _summarize_mode("lockstep"),
                "lockstep_shed": _summarize_mode("lockstep_shed"),
                "wavefront": _summarize_mode("wavefront"),
                "wavefront_shed": _summarize_mode("wavefront_shed"),
                "ratios_vs_lockstep": {
                    "lockstep_shed_loads": paired_bootstrap_diff(
                        aggs["lockstep_shed"]["loads"], aggs["lockstep"]["loads"], seed=seed, resamples=resamples
                    ),
                    "wavefront_loads": paired_bootstrap_diff(
                        aggs["wavefront"]["loads"], aggs["lockstep"]["loads"], seed=seed, resamples=resamples
                    ),
                    "wavefront_shed_loads": paired_bootstrap_diff(
                        aggs["wavefront_shed"]["loads"], aggs["lockstep"]["loads"], seed=seed, resamples=resamples
                    ),
                    "wavefront_shed_pure_verify_ms": paired_bootstrap_diff(
                        aggs["wavefront_shed"]["verify_ms"], aggs["lockstep"]["verify_ms"], seed=seed, resamples=resamples
                    ),
                    "wavefront_shed_total_amortized_ms": paired_bootstrap_diff(
                        aggs["wavefront_shed"]["total_ms"], aggs["lockstep"]["total_ms"], seed=seed, resamples=resamples
                    ),
                },
                "ratios_vs_wavefront": {
                    "wavefront_shed_loads": paired_bootstrap_diff(
                        aggs["wavefront_shed"]["loads"], aggs["wavefront"]["loads"], seed=seed, resamples=resamples
                    ),
                    "wavefront_shed_pure_verify_ms": paired_bootstrap_diff(
                        aggs["wavefront_shed"]["verify_ms"], aggs["wavefront"]["verify_ms"], seed=seed, resamples=resamples
                    ),
                },
            }
        )

    # Explicit paired k=7 (stage_width=1) vs k=8 (stage_width=2) comparison when both are present (Huginn!)
    paired_k7_vs_k8 = None
    if 7 in agg_cache_by_k and 8 in agg_cache_by_k:
        paired_k7_vs_k8 = {
            "stage_width_k7": int(max(1, math.ceil(8 / max(1, num_loops)))),
            "stage_width_k8": int(max(1, math.ceil(9 / max(1, num_loops)))),
            "wavefront_k8_over_k7_loads": paired_bootstrap_diff(
                agg_cache_by_k[8]["wavefront"]["loads"],
                agg_cache_by_k[7]["wavefront"]["loads"],
                seed=seed,
                resamples=resamples,
            ),
            "wavefront_k8_over_k7_pure_verify_ms": paired_bootstrap_diff(
                agg_cache_by_k[8]["wavefront"]["verify_ms"],
                agg_cache_by_k[7]["wavefront"]["verify_ms"],
                seed=seed,
                resamples=resamples,
            ),
            "wavefront_shed_k8_over_k7_loads": paired_bootstrap_diff(
                agg_cache_by_k[8]["wavefront_shed"]["loads"],
                agg_cache_by_k[7]["wavefront_shed"]["loads"],
                seed=seed,
                resamples=resamples,
            ),
            "wavefront_shed_k8_over_k7_pure_verify_ms": paired_bootstrap_diff(
                agg_cache_by_k[8]["wavefront_shed"]["verify_ms"],
                agg_cache_by_k[7]["wavefront_shed"]["verify_ms"],
                seed=seed,
                resamples=resamples,
            ),
        }

    return {
        "num_eval_steps": len(eval_steps),
        "num_eval_requests": len(ar_req),
        "draft_k_native": int(draft_k_native),
        "cut_loop_0idx": int(cut_loop),
        "draft_overhead_us_per_admitted_draft": float(draft_us_per_tok),
        "ar_baseline": {
            "expert_loads_per_tok": bootstrap_mean_ci(list(ar_agg["loads"].values()), seed=seed, resamples=resamples),
            "expert_mbytes_per_tok": bootstrap_mean_ci(list(ar_agg["mbytes"].values()), seed=seed, resamples=resamples),
            "pure_verify_ms_per_tok": bootstrap_mean_ci(list(ar_agg["verify_ms"].values()), seed=seed, resamples=resamples),
        },
        "by_draft_budget": by_budget,
        "paired_k7_vs_k8": paired_k7_vs_k8,
    }


# ---------------------------------------------------------------------------
# 4. Live GPU End-to-End Verification Benchmark (§17.3 & §17.5) + §17.1 Losslessness
# ---------------------------------------------------------------------------


def _run_single_request_mode(
    engine: FastIFMPhase2Engine,
    prompt_ids: Sequence[int],
    *,
    mode: str,
    max_new_tokens: int,
    draft_k: int,
    draft_loops: int,
    cut_loop: int = 0,
    lockstep_probe_fn: Callable | None = None,
    wf_slot_prob_fn: Callable | None = None,
    shed_tau: float = 0.5,
    eos_id: int | None = None,
    temperature: float = 0.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run one complete decode on `engine` (prefill explicitly excluded from decode timing §17.5!)."""
    use_cuda = engine.device.type == "cuda"

    def _start_timer():
        if use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def _stop_timer(t0) -> float:
        if use_cuda:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            ev1.synchronize()
            return float(t0.elapsed_time(ev1))
        return float((time.perf_counter() - t0) * 1000.0)

    engine.reset()
    # Prefill prompt OUTSIDE decode timing (§17.5)
    pre_out = engine.forward_full(prompt_ids, capture_routing=False)
    anchor = position_fixed_gumbel_sample(
        pre_out["logits"][-1], out_pos=0, temperature=temperature, seed=seed
    )
    gen_ids: list[int] = [anchor]
    if eos_id is not None and anchor == int(eos_id):
        return {
            "generated_ids": gen_ids,
            "decoded_tokens": 0,
            "steps": 0,
            "verify_ms": 0.0,
            "draft_ms": 0.0,
            "total_ms": 0.0,
            "mean_keep_k": 0.0,
            "shed_frac": 0.0,
        }

    if use_cuda:
        torch.cuda.synchronize(engine.device)

    verify_ms = 0.0
    draft_ms = 0.0
    steps = 0
    keep_k_sum = 0
    draft_k_sum = 0
    decoded_tokens = 0

    while len(gen_ids) < max_new_tokens:
        rem = max_new_tokens - len(gen_ids)
        out_pos = len(gen_ids)  # output position of next token predicted by `anchor`
        if mode == "ar_live":
            t0 = _start_timer()
            out = engine.forward_full([anchor], capture_routing=False)
            nxt = position_fixed_gumbel_sample(
                out["logits"][-1], out_pos=out_pos, temperature=temperature, seed=seed
            )
            verify_ms += _stop_timer(t0)
            gen_ids.append(nxt)
            decoded_tokens += 1
            steps += 1
            anchor = nxt
            if eos_id is not None and nxt == int(eos_id):
                break
            continue

        k_cur = min(draft_k, rem - 1)
        if k_cur <= 0:
            t0 = _start_timer()
            out = engine.forward_full([anchor], capture_routing=False)
            nxt = position_fixed_gumbel_sample(
                out["logits"][-1], out_pos=out_pos, temperature=temperature, seed=seed
            )
            verify_ms += _stop_timer(t0)
            gen_ids.append(nxt)
            decoded_tokens += 1
            steps += 1
            anchor = nxt
            break

        # 1. Shallow self-drafting (timed separately from verification!)
        td0 = _start_timer()
        draft_ids, draft_probs, _ = engine.draft_shallow_rollout_parasitic(
            anchor, k_cur, draft_loops=draft_loops, mode="unconstrained"
        )
        draft_ms += _stop_timer(td0)
        block_ids = [anchor] + draft_ids

        # 2. Pure verification (timed with CUDA Events!)
        tv0 = _start_timer()
        if mode == "lockstep_live":
            res = engine.verify_with_shedding(
                block_ids,
                draft_probs,
                cut_loop=cut_loop,
                keep_k_override=k_cur,
                temperature=temperature,
                seed=seed,
                start_out_pos=out_pos,
            )
        elif mode == "lockstep_shed_live":
            res = engine.verify_with_shedding(
                block_ids,
                draft_probs,
                cut_loop=cut_loop,
                probe_fn=lockstep_probe_fn,
                temperature=temperature,
                seed=seed,
                start_out_pos=out_pos,
            )
        elif mode == "wavefront_live":
            res = engine.verify_wavefront_block(
                block_ids,
                draft_probs,
                cut_loop=cut_loop,
                enable_shedding=False,
                temperature=temperature,
                seed=seed,
                start_out_pos=out_pos,
            )
        elif mode == "wavefront_shed_live":
            res = engine.verify_wavefront_block(
                block_ids,
                draft_probs,
                cut_loop=cut_loop,
                enable_shedding=True,
                slot_accept_prob_fn=wf_slot_prob_fn,
                shed_tau=shed_tau,
                temperature=temperature,
                seed=seed,
                start_out_pos=out_pos,
            )
        else:
            raise ValueError(f"Unknown live mode: {mode}")
        verify_ms += _stop_timer(tv0)

        steps += 1
        keep_k_sum += int(res["keep_k"])
        draft_k_sum += k_cur
        stopped = False
        for tok in res["committed_tokens"]:
            gen_ids.append(int(tok))
            decoded_tokens += 1
            if eos_id is not None and int(tok) == int(eos_id):
                stopped = True
                break
            if len(gen_ids) >= max_new_tokens:
                stopped = True
                break
        if stopped:
            break
        anchor = int(res["next_anchor"])

    return {
        "generated_ids": gen_ids,
        "decoded_tokens": int(decoded_tokens),
        "steps": int(steps),
        "verify_ms": float(verify_ms),
        "draft_ms": float(draft_ms),
        "total_ms": float(verify_ms + draft_ms),
        "mean_keep_k": float(keep_k_sum / max(1, steps)),
        "shed_frac": float(1.0 - keep_k_sum / max(1, draft_k_sum)) if draft_k_sum > 0 else 0.0,
    }


def verify_live_losslessness(
    engine: FastIFMPhase2Engine,
    encoded_eval_prompts: Sequence[dict[str, Any]],
    *,
    draft_k: int,
    draft_loops: int,
    cut_loop: int = 0,
    lockstep_probe_fn: Callable | None = None,
    wf_slot_prob_fn: Callable | None = None,
    shed_tau: float = 0.5,
    max_new_tokens: int = 32,
    temperatures: Sequence[float] = (0.0, 0.7),
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Strict §17.1 live engine token-by-token losslessness verification on balanced eval prompts.

    Compares `ar_live`, `lockstep_shed_live`, and `wavefront_shed_live` under BOTH:
      (a) Greedy (`T = 0.0`)
      (b) Position-Fixed Gumbel-Max (`T = 0.7`)
    """
    checks = []
    with torch.inference_mode():
        for idx, row in enumerate(encoded_eval_prompts):
            p_ids = row["prompt_token_ids"]
            for temp in temperatures:
                req_seed = int(seed) + idx * 7919 + int(round(temp * 100))
                ar_r = _run_single_request_mode(
                    engine,
                    p_ids,
                    mode="ar_live",
                    max_new_tokens=max_new_tokens,
                    draft_k=draft_k,
                    draft_loops=draft_loops,
                    eos_id=eos_id,
                    temperature=temp,
                    seed=req_seed,
                )
                ls_r = _run_single_request_mode(
                    engine,
                    p_ids,
                    mode="lockstep_shed_live",
                    max_new_tokens=max_new_tokens,
                    draft_k=draft_k,
                    draft_loops=draft_loops,
                    cut_loop=cut_loop,
                    lockstep_probe_fn=lockstep_probe_fn,
                    eos_id=eos_id,
                    temperature=temp,
                    seed=req_seed,
                )
                wf_r = _run_single_request_mode(
                    engine,
                    p_ids,
                    mode="wavefront_shed_live",
                    max_new_tokens=max_new_tokens,
                    draft_k=draft_k,
                    draft_loops=draft_loops,
                    cut_loop=cut_loop,
                    wf_slot_prob_fn=wf_slot_prob_fn,
                    shed_tau=shed_tau,
                    eos_id=eos_id,
                    temperature=temp,
                    seed=req_seed,
                )
                ar_toks = ar_r["generated_ids"]
                ls_toks = ls_r["generated_ids"]
                wf_toks = wf_r["generated_ids"]
                ls_exact = ls_toks == ar_toks
                wf_exact = wf_toks == ar_toks
                checks.append(
                    {
                        "request_id": row["id"],
                        "domain": row["domain"],
                        "temperature": float(temp),
                        "num_tokens": len(ar_toks),
                        "lockstep_shed_exact_match": ls_exact,
                        "wavefront_shed_exact_match": wf_exact,
                        "lockstep_shed_mismatches": sum(a != b for a, b in zip(ar_toks, ls_toks))
                        + abs(len(ar_toks) - len(ls_toks)),
                        "wavefront_shed_mismatches": sum(a != b for a, b in zip(ar_toks, wf_toks))
                        + abs(len(ar_toks) - len(wf_toks)),
                        "lockstep_shed_frac": ls_r["shed_frac"],
                        "wavefront_shed_frac": wf_r["shed_frac"],
                    }
                )

    return {
        "num_checks": len(checks),
        "all_100pct_exact": all(c["lockstep_shed_exact_match"] and c["wavefront_shed_exact_match"] for c in checks),
        "greedy_all_exact": all(
            c["lockstep_shed_exact_match"] and c["wavefront_shed_exact_match"]
            for c in checks
            if c["temperature"] == 0.0
        ),
        "gumbel_all_exact": all(
            c["lockstep_shed_exact_match"] and c["wavefront_shed_exact_match"]
            for c in checks
            if c["temperature"] > 0.0
        ),
        "checks": checks,
    }


def benchmark_live_end_to_end(
    engine: FastIFMPhase2Engine,
    encoded_eval_prompts: Sequence[dict[str, Any]],
    *,
    draft_k_list: Sequence[int],
    draft_loops: int,
    cut_loop: int = 0,
    lockstep_probe_fn: Callable | None = None,
    wf_slot_prob_fn: Callable | None = None,
    shed_tau: float = 0.5,
    max_new_tokens: int = 64,
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Live GPU wall-clock CUDA-Event benchmark across all 5 execution modes (excluding prefill §17.5).

    Warms up all active token shapes before timing. Separates pure verification time cleanly from
    shallow drafter time, AND verifies exact token parity against `ar_live`.
    """
    # Build mode specs: ar_live once + (lockstep, lockstep_shed, wavefront, wavefront_shed) for each draft_k
    primary_k = int(draft_k_list[0])
    mode_specs: list[tuple[str, str, int]] = [("ar_live", "ar_live", 0)]
    for dk in draft_k_list:
        dk_i = int(dk)
        suf = "" if dk_i == primary_k else f"_k{dk_i}"
        mode_specs.append((f"lockstep_live{suf}", "lockstep_live", dk_i))
        mode_specs.append((f"lockstep_shed_live{suf}", "lockstep_shed_live", dk_i))
        mode_specs.append((f"wavefront_live{suf}", "wavefront_live", dk_i))
        mode_specs.append((f"wavefront_shed_live{suf}", "wavefront_shed_live", dk_i))

    # Explicit warmup across ALL active token shapes & modes before any timed measurement (§17.5)
    with torch.inference_mode():
        if encoded_eval_prompts:
            warm_p = encoded_eval_prompts[0]["prompt_token_ids"][:16]
            for _label, m_name, dk_i in mode_specs:
                _run_single_request_mode(
                    engine,
                    warm_p,
                    mode=m_name,
                    max_new_tokens=max(4, dk_i + 2),
                    draft_k=max(1, dk_i),
                    draft_loops=draft_loops,
                    cut_loop=cut_loop,
                    lockstep_probe_fn=lockstep_probe_fn,
                    wf_slot_prob_fn=wf_slot_prob_fn,
                    shed_tau=shed_tau,
                    eos_id=eos_id,
                    temperature=0.0,
                    seed=seed,
                )
            if engine.device.type == "cuda":
                torch.cuda.synchronize(engine.device)

    per_mode_rows: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in mode_specs}
    with torch.inference_mode():
        for req_i, row in enumerate(encoded_eval_prompts):
            p_ids = row["prompt_token_ids"]
            ar_toks: list[int] | None = None
            for label, m_name, dk_i in mode_specs:
                r = _run_single_request_mode(
                    engine,
                    p_ids,
                    mode=m_name,
                    max_new_tokens=max_new_tokens,
                    draft_k=max(1, dk_i),
                    draft_loops=draft_loops,
                    cut_loop=cut_loop,
                    lockstep_probe_fn=lockstep_probe_fn,
                    wf_slot_prob_fn=wf_slot_prob_fn,
                    shed_tau=shed_tau,
                    eos_id=eos_id,
                    temperature=0.0,
                    seed=seed,
                )
                if label == "ar_live":
                    ar_toks = r["generated_ids"]
                n_dec = max(1, r["decoded_tokens"])
                exact_match = (r["generated_ids"] == ar_toks) if ar_toks is not None else True
                per_mode_rows[label].append(
                    {
                        "request_id": row["id"],
                        "domain": row["domain"],
                        "decoded_tokens": r["decoded_tokens"],
                        "steps": r["steps"],
                        "pure_verify_ms_per_tok": float(r["verify_ms"] / n_dec),
                        "draft_ms_per_tok": float(r["draft_ms"] / n_dec),
                        "total_decode_ms_per_tok": float(r["total_ms"] / n_dec),
                        "committed_per_step": float(r["decoded_tokens"] / max(1, r["steps"])),
                        "mean_keep_k": r["mean_keep_k"],
                        "shed_frac": r["shed_frac"],
                        "exact_match_vs_ar": exact_match,
                    }
                )
            if progress_cb is not None:
                progress_cb(req_i + 1, len(encoded_eval_prompts))

    def _by_req(label: str, key: str) -> dict[str, float]:
        return {r["request_id"]: float(r[key]) for r in per_mode_rows[label]}

    ar_ver = _by_req("ar_live", "pure_verify_ms_per_tok")
    ls_ver = _by_req("lockstep_live", "pure_verify_ms_per_tok")

    summary_by_mode: dict[str, Any] = {}
    for label, _, dk_i in mode_specs:
        rows = per_mode_rows[label]
        ver_map = _by_req(label, "pure_verify_ms_per_tok")
        tot_map = _by_req(label, "total_decode_ms_per_tok")
        vs_ar = paired_bootstrap_diff(ar_ver, ver_map, seed=seed, resamples=resamples)
        vs_ls = paired_bootstrap_diff(ls_ver, ver_map, seed=seed, resamples=resamples)
        tot_vs_ar = paired_bootstrap_diff(ar_ver, tot_map, seed=seed, resamples=resamples)
        summary_by_mode[label] = {
            "draft_k": dk_i,
            "num_requests": len(rows),
            "pure_verify_ms_per_tok": bootstrap_mean_ci(
                [r["pure_verify_ms_per_tok"] for r in rows], seed=seed, resamples=resamples
            ),
            "draft_ms_per_tok": bootstrap_mean_ci(
                [r["draft_ms_per_tok"] for r in rows], seed=seed, resamples=resamples
            ),
            "total_decode_ms_per_tok": bootstrap_mean_ci(
                [r["total_decode_ms_per_tok"] for r in rows], seed=seed, resamples=resamples
            ),
            "mean_committed_per_step": float(np.mean([r["committed_per_step"] for r in rows])) if rows else 0.0,
            "mean_keep_k": float(np.mean([r["mean_keep_k"] for r in rows])) if rows else 0.0,
            "mean_shed_frac": float(np.mean([r["shed_frac"] for r in rows])) if rows else 0.0,
            "exact_match_rate_vs_ar": float(np.mean([1.0 if r["exact_match_vs_ar"] else 0.0 for r in rows])) if rows else 1.0,
            "pure_verify_speedup_vs_ar": vs_ar["ratio_of_means"],
            "pure_verify_speedup_vs_ar_ci95": [vs_ar["ratio_ci95_low"], vs_ar["ratio_ci95_high"]],
            "pure_verify_speedup_vs_lockstep": vs_ls["ratio_of_means"],
            "pure_verify_speedup_vs_lockstep_ci95": [vs_ls["ratio_ci95_low"], vs_ls["ratio_ci95_high"]],
            "total_decode_speedup_vs_ar": tot_vs_ar["ratio_of_means"],
            "total_decode_speedup_vs_ar_ci95": [tot_vs_ar["ratio_ci95_low"], tot_vs_ar["ratio_ci95_high"]],
        }

    return {
        "num_requests": len(encoded_eval_prompts),
        "max_new_tokens": int(max_new_tokens),
        "prefill_excluded": True,
        "modes": summary_by_mode,
    }


# ---------------------------------------------------------------------------
# 5. E8 Part 1 — Parasitic Self-Drafting Fidelity (IFM 25-choose-2)
# ---------------------------------------------------------------------------


def run_e8_part1_parasitic_fidelity(
    engine: FastIFMPhase2Engine,
    encoded_eval_prompts: Sequence[dict[str, Any]],
    *,
    draft_k: int = 7,
    draft_loops: int = 3,
    max_new_tokens: int = 64,
    slack_grid: Sequence[int] = (0, 1, 2, 4),
    eos_id: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """E8 Part 1: Parasitic Self-Drafting Fidelity on IFM (25-choose-2).

    Compares:
      - `unconstrained`: native Top-2 shallow drafting
      - `parasitic_noren_b{0,1,2,4}`: restricted to `S_spine` + elastic slack `delta_b`, NoRen
      - `parasitic_renorm_b{0,1,2,4}`: restricted to `S_spine` + elastic slack `delta_b`, Renorm
      - `shuffled_pool_control_b0`: same pool size drawn from another request's spine (control)
    """
    variants: list[tuple[str, str, int, bool]] = [("unconstrained", "unconstrained", 0, False)]
    for b in slack_grid:
        variants.append((f"parasitic_noren_b{int(b)}", "noren", int(b), False))
    for b in slack_grid:
        variants.append((f"parasitic_renorm_b{int(b)}", "renorm", int(b), False))
    variants.append(("shuffled_pool_control_b0", "noren", 0, True))

    use_cuda = engine.device.type == "cuda"

    # First pass: collect each request's initial spine pool from its prompt prefill anchor
    # so shuffled_pool_control_b0 always has a real other-request spine pool of matching size!
    donor_pools: list[dict[int, torch.Tensor]] = []
    with torch.inference_mode():
        for row in encoded_eval_prompts:
            engine.reset()
            pre_out = engine.forward_full(row["prompt_token_ids"], capture_routing=False)
            anchor0 = int(pre_out["logits"][-1].argmax(dim=-1).item())
            anc_out = engine.forward_full([anchor0], capture_routing=True)
            donor_pools.append(engine.build_spine_pool_by_layer(anc_out["routes"][0]))

    n_req = len(encoded_eval_prompts)
    per_var_req_acc: dict[str, dict[str, float]] = {v[0]: {} for v in variants}
    per_var_req_uniq: dict[str, dict[str, float]] = {v[0]: {} for v in variants}
    per_var_req_ms: dict[str, dict[str, float]] = {v[0]: {} for v in variants}
    per_var_req_active: dict[str, dict[str, float]] = {v[0]: {} for v in variants}
    exact_match_all = True

    with torch.inference_mode():
        for req_i, row in enumerate(encoded_eval_prompts):
            p_ids = row["prompt_token_ids"]
            rid = row["id"]
            # Shuffled donor pool from cyclic-shifted request (same model layer distribution, wrong context!)
            donor_idx = (req_i + max(1, n_req // 2)) % max(1, n_req)
            shuffled_pool = donor_pools[donor_idx]
            ref_gen_ids: list[int] | None = None

            for v_name, p_mode, delta_b, use_shuffled in variants:
                engine.reset()
                pre_out = engine.forward_full(p_ids, capture_routing=False)
                anchor = int(pre_out["logits"][-1].argmax(dim=-1).item())
                gen_ids = [anchor]
                # Initial spine pool from prompt's last token (or donor if shuffled)
                cur_spine_pool = shuffled_pool if use_shuffled else donor_pools[req_i]

                step_accs: list[float] = []
                step_uniqs: list[float] = []
                step_ms: list[float] = []
                step_acts: list[float] = []

                while len(gen_ids) < max_new_tokens:
                    rem = max_new_tokens - len(gen_ids)
                    k_cur = min(draft_k, rem - 1)
                    if k_cur <= 0:
                        out = engine.forward_full([anchor], capture_routing=False)
                        nxt = int(out["logits"][-1].argmax(dim=-1).item())
                        gen_ids.append(nxt)
                        break

                    if use_cuda:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        draft_ids, _dp, d_stats = engine.draft_shallow_rollout_parasitic(
                            anchor,
                            k_cur,
                            draft_loops=draft_loops,
                            spine_pool_by_layer=(None if p_mode == "unconstrained" else cur_spine_pool),
                            slack_delta_b=delta_b,
                            mode=p_mode,
                            track_stats=True,
                        )
                        ev1.record()
                        ev1.synchronize()
                        step_ms.append(float(ev0.elapsed_time(ev1)))
                    else:
                        t0 = time.perf_counter()
                        draft_ids, _dp, d_stats = engine.draft_shallow_rollout_parasitic(
                            anchor,
                            k_cur,
                            draft_loops=draft_loops,
                            spine_pool_by_layer=(None if p_mode == "unconstrained" else cur_spine_pool),
                            slack_delta_b=delta_b,
                            mode=p_mode,
                            track_stats=True,
                        )
                        step_ms.append(float((time.perf_counter() - t0) * 1000.0))

                    base_len = engine.snapshot_len()
                    ver_out = engine.forward_full([anchor] + draft_ids, capture_routing=True)
                    preds = ver_out["logits"].argmax(dim=-1).detach().cpu().tolist()
                    acc_len = 0
                    for j in range(k_cur):
                        if int(draft_ids[j]) == int(preds[j]):
                            acc_len += 1
                        else:
                            break
                    next_anchor = int(preds[acc_len])
                    engine.truncate_all(base_len + 1 + acc_len)

                    # Update live spine pool from the newly verified committed spine token
                    if not use_shuffled:
                        cur_spine_pool = engine.build_spine_pool_by_layer(ver_out["routes"][acc_len])

                    step_accs.append(float(acc_len))
                    step_uniqs.append(float(d_stats.get("mean_unique_draft_experts_per_visit", 0.0)))
                    step_acts.append(float(d_stats.get("active_slot_rate", 1.0)))

                    committed_now = [int(draft_ids[j]) for j in range(acc_len)] + [next_anchor]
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

                if ref_gen_ids is None:
                    ref_gen_ids = gen_ids
                elif gen_ids != ref_gen_ids:
                    exact_match_all = False

                per_var_req_acc[v_name][rid] = float(np.mean(step_accs)) if step_accs else 0.0
                per_var_req_uniq[v_name][rid] = float(np.mean(step_uniqs)) if step_uniqs else 0.0
                per_var_req_ms[v_name][rid] = float(np.mean(step_ms)) if step_ms else 0.0
                per_var_req_active[v_name][rid] = float(np.mean(step_acts)) if step_acts else 1.0

            if progress_cb is not None:
                progress_cb(req_i + 1, n_req)

    base_acc = per_var_req_acc["unconstrained"]
    summary_variants: dict[str, Any] = {}
    for v_name, p_mode, delta_b, use_shuffled in variants:
        ret = paired_bootstrap_diff(per_var_req_acc[v_name], base_acc, seed=seed, resamples=resamples)
        summary_variants[v_name] = {
            "mode": p_mode,
            "slack_delta_b": delta_b,
            "shuffled_control": use_shuffled,
            "mean_accepted_len": bootstrap_mean_ci(
                list(per_var_req_acc[v_name].values()), seed=seed, resamples=resamples
            ),
            "retention_vs_unconstrained": ret["ratio_of_means"],
            "retention_ci95": [ret["ratio_ci95_low"], ret["ratio_ci95_high"]],
            "unique_draft_experts_per_visit": bootstrap_mean_ci(
                list(per_var_req_uniq[v_name].values()), seed=seed, resamples=resamples
            ),
            "draft_ms_per_step": bootstrap_mean_ci(
                list(per_var_req_ms[v_name].values()), seed=seed, resamples=resamples
            ),
            "active_router_slot_rate": float(np.mean(list(per_var_req_active[v_name].values()))),
        }

    return {
        "num_requests": n_req,
        "draft_k": int(draft_k),
        "draft_loops": int(draft_loops),
        "max_new_tokens": int(max_new_tokens),
        "all_variants_exact_target_output": exact_match_all,
        "variants": summary_variants,
    }


# ---------------------------------------------------------------------------
# 6. Main Entry Point: `run_phase2_ifm`
# ---------------------------------------------------------------------------


def _select_balanced_eval_subset(
    encoded_prompts: Sequence[dict[str, Any]],
    *,
    per_domain: int,
) -> list[dict[str, Any]]:
    """Select `per_domain` held-out `eval` prompts per domain (math, code, text)."""
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in encoded_prompts:
        if row.get("calib_split") == "eval":
            by_dom[row["domain"]].append(row)
    selected: list[dict[str, Any]] = []
    for i in range(per_domain):
        for dom in ("math", "code", "text"):
            if i < len(by_dom[dom]):
                selected.append(by_dom[dom][i])
    return selected


def run_phase2_ifm(
    cfg: dict[str, Any],
    model_path: Path,
    xllm_loop_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run complete Phase 2 P2 pipeline on IFM Ouro (R=4) or IFM Huginn (R=8)."""
    from loop_research.ifm_runtime import bootstrap_xllm, load_ifm_model_for_autograd

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    model_kind = str(cfg["model"])
    p2_cfg = cfg["phase2_ifm"]
    per_domain = int(p2_cfg.get("per_domain", 24))
    trace_max_new_tokens = int(p2_cfg.get("trace_max_new_tokens", 64))
    draft_k_native = int(p2_cfg.get("draft_k", 8 if model_kind == "ifm_huginn" else 7))
    draft_loops = int(p2_cfg.get("draft_loops", 3))
    cut_loops = tuple(int(c) for c in p2_cfg.get("cut_loops", [0, 1] if model_kind == "ifm_huginn" else [0]))
    joint_draft_budgets = [
        int(k)
        for k in p2_cfg.get(
            "joint_draft_budgets",
            [1, 2, 4, 7, 8] if model_kind == "ifm_huginn" else [1, 2, 4, 7],
        )
    ]
    live_draft_k_list = [
        int(k)
        for k in p2_cfg.get("live_draft_k_list", [7, 8] if model_kind == "ifm_huginn" else [7])
    ]
    live_per_domain = int(p2_cfg.get("live_per_domain", 6))
    live_max_new_tokens = int(p2_cfg.get("live_max_new_tokens", 64))
    lossless_per_domain = int(p2_cfg.get("lossless_per_domain", 2))
    lossless_max_new_tokens = int(p2_cfg.get("lossless_max_new_tokens", 32))
    e8_per_domain = int(p2_cfg.get("e8_per_domain", 8))
    e8_max_new_tokens = int(p2_cfg.get("e8_max_new_tokens", 64))
    target_damage_rate = float(p2_cfg.get("target_damage_rate", 0.02))
    probe_epochs = int(p2_cfg.get("probe_epochs", 25))
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))

    topo = topology(model_kind)
    profile = PROFILES[model_kind]

    # Stage 0: Load model & startup parity check
    _report("load_model", step=0, total=1)
    bootstrap_xllm(xllm_loop_dir, attention_backend="sdpa")
    model, tokenizer, _mcfg = load_ifm_model_for_autograd(
        model_path, device="cuda:0", attention_backend="sdpa"
    )
    engine = FastIFMPhase2Engine(model, model_kind)

    with torch.inference_mode():
        chk_ids = [1, 42, 100, 200, 300, 400]
        ref_logits = model(
            torch.tensor([chk_ids], dtype=torch.long, device=engine.device),
            multi_segments=False,
            cache=None,
        )[0][0]
        engine.reset()
        engine.forward_full(chk_ids[:4], capture_routing=False)
        test_out2 = engine.forward_full(chk_ids[4:], capture_routing=True, capture_loop_hiddens=cut_loops)
        diff_max = float((test_out2["logits"][-1].float() - ref_logits[-1].float()).abs().max().item())
        top1_eq = int(test_out2["logits"][-1].argmax().item()) == int(ref_logits[-1].argmax().item())
        print(f"[phase2-ifm] Startup KV+SyncFree-Triton parity: max_abs={diff_max:.5f} top1_eq={top1_eq}", flush=True)
        if not top1_eq and diff_max > 0.25:
            raise RuntimeError(f"IFM Phase 2 startup parity mismatch: max_abs={diff_max}")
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
    # Stage 1: Clean Trace Collection with `h_loop1` (and `h_loop2` for Huginn)
    # ------------------------------------------------------------------
    _report("collect_traces", step=0, total=len(encoded_prompts))
    all_verify_steps: list[dict[str, Any]] = []
    draft_block_times_us: list[float] = []

    with torch.inference_mode():
        for idx, row in enumerate(encoded_prompts):
            engine.reset()
            prompt_ids = row["prompt_token_ids"]
            pre_out = engine.forward_full(prompt_ids, capture_routing=False)
            anchor = int(pre_out["logits"][-1].argmax(dim=-1).item())
            gen_ids = [anchor]
            req_steps: list[dict[str, Any]] = []
            step_idx = 0

            while len(gen_ids) < trace_max_new_tokens:
                rem = trace_max_new_tokens - len(gen_ids)
                k_cur = min(draft_k_native, rem)
                if k_cur <= 0:
                    break

                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                draft_ids, draft_probs, _ = engine.draft_shallow_rollout_parasitic(
                    anchor, k_cur, draft_loops=draft_loops, mode="unconstrained"
                )
                ev1.record()
                ev1.synchronize()
                if k_cur == draft_k_native:
                    draft_block_times_us.append(float(ev0.elapsed_time(ev1) * 1000.0))

                base_len = engine.snapshot_len()
                ver_out = engine.forward_full(
                    [anchor] + draft_ids,
                    capture_routing=True,
                    capture_loop_readouts=cut_loops,
                    capture_loop_hiddens=cut_loops,
                )
                target_preds = ver_out["logits"].argmax(dim=-1).detach().cpu().tolist()
                acc_len = 0
                for j in range(k_cur):
                    if int(draft_ids[j]) == int(target_preds[j]):
                        acc_len += 1
                    else:
                        break
                next_anchor = int(target_preds[acc_len])
                engine.truncate_all(base_len + 1 + acc_len)

                readout_by_loop: dict[int, dict[str, Any]] = {}
                for c_lp in cut_loops:
                    if c_lp in ver_out["loop_readout_logits"]:
                        readout_by_loop[c_lp] = _summarize_ifm_readout(
                            ver_out["loop_readout_logits"][c_lp], draft_ids
                        )

                step_rec = {
                    "request_id": row["id"],
                    "domain": row["domain"],
                    "calib_split": row["calib_split"],
                    "step_idx": step_idx,
                    "draft_k": k_cur,
                    "accepted_len": acc_len,
                    "draft_tokens": draft_ids,
                    "draft_probs": draft_probs,
                    "routes": ver_out["routes"],
                    "gate_entropy": ver_out["entropy"],
                    "gate_margin": ver_out["margin"],
                    "readout_by_loop": readout_by_loop,
                    "h_by_loop": {
                        c_lp: ver_out["loop_hiddens"][c_lp].numpy()
                        for c_lp in cut_loops
                        if c_lp in ver_out["loop_hiddens"]
                    },
                }
                req_steps.append(step_rec)
                all_verify_steps.append(step_rec)

                stopped = False
                for tok in [int(draft_ids[j]) for j in range(acc_len)] + [next_anchor]:
                    gen_ids.append(tok)
                    if eos_id is not None and tok == int(eos_id):
                        stopped = True
                        break
                    if len(gen_ids) >= trace_max_new_tokens:
                        stopped = True
                        break
                if stopped:
                    break
                anchor = next_anchor
                step_idx += 1

            # Persist compact per-request trace (including fp16 h_by_loop)
            torch.save(
                {
                    "request_id": row["id"],
                    "domain": row["domain"],
                    "calib_split": row["calib_split"],
                    "model": model_kind,
                    "draft_k_native": draft_k_native,
                    "verify_steps": req_steps,
                },
                trace_dir / f"{row['id']}.pt",
            )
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

    # ------------------------------------------------------------------
    # Stage 2: §17.6 Uncontaminated Probe Training & `h_loop1` Coda-Bypass Probe
    # ------------------------------------------------------------------
    _report("train_probes", step=0, total=1)
    probe_report, probe_artifacts = train_and_eval_phase2_probes(
        all_verify_steps,
        topo,
        cut_loops=cut_loops,
        device=engine.device,
        seed=seed,
        target_damage_rate=target_damage_rate,
        probe_epochs=probe_epochs,
    )
    (out_dir / f"phase2_probes_{model_kind}.json").write_text(
        json.dumps(probe_report, ensure_ascii=False, indent=2) + "\n"
    )
    # Save trained Loop-1 (and Loop-2) probes
    for c_lp, art in probe_artifacts.items():
        if art["probe"] is not None:
            torch.save(
                {
                    "state_dict": art["probe"].state_dict(),
                    "hidden_dim": art["probe"].hidden_dim,
                    "scalar_dim": art["probe"].scalar_dim,
                    "tau_star": art["tau_star"],
                    "cut_loop": c_lp,
                    "model": model_kind,
                },
                out_dir / f"probe_after_loop_{c_lp + 1}_{model_kind}.pt",
            )

    l1_rep = probe_report.get("after_loop_1", {})
    l1_models = l1_rep.get("models", {})
    l1_probe_auroc = (l1_models.get("h_loop1_coda_bypass_probe", {}).get("valid_prefix_auroc") or {}).get("point")
    l1_scalar_auroc = (l1_models.get("scalar_clean_fusion", {}).get("valid_prefix_auroc") or {}).get("point")
    l1_draft_auroc = (l1_models.get("draft_prob_only", {}).get("valid_prefix_auroc") or {}).get("point")
    l1_probe_lat = (l1_rep.get("probe_latency_us") or {}).get("median_us")
    l2_rep = probe_report.get("after_loop_2", {})
    l2_probe_auroc = (
        (l2_rep.get("models", {}).get("h_loop2_coda_bypass_probe", {}).get("valid_prefix_auroc") or {}).get("point")
    )
    probe_card = {
        k: float(v)
        for k, v in {
            "loop1_probe_auroc": l1_probe_auroc,
            "loop1_scalar_auroc": l1_scalar_auroc,
            "loop1_draft_auroc": l1_draft_auroc,
            "loop1_probe_latency_us": l1_probe_lat,
            "loop2_probe_auroc": l2_probe_auroc,
        }.items()
        if v is not None
    }
    _report("train_probes", step=1, total=1, **probe_card)

    # ------------------------------------------------------------------
    # Stage 3: §17.3 Cold-L2 Microbenchmark + §17.2 Step-Aligned Joint Analysis
    # ------------------------------------------------------------------
    _report("hw_microbench", step=0, total=1)
    hw_layers = p2_cfg.get(
        "hw_layers",
        [0, 8, 13, 19, 27] if model_kind == "ifm_huginn" else [0, 7, 14, 21, 27],
    )
    med_draft_block_us = float(np.median(draft_block_times_us)) if draft_block_times_us else 0.0
    hw_data = benchmark_ifm_hw_cost_model_cold(
        engine,
        layers=hw_layers,
        token_buckets=p2_cfg.get("hw_token_buckets", [1, 2, 3, 5, 8, 9, 12, 16]),
        union_grid=p2_cfg.get("hw_union_grid", [2, 4, 6, 8, 12, 16, 20, 25]),
        warmup=int(p2_cfg.get("hw_warmup", 8)),
        repeats=int(p2_cfg.get("hw_repeats", 25)),
        flush_mib=int(p2_cfg.get("hw_flush_mib", 256)),
        seed=seed,
        draft_overhead_us_per_block=med_draft_block_us,
        draft_k_native=draft_k_native,
    )
    (out_dir / f"{model_kind}_hw_cost_model_cold.json").write_text(json.dumps(hw_data, indent=2) + "\n")

    cost_model = HardwareCostModel(
        moe_points=hw_data["moe_points"],
        non_moe_us_by_stage={
            st: {int(t): float(v) for t, v in tmap.items()}
            for st, tmap in hw_data["non_moe_us_by_stage"].items()
        },
        bytes_per_expert_by_layer={int(k): int(v) for k, v in hw_data["bytes_per_expert_by_layer"].items()},
        draft_overhead_us_per_step=float(hw_data["draft_overhead_us_per_block"]),
    )

    l1_art = probe_artifacts[0]
    joint_analysis = analyze_step_aligned_joint_wavefront_shedding(
        all_verify_steps,
        topo,
        draft_budgets=joint_draft_budgets,
        draft_k_native=draft_k_native,
        cut_loop=0,
        keep_k_by_step=l1_art["keep_k_by_step"],
        cost_model=cost_model,
        draft_overhead_us_per_block=med_draft_block_us,
        seed=seed,
    )
    (out_dir / f"phase2_joint_analysis_{model_kind}.json").write_text(
        json.dumps(joint_analysis, ensure_ascii=False, indent=2) + "\n"
    )
    k_primary = 7 if any(b["draft_budget_k"] == 7 for b in joint_analysis["by_draft_budget"]) else draft_k_native
    j_row = next(b for b in joint_analysis["by_draft_budget"] if b["draft_budget_k"] == k_primary)
    j_loads_ratio = j_row["ratios_vs_lockstep"]["wavefront_shed_loads"]["ratio_of_means"]
    j_ms_ratio = j_row["ratios_vs_lockstep"]["wavefront_shed_pure_verify_ms"]["ratio_of_means"]
    _report(
        "hw_microbench",
        step=1,
        total=1,
        **{
            k: float(v)
            for k, v in {
                "joint_wf_shed_loads_ratio": j_loads_ratio,
                "joint_wf_shed_verify_ms_ratio": j_ms_ratio,
            }.items()
            if v is not None
        },
    )

    # ------------------------------------------------------------------
    # Stage 4: Live GPU End-to-End Verification Benchmark + §17.1 Losslessness
    # ------------------------------------------------------------------
    live_eval_prompts = _select_balanced_eval_subset(encoded_prompts, per_domain=live_per_domain)
    lossless_prompts = _select_balanced_eval_subset(encoded_prompts, per_domain=lossless_per_domain)
    _report("live_bench", step=0, total=len(live_eval_prompts))

    lockstep_probe_fn, wf_slot_prob_fn = make_live_probe_callbacks(
        engine,
        l1_art["probe"],
        tau_star=l1_art["tau_star"],
        cut_loop=0,
    )

    live_bench = benchmark_live_end_to_end(
        engine,
        live_eval_prompts,
        draft_k_list=live_draft_k_list,
        draft_loops=draft_loops,
        cut_loop=0,
        lockstep_probe_fn=lockstep_probe_fn,
        wf_slot_prob_fn=wf_slot_prob_fn,
        shed_tau=l1_art["tau_star"],
        max_new_tokens=live_max_new_tokens,
        eos_id=eos_id,
        seed=seed,
        progress_cb=lambda done, tot: _report("live_bench", step=done, total=tot),
    )
    lossless_res = verify_live_losslessness(
        engine,
        lossless_prompts,
        draft_k=live_draft_k_list[0],
        draft_loops=draft_loops,
        cut_loop=0,
        lockstep_probe_fn=lockstep_probe_fn,
        wf_slot_prob_fn=wf_slot_prob_fn,
        shed_tau=l1_art["tau_star"],
        max_new_tokens=lossless_max_new_tokens,
        temperatures=(0.0, 0.7),
        eos_id=eos_id,
        seed=seed,
    )
    (out_dir / f"phase2_live_bench_{model_kind}.json").write_text(
        json.dumps(live_bench, ensure_ascii=False, indent=2) + "\n"
    )
    (out_dir / f"phase2_losslessness_{model_kind}.json").write_text(
        json.dumps(lossless_res, ensure_ascii=False, indent=2) + "\n"
    )

    m_live = live_bench["modes"]
    live_card = {
        k: float(v)
        for k, v in {
            "live_ar_ms_per_tok": m_live["ar_live"]["pure_verify_ms_per_tok"]["mean"],
            "live_lockstep_verify_ms_per_tok": m_live["lockstep_live"]["pure_verify_ms_per_tok"]["mean"],
            "live_lockstep_shed_verify_ms_per_tok": m_live["lockstep_shed_live"]["pure_verify_ms_per_tok"]["mean"],
            "live_wf_verify_ms_per_tok": m_live["wavefront_live"]["pure_verify_ms_per_tok"]["mean"],
            "live_wf_shed_verify_ms_per_tok": m_live["wavefront_shed_live"]["pure_verify_ms_per_tok"]["mean"],
            "live_wf_shed_speedup_vs_lockstep": m_live["wavefront_shed_live"]["pure_verify_speedup_vs_lockstep"],
            "live_wf_shed_speedup_vs_ar": m_live["wavefront_shed_live"]["pure_verify_speedup_vs_ar"],
            "lossless_exact_valid": 1.0 if lossless_res["all_100pct_exact"] else 0.0,
        }.items()
        if v is not None
    }
    _report("live_bench", step=len(live_eval_prompts), total=len(live_eval_prompts), **live_card)

    # ------------------------------------------------------------------
    # Stage 5: E8 Part 1 — Parasitic Self-Drafting Fidelity (IFM 25-choose-2)
    # ------------------------------------------------------------------
    e8_eval_prompts = _select_balanced_eval_subset(encoded_prompts, per_domain=e8_per_domain)
    _report("e8_parasitic", step=0, total=len(e8_eval_prompts))
    e8_part1 = run_e8_part1_parasitic_fidelity(
        engine,
        e8_eval_prompts,
        draft_k=7,
        draft_loops=draft_loops,
        max_new_tokens=e8_max_new_tokens,
        slack_grid=(0, 1, 2, 4),
        eos_id=eos_id,
        seed=seed,
        progress_cb=lambda done, tot: _report("e8_parasitic", step=done, total=tot),
    )
    (out_dir / f"phase2_e8_part1_{model_kind}.json").write_text(
        json.dumps(e8_part1, ensure_ascii=False, indent=2) + "\n"
    )
    e8_v = e8_part1["variants"]
    e8_card = {
        k: float(v)
        for k, v in {
            "e8_noren_b0_retention": e8_v["parasitic_noren_b0"]["retention_vs_unconstrained"],
            "e8_renorm_b0_retention": e8_v["parasitic_renorm_b0"]["retention_vs_unconstrained"],
            "e8_noren_b2_retention": e8_v["parasitic_noren_b2"]["retention_vs_unconstrained"],
            "e8_shuffled_b0_retention": e8_v["shuffled_pool_control_b0"]["retention_vs_unconstrained"],
        }.items()
        if v is not None
    }
    _report("e8_parasitic", step=len(e8_eval_prompts), total=len(e8_eval_prompts), **e8_card)

    # ------------------------------------------------------------------
    # Stage 6: Final Summary
    # ------------------------------------------------------------------
    _report("summarize", step=0, total=1)
    summary = {
        "experiment": f"phase2_p2_{model_kind}",
        "model": profile["repo"],
        "model_kind": model_kind,
        "draft_k_native": draft_k_native,
        "num_trace_requests": len(encoded_prompts),
        "num_verify_steps": len(all_verify_steps),
        "mean_self_draft_accepted_len": float(np.mean([s["accepted_len"] for s in all_verify_steps]))
        if all_verify_steps
        else 0.0,
        "headline": {
            **probe_card,
            **{
                k: float(v)
                for k, v in {
                    "joint_wf_shed_loads_ratio": j_loads_ratio,
                    "joint_wf_shed_verify_ms_ratio": j_ms_ratio,
                }.items()
                if v is not None
            },
            **live_card,
            **e8_card,
            "losslessness_100pct_exact": bool(lossless_res["all_100pct_exact"]),
            "e8_all_variants_exact_target": bool(e8_part1["all_variants_exact_target_output"]),
        },
        "files": {
            "probes": str(out_dir / f"phase2_probes_{model_kind}.json"),
            "hw_cost_model_cold": str(out_dir / f"{model_kind}_hw_cost_model_cold.json"),
            "joint_analysis": str(out_dir / f"phase2_joint_analysis_{model_kind}.json"),
            "live_bench": str(out_dir / f"phase2_live_bench_{model_kind}.json"),
            "losslessness": str(out_dir / f"phase2_losslessness_{model_kind}.json"),
            "e8_part1": str(out_dir / f"phase2_e8_part1_{model_kind}.json"),
        },
    }
    (out_dir / f"phase2_{model_kind}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    numeric_headline = {
        k: float(v)
        for k, v in summary["headline"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    _report("summarize", step=1, total=1, **numeric_headline)
    return summary
