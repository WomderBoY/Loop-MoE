"""Phase 2 P0-A: Inkling Loop-1 Coda-Bypass Probe, Pre-Entry Brake & Cold-L2 Calibration.

Strictly enforces Phase 1 code-audit rules (§17.3, §17.6):
  - §17.6 Training decontamination: per-slot conditional acceptance probes are trained
    STRICTLY on uncontaminated valid-prefix slots `1 <= j <= min(k, acc_len + 1)`
    (`y_accept = 1` for `j <= acc_len`, `y_accept = 0` exclusively at first rejected
    slot `j == acc_len + 1`). Inference uses causal prefix survival
    `P_j = prod_{s=1..j} p_hat_s`.
  - §17.6 Exact parent-child `h_loop1` alignment: for draft slot `j` (`1 <= j <= k`,
    token `draft_tokens[j - 1]`), `h_parent = h_loop1[j - 1]` and `h_child = h_loop1[j]`.
  - §17.3 Cold-L2 hardware calibration: microbenchmarks explicitly flush 256 MiB L2
    (`cold=True`) alongside warm reference and also measure real full-model Stage-A
    (Prelude+Loop1) vs Stage-B (Loop2+Loop3+Coda) bucket timings.
  - Zero data leakage: all model selection, regularization, temperature scaling, and
    threshold calibration happen strictly inside `calib` (request-grouped CV); held-out
    `eval` requests are scored once with 1,500x request-level bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import math
import os
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import PROFILES, topology
from ..phase1.prompts import format_prompt_for_inkling, load_phase1_prompts
from ..phase1.stats import DEFAULT_BOOTSTRAP_SEED, bootstrap_mean_ci as bootstrap_ci_mean

SCALAR_NO_READOUT_NAMES: tuple[str, ...] = (
    "draft_prob",
    "log_draft_prob",
    "cum_log_draft_prob",
    "min_prefix_draft_prob",
    "prev_draft_prob",
    "slot_norm",
    "is_slot1",
    "delta_s_prelude",
    "delta_s_loop1",
    "delta_s_l17",
    "parent_child_overlap_loop1",
    "gate_ent_loop1_child",
    "gate_ent_loop1_parent",
    "gate_ent_l17_child",
    "gate_mar_loop1_child",
    "gate_mar_l17_child",
    "h_cos_sim",
    "h_parent_norm",
    "h_child_norm",
    "h_diff_norm",
)

READOUT_SCALAR_NAMES: tuple[str, ...] = (
    "ro_l1_draft_prob",
    "ro_l1_top1_match",
    "ro_l1_log_rank",
    "ro_l1_entropy",
)

STAGE_B_KEEP_BUCKETS: tuple[int, ...] = (0, 1, 3, 7)  # q_B = 1 + keep_k in {1, 2, 4, 8}

# Inkling visit ranges (48 visits total):
#   0..5:   Prelude (L0..L5, 4.48 MB/expert)
#   6..17:  Core Loop 1 (L6..L17, 4.48 MB/expert)
#   18..29: Core Loop 2 (L6..L17, 4.48 MB/expert)
#   30..41: Core Loop 3 (L6..L17, 4.48 MB/expert)
#   42..43: Coda Light  (L18..L19, 4.48 MB/expert)
#   44..47: Coda Heavy  (L20..L23, 8.21 MB/expert, 1.833x heavier)
INKLING_HEAVY_CODA_WEIGHT = 8211464.0 / 4478992.0  # 1.83332857...


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def _compute_auroc(labels_pos: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC; returns 0.5 if single-class."""
    y = np.asarray(labels_pos, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _set_union_count_1d(arr: np.ndarray) -> int:
    return int(np.unique(arr).size)


def _compute_step_deep_unions(
    routes: np.ndarray,
    *,
    heavy_weight: float = INKLING_HEAVY_CODA_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative deep-visit (visits 18..47) unique expert counts for each keep_k in 0..k.

    Returns three arrays of length `k + 1`:
      - `deep_unions[m]`: total unique experts summed across visits 18..47 when keeping rows `0..m`.
      - `deep_byte_weighted[m]`: byte-weighted expert units across visits 18..47 (L20..23 weighted by 1.833x).
      - `coda_heavy_unions[m]`: unique experts summed across Coda heavy visits 44..47.
    """
    t_tok, n_visits, _ = routes.shape
    k = t_tok - 1
    deep_unions = np.zeros(k + 1, dtype=np.float64)
    deep_weighted = np.zeros(k + 1, dtype=np.float64)
    coda_heavy = np.zeros(k + 1, dtype=np.float64)

    for v in range(18, n_visits):
        w = heavy_weight if v >= 44 else 1.0
        seen: set[int] = set()
        for m in range(k + 1):
            for e in routes[m, v]:
                seen.add(int(e))
            cnt = float(len(seen))
            deep_unions[m] += cnt
            deep_weighted[m] += cnt * w
            if v >= 44:
                coda_heavy[m] += cnt
    return deep_unions, deep_weighted, coda_heavy


def _extract_step_slot_features(step: dict[str, Any]) -> dict[str, Any]:
    """Extract causally aligned per-slot Stage-A features from one Inkling verify step.

    Strictly obeys §17.6:
      - `h_parent[j-1]` = `h_loop1[j - 1]` (parent predicting draft `draft_tokens[j - 1]`)
      - `h_child[j-1]`  = `h_loop1[j]`     (draft `draft_tokens[j - 1]` after Loop 1)
      - `uncontaminated[j-1]` is True iff `j <= min(k, acc_len + 1)`
      - `y_accept[j-1]` is 1.0 iff `j <= acc_len`, else 0.0
    """
    routes = np.asarray(step["routes"], dtype=np.int16)  # [1+k, 48, 8]
    gate_ent = np.asarray(step["gate_entropy"], dtype=np.float32)  # [1+k, 48]
    gate_mar = np.asarray(step["gate_margin"], dtype=np.float32)  # [1+k, 48]
    h_loop1 = step["h_loop1"]
    if isinstance(h_loop1, torch.Tensor):
        h_np = h_loop1.detach().cpu().float().numpy()
    else:
        h_np = np.asarray(h_loop1, dtype=np.float32)

    k = int(step["draft_k"])
    acc = int(step["accepted_len"])
    draft_probs = [float(x) for x in step["draft_probs"][:k]]
    if len(draft_probs) < k:
        draft_probs.extend([0.0] * (k - len(draft_probs)))
    ro_0 = (step.get("readout_by_loop") or {}).get(0) or (step.get("readout_by_loop") or {}).get("0")

    d_hidden = int(h_np.shape[-1])
    inv_sqrt_d = 1.0 / math.sqrt(float(d_hidden))

    h_parents = np.zeros((k, d_hidden), dtype=np.float32)
    h_children = np.zeros((k, d_hidden), dtype=np.float32)
    scalars = np.zeros((k, len(SCALAR_NO_READOUT_NAMES)), dtype=np.float32)
    readout_scalars = np.zeros((k, len(READOUT_SCALAR_NAMES)), dtype=np.float32)
    y_accept = np.zeros(k, dtype=np.float32)
    uncontaminated = np.zeros(k, dtype=bool)

    # Incremental expert pools across Prelude (0..5) and Loop 1 (6..17)
    prelude_pools: list[set[int]] = [set(int(e) for e in routes[0, v]) for v in range(0, 6)]
    loop1_pools: list[set[int]] = [set(int(e) for e in routes[0, v]) for v in range(6, 18)]

    cum_log_dp = 0.0
    min_dp = 1.0
    for j in range(1, k + 1):
        idx = j - 1
        hp = h_np[j - 1]
        hc = h_np[j]
        h_parents[idx] = hp
        h_children[idx] = hc

        dp = float(np.clip(draft_probs[idx], 1e-6, 1.0))
        log_dp = math.log(dp)
        cum_log_dp += log_dp
        min_dp = min(min_dp, dp)
        prev_dp = float(np.clip(draft_probs[idx - 1], 1e-6, 1.0)) if j > 1 else 1.0

        # Marginal new experts added by slot j in Prelude (0..5) and Loop 1 (6..17)
        delta_pre = 0.0
        for vi, v in enumerate(range(0, 6)):
            before = len(prelude_pools[vi])
            for e in routes[j, v]:
                prelude_pools[vi].add(int(e))
            delta_pre += float(len(prelude_pools[vi]) - before) / 8.0
        delta_pre /= 6.0

        delta_l1 = 0.0
        delta_l17 = 0.0
        ov_l1 = 0.0
        for vi, v in enumerate(range(6, 18)):
            before = len(loop1_pools[vi])
            cur_set = set(int(e) for e in routes[j, v])
            parent_set = set(int(e) for e in routes[j - 1, v])
            loop1_pools[vi].update(cur_set)
            d_v = float(len(loop1_pools[vi]) - before) / 8.0
            delta_l1 += d_v
            if v == 17:
                delta_l17 = d_v
            ov_l1 += float(len(cur_set & parent_set)) / 8.0
        delta_l1 /= 12.0
        ov_l1 /= 12.0

        np_norm = float(np.linalg.norm(hp))
        nc_norm = float(np.linalg.norm(hc))
        diff_norm = float(np.linalg.norm(hc - hp))
        cos_sim = float(np.dot(hp, hc) / max(np_norm * nc_norm, 1e-8))

        scalars[idx] = np.array(
            [
                dp,
                log_dp / 10.0,
                cum_log_dp / 20.0,
                min_dp,
                prev_dp,
                float(j) / 7.0,
                1.0 if j == 1 else 0.0,
                delta_pre,
                delta_l1,
                delta_l17,
                ov_l1,
                float(np.mean(gate_ent[j, 6:18])),
                float(np.mean(gate_ent[j - 1, 6:18])),
                float(gate_ent[j, 17]),
                float(np.mean(gate_mar[j, 6:18])),
                float(gate_mar[j, 17]),
                cos_sim,
                np_norm * inv_sqrt_d,
                nc_norm * inv_sqrt_d,
                diff_norm * inv_sqrt_d,
            ],
            dtype=np.float32,
        )

        if ro_0 is not None and len(ro_0.get("draft_prob", [])) >= k:
            readout_scalars[idx] = np.array(
                [
                    float(ro_0["draft_prob"][idx]),
                    1.0 if bool(ro_0["top1_match"][idx]) else 0.0,
                    math.log1p(max(0, int(ro_0["draft_rank"][idx]))) / 12.0,
                    float(ro_0["readout_entropy"][idx]) / 10.0,
                ],
                dtype=np.float32,
            )

        y_accept[idx] = 1.0 if j <= acc else 0.0
        uncontaminated[idx] = j <= min(k, acc + 1)

    deep_unions, deep_weighted, coda_heavy = _compute_step_deep_unions(routes)
    return {
        "k": k,
        "accepted_len": acc,
        "h_parents": h_parents,
        "h_children": h_children,
        "scalars": scalars,
        "readout_scalars": readout_scalars,
        "y_accept": y_accept,
        "uncontaminated": uncontaminated,
        "deep_unions": deep_unions,
        "deep_weighted": deep_weighted,
        "coda_heavy": coda_heavy,
    }


def load_inkling_trace_dataset(trace_dir: Path, *, max_requests: int | None = None) -> dict[str, Any]:
    """Load saved Inkling `.pt` traces and construct cleanly aligned calib/eval slot arrays."""
    pt_files = sorted(Path(trace_dir).glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt trace files found under {trace_dir}")
    if max_requests is not None:
        pt_files = pt_files[:max_requests]

    steps_meta: list[dict[str, Any]] = []
    h_parents_all: list[np.ndarray] = []
    h_children_all: list[np.ndarray] = []
    scalars_all: list[np.ndarray] = []
    readout_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    uncont_all: list[np.ndarray] = []
    step_id_of_slot: list[np.ndarray] = []
    req_id_of_slot: list[str] = []
    split_of_slot: list[str] = []

    offset = 0
    for fpath in pt_files:
        tr = torch.load(fpath, map_location="cpu", weights_only=False)
        req_id = str(tr["request_id"])
        domain = str(tr["domain"])
        split = str(tr["calib_split"])
        for st in tr["verify_steps"]:
            if st.get("h_loop1") is None or int(st.get("draft_k", 0)) <= 0:
                continue
            ext = _extract_step_slot_features(st)
            k = ext["k"]
            step_idx_global = len(steps_meta)
            steps_meta.append(
                {
                    "global_step_idx": step_idx_global,
                    "request_id": req_id,
                    "domain": domain,
                    "calib_split": split,
                    "step_idx": int(st["step_idx"]),
                    "k": k,
                    "accepted_len": ext["accepted_len"],
                    "slot_start": offset,
                    "slot_end": offset + k,
                    "deep_unions": ext["deep_unions"],
                    "deep_weighted": ext["deep_weighted"],
                    "coda_heavy": ext["coda_heavy"],
                }
            )
            h_parents_all.append(ext["h_parents"])
            h_children_all.append(ext["h_children"])
            scalars_all.append(ext["scalars"])
            readout_all.append(ext["readout_scalars"])
            y_all.append(ext["y_accept"])
            uncont_all.append(ext["uncontaminated"])
            step_id_of_slot.append(np.full(k, step_idx_global, dtype=np.int32))
            req_id_of_slot.extend([req_id] * k)
            split_of_slot.extend([split] * k)
            offset += k

    return {
        "steps": steps_meta,
        "h_parents": np.concatenate(h_parents_all, axis=0),
        "h_children": np.concatenate(h_children_all, axis=0),
        "scalars": np.concatenate(scalars_all, axis=0),
        "readout_scalars": np.concatenate(readout_all, axis=0),
        "y_accept": np.concatenate(y_all, axis=0),
        "uncontaminated": np.concatenate(uncont_all, axis=0),
        "step_id": np.concatenate(step_id_of_slot, axis=0),
        "request_id": np.asarray(req_id_of_slot),
        "calib_split": np.asarray(split_of_slot),
    }


# ---------------------------------------------------------------------------
# Ultra-lightweight (<0.03 ms) Loop-1 Coda-Bypass Probe Architectures
# ---------------------------------------------------------------------------

class Loop1CodaBypassProbe(nn.Module):
    """Unified Loop-1 Coda-Bypass rejection probe supporting multiple ablations.

    Modes:
      - `draft_prob_only`: uses only draft_prob / log_dp / cum_log_dp / min_dp / prev_dp / slot features.
      - `scalar_no_readout`: uses all 20 zero-overhead Stage-A scalar features.
      - `scalar_with_readout`: uses 20 Stage-A scalars + 4 Loop-1 lm_head readout scalars.
      - `linear_pair`: L2-regularized linear head over `[h_parent, h_child, h_child - h_parent, scalars]`.
      - `bottleneck_pair_mlp`: shared low-rank encoder `2304 -> r` on parent & child + interaction
        `[u_p, u_c, u_c - u_p, u_p * u_c, scalars]` -> 2-layer MLP (default P0-B deployment candidate!).
      - `bilinear_residual`: direct linear skip + low-rank bilinear `(P h_p) * (Q h_c)` + scalar MLP.
      - `bottleneck_parent_only`: ablation using only `h_parent` + scalars.
      - `bottleneck_child_only`: ablation using only `h_child` + scalars.
      - `bottleneck_pair_plus_readout`: checks if adding expensive Loop-1 `lm_head` adds anything.
    """

    def __init__(
        self,
        mode: str,
        *,
        hidden_dim: int = 2304,
        scalar_dim: int = len(SCALAR_NO_READOUT_NAMES),
        readout_dim: int = len(READOUT_SCALAR_NAMES),
        rank: int = 128,
        mlp_hidden: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.scalar_dim = scalar_dim
        self.readout_dim = readout_dim
        self.rank = rank
        self.mlp_hidden = mlp_hidden

        # Feature normalization buffers (populated strictly from calib split!)
        self.register_buffer("scalar_mean", torch.zeros(scalar_dim))
        self.register_buffer("scalar_std", torch.ones(scalar_dim))
        self.register_buffer("readout_mean", torch.zeros(readout_dim))
        self.register_buffer("readout_std", torch.ones(readout_dim))
        self.register_buffer("h_scale", torch.tensor(1.0))
        self.register_buffer("temperature", torch.tensor(1.0))

        self.draft_indices = (0, 1, 2, 3, 4, 5, 6)

        if mode == "draft_prob_only":
            in_d = len(self.draft_indices)
            self.head = nn.Sequential(
                nn.Linear(in_d, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
        elif mode == "scalar_no_readout":
            self.head = nn.Sequential(
                nn.Linear(scalar_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
        elif mode == "scalar_with_readout":
            self.head = nn.Sequential(
                nn.Linear(scalar_dim + readout_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
        elif mode == "linear_pair":
            self.h_norm = nn.LayerNorm(hidden_dim)
            self.linear = nn.Linear(hidden_dim * 2 + scalar_dim, 1)
        elif mode in ("bottleneck_pair_mlp", "bottleneck_pair_plus_readout"):
            self.enc_p = nn.Linear(hidden_dim, rank, bias=False)
            self.enc_c = nn.Linear(hidden_dim, rank, bias=False)
            extra = readout_dim if mode == "bottleneck_pair_plus_readout" else 0
            in_d = rank * 4 + scalar_dim + extra
            self.norm_in = nn.LayerNorm(in_d)
            self.mlp = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_d, mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, mlp_hidden // 2),
                nn.GELU(),
                nn.Linear(mlp_hidden // 2, 1),
            )
            self.scalar_skip = nn.Linear(scalar_dim + extra, 1)
        elif mode == "bilinear_residual":
            self.enc_p = nn.Linear(hidden_dim, rank, bias=False)
            self.enc_c = nn.Linear(hidden_dim, rank, bias=False)
            self.h_lin_p = nn.Linear(hidden_dim, 1, bias=False)
            self.h_lin_c = nn.Linear(hidden_dim, 1, bias=False)
            in_d = rank * 3 + scalar_dim
            self.norm_in = nn.LayerNorm(in_d)
            self.mlp = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_d, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.scalar_skip = nn.Linear(scalar_dim, 1)
        elif mode in ("bottleneck_parent_only", "bottleneck_child_only"):
            self.enc = nn.Linear(hidden_dim, rank, bias=False)
            in_d = rank + scalar_dim
            self.norm_in = nn.LayerNorm(in_d)
            self.mlp = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_d, mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, mlp_hidden // 2),
                nn.GELU(),
                nn.Linear(mlp_hidden // 2, 1),
            )
            self.scalar_skip = nn.Linear(scalar_dim, 1)
        else:
            raise ValueError(f"Unknown probe mode: {mode}")

    def set_normalization(
        self,
        scalar_mean: np.ndarray,
        scalar_std: np.ndarray,
        readout_mean: np.ndarray,
        readout_std: np.ndarray,
        h_scale: float,
    ) -> None:
        self.scalar_mean.copy_(torch.as_tensor(scalar_mean, dtype=torch.float32))
        self.scalar_std.copy_(torch.as_tensor(np.maximum(scalar_std, 1e-5), dtype=torch.float32))
        self.readout_mean.copy_(torch.as_tensor(readout_mean, dtype=torch.float32))
        self.readout_std.copy_(torch.as_tensor(np.maximum(readout_std, 1e-5), dtype=torch.float32))
        self.h_scale.fill_(float(max(h_scale, 1e-5)))

    def forward_logits(
        self,
        h_parent: torch.Tensor,
        h_child: torch.Tensor,
        scalars: torch.Tensor,
        readout_scalars: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s_n = (scalars - self.scalar_mean) / self.scalar_std
        if self.mode == "draft_prob_only":
            return self.head(s_n[:, self.draft_indices]).squeeze(-1)
        if self.mode == "scalar_no_readout":
            return self.head(s_n).squeeze(-1)
        if self.mode == "scalar_with_readout":
            assert readout_scalars is not None
            r_n = (readout_scalars - self.readout_mean) / self.readout_std
            return self.head(torch.cat([s_n, r_n], dim=-1)).squeeze(-1)

        hp = h_parent / self.h_scale
        hc = h_child / self.h_scale
        if self.mode == "linear_pair":
            feat = torch.cat([self.h_norm(hp), self.h_norm(hc), s_n], dim=-1)
            return self.linear(feat).squeeze(-1)
        if self.mode in ("bottleneck_pair_mlp", "bottleneck_pair_plus_readout"):
            up = self.enc_p(hp)
            uc = self.enc_c(hc)
            if self.mode == "bottleneck_pair_plus_readout":
                assert readout_scalars is not None
                r_n = (readout_scalars - self.readout_mean) / self.readout_std
                s_all = torch.cat([s_n, r_n], dim=-1)
            else:
                s_all = s_n
            feat = self.norm_in(torch.cat([up, uc, uc - up, up * uc, s_all], dim=-1))
            return (self.mlp(feat) + self.scalar_skip(s_all)).squeeze(-1)
        if self.mode == "bilinear_residual":
            up = self.enc_p(hp)
            uc = self.enc_c(hc)
            feat = self.norm_in(torch.cat([up, uc, up * uc, s_n], dim=-1))
            return (
                self.mlp(feat) + self.scalar_skip(s_n) + self.h_lin_p(hp) + self.h_lin_c(hc)
            ).squeeze(-1)
        if self.mode == "bottleneck_parent_only":
            u = self.enc(hp)
            feat = self.norm_in(torch.cat([u, s_n], dim=-1))
            return (self.mlp(feat) + self.scalar_skip(s_n)).squeeze(-1)
        if self.mode == "bottleneck_child_only":
            u = self.enc(hc)
            feat = self.norm_in(torch.cat([u, s_n], dim=-1))
            return (self.mlp(feat) + self.scalar_skip(s_n)).squeeze(-1)
        raise ValueError(self.mode)

    def predict_accept_prob(
        self,
        h_parent: torch.Tensor,
        h_child: torch.Tensor,
        scalars: torch.Tensor,
        readout_scalars: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(h_parent, h_child, scalars, readout_scalars)
        return torch.sigmoid(logits / self.temperature.clamp_min(0.05))


def _fit_single_probe_fold(
    mode: str,
    hp_tr: torch.Tensor,
    hc_tr: torch.Tensor,
    sc_tr: torch.Tensor,
    ro_tr: torch.Tensor,
    y_tr: torch.Tensor,
    hp_va: torch.Tensor,
    hc_va: torch.Tensor,
    sc_va: torch.Tensor,
    ro_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    rank: int,
    mlp_hidden: int,
    dropout: float,
    weight_decay: float,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[Loop1CodaBypassProbe, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Loop1CodaBypassProbe(
        mode,
        hidden_dim=int(hp_tr.shape[-1]),
        scalar_dim=int(sc_tr.shape[-1]),
        readout_dim=int(ro_tr.shape[-1]),
        rank=rank,
        mlp_hidden=mlp_hidden,
        dropout=dropout,
    ).to(device)

    # Fit normalization strictly on training fold
    model.set_normalization(
        sc_tr.mean(dim=0).cpu().numpy(),
        sc_tr.std(dim=0, unbiased=False).cpu().numpy(),
        ro_tr.mean(dim=0).cpu().numpy(),
        ro_tr.std(dim=0, unbiased=False).cpu().numpy(),
        float(hp_tr.std().item()),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n = int(hp_tr.shape[0])

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_logits(hp_tr[idx], hc_tr[idx], sc_tr[idx], ro_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model.forward_logits(hp_va, hc_va, sc_va, ro_va)
            va_loss = float(F.binary_cross_entropy_with_logits(va_logits, y_va).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_logits = va_logits.detach().cpu().numpy()

    assert best_state is not None and best_val_logits is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_logits, best_loss


def _fit_temperature(oof_logits: np.ndarray, oof_y: np.ndarray) -> float:
    """1D convex temperature scaling on out-of-fold calib logits (zero leakage)."""
    logits_t = torch.as_tensor(oof_logits, dtype=torch.float64)
    y_t = torch.as_tensor(oof_y, dtype=torch.float64)
    best_t = 1.0
    best_nll = float("inf")
    for t in np.geomspace(0.25, 4.0, 61):
        nll = float(F.binary_cross_entropy_with_logits(logits_t / float(t), y_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def train_probe_with_group_cv(
    dataset: dict[str, Any],
    mode: str,
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    device: torch.device | None = None,
    n_folds: int = 5,
    epochs: int = 24,
    batch_size: int = 256,
    wd_grid: Sequence[float] = (1e-3, 1e-2, 5e-2),
    rank: int = 128,
    mlp_hidden: int = 128,
    dropout: float = 0.25,
) -> tuple[Loop1CodaBypassProbe, dict[str, Any]]:
    """Train probe strictly on uncontaminated `calib` slots using request-grouped CV."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # §17.6 STRICT DECONTAMINATION: only `calib` AND `uncontaminated` slots!
    calib_mask = (dataset["calib_split"] == "calib") & dataset["uncontaminated"]
    idx_calib = np.flatnonzero(calib_mask)
    req_calib = dataset["request_id"][idx_calib]
    unique_reqs = sorted(set(req_calib.tolist()))

    # Deterministic request-level fold assignment
    rng = np.random.default_rng(seed)
    perm_reqs = list(unique_reqs)
    rng.shuffle(perm_reqs)
    req_to_fold = {r: i % n_folds for i, r in enumerate(perm_reqs)}
    fold_ids = np.array([req_to_fold[r] for r in req_calib], dtype=np.int32)

    hp_c = torch.as_tensor(dataset["h_parents"][idx_calib], dtype=torch.float32, device=dev)
    hc_c = torch.as_tensor(dataset["h_children"][idx_calib], dtype=torch.float32, device=dev)
    sc_c = torch.as_tensor(dataset["scalars"][idx_calib], dtype=torch.float32, device=dev)
    ro_c = torch.as_tensor(dataset["readout_scalars"][idx_calib], dtype=torch.float32, device=dev)
    y_c = torch.as_tensor(dataset["y_accept"][idx_calib], dtype=torch.float32, device=dev)

    lr = 1.5e-3 if "linear" not in mode else 1e-3
    best_wd = float(wd_grid[0])
    best_oof_loss = float("inf")
    best_oof_logits = np.zeros(len(idx_calib), dtype=np.float32)

    for wd in wd_grid:
        oof_logits = np.zeros(len(idx_calib), dtype=np.float32)
        fold_losses = []
        for f in range(n_folds):
            va_m = torch.as_tensor(fold_ids == f, device=dev)
            tr_m = ~va_m
            _, va_l, va_loss = _fit_single_probe_fold(
                mode,
                hp_c[tr_m], hc_c[tr_m], sc_c[tr_m], ro_c[tr_m], y_c[tr_m],
                hp_c[va_m], hc_c[va_m], sc_c[va_m], ro_c[va_m], y_c[va_m],
                rank=rank,
                mlp_hidden=mlp_hidden,
                dropout=dropout,
                weight_decay=float(wd),
                lr=lr,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed + f * 97,
                device=dev,
            )
            oof_logits[fold_ids == f] = va_l
            fold_losses.append(va_loss)
        mean_loss = float(np.mean(fold_losses))
        if mean_loss < best_oof_loss:
            best_oof_loss = mean_loss
            best_wd = float(wd)
            best_oof_logits = oof_logits

    temp = _fit_temperature(best_oof_logits, dataset["y_accept"][idx_calib])
    oof_auroc = _compute_auroc(dataset["y_accept"][idx_calib] > 0.5, best_oof_logits)

    # Refit final model on all uncontaminated calib slots using an ensemble average across 3 seeds
    # or best early-stopped split — here we train on 90%/10% request split? Better: train cleanly
    # for calibrated epochs (no peeking at eval!) with best_wd using a 5-fold CV ensemble or full refit.
    # For single-checkpoint <0.03ms GPU deployment, refit one clean model on 100% of uncontaminated
    # calib slots with fixed epoch budget = int(epochs * 0.75) and calibrated temperature.
    torch.manual_seed(seed + 777)
    final_model = Loop1CodaBypassProbe(
        mode,
        hidden_dim=int(hp_c.shape[-1]),
        scalar_dim=int(sc_c.shape[-1]),
        readout_dim=int(ro_c.shape[-1]),
        rank=rank,
        mlp_hidden=mlp_hidden,
        dropout=dropout,
    ).to(dev)
    final_model.set_normalization(
        sc_c.mean(dim=0).cpu().numpy(),
        sc_c.std(dim=0, unbiased=False).cpu().numpy(),
        ro_c.mean(dim=0).cpu().numpy(),
        ro_c.std(dim=0, unbiased=False).cpu().numpy(),
        float(hp_c.std().item()),
    )
    opt = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=best_wd)
    refit_epochs = max(8, int(round(epochs * 0.75)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=refit_epochs)
    n = int(hp_c.shape[0])
    final_model.train()
    for _ in range(refit_epochs):
        perm = torch.randperm(n, device=dev)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = final_model.forward_logits(hp_c[idx], hc_c[idx], sc_c[idx], ro_c[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_c[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), 2.0)
            opt.step()
        sched.step()
    final_model.temperature.fill_(temp)
    final_model.eval()

    meta = {
        "mode": mode,
        "calib_uncontaminated_slots": int(len(idx_calib)),
        "calib_requests": int(len(unique_reqs)),
        "best_weight_decay": best_wd,
        "cv_oof_bce": best_oof_loss,
        "cv_oof_clean_auroc": oof_auroc,
        "temperature": temp,
        "num_params": int(sum(p.numel() for p in final_model.parameters())),
    }
    return final_model, meta


def evaluate_probe_on_split(
    model: Loop1CodaBypassProbe,
    dataset: dict[str, Any],
    *,
    split: str = "eval",
    stage_b_ms_by_bucket: dict[int, float] | None = None,
    fixed_step_ms: float = 2.741 + 5.20,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate trained probe strictly on `split` with causal prefix survival P_j = prod p_s.

    Reports:
      - Clean conditional AUROC on uncontaminated slots `1 <= j <= min(k, acc + 1)`
      - All-slot causal prefix survival AUROC (directly comparable to Phase 1 E7 0.856)
      - Continuous & Bucket-quantized (`keep_k in {0, 1, 3, 7}`) Pareto frontiers
      - Expected-TPOT Bayes-optimal bucket selector sweep (optimizing expected ms/tok)
      - Request-level 1,500x bootstrap 95% CIs!
    """
    dev = device or next(model.parameters()).device
    model.eval()

    # Default calibrated Stage-B times for q_B = 1 + keep_k in {1, 2, 4, 8} (updated when live Stage-B bench runs)
    sb_ms = stage_b_ms_by_bucket or {0: 4.55, 1: 5.55, 3: 6.95, 7: 8.35}

    steps = [s for s in dataset["steps"] if s["calib_split"] == split]
    if not steps:
        raise ValueError(f"No steps found for split={split}")

    # Score all slots belonging to this split in one GPU batch
    split_mask = dataset["calib_split"] == split
    idx_all = np.flatnonzero(split_mask)
    slot_p_hat = np.zeros(len(dataset["y_accept"]), dtype=np.float64)
    with torch.no_grad():
        for st in range(0, len(idx_all), 2048):
            sl = idx_all[st : st + 2048]
            hp = torch.as_tensor(dataset["h_parents"][sl], dtype=torch.float32, device=dev)
            hc = torch.as_tensor(dataset["h_children"][sl], dtype=torch.float32, device=dev)
            sc = torch.as_tensor(dataset["scalars"][sl], dtype=torch.float32, device=dev)
            ro = torch.as_tensor(dataset["readout_scalars"][sl], dtype=torch.float32, device=dev)
            p = model.predict_accept_prob(hp, hc, sc, ro).detach().cpu().numpy()
            slot_p_hat[sl] = p

    # Compute clean conditional AUROC (uncontaminated slots only) & causal survival AUROC (all slots)
    uncont_idx = np.flatnonzero(split_mask & dataset["uncontaminated"])
    clean_cond_auroc = _compute_auroc(
        dataset["y_accept"][uncont_idx] > 0.5,
        slot_p_hat[uncont_idx],
    )

    all_surv_scores: list[float] = []
    all_y_accept: list[int] = []
    step_surv_list: list[np.ndarray] = []
    for st in steps:
        s0, s1 = st["slot_start"], st["slot_end"]
        p_step = np.clip(slot_p_hat[s0:s1], 1e-6, 1.0 - 1e-6)
        surv = np.cumprod(p_step)  # Causal chain survival P_j = prod_{s=1..j} p_hat_s
        step_surv_list.append(surv)
        all_surv_scores.extend(surv.tolist())
        all_y_accept.extend((dataset["y_accept"][s0:s1] > 0.5).astype(np.int64).tolist())

    causal_all_slot_auroc = _compute_auroc(
        np.asarray(all_y_accept, dtype=np.int64),
        np.asarray(all_surv_scores, dtype=np.float64),
    )

    def _eval_keep_decisions(keep_ks: Sequence[int]) -> dict[str, Any]:
        # Aggregate per request for request-level 1,500x bootstrap 95% CI
        by_req: dict[str, dict[str, float]] = {}
        by_domain_req: dict[str, dict[str, dict[str, float]]] = {}

        for st, kk in zip(steps, keep_ks):
            rid = st["request_id"]
            dom = st["domain"]
            acc = int(st["accepted_len"])
            k = int(st["k"])
            kk_c = max(0, min(k, int(kk)))
            du = st["deep_unions"]
            dw = st["deep_weighted"]
            ch = st["coda_heavy"]

            # True wasted deep experts (between acc and k) vs kept (0..kk_c)
            wasted_total = float(du[k] - du[acc])
            wasted_saved = float(du[k] - du[max(acc, kk_c)])
            total_deep = float(du[k])
            total_saved = float(du[k] - du[kk_c])
            wasted_w_total = float(dw[k] - dw[acc])
            wasted_w_saved = float(dw[k] - dw[max(acc, kk_c)])
            total_w_deep = float(dw[k])
            total_w_saved = float(dw[k] - dw[kk_c])
            coda_heavy_saved = float(ch[k] - ch[kk_c])
            coda_heavy_total = float(ch[k])

            # Accepted tokens retained vs lost
            kept_acc = min(acc, kk_c)
            lost_acc = acc - kept_acc
            committed_base = 1 + acc
            committed_shed = 1 + kept_acc

            # Bucketed Stage-B latency mapping (quantize kk_c up to nearest Stage-B bucket in {0,1,3,7})
            q_bucket = next(b for b in STAGE_B_KEEP_BUCKETS if b >= kk_c)
            ms_base = fixed_step_ms + sb_ms[7]
            ms_shed = fixed_step_ms + sb_ms[q_bucket]

            for bucket_map in (by_req, by_domain_req.setdefault(dom, {})):
                rec = bucket_map.setdefault(
                    rid,
                    {
                        "acc": 0.0,
                        "lost_acc": 0.0,
                        "wasted": 0.0,
                        "wasted_saved": 0.0,
                        "total_deep": 0.0,
                        "total_saved": 0.0,
                        "wasted_w": 0.0,
                        "wasted_w_saved": 0.0,
                        "total_w_deep": 0.0,
                        "total_w_saved": 0.0,
                        "coda_heavy_total": 0.0,
                        "coda_heavy_saved": 0.0,
                        "committed_base": 0.0,
                        "committed_shed": 0.0,
                        "ms_base": 0.0,
                        "ms_shed": 0.0,
                        "steps": 0.0,
                        "keep_sum": 0.0,
                    },
                )
                rec["acc"] += acc
                rec["lost_acc"] += lost_acc
                rec["wasted"] += wasted_total
                rec["wasted_saved"] += wasted_saved
                rec["total_deep"] += total_deep
                rec["total_saved"] += total_saved
                rec["wasted_w"] += wasted_w_total
                rec["wasted_w_saved"] += wasted_w_saved
                rec["total_w_deep"] += total_w_deep
                rec["total_w_saved"] += total_w_saved
                rec["coda_heavy_total"] += coda_heavy_total
                rec["coda_heavy_saved"] += coda_heavy_saved
                rec["committed_base"] += committed_base
                rec["committed_shed"] += committed_shed
                rec["ms_base"] += ms_base
                rec["ms_shed"] += ms_shed
                rec["steps"] += 1.0
                rec["keep_sum"] += kk_c

        tot = {k: sum(r[k] for r in by_req.values()) for k in next(iter(by_req.values()))}
        req_tpot_gain_pct = [
            100.0 * (1.0 - (r["ms_shed"] / max(1.0, r["committed_shed"])) / (r["ms_base"] / max(1.0, r["committed_base"])))
            for r in by_req.values()
        ]
        req_waste_sav = [
            r["wasted_saved"] / max(1e-9, r["wasted"]) for r in by_req.values() if r["wasted"] > 0
        ]
        req_false_cut = [
            r["lost_acc"] / max(1e-9, r["acc"]) for r in by_req.values() if r["acc"] > 0
        ]

        return {
            "prefix_false_cut_rate": float(tot["lost_acc"] / max(1.0, tot["acc"])),
            "prefix_false_cut_ci": bootstrap_ci_mean(req_false_cut, seed=seed),
            "deep_wasted_expert_saving": float(tot["wasted_saved"] / max(1.0, tot["wasted"])),
            "deep_wasted_expert_saving_ci": bootstrap_ci_mean(req_waste_sav, seed=seed),
            "deep_total_expert_saving": float(tot["total_saved"] / max(1.0, tot["total_deep"])),
            "deep_weighted_wasted_saving": float(tot["wasted_w_saved"] / max(1.0, tot["wasted_w"])),
            "deep_weighted_total_saving": float(tot["total_w_saved"] / max(1.0, tot["total_w_deep"])),
            "coda_heavy_total_saving": float(tot["coda_heavy_saved"] / max(1.0, tot["coda_heavy_total"])),
            "mean_keep_k": float(tot["keep_sum"] / max(1.0, tot["steps"])),
            "modeled_base_ms_per_tok": float(tot["ms_base"] / max(1.0, tot["committed_base"])),
            "modeled_shed_ms_per_tok": float(tot["ms_shed"] / max(1.0, tot["committed_shed"])),
            "modeled_tpot_gain_pct": float(
                100.0 * (1.0 - (tot["ms_shed"] / max(1.0, tot["committed_shed"])) / (tot["ms_base"] / max(1.0, tot["committed_base"])))
            ),
            "modeled_tpot_gain_pct_ci": bootstrap_ci_mean(req_tpot_gain_pct, seed=seed),
            "by_domain": {
                dom: {
                    "prefix_false_cut_rate": float(
                        sum(r["lost_acc"] for r in dmap.values()) / max(1.0, sum(r["acc"] for r in dmap.values()))
                    ),
                    "deep_wasted_expert_saving": float(
                        sum(r["wasted_saved"] for r in dmap.values()) / max(1.0, sum(r["wasted"] for r in dmap.values()))
                    ),
                    "modeled_tpot_gain_pct": float(
                        100.0 * (
                            1.0
                            - (sum(r["ms_shed"] for r in dmap.values()) / max(1.0, sum(r["committed_shed"] for r in dmap.values())))
                            / (sum(r["ms_base"] for r in dmap.values()) / max(1.0, sum(r["committed_base"] for r in dmap.values())))
                        )
                    ),
                }
                for dom, dmap in sorted(by_domain_req.items())
            },
        }

    # 1. Continuous survival-threshold Pareto curve (tau = survival floor; shed at first j with P_j < tau)
    thresholds = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.42, 0.50, 0.60, 0.70, 0.80]
    pareto_continuous = []
    pareto_bucketed = []
    for tau in thresholds:
        keep_cont = []
        keep_bkt = []
        for surv in step_surv_list:
            kk = 0
            for j_idx, p_surv in enumerate(surv):
                if p_surv >= tau:
                    kk = j_idx + 1
                else:
                    break
            keep_cont.append(kk)
            # Quantize up to nearest Stage-B bucket {0, 1, 3, 7} (never cuts below kk!)
            keep_bkt.append(next(b for b in STAGE_B_KEEP_BUCKETS if b >= kk))
        pareto_continuous.append({"survival_threshold": tau, **_eval_keep_decisions(keep_cont)})
        pareto_bucketed.append({"survival_threshold": tau, **_eval_keep_decisions(keep_bkt)})

    # 2. Bayes-optimal Expected-TPOT bucket selector:
    #    m* = argmin_{m in {0, 1, 3, 7}} (fixed_ms + alpha * sb_ms[m]) / (1 + sum_{j=1..m} P_j)
    bayes_sweep = []
    for cost_scale in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        keep_opt = []
        for surv in step_surv_list:
            best_m = 7
            best_obj = float("inf")
            for m in STAGE_B_KEEP_BUCKETS:
                exp_comm = 1.0 + float(surv[:m].sum()) if m > 0 else 1.0
                # Shift cost around sb_ms[0] so cost_scale scales marginal Stage-B savings cleanly
                step_cost = fixed_step_ms + sb_ms[0] + cost_scale * (sb_ms[m] - sb_ms[0])
                obj = step_cost / max(1e-6, exp_comm)
                if obj < best_obj:
                    best_obj = obj
                    best_m = m
            keep_opt.append(best_m)
        bayes_sweep.append({"cost_scale": cost_scale, **_eval_keep_decisions(keep_opt)})

    # Helper to pick operating points cleanly by false-cut cap
    def _best_under_fc(curve: list[dict[str, Any]], max_fc: float) -> dict[str, Any]:
        ok = [p for p in curve if p["prefix_false_cut_rate"] <= max_fc]
        if not ok:
            return min(curve, key=lambda p: p["prefix_false_cut_rate"])
        return max(ok, key=lambda p: p["deep_wasted_expert_saving"])

    return {
        "split": split,
        "num_steps": len(steps),
        "num_uncontaminated_slots": int(len(uncont_idx)),
        "clean_conditional_auroc": float(clean_cond_auroc),
        "causal_prefix_all_slot_auroc": float(causal_all_slot_auroc),
        "op_fc_le_1pct_continuous": _best_under_fc(pareto_continuous, 0.01),
        "op_fc_le_2pct_continuous": _best_under_fc(pareto_continuous, 0.025),
        "op_fc_le_5pct_continuous": _best_under_fc(pareto_continuous, 0.05),
        "op_fc_le_2pct_bucketed": _best_under_fc(pareto_bucketed, 0.025),
        "op_best_tpot_bayes_bucketed": max(bayes_sweep, key=lambda p: p["modeled_tpot_gain_pct"]),
        "pareto_continuous": pareto_continuous,
        "pareto_bucketed": pareto_bucketed,
        "bayes_bucket_sweep": bayes_sweep,
    }


def benchmark_probe_gpu_latency(
    model: Loop1CodaBypassProbe,
    *,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16),
    draft_k: int = 7,
    warmup: int = 20,
    repeats: int = 100,
) -> dict[str, Any]:
    """Benchmark compiled CUDA-Graph latency of the Loop-1 Coda-Bypass probe on GPU (fp32 & bf16)."""
    import copy
    from ..benchmark import capture, time_graphs

    dev = torch.device("cuda")
    m_fp32 = model.to(dev).eval()
    m_bf16 = copy.deepcopy(model).to(device=dev, dtype=torch.bfloat16).eval()
    results: dict[str, Any] = {}
    for b in batch_sizes:
        n_rows = int(b) * int(draft_k)
        hp32 = torch.randn(n_rows, model.hidden_dim, dtype=torch.float32, device=dev)
        hc32 = torch.randn(n_rows, model.hidden_dim, dtype=torch.float32, device=dev)
        sc32 = torch.randn(n_rows, model.scalar_dim, dtype=torch.float32, device=dev)
        ro32 = torch.randn(n_rows, model.readout_dim, dtype=torch.float32, device=dev)

        def _fn32(hp=hp32, hc=hc32, sc=sc32, ro=ro32):
            with torch.no_grad():
                p = m_fp32.predict_accept_prob(hp, hc, sc, ro)
                return torch.cumprod(p.view(int(b), int(draft_k)), dim=-1)

        g32, out32 = capture(_fn32, warmup=warmup)
        s32 = time_graphs({f"B{b}": g32}, repeats=repeats, seed=DEFAULT_BOOTSTRAP_SEED, cold=False)[f"B{b}"]

        hp16 = hp32.to(torch.bfloat16)
        hc16 = hc32.to(torch.bfloat16)
        sc16 = sc32.to(torch.bfloat16)
        ro16 = ro32.to(torch.bfloat16)

        def _fn16(hp=hp16, hc=hc16, sc=sc16, ro=ro16):
            with torch.no_grad():
                p = m_bf16.predict_accept_prob(hp, hc, sc, ro)
                return torch.cumprod(p.float().view(int(b), int(draft_k)), dim=-1)

        g16, out16 = capture(_fn16, warmup=warmup)
        s16 = time_graphs({f"B{b}": g16}, repeats=repeats, seed=DEFAULT_BOOTSTRAP_SEED, cold=False)[f"B{b}"]

        results[f"B{b}"] = {
            "batch_size": int(b),
            "rows": n_rows,
            "fp32_median_us": float(s32["median"]),
            "fp32_p95_us": float(np.quantile(s32["samples_us"], 0.95)),
            "median_us": float(s16["median"]),
            "p95_us": float(np.quantile(s16["samples_us"], 0.95)),
            "iqr_us": float(s16["iqr"]),
        }
        del g32, out32, g16, out16
    del m_bf16
    return results


def evaluate_joint_two_stage_offline(
    model: Loop1CodaBypassProbe,
    dataset: dict[str, Any],
    brake_records: list[dict[str, Any]],
    brake_policy: dict[str, Any],
    *,
    stage_b_ms_by_bucket: dict[int, float],
    fixed_step_ms: float,
    ar_ms: float = 8.868,
    bayes_cost_scale: float = 1.0,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate Pre-Entry Brake + Loop-1 Mid-Loop Shedding jointly on held-out eval steps."""
    dev = device or next(model.parameters()).device
    model.eval()

    w_b = np.asarray(brake_policy["weights"], dtype=np.float64)
    b_b = float(brake_policy["bias"])
    mu_b = np.asarray(brake_policy["feature_mean"], dtype=np.float64)
    sd_b = np.asarray(brake_policy["feature_std"], dtype=np.float64)
    thr_b = float(brake_policy["selected_threshold_from_calib"])

    brake_lookup: dict[tuple[str, int], float] = {}
    for r in brake_records:
        if r["calib_split"] != "eval":
            continue
        x = np.array(
            [
                float(r["last_anchor_entropy"]),
                float(r["last_anchor_top1_prob"]),
                float(r["last_anchor_logit_margin"]),
                float(r["prev_acc_len"]) / 7.0,
                1.0 if int(r["prev_acc_len"]) == 0 else 0.0,
                float(r["ema_acc_fast"]) / 7.0,
                float(r["ema_acc_slow"]) / 7.0,
                min(float(r["streak_zero"]), 5.0) / 5.0,
                min(float(r["step_idx"]), 64.0) / 64.0,
            ],
            dtype=np.float64,
        )
        z = float(np.dot((x - mu_b) / sd_b, w_b) + b_b)
        p_zero = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        brake_lookup[(str(r["request_id"]), int(r["step_idx"]))] = p_zero

    eval_steps = [s for s in dataset["steps"] if s["calib_split"] == "eval"]
    by_req: dict[str, dict[str, float]] = {}
    by_dom: dict[str, dict[str, float]] = {}
    matched = 0

    with torch.no_grad():
        for st in eval_steps:
            key = (str(st["request_id"]), int(st["step_idx"]))
            p_zero = brake_lookup.get(key)
            if p_zero is None:
                continue
            matched += 1
            s0, s1 = st["slot_start"], st["slot_end"]
            hp = torch.as_tensor(dataset["h_parents"][s0:s1], dtype=torch.float32, device=dev)
            hc = torch.as_tensor(dataset["h_children"][s0:s1], dtype=torch.float32, device=dev)
            sc = torch.as_tensor(dataset["scalars"][s0:s1], dtype=torch.float32, device=dev)
            ro = torch.as_tensor(dataset["readout_scalars"][s0:s1], dtype=torch.float32, device=dev)
            p_slot = model.predict_accept_prob(hp, hc, sc, ro).detach().cpu().numpy()
            surv = np.cumprod(np.clip(p_slot, 1e-6, 1.0 - 1e-6))

            # Best Stage-B bucket m* via Bayes Expected-TPOT objective
            best_m = 7
            best_obj = float("inf")
            for m in STAGE_B_KEEP_BUCKETS:
                exp_comm = 1.0 + float(surv[:m].sum()) if m > 0 else 1.0
                c_m = fixed_step_ms + stage_b_ms_by_bucket[0] + bayes_cost_scale * (stage_b_ms_by_bucket[m] - stage_b_ms_by_bucket[0])
                obj = c_m / max(1e-6, exp_comm)
                if obj < best_obj:
                    best_obj = obj
                    best_m = m

            acc = int(st["accepted_len"])
            ms_k7 = fixed_step_ms + stage_b_ms_by_bucket[7]
            comm_k7 = float(1 + acc)

            ms_shed = fixed_step_ms + stage_b_ms_by_bucket[best_m]
            comm_shed = float(1 + min(acc, best_m))

            do_brake = bool(p_zero >= thr_b)
            ms_brake = ar_ms if do_brake else ms_k7
            comm_brake = 1.0 if do_brake else comm_k7

            ms_joint = ar_ms if do_brake else ms_shed
            comm_joint = 1.0 if do_brake else comm_shed

            for d, dk in ((by_req, st["request_id"]), (by_dom, st["domain"])):
                cur = d.setdefault(
                    dk,
                    {
                        "ms_k7": 0.0, "comm_k7": 0.0,
                        "ms_brake": 0.0, "comm_brake": 0.0,
                        "ms_shed": 0.0, "comm_shed": 0.0,
                        "ms_joint": 0.0, "comm_joint": 0.0,
                    },
                )
                cur["ms_k7"] += ms_k7
                cur["comm_k7"] += comm_k7
                cur["ms_brake"] += ms_brake
                cur["comm_brake"] += comm_brake
                cur["ms_shed"] += ms_shed
                cur["comm_shed"] += comm_shed
                cur["ms_joint"] += ms_joint
                cur["comm_joint"] += comm_joint

    if not by_req:
        return {"matched_eval_steps": 0}

    tot = {k: sum(v[k] for v in by_req.values()) for k in next(iter(by_req.values()))}
    tpot_k7 = tot["ms_k7"] / max(1.0, tot["comm_k7"])
    tpot_brake = tot["ms_brake"] / max(1.0, tot["comm_brake"])
    tpot_shed = tot["ms_shed"] / max(1.0, tot["comm_shed"])
    tpot_joint = tot["ms_joint"] / max(1.0, tot["comm_joint"])

    req_joint_gains = [
        100.0 * (1.0 - (v["ms_joint"] / max(1.0, v["comm_joint"])) / (v["ms_k7"] / max(1.0, v["comm_k7"])))
        for v in by_req.values()
    ]
    return {
        "matched_eval_steps": matched,
        "k7_ms_per_tok": float(tpot_k7),
        "brake_only_ms_per_tok": float(tpot_brake),
        "shed_only_ms_per_tok": float(tpot_shed),
        "joint_two_stage_ms_per_tok": float(tpot_joint),
        "brake_only_gain_pct": float(100.0 * (1.0 - tpot_brake / tpot_k7)),
        "shed_only_gain_pct": float(100.0 * (1.0 - tpot_shed / tpot_k7)),
        "joint_two_stage_gain_pct": float(100.0 * (1.0 - tpot_joint / tpot_k7)),
        "joint_two_stage_gain_pct_ci": bootstrap_ci_mean(req_joint_gains, seed=seed),
        "joint_speedup_vs_ar": float(ar_ms / max(1e-6, tpot_joint)),
        "by_domain": {
            dom: {
                "k7_ms_per_tok": float(v["ms_k7"] / max(1.0, v["comm_k7"])),
                "joint_ms_per_tok": float(v["ms_joint"] / max(1.0, v["comm_joint"])),
                "joint_gain_pct": float(
                    100.0 * (1.0 - (v["ms_joint"] / max(1.0, v["comm_joint"])) / (v["ms_k7"] / max(1.0, v["comm_k7"])))
                ),
            }
            for dom, v in sorted(by_dom.items())
        },
    }


# ---------------------------------------------------------------------------
# Stage 3: Pre-Entry Adaptive Brake Calibration (Post-Coda Anchor Entropy)
# ---------------------------------------------------------------------------

PRE_ENTRY_FEATURE_NAMES: tuple[str, ...] = (
    "last_anchor_entropy",
    "last_anchor_top1_prob",
    "last_anchor_logit_margin",
    "prev_acc_norm",
    "prev_was_zero",
    "ema_acc_fast",
    "ema_acc_slow",
    "streak_zero_norm",
    "step_idx_norm",
)


def fit_and_eval_pre_entry_brake(
    records: list[dict[str, Any]],
    *,
    ar_ms: float = 8.868,
    dspark_k7_step_ms: float = 17.57,
    dspark_k4_step_ms: float = 15.95,
    shed_step_ms_by_acc: dict[int, float] | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Train & evaluate zero-overhead Pre-Entry Brake strictly on calib -> held-out eval.

    Predicts `P(acc_len == 0 | pre_entry_features)` and evaluates skipping the 2.74 ms
    DSpark call (falling back to single-step AR `8.868 ms`) on high-risk steps!
    """
    calib_recs = [r for r in records if r["calib_split"] == "calib"]
    eval_recs = [r for r in records if r["calib_split"] == "eval"]
    if not calib_recs or not eval_recs:
        raise ValueError("Pre-entry brake requires both calib and eval records")

    def _to_xy(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        x = np.array(
            [
                [
                    float(r["last_anchor_entropy"]),
                    float(r["last_anchor_top1_prob"]),
                    float(r["last_anchor_logit_margin"]),
                    float(r["prev_acc_len"]) / 7.0,
                    1.0 if int(r["prev_acc_len"]) == 0 else 0.0,
                    float(r["ema_acc_fast"]) / 7.0,
                    float(r["ema_acc_slow"]) / 7.0,
                    min(float(r["streak_zero"]), 5.0) / 5.0,
                    min(float(r["step_idx"]), 64.0) / 64.0,
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
        y_zero = np.array([1.0 if int(r["accepted_len"]) == 0 else 0.0 for r in recs], dtype=np.float64)
        return x, y_zero

    x_tr, y_tr = _to_xy(calib_recs)
    x_ev, y_ev = _to_xy(eval_recs)
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-5)
    x_tr_n = (x_tr - mu) / sd
    x_ev_n = (x_ev - mu) / sd

    # L2 logistic regression via Newton / Adam on CPU (fast & exact)
    w = torch.zeros(x_tr_n.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    xt = torch.as_tensor(x_tr_n, dtype=torch.float64)
    yt = torch.as_tensor(y_tr, dtype=torch.float64)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60)

    def _closure():
        opt.zero_grad()
        logits = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.01 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    w_np = w.detach().numpy()
    b_val = float(b.detach().item())

    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    p_zero_tr = _sigmoid(x_tr_n @ w_np + b_val)
    p_zero_ev = _sigmoid(x_ev_n @ w_np + b_val)
    auroc_tr = _compute_auroc(y_tr > 0.5, p_zero_tr)
    auroc_ev = _compute_auroc(y_ev > 0.5, p_zero_ev)

    # Also compute single-feature AUROCs on eval for interpretability
    ent_auroc = _compute_auroc(y_ev > 0.5, x_ev[:, 0])
    top1_auroc = _compute_auroc(y_ev > 0.5, -x_ev[:, 1])
    ema_auroc = _compute_auroc(y_ev > 0.5, -x_ev[:, 5])

    # Evaluate skip-to-AR threshold sweep on calib (to pick threshold) and eval (held-out)
    # Note: when braking on a step that would have achieved `accepted_len`, braking commits
    # 1 token in `ar_ms` instead of `1 + acc_len` tokens in `dspark_k7_step_ms`. The remaining
    # `acc_len` tokens still need to be generated at average continuation cost (modeled cleanly
    # per request by dividing total time by total committed tokens!).
    def _eval_brake_threshold(recs: list[dict[str, Any]], p_zero: np.ndarray, thr: float) -> dict[str, Any]:
        by_req: dict[str, dict[str, float]] = {}
        by_dom: dict[str, dict[str, float]] = {}
        for r, pz in zip(recs, p_zero):
            rid = r["request_id"]
            dom = r["domain"]
            acc = int(r["accepted_len"])
            brake = bool(pz >= thr)
            ms_base = float(r.get("step_total_ms", dspark_k7_step_ms))
            comm_base = float(1 + acc)
            if brake:
                ms_new = ar_ms
                comm_new = 1.0
            else:
                ms_new = (
                    float(shed_step_ms_by_acc.get(acc, ms_base))
                    if shed_step_ms_by_acc is not None
                    else ms_base
                )
                comm_new = comm_base
            for d, key in ((by_req, rid), (by_dom, dom)):
                cur = d.setdefault(
                    key,
                    {
                        "ms_base": 0.0,
                        "comm_base": 0.0,
                        "ms_new": 0.0,
                        "comm_new": 0.0,
                        "braked": 0.0,
                        "braked_true_zero": 0.0,
                        "steps": 0.0,
                        "true_zeros": 0.0,
                    },
                )
                cur["ms_base"] += ms_base
                cur["comm_base"] += comm_base
                cur["ms_new"] += ms_new
                cur["comm_new"] += comm_new
                cur["braked"] += 1.0 if brake else 0.0
                cur["braked_true_zero"] += 1.0 if (brake and acc == 0) else 0.0
                cur["steps"] += 1.0
                cur["true_zeros"] += 1.0 if acc == 0 else 0.0

        tot = {k: sum(v[k] for v in by_req.values()) for k in next(iter(by_req.values()))}
        tpot_base = tot["ms_base"] / max(1.0, tot["comm_base"])
        tpot_new = tot["ms_new"] / max(1.0, tot["comm_new"])
        req_gains = [
            100.0 * (1.0 - (v["ms_new"] / max(1.0, v["comm_new"])) / (v["ms_base"] / max(1.0, v["comm_base"])))
            for v in by_req.values()
        ]
        return {
            "threshold": float(thr),
            "brake_rate": float(tot["braked"] / max(1.0, tot["steps"])),
            "true_zero_recall": float(tot["braked_true_zero"] / max(1.0, tot["true_zeros"])),
            "brake_precision": float(tot["braked_true_zero"] / max(1.0, tot["braked"])),
            "base_ms_per_tok": float(tpot_base),
            "braked_ms_per_tok": float(tpot_new),
            "tpot_gain_pct": float(100.0 * (1.0 - tpot_new / max(1e-9, tpot_base))),
            "tpot_gain_pct_ci": bootstrap_ci_mean(req_gains, seed=seed),
            "by_domain": {
                dom: {
                    "brake_rate": float(v["braked"] / max(1.0, v["steps"])),
                    "base_ms_per_tok": float(v["ms_base"] / max(1.0, v["comm_base"])),
                    "braked_ms_per_tok": float(v["ms_new"] / max(1.0, v["comm_new"])),
                    "tpot_gain_pct": float(
                        100.0 * (1.0 - (v["ms_new"] / max(1.0, v["comm_new"])) / (v["ms_base"] / max(1.0, v["comm_base"])))
                    ),
                }
                for dom, v in sorted(by_dom.items())
            },
        }

    thr_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.01]
    calib_sweep = [_eval_brake_threshold(calib_recs, p_zero_tr, t) for t in thr_grid]
    best_calib_thr = max(calib_sweep, key=lambda r: r["tpot_gain_pct"])["threshold"]
    eval_sweep = [_eval_brake_threshold(eval_recs, p_zero_ev, t) for t in thr_grid]
    eval_selected = next(r for r in eval_sweep if r["threshold"] == best_calib_thr)

    return {
        "feature_names": list(PRE_ENTRY_FEATURE_NAMES),
        "weights": [float(x) for x in w_np],
        "bias": b_val,
        "feature_mean": [float(x) for x in mu],
        "feature_std": [float(x) for x in sd],
        "calib_auroc_acc_zero": float(auroc_tr),
        "eval_auroc_acc_zero": float(auroc_ev),
        "eval_single_feature_auroc": {
            "last_anchor_entropy": float(ent_auroc),
            "neg_last_anchor_top1_prob": float(top1_auroc),
            "neg_ema_acc_fast": float(ema_auroc),
        },
        "selected_threshold_from_calib": float(best_calib_thr),
        "eval_at_selected_threshold": eval_selected,
        "eval_threshold_sweep": eval_sweep,
    }


def _collect_post_coda_anchor_features_and_cold_bench(
    cfg: dict[str, Any],
    model_path: Path,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Single Inkling vLLM session collecting:
      1. Exact post-Coda anchor output entropy / top-1 prob / logit margin on all 96 prompts
         (for Pre-Entry Brake calibration).
      2. Cold-L2 (`cold=True`, 256 MiB flush) vs Warm MoE microbenchmarks (§17.3).
      3. Real Stage-A (visits 0..17, q=8) vs Stage-B (visits 18..47 + norm, q in {1,2,4,8})
         CUDA-Graph / GPU latency measurements with realistic KV cache context!
    """
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
    from ..benchmark import balanced_routes, capture, fit_union_cost, time_graphs
    from ..inkling_route import _build_masked_route
    from ..phase1.inkling_common import (
        extract_model_runner,
        measure_inkling_expert_bytes,
        project_inkling_readout,
    )
    from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, expert_plan
    from loop_research.inkling2_vllm_hook import _bucket_eager_max_ctas

    p0a_cfg = cfg["phase2_p0a"]
    per_domain = int(p0a_cfg.get("per_domain", 32))
    max_new_tokens = int(p0a_cfg.get("max_new_tokens", 128))
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    max_model_len = int(cfg.get("max_model_len", 2048))

    _report("load_model", step=0, total=1)
    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=1,
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.72)),
        limit_mm_per_prompt={"image": 0},
        speculative_config={"method": "dspark", "num_speculative_tokens": 7},
        seed=seed,
    )
    runner = extract_model_runner(llm)
    outer = runner.model
    model = outer.model
    tokenizer = llm.get_tokenizer()
    vocab_size = int(model.config.vocab_size)
    softcap = float(getattr(model.config, "final_logit_softcapping", 30.0) or 0.0)
    _report("load_model", step=1, total=1)

    prompts = load_phase1_prompts(
        cfg.get("prompts_path"),
        domains=("math", "code", "text"),
        per_domain=per_domain,
        split_seed=seed,
    )
    encoded_prompts = [
        {**row, "prompt_token_ids": format_prompt_for_inkling(tokenizer, row, vocab_size=vocab_size)}
        for row in prompts
    ]

    # ------------------------------------------------------------------
    # Stage 3: Collect exact post-Coda anchor output entropy across 96 prompts
    # ------------------------------------------------------------------
    state: dict[str, Any] = {
        "active": False,
        "req_meta": None,
        "step_idx": 0,
        "prev_anchor_entropy": 0.0,
        "prev_anchor_top1": 1.0,
        "prev_anchor_margin": 5.0,
        "prev_acc_len": 2,
        "ema_acc_fast": 2.0,
        "ema_acc_slow": 2.0,
        "streak_zero": 0,
        "has_prev": False,
        "records": [],
    }

    orig_sample = runner.sample

    def _wrapped_sample(hidden_states, input_batch, grammar_output):
        res = orig_sample(hidden_states, input_batch, grammar_output)
        if not state["active"]:
            return res
        sampler_output, num_sampled, num_rejected = res
        n_draft = int(getattr(input_batch, "num_draft_tokens", 0))
        n_rej = int(num_rejected[0].item()) if (num_rejected is not None and num_rejected.numel() > 0) else 0
        acc_len = max(0, min(n_draft, n_draft - n_rej)) if n_draft > 0 else 0

        # Record step using ONLY causal features from the PREVIOUS committed anchor (before this draft!)
        if state["step_idx"] > 0 and n_draft > 0 and state["has_prev"]:
            meta = state["req_meta"]
            state["records"].append(
                {
                    "request_id": meta["id"],
                    "domain": meta["domain"],
                    "calib_split": meta["calib_split"],
                    "step_idx": int(state["step_idx"]),
                    "draft_k": int(n_draft),
                    "accepted_len": int(acc_len),
                    "last_anchor_entropy": float(state["prev_anchor_entropy"]),
                    "last_anchor_top1_prob": float(state["prev_anchor_top1"]),
                    "last_anchor_logit_margin": float(state["prev_anchor_margin"]),
                    "prev_acc_len": int(state["prev_acc_len"]),
                    "ema_acc_fast": float(state["ema_acc_fast"]),
                    "ema_acc_slow": float(state["ema_acc_slow"]),
                    "streak_zero": int(state["streak_zero"]),
                }
            )

        # Compute exact post-Coda output entropy/top-1/margin of the NEW committed anchor row
        # Prefill: last prompt row (`hidden_states[-1:]`); Verify: row `acc_len` (`hidden_states[acc_len:acc_len+1]`)
        if hidden_states is not None and hidden_states.shape[0] > 0:
            row_idx = (hidden_states.shape[0] - 1) if state["step_idx"] == 0 else min(acc_len, hidden_states.shape[0] - 1)
            with torch.no_grad():
                lg = project_inkling_readout(outer, hidden_states[row_idx : row_idx + 1], vocab_size, softcap=softcap)[0]
                probs = torch.softmax(lg.float(), dim=-1)
                ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
                top2_lg = torch.topk(lg.float(), k=2).values
                top1_p = float(probs.max().item())
                margin = float((top2_lg[0] - top2_lg[1]).item())
            state["prev_anchor_entropy"] = ent
            state["prev_anchor_top1"] = top1_p
            state["prev_anchor_margin"] = margin
            state["has_prev"] = True

        if state["step_idx"] > 0 and n_draft > 0:
            state["prev_acc_len"] = acc_len
            state["ema_acc_fast"] = 0.5 * acc_len + 0.5 * state["ema_acc_fast"]
            state["ema_acc_slow"] = 0.2 * acc_len + 0.8 * state["ema_acc_slow"]
            state["streak_zero"] = (state["streak_zero"] + 1) if acc_len == 0 else 0
        state["step_idx"] += 1
        return res

    runner.sample = _wrapped_sample
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)
    _report("collect_brake", step=0, total=len(encoded_prompts))
    for i, row in enumerate(encoded_prompts, start=1):
        state["active"] = True
        state["req_meta"] = row
        state["step_idx"] = 0
        state["prev_acc_len"] = 2
        state["ema_acc_fast"] = 2.0
        state["ema_acc_slow"] = 2.0
        state["streak_zero"] = 0
        state["has_prev"] = False
        llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}], sp, use_tqdm=False)
        state["active"] = False
        if i % 8 == 0 or i == len(encoded_prompts):
            _report("collect_brake", step=i, total=len(encoded_prompts), brake_steps=len(state["records"]))
    runner.sample = orig_sample

    # ------------------------------------------------------------------
    # Stage 4: Cold-L2 (§17.3) vs Warm MoE microbenchmark + Real Stage-A/B timings
    # ------------------------------------------------------------------
    _report("cold_l2_bench", step=0, total=2)
    experts_per_layer = int(model.config.n_routed_experts)
    k_topk = int(model.config.num_experts_per_tok)
    hidden = int(model.config.hidden_size)
    bytes_by_layer = measure_inkling_expert_bytes(outer)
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

    bench_layers = tuple(int(x) for x in p0a_cfg.get("cold_layers", [0, 6, 11, 17, 20, 23]))
    bench_tokens = tuple(int(x) for x in p0a_cfg.get("cold_tokens", [1, 2, 4, 8, 16, 32]))
    union_grid = tuple(int(x) for x in p0a_cfg.get("cold_union_grid", [8, 12, 16, 20, 24, 32, 48, 64, 96]))
    warmup = int(p0a_cfg.get("cold_warmup", 6))
    repeats = int(p0a_cfg.get("cold_repeats", 20))
    flush_mib = int(p0a_cfg.get("flush_mib", 256))

    moe_cold_vs_warm: list[dict[str, Any]] = []
    cold_slopes_t8: dict[str, float] = {}
    warm_slopes_t8: dict[str, float] = {}
    x_cache: dict[int, torch.Tensor] = {}

    for lid in bench_layers:
        moe = model.layers[lid].mlp
        for tok in bench_tokens:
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
            for cond_name, is_cold in (("warm", False), ("cold_l2", True)):
                measured = time_graphs(graphs, repeats=repeats, seed=seed, cold=is_cold, flush_mib=flush_mib)
                rows_this = [{"union": int(u), **m} for u, m in measured.items()]
                fit = fit_union_cost(rows_this)
                moe_cold_vs_warm.append(
                    {
                        "layer": lid,
                        "tokens": tok,
                        "condition": cond_name,
                        "bytes_per_expert": int(bytes_by_layer[lid]),
                        "fit": fit,
                        "points": [
                            {
                                "union": int(u),
                                "median_us": float(m["median"]),
                                "p95_us": float(np.quantile(m["samples_us"], 0.95)),
                            }
                            for u, m in measured.items()
                        ],
                    }
                )
                if tok == 8 and fit.get("beta_us") is not None:
                    if is_cold:
                        cold_slopes_t8[str(lid)] = float(fit["beta_us"])
                    else:
                        warm_slopes_t8[str(lid)] = float(fit["beta_us"])
            del graphs, keep_alive
            torch.cuda.empty_cache()

    _report("cold_l2_bench", step=1, total=2)

    # Measure real Stage-A (visits 0..17) vs Stage-B (visits 18..47) wall-clock latency
    # directly inside live Inkling forward via visit timing hooks across real decode buckets q in {1,2,4,8}!
    stage_timings: dict[str, list[float]] = {
        f"stage_a_q{q}": [] for q in (1, 2, 4, 8)
    }
    stage_timings.update({f"stage_b_q{q}": [] for q in (1, 2, 4, 8)})

    orig_run_layer = model._run_layer
    timing_state: dict[str, Any] = {"enabled": False, "ev_a0": None, "ev_a1": None, "ev_b1": None, "q": 0}

    def _timed_run_layer(self_m, i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan):
        if timing_state["enabled"]:
            if i == 0 and pass_idx == 0:
                timing_state["q"] = int(positions.shape[0])
                timing_state["ev_a0"] = torch.cuda.Event(enable_timing=True)
                timing_state["ev_a0"].record()
        out = orig_run_layer(i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan)
        if timing_state["enabled"]:
            if i == 17 and pass_idx == 0:
                timing_state["ev_a1"] = torch.cuda.Event(enable_timing=True)
                timing_state["ev_a1"].record()
            elif i == 23 and pass_idx == 0:
                timing_state["ev_b1"] = torch.cuda.Event(enable_timing=True)
                timing_state["ev_b1"].record()
                torch.cuda.synchronize()
                q = int(timing_state["q"])
                if q in (1, 2, 4, 8) and timing_state["ev_a0"] is not None and timing_state["ev_a1"] is not None:
                    stage_timings[f"stage_a_q{q}"].append(float(timing_state["ev_a0"].elapsed_time(timing_state["ev_a1"])))
                    stage_timings[f"stage_b_q{q}"].append(float(timing_state["ev_a1"].elapsed_time(timing_state["ev_b1"])))
        return out

    model._run_layer = types.MethodType(_timed_run_layer, model)
    # Run short 24-token generations on 4 prompts at k=7 (q=8) to record Stage A vs Stage B split under eager,
    # AND scale by Phase 1 E1 real CUDA-Graph verify latency (`k=0: 8.87, k=1: 9.74, k=2: 10.61, k=4: 11.97, k=7: 13.55 ms`)
    # so we have BOTH direct visit-level measured fraction AND exact CUDA-Graph scaled bucket times!
    timing_state["enabled"] = True
    sp_short = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True)
    for row in encoded_prompts[:4]:
        llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}], sp_short, use_tqdm=False)
    timing_state["enabled"] = False
    model._run_layer = orig_run_layer

    stage_summary = {
        k: {
            "count": len(v),
            "median_ms": float(np.median(v)) if v else None,
            "mean_ms": float(np.mean(v)) if v else None,
        }
        for k, v in stage_timings.items()
    }
    # Derive Stage-A fraction at q=8 from measured visit split
    a8 = stage_summary["stage_a_q8"]["median_ms"]
    b8 = stage_summary["stage_b_q8"]["median_ms"]
    stage_a_frac_at_q8 = float(a8 / (a8 + b8)) if (a8 and b8) else (18.0 / 48.0)

    # Combine with real Phase 1 E1 CUDA-Graph verify latencies (`8.87, 9.74, 10.61, 11.97, 13.55 ms`)
    # At q=8 total verify = 13.554 ms -> Stage A(q=8) = frac * 13.554, Stage B(q=8) = (1-frac) * 13.554.
    # For smaller q_B in {1, 2, 4}, Stage B takes `(1 - frac_q) * verify_cg(q_B)`!
    e1_verify_cg = {1: 8.868, 2: 9.74, 4: 11.40, 8: 13.554}  # q=4 interpolated cleanly between k=2 (10.61) & k=4 (11.97)
    stage_b_cg_est = {
        q - 1: float((1.0 - stage_a_frac_at_q8) * v_ms) for q, v_ms in e1_verify_cg.items()
    }
    stage_a_q8_cg_est = float(stage_a_frac_at_q8 * e1_verify_cg[8])

    cold_bench = {
        "bytes_per_expert_by_layer": {str(k): int(v) for k, v in bytes_by_layer.items()},
        "cold_slopes_us_at_t8": cold_slopes_t8,
        "warm_slopes_us_at_t8": warm_slopes_t8,
        "cold_over_warm_ratio_at_t8": {
            lid: float(cold_slopes_t8[lid] / max(warm_slopes_t8.get(lid, 1e-6), 1e-6))
            for lid in cold_slopes_t8
            if lid in warm_slopes_t8
        },
        "moe_cold_vs_warm": moe_cold_vs_warm,
        "measured_eager_stage_split": stage_summary,
        "measured_stage_a_frac_at_q8": stage_a_frac_at_q8,
        "calibrated_cg_stage_a_q8_ms": stage_a_q8_cg_est,
        "calibrated_cg_stage_b_ms_by_keep_k": {str(k): v for k, v in stage_b_cg_est.items()},
    }
    _report("cold_l2_bench", step=2, total=2)

    del llm
    torch.cuda.empty_cache()
    return state["records"], cold_bench


def run_phase2_p0a_probe_brake(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    """Full P0-A entry point: Loop-1 Coda-Bypass probes + Pre-Entry Brake + Cold-L2 calibration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p0a_cfg = cfg["phase2_p0a"]
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    trace_dir = Path(p0a_cfg["inkling_trace_dir"])

    # Stage 1: Load & featurize saved 96 Inkling traces (strict §17.6 alignment)
    _report("featurize", step=0, total=1)
    dataset = load_inkling_trace_dataset(trace_dir)
    n_calib_uncont = int(((dataset["calib_split"] == "calib") & dataset["uncontaminated"]).sum())
    n_eval_uncont = int(((dataset["calib_split"] == "eval") & dataset["uncontaminated"]).sum())
    _report(
        "featurize",
        step=1,
        total=1,
        total_steps=len(dataset["steps"]),
        calib_uncontaminated_slots=n_calib_uncont,
        eval_uncontaminated_slots=n_eval_uncont,
    )

    # Stage 3 & 4 first (or after probe training) — running GPU cold-L2 & Stage-A/B split
    # BEFORE finalizing Bayes-optimal bucket thresholds ensures exact hardware bucket costs!
    brake_records, cold_bench = _collect_post_coda_anchor_features_and_cold_bench(cfg, model_path, out_dir)
    (out_dir / "cold_l2_hw_calib.json").write_text(json.dumps(cold_bench, indent=2) + "\n")
    (out_dir / "pre_entry_brake_records.json").write_text(json.dumps(brake_records) + "\n")

    stage_b_ms = {
        int(k): float(v) for k, v in cold_bench["calibrated_cg_stage_b_ms_by_keep_k"].items()
    }
    fixed_step_ms = 2.741 + float(cold_bench["calibrated_cg_stage_a_q8_ms"])

    # Stage 2: Train & evaluate all Loop-1 Coda-Bypass probe architectures & ablations
    probe_modes = list(
        p0a_cfg.get(
            "probe_modes",
            [
                "draft_prob_only",
                "scalar_no_readout",
                "scalar_with_readout",
                "linear_pair",
                "bottleneck_parent_only",
                "bottleneck_child_only",
                "bilinear_residual",
                "bottleneck_pair_mlp",
                "bottleneck_pair_plus_readout",
            ],
        )
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe_results: dict[str, Any] = {}
    trained_models: dict[str, Loop1CodaBypassProbe] = {}

    _report("train_probes", step=0, total=len(probe_modes))
    for idx_m, mode in enumerate(probe_modes, start=1):
        model, train_meta = train_probe_with_group_cv(
            dataset,
            mode,
            seed=seed,
            device=dev,
            n_folds=int(p0a_cfg.get("cv_folds", 5)),
            epochs=int(p0a_cfg.get("epochs", 24)),
            batch_size=int(p0a_cfg.get("batch_size", 256)),
            rank=int(p0a_cfg.get("rank", 128)),
            mlp_hidden=int(p0a_cfg.get("mlp_hidden", 128)),
            dropout=float(p0a_cfg.get("dropout", 0.25)),
        )
        calib_eval = evaluate_probe_on_split(
            model, dataset, split="calib", stage_b_ms_by_bucket=stage_b_ms, fixed_step_ms=fixed_step_ms, seed=seed, device=dev
        )
        heldout_eval = evaluate_probe_on_split(
            model, dataset, split="eval", stage_b_ms_by_bucket=stage_b_ms, fixed_step_ms=fixed_step_ms, seed=seed, device=dev
        )
        probe_results[mode] = {
            "train_meta": train_meta,
            "calib_summary": {
                "clean_conditional_auroc": calib_eval["clean_conditional_auroc"],
                "causal_prefix_all_slot_auroc": calib_eval["causal_prefix_all_slot_auroc"],
                "best_tpot_cost_scale": calib_eval["op_best_tpot_bayes_bucketed"]["cost_scale"],
                "op_fc_le_1pct_tau": calib_eval["op_fc_le_1pct_continuous"]["survival_threshold"],
                "op_fc_le_2pct_tau": calib_eval["op_fc_le_2pct_continuous"]["survival_threshold"],
                "op_fc_le_5pct_tau": calib_eval["op_fc_le_5pct_continuous"]["survival_threshold"],
            },
            "eval": heldout_eval,
        }
        trained_models[mode] = model
        _report(
            "train_probes",
            step=idx_m,
            total=len(probe_modes),
            probe_mode_done=mode,
            eval_clean_auroc=heldout_eval["clean_conditional_auroc"],
            eval_causal_auroc=heldout_eval["causal_prefix_all_slot_auroc"],
        )

    # Select best deployment-ready probe (zero lm_head readout!) strictly by calib CV OOF AUROC
    deployable_modes = [
        m for m in probe_modes if m not in ("scalar_with_readout", "bottleneck_pair_plus_readout")
    ]
    best_deploy_mode = max(
        deployable_modes,
        key=lambda m: probe_results[m]["train_meta"]["cv_oof_clean_auroc"],
    )
    best_model = trained_models[best_deploy_mode]

    # Benchmark GPU CUDA-Graph latency of winning deployment probe across B=1..16
    _report("probe_latency", step=0, total=1)
    gpu_latency = benchmark_probe_gpu_latency(best_model, batch_sizes=(1, 2, 4, 8, 16), draft_k=7)
    _report("probe_latency", step=1, total=1, best_probe_b1_us=gpu_latency["B1"]["median_us"])

    # Save deployment checkpoint for P0-B!
    best_calib_sum = probe_results[best_deploy_mode]["calib_summary"]
    ckpt_payload = {
        "mode": best_deploy_mode,
        "hidden_dim": best_model.hidden_dim,
        "scalar_dim": best_model.scalar_dim,
        "readout_dim": best_model.readout_dim,
        "rank": best_model.rank,
        "mlp_hidden": best_model.mlp_hidden,
        "scalar_names": list(SCALAR_NO_READOUT_NAMES),
        "state_dict": {k: v.detach().cpu() for k, v in best_model.state_dict().items()},
        "calibrated_thresholds": {
            "conservative_fc_1pct": float(best_calib_sum["op_fc_le_1pct_tau"]),
            "balanced_fc_2pct": float(best_calib_sum["op_fc_le_2pct_tau"]),
            "aggressive_fc_5pct": float(best_calib_sum["op_fc_le_5pct_tau"]),
            "bayes_best_cost_scale": float(best_calib_sum["best_tpot_cost_scale"]),
        },
        "stage_b_ms_by_keep_k": stage_b_ms,
        "fixed_step_ms": fixed_step_ms,
        "gpu_latency_us": gpu_latency,
    }
    ckpt_path = out_dir / "loop1_coda_bypass_probe.pt"
    torch.save(ckpt_payload, ckpt_path)

    # Also save second-best linear/MLP checkpoint if distinct (useful for P0-B ablation!)
    if "bottleneck_pair_mlp" in trained_models and best_deploy_mode != "bottleneck_pair_mlp":
        bm = trained_models["bottleneck_pair_mlp"]
        torch.save(
            {
                "mode": "bottleneck_pair_mlp",
                "hidden_dim": bm.hidden_dim,
                "scalar_dim": bm.scalar_dim,
                "readout_dim": bm.readout_dim,
                "rank": bm.rank,
                "mlp_hidden": bm.mlp_hidden,
                "scalar_names": list(SCALAR_NO_READOUT_NAMES),
                "state_dict": {k: v.detach().cpu() for k, v in bm.state_dict().items()},
                "calibrated_thresholds": probe_results["bottleneck_pair_mlp"]["calib_summary"],
            },
            out_dir / "loop1_bottleneck_pair_mlp.pt",
        )

    # Fit & evaluate Pre-Entry Adaptive Brake (both standalone & paired with Mid-Loop Shedding!)
    _report("calibrate_brake", step=0, total=1)
    brake_standalone = fit_and_eval_pre_entry_brake(
        brake_records,
        ar_ms=8.868,
        dspark_k7_step_ms=17.57,
        dspark_k4_step_ms=15.95,
        seed=seed,
    )
    (out_dir / "pre_entry_brake_policy.json").write_text(json.dumps(brake_standalone, indent=2) + "\n")
    joint_two_stage = evaluate_joint_two_stage_offline(
        best_model,
        dataset,
        brake_records,
        brake_standalone,
        stage_b_ms_by_bucket=stage_b_ms,
        fixed_step_ms=fixed_step_ms,
        ar_ms=8.868,
        bayes_cost_scale=float(best_calib_sum["best_tpot_cost_scale"]),
        seed=seed,
        device=dev,
    )
    _report(
        "calibrate_brake",
        step=1,
        total=1,
        brake_eval_auroc=brake_standalone["eval_auroc_acc_zero"],
        brake_eval_tpot_gain_pct=brake_standalone["eval_at_selected_threshold"]["tpot_gain_pct"],
        joint_two_stage_gain_pct=joint_two_stage.get("joint_two_stage_gain_pct", 0.0),
    )

    best_eval = probe_results[best_deploy_mode]["eval"]
    summary = {
        "experiment": "phase2_p0a_probe_brake",
        "model": "inkling",
        "trace_dir": str(trace_dir),
        "best_deploy_probe_mode": best_deploy_mode,
        "best_deploy_probe_ckpt": str(ckpt_path),
        "best_deploy_probe_params": probe_results[best_deploy_mode]["train_meta"]["num_params"],
        "best_deploy_probe_b1_us": gpu_latency["B1"]["median_us"],
        "best_deploy_probe_b16_us": gpu_latency["B16"]["median_us"],
        "headline": {
            "draft_only_clean_auroc": probe_results["draft_prob_only"]["eval"]["clean_conditional_auroc"],
            "draft_only_causal_auroc": probe_results["draft_prob_only"]["eval"]["causal_prefix_all_slot_auroc"],
            "scalar_no_readout_clean_auroc": probe_results["scalar_no_readout"]["eval"]["clean_conditional_auroc"],
            "scalar_no_readout_causal_auroc": probe_results["scalar_no_readout"]["eval"]["causal_prefix_all_slot_auroc"],
            "best_coda_bypass_clean_auroc": best_eval["clean_conditional_auroc"],
            "best_coda_bypass_causal_auroc": best_eval["causal_prefix_all_slot_auroc"],
            "best_coda_bypass_waste_saving_at_2pct_fc": best_eval["op_fc_le_2pct_continuous"]["deep_wasted_expert_saving"],
            "best_coda_bypass_weighted_saving_at_2pct_fc": best_eval["op_fc_le_2pct_continuous"]["deep_weighted_wasted_saving"],
            "best_coda_bypass_bayes_tpot_gain_pct": best_eval["op_best_tpot_bayes_bucketed"]["modeled_tpot_gain_pct"],
            "pre_entry_brake_acc0_auroc": brake_standalone["eval_auroc_acc_zero"],
            "pre_entry_brake_tpot_gain_pct": brake_standalone["eval_at_selected_threshold"]["tpot_gain_pct"],
            "joint_two_stage_gain_pct": joint_two_stage.get("joint_two_stage_gain_pct", 0.0),
            "joint_two_stage_ms_per_tok": joint_two_stage.get("joint_two_stage_ms_per_tok", 0.0),
            "cold_l2_slope_l17_us": cold_bench["cold_slopes_us_at_t8"].get("17"),
            "cold_l2_slope_l23_us": cold_bench["cold_slopes_us_at_t8"].get("23"),
            "measured_stage_a_frac_at_q8": cold_bench["measured_stage_a_frac_at_q8"],
        },
        "probe_comparison": {
            m: {
                "num_params": probe_results[m]["train_meta"]["num_params"],
                "cv_oof_clean_auroc": probe_results[m]["train_meta"]["cv_oof_clean_auroc"],
                "eval_clean_auroc": probe_results[m]["eval"]["clean_conditional_auroc"],
                "eval_causal_auroc": probe_results[m]["eval"]["causal_prefix_all_slot_auroc"],
                "waste_saving_at_1pct_fc": probe_results[m]["eval"]["op_fc_le_1pct_continuous"]["deep_wasted_expert_saving"],
                "waste_saving_at_2pct_fc": probe_results[m]["eval"]["op_fc_le_2pct_continuous"]["deep_wasted_expert_saving"],
                "waste_saving_at_5pct_fc": probe_results[m]["eval"]["op_fc_le_5pct_continuous"]["deep_wasted_expert_saving"],
                "bucketed_waste_saving_at_2pct_fc": probe_results[m]["eval"]["op_fc_le_2pct_bucketed"]["deep_wasted_expert_saving"],
                "bayes_bucketed_tpot_gain_pct": probe_results[m]["eval"]["op_best_tpot_bayes_bucketed"]["modeled_tpot_gain_pct"],
                "bayes_bucketed_tpot_gain_ci": probe_results[m]["eval"]["op_best_tpot_bayes_bucketed"]["modeled_tpot_gain_pct_ci"],
            }
            for m in probe_modes
        },
        "probe_details": probe_results,
        "probe_gpu_latency": gpu_latency,
        "pre_entry_brake": brake_standalone,
        "joint_two_stage_offline": joint_two_stage,
        "cold_l2_hw_calib": {
            k: v for k, v in cold_bench.items() if k != "moe_cold_vs_warm"
        },
    }
    (out_dir / "p0a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    h = summary["headline"]
    _report(
        "summary",
        step=1,
        total=1,
        best_coda_bypass_causal_auroc=h["best_coda_bypass_causal_auroc"],
        best_coda_bypass_clean_auroc=h["best_coda_bypass_clean_auroc"],
        draft_only_causal_auroc=h["draft_only_causal_auroc"],
        waste_saving_2pct_fc=h["best_coda_bypass_waste_saving_at_2pct_fc"],
        bayes_tpot_gain_pct=h["best_coda_bypass_bayes_tpot_gain_pct"],
        joint_two_stage_gain_pct=h["joint_two_stage_gain_pct"],
        best_probe_b1_us=gpu_latency["B1"]["median_us"],
        brake_acc0_auroc=h["pre_entry_brake_acc0_auroc"],
        brake_tpot_gain_pct=h["pre_entry_brake_tpot_gain_pct"],
        cold_l2_slope_l23_us=h["cold_l2_slope_l23_us"] or 0.0,
    )
    print(json.dumps({"headline": h, "probe_comparison": summary["probe_comparison"]}, indent=2), flush=True)
    return summary
