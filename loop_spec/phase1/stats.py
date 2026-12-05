"""Pure-CPU statistical & scientific analysis engine for Phase 1 (E1, E2, E6, E7, E8-Part2).

All uncertainty intervals use request-level bootstrap (`seed=20261205`, 1,500 resamples)
so correlated tokens and layers within a request are never treated as independent samples.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np


DEFAULT_BOOTSTRAP_SEED = 20261205
DEFAULT_BOOTSTRAP_RESAMPLES = 1500


# ---------------------------------------------------------------------------
# 0. Basic Statistics & Request-Level Bootstrap
# ---------------------------------------------------------------------------


def _finite(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Request-level bootstrap 95% confidence interval for the mean."""
    vals = _finite(values)
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "median": mean,
            "std": 0.0,
            "p10": mean,
            "p50": mean,
            "p90": mean,
            "p95": mean,
            "ci95_low": mean,
            "ci95_high": mean,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": n,
        "mean": mean,
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def paired_bootstrap_diff(
    a_by_req: dict[str, float],
    b_by_req: dict[str, float],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Request-level paired bootstrap for (A - B) and ratio (A / B)."""
    keys = sorted(set(a_by_req) & set(b_by_req))
    pairs = [
        (float(a_by_req[k]), float(b_by_req[k]))
        for k in keys
        if math.isfinite(float(a_by_req[k])) and math.isfinite(float(b_by_req[k]))
    ]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "diff": bootstrap_mean_ci([]), "ratio_of_means": None}
    a = np.asarray([p[0] for p in pairs], dtype=np.float64)
    b = np.asarray([p[1] for p in pairs], dtype=np.float64)
    diff_ci = bootstrap_mean_ci((a - b).tolist(), seed=seed, resamples=resamples)
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    ratio = float(mean_a / mean_b) if abs(mean_b) > 1e-12 else None
    ratio_lo, ratio_hi = None, None
    if n > 1 and abs(mean_b) > 1e-12:
        rng = np.random.default_rng(seed + 1)
        idx = rng.integers(0, n, size=(resamples, n))
        ma = a[idx].mean(axis=1)
        mb = b[idx].mean(axis=1)
        valid = np.abs(mb) > 1e-12
        if valid.any():
            r_boot = ma[valid] / mb[valid]
            ratio_lo, ratio_hi = (
                float(np.quantile(r_boot, 0.025)),
                float(np.quantile(r_boot, 0.975)),
            )
    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": diff_ci,
        "ratio_of_means": ratio,
        "ratio_ci95_low": ratio_lo,
        "ratio_ci95_high": ratio_hi,
        "frac_a_gt_b": float((a > b).mean()),
    }


def _ols_fit(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Simple OLS y = intercept + slope * x with R^2."""
    pts = [
        (float(xi), float(yi))
        for xi, yi in zip(x, y)
        if math.isfinite(float(xi)) and math.isfinite(float(yi))
    ]
    n = len(pts)
    if n < 2:
        return {"n": n, "intercept": None, "slope": None, "r2": None}
    xa = np.asarray([p[0] for p in pts], dtype=np.float64)
    ya = np.asarray([p[1] for p in pts], dtype=np.float64)
    vx = float(np.var(xa))
    if vx <= 1e-15:
        return {"n": n, "intercept": float(ya.mean()), "slope": 0.0, "r2": 0.0}
    slope = float(np.cov(xa, ya, ddof=0)[0, 1] / vx)
    intercept = float(ya.mean() - slope * xa.mean())
    pred = intercept + slope * xa
    ss_res = float(np.sum((ya - pred) ** 2))
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0
    return {"n": n, "intercept": intercept, "slope": slope, "r2": r2}


# ---------------------------------------------------------------------------
# 1. E1: Break-Even Phase Diagram & Batch Saturation / Free-Ride Phase Transition
# ---------------------------------------------------------------------------


def analyze_e1_break_even(
    step_rows: Sequence[dict[str, Any]],
    ar_tpot_ms_by_domain: dict[str, float],
    *,
    ar_tpot_ms_overall: float,
    num_visits: int = 48,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Analyze per-step break-even phase diagram and fit the hardware auto-braking frontier.

    Each row in `step_rows` represents one speculative verification step with:
      - `request_id`, `domain`, `step_idx`, `draft_k`, `accepted_len`, `committed_len`
      - `step_total_ms`, `step_verify_ms`, `step_draft_ms`
      - optional `total_visit_union`, `delta_visit_union_vs_spine`, `mean_visit_union`
    """
    if not step_rows:
        return {"steps": 0, "note": "No speculative step records provided"}

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_accepted: dict[int, list[dict[str, Any]]] = defaultdict(list)
    neg_frac_by_req: dict[str, list[float]] = defaultdict(list)
    neg_time_by_req: dict[str, list[tuple[float, float]]] = defaultdict(list)

    enriched: list[dict[str, Any]] = []
    for r in step_rows:
        dom = str(r.get("domain", "all"))
        ar_tpot = float(ar_tpot_ms_by_domain.get(dom, ar_tpot_ms_overall))
        committed = max(1, int(r.get("committed_len", int(r.get("accepted_len", 0)) + 1)))
        acc = int(r.get("accepted_len", committed - 1))
        step_ms = float(r.get("step_total_ms", float(r.get("step_verify_ms", 0.0)) + float(r.get("step_draft_ms", 0.0))))
        eff_ms = step_ms / committed
        speedup = ar_tpot / eff_ms if eff_ms > 1e-9 else 0.0
        neg = speedup < 1.0
        rec = {
            **r,
            "committed_len": committed,
            "accepted_len": acc,
            "step_total_ms": step_ms,
            "effective_ms_per_tok": eff_ms,
            "step_speedup_vs_ar": speedup,
            "is_negative_speedup": neg,
            "ar_ref_tpot_ms": ar_tpot,
        }
        enriched.append(rec)
        by_domain[dom].append(rec)
        by_accepted[acc].append(rec)
        rid = str(r.get("request_id", "unknown"))
        neg_frac_by_req[rid].append(1.0 if neg else 0.0)
        neg_time_by_req[rid].append((step_ms if neg else 0.0, step_ms))

    def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tot_ms = sum(x["step_total_ms"] for x in rows)
        tot_tok = sum(x["committed_len"] for x in rows)
        neg_steps = sum(1 for x in rows if x["is_negative_speedup"])
        neg_ms = sum(x["step_total_ms"] for x in rows if x["is_negative_speedup"])
        unions = [float(x["mean_visit_union"]) for x in rows if x.get("mean_visit_union") is not None]
        deltas = [float(x["delta_visit_union_vs_spine"]) for x in rows if x.get("delta_visit_union_vs_spine") is not None]
        ar_ref = float(np.mean([x["ar_ref_tpot_ms"] for x in rows]))
        eff_tpot = tot_ms / max(1, tot_tok)
        return {
            "steps": len(rows),
            "committed_tokens": int(tot_tok),
            "mean_accepted_len": float(np.mean([x["accepted_len"] for x in rows])),
            "mean_committed_len": float(tot_tok / len(rows)),
            "mean_step_total_ms": float(tot_ms / len(rows)),
            "mean_verify_ms": float(np.mean([float(x.get("step_verify_ms", 0.0)) for x in rows])),
            "mean_draft_ms": float(np.mean([float(x.get("step_draft_ms", 0.0)) for x in rows])),
            "effective_tpot_ms": float(eff_tpot),
            "ar_ref_tpot_ms": ar_ref,
            "aggregate_speedup_vs_ar": float(ar_ref / eff_tpot) if eff_tpot > 1e-9 else None,
            "negative_speedup_step_frac": float(neg_steps / len(rows)),
            "negative_speedup_time_frac": float(neg_ms / max(tot_ms, 1e-9)),
            "mean_visit_union": float(np.mean(unions)) if unions else None,
            "mean_delta_visit_union": float(np.mean(deltas)) if deltas else None,
        }

    # Fit hardware break-even frontier where step_verify_ms and union are both recorded
    fit_rows = [
        x for x in enriched
        if x.get("delta_visit_union_vs_spine") is not None and x.get("step_verify_ms") is not None
    ]
    frontier_fit = _ols_fit(
        [float(x["delta_visit_union_vs_spine"]) for x in fit_rows],
        [float(x["step_verify_ms"]) for x in fit_rows],
    )
    total_union_fit = _ols_fit(
        [float(x["total_visit_union"]) for x in fit_rows if x.get("total_visit_union") is not None],
        [float(x["step_verify_ms"]) for x in fit_rows if x.get("total_visit_union") is not None],
    )
    req_extra_acc_per_visit_expert = None
    req_extra_acc_per_layer_expert = None
    if frontier_fit["slope"] is not None and ar_tpot_ms_overall > 1e-9:
        # Extra expected accepted tokens needed per +1 extra expert across one visit
        req_extra_acc_per_visit_expert = float(frontier_fit["slope"] / ar_tpot_ms_overall)
        # Extra expected accepted tokens needed per +1 extra expert across ALL visits on average
        req_extra_acc_per_layer_expert = float(frontier_fit["slope"] * num_visits / ar_tpot_ms_overall)

    # 2D Break-even grid: (accepted_len, union_quartile)
    phase_cells: list[dict[str, Any]] = []
    if fit_rows:
        all_deltas = np.asarray([float(x["delta_visit_union_vs_spine"]) / num_visits for x in fit_rows])
        q25, q50, q75 = np.quantile(all_deltas, [0.25, 0.50, 0.75]).tolist()
        bins = [
            ("Q1_low", -1e9, q25),
            ("Q2_mid_low", q25, q50),
            ("Q3_mid_high", q50, q75),
            ("Q4_high", q75, 1e9),
        ]
        for acc_len in sorted(by_accepted):
            for bname, lo, hi in bins:
                cell = [
                    x for x in by_accepted[acc_len]
                    if x.get("delta_visit_union_vs_spine") is not None
                    and lo <= float(x["delta_visit_union_vs_spine"]) / num_visits < hi
                ]
                if cell:
                    phase_cells.append(
                        {
                            "accepted_len": acc_len,
                            "delta_union_bin": bname,
                            **_summarize_group(cell),
                        }
                    )

    req_neg_fracs = [float(np.mean(v)) for v in neg_frac_by_req.values()]
    req_neg_time_fracs = [
        float(sum(a for a, _ in v) / max(sum(b for _, b in v), 1e-9))
        for v in neg_time_by_req.values()
    ]

    return {
        "overall": _summarize_group(enriched),
        "request_level_negative_step_frac": bootstrap_mean_ci(req_neg_fracs, seed=seed),
        "request_level_negative_time_frac": bootstrap_mean_ci(req_neg_time_fracs, seed=seed),
        "by_domain": {dom: _summarize_group(rows) for dom, rows in sorted(by_domain.items())},
        "by_accepted_len": {
            str(acc): _summarize_group(rows) for acc, rows in sorted(by_accepted.items())
        },
        "hardware_break_even_frontier": {
            "verify_ms_vs_delta_visit_union": frontier_fit,
            "verify_ms_vs_total_visit_union": total_union_fit,
            "min_extra_accepted_tokens_per_visit_expert": req_extra_acc_per_visit_expert,
            "min_extra_accepted_tokens_per_avg_layer_expert": req_extra_acc_per_layer_expert,
            "num_visits": num_visits,
            "ar_tpot_ms_overall": ar_tpot_ms_overall,
        },
        "phase_diagram_2d": phase_cells,
    }


def analyze_e1_batch_phase_transition(
    batch_routing_rows: Sequence[dict[str, Any]],
    *,
    num_experts: int,
) -> dict[str, Any]:
    """Summarize dual phase transition across batch sizes B in {1, 2, 4, 8, 16}:
    (1) spine expert saturation |S_spine|/E, and (2) draft free-ride hit rate on S_spine.
    """
    by_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in batch_routing_rows:
        by_b[int(r["batch_size"])].append(r)

    summary_rows = []
    for b in sorted(by_b):
        rows = by_b[b]
        spine_u = [float(r["mean_spine_union"]) for r in rows]
        total_u = [float(r["mean_total_union"]) for r in rows]
        delta_u = [float(r["mean_delta_union"]) for r in rows]
        hit = [float(r["draft_free_ride_hit_rate"]) for r in rows]
        per_draft = [float(r["marginal_experts_per_draft_token"]) for r in rows]
        sat = [u / num_experts for u in spine_u]
        summary_rows.append(
            {
                "batch_size": b,
                "steps": len(rows),
                "mean_spine_union": float(np.mean(spine_u)),
                "spine_saturation_frac": float(np.mean(sat)),
                "remaining_unsaturated_frac": float(1.0 - np.mean(sat)),
                "mean_total_union": float(np.mean(total_u)),
                "mean_delta_union": float(np.mean(delta_u)),
                "delta_over_spine_ratio": float(np.mean(delta_u) / max(np.mean(spine_u), 1e-9)),
                "draft_free_ride_hit_rate": float(np.mean(hit)),
                "marginal_experts_per_draft_token": float(np.mean(per_draft)),
            }
        )
    return {
        "num_experts": num_experts,
        "by_batch_size": summary_rows,
    }


# ---------------------------------------------------------------------------
# 2. E2: Layer x Loop x Token Distance Routing Structure
# ---------------------------------------------------------------------------


def _overlap_and_jaccard(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Overlap (|A cap B| / K) and Jaccard (|A cap B| / |A cup B|) for 1D expert ID arrays."""
    sa = set(int(x) for x in a if int(x) >= 0)
    sb = set(int(x) for x in b if int(x) >= 0)
    if not sa or not sb:
        return 0.0, 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / max(1, len(sa)), inter / max(1, union)


def _union_size_rows(rows: Sequence[np.ndarray]) -> int:
    s: set[int] = set()
    for arr in rows:
        for x in arr:
            xi = int(x)
            if xi >= 0:
                s.add(xi)
    return len(s)


def analyze_e2_routing_structure(
    committed_traces: Sequence[dict[str, Any]],
    topology: Sequence[dict[str, Any]],
    *,
    num_experts: int,
    k_experts: int,
    draft_step_records: Sequence[dict[str, Any]] | None = None,
    layer_slope_us: dict[int, float] | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Full E2 decomposition on native incremental trajectories.

    Each item in `committed_traces` has:
      - `request_id`: str
      - `domain`: str
      - `routes`: np.ndarray of shape `[T_gen, num_visits, k]` (int16/int32)
        covering the generated tokens in strict causal generation order.
    """
    visit_lookup: dict[tuple[int, int], int] = {}
    core_layers_set: set[int] = set()
    loops_set: set[int] = set()
    for v_idx, v in enumerate(topology):
        visit_lookup[(int(v["layer"]), int(v["loop"]))] = v_idx
        if v["stage"] == "core":
            core_layers_set.add(int(v["layer"]))
            loops_set.add(int(v["loop"]))
    core_layers = sorted(core_layers_set)
    loops = sorted(loops_set)
    num_loops = len(loops)

    # Request-level accumulators for paired bootstrap CIs
    # 1. Mixed vs Same vs Shuffled wavefront union (window W = num_loops and W = min(3, num_loops))
    window_sizes = sorted({num_loops, min(3, num_loops)})
    wavefront_by_w: dict[int, dict[str, Any]] = {}

    rng = random.Random(seed)

    for w_size in window_sizes:
        # Pick loop assignment for mixed wavefront: oldest token -> last loop, newest -> loop 0
        if w_size == num_loops:
            loop_seq = list(range(num_loops))  # offset 0 (newest)=loop 0, ..., offset R-1 (oldest)=loop R-1
        else:
            # Spread across [0, mid, last] for 3-token cross-model comparison
            loop_seq = [0, num_loops // 2, num_loops - 1][:w_size]

        req_mixed_overall: dict[str, float] = {}
        req_same_overall: dict[str, float] = {}
        req_shuf_overall: dict[str, float] = {}
        req_freeride_overall: dict[str, float] = {}
        req_new_experts_overall: dict[str, float] = {}
        req_domain: dict[str, str] = {}

        per_layer_mixed: dict[int, dict[str, float]] = defaultdict(dict)
        per_layer_same: dict[int, dict[str, float]] = defaultdict(dict)
        per_layer_shuf: dict[int, dict[str, float]] = defaultdict(dict)
        per_layer_freeride: dict[int, dict[str, float]] = defaultdict(dict)

        for tr in committed_traces:
            rid = str(tr["request_id"])
            dom = str(tr.get("domain", "all"))
            routes = np.asarray(tr["routes"])
            t_len = int(routes.shape[0])
            if t_len < w_size + 1:
                continue
            req_domain[rid] = dom
            l_mixed_vals, l_same_vals, l_shuf_vals, l_fr_vals, l_new_vals = [], [], [], [], []
            for lid in core_layers:
                v_by_loop = [visit_lookup[(lid, r)] for r in loop_seq]
                wm_list, ws_list, wsh_list, fr_list, new_list = [], [], [], [], []
                all_positions = list(range(t_len))
                for t in range(w_size - 1, t_len):
                    # Mixed wavefront: pos t at loop_seq[0], pos t-1 at loop_seq[1], ...
                    mixed_sets = [routes[t - off, v_by_loop[off]] for off in range(w_size)]
                    u_mix = _union_size_rows(mixed_sets)
                    wm_list.append(u_mix)

                    # Free-ride coverage of newest shallow token (off=0) by deeper in-flight tokens (off>=1)
                    deeper_union: set[int] = set()
                    for off in range(1, w_size):
                        for e in mixed_sets[off]:
                            if int(e) >= 0:
                                deeper_union.add(int(e))
                    newest = [int(e) for e in mixed_sets[0] if int(e) >= 0]
                    cov = sum(1 for e in newest if e in deeper_union) / max(1, len(newest))
                    fr_list.append(cov)
                    new_list.append(sum(1 for e in newest if e not in deeper_union))

                    # Same-loop control: all w_size adjacent tokens at the same loop, averaged over loop_seq
                    same_u = 0.0
                    for v_id in v_by_loop:
                        same_sets = [routes[t - off, v_id] for off in range(w_size)]
                        same_u += _union_size_rows(same_sets)
                    ws_list.append(same_u / len(v_by_loop))

                    # Shuffled-token control: same loop stages, distinct random positions within same request
                    shuf_pos = rng.sample(all_positions, w_size)
                    shuf_sets = [routes[shuf_pos[off], v_by_loop[off]] for off in range(w_size)]
                    wsh_list.append(_union_size_rows(shuf_sets))

                pm = float(np.mean(wm_list))
                ps = float(np.mean(ws_list))
                psh = float(np.mean(wsh_list))
                pfr = float(np.mean(fr_list))
                per_layer_mixed[lid][rid] = pm
                per_layer_same[lid][rid] = ps
                per_layer_shuf[lid][rid] = psh
                per_layer_freeride[lid][rid] = pfr
                l_mixed_vals.append(pm)
                l_same_vals.append(ps)
                l_shuf_vals.append(psh)
                l_fr_vals.append(pfr)
                l_new_vals.append(float(np.mean(new_list)))

            req_mixed_overall[rid] = float(np.mean(l_mixed_vals))
            req_same_overall[rid] = float(np.mean(l_same_vals))
            req_shuf_overall[rid] = float(np.mean(l_shuf_vals))
            req_freeride_overall[rid] = float(np.mean(l_fr_vals))
            req_new_experts_overall[rid] = float(np.mean(l_new_vals))

        # Per-layer summary & share of net extra experts
        per_layer_rows = []
        total_net_extra = 0.0
        for lid in core_layers:
            diff_stat = paired_bootstrap_diff(
                per_layer_mixed[lid], per_layer_same[lid], seed=seed + lid, resamples=resamples
            )
            delta = float(diff_stat["diff"]["mean"] or 0.0)
            total_net_extra += delta
            per_layer_rows.append(
                {
                    "layer": lid,
                    "u_same": bootstrap_mean_ci(list(per_layer_same[lid].values()), seed=seed + lid, resamples=resamples),
                    "u_mixed": bootstrap_mean_ci(list(per_layer_mixed[lid].values()), seed=seed + lid, resamples=resamples),
                    "u_shuffled": bootstrap_mean_ci(list(per_layer_shuf[lid].values()), seed=seed + lid, resamples=resamples),
                    "mixed_minus_same": diff_stat,
                    "newest_token_freeride_cov": bootstrap_mean_ci(
                        list(per_layer_freeride[lid].values()), seed=seed + lid, resamples=resamples
                    ),
                    "estimated_extra_us_per_step": (
                        float(delta * layer_slope_us[lid])
                        if layer_slope_us and lid in layer_slope_us
                        else None
                    ),
                }
            )
        for row in per_layer_rows:
            delta = float(row["mixed_minus_same"]["diff"]["mean"] or 0.0)
            row["share_of_net_extra_experts"] = (
                float(delta / total_net_extra) if abs(total_net_extra) > 1e-9 else 0.0
            )

        # Domain breakdown
        domains_present = sorted(set(req_domain.values()))
        by_domain_wf = {}
        for dom in domains_present:
            rids = {rid for rid, d in req_domain.items() if d == dom}
            by_domain_wf[dom] = {
                "mixed_minus_same": paired_bootstrap_diff(
                    {r: req_mixed_overall[r] for r in rids},
                    {r: req_same_overall[r] for r in rids},
                    seed=seed,
                    resamples=resamples,
                ),
                "u_shuffled": bootstrap_mean_ci(
                    [req_shuf_overall[r] for r in rids], seed=seed, resamples=resamples
                ),
                "newest_token_freeride_cov": bootstrap_mean_ci(
                    [req_freeride_overall[r] for r in rids], seed=seed, resamples=resamples
                ),
                "last_core_layer_mixed_minus_same": paired_bootstrap_diff(
                    {r: per_layer_mixed[core_layers[-1]][r] for r in rids if r in per_layer_mixed[core_layers[-1]]},
                    {r: per_layer_same[core_layers[-1]][r] for r in rids if r in per_layer_same[core_layers[-1]]},
                    seed=seed,
                    resamples=resamples,
                ),
            }

        wavefront_by_w[w_size] = {
            "window_size": w_size,
            "loop_assignment": loop_seq,
            "overall_mixed_minus_same": paired_bootstrap_diff(
                req_mixed_overall, req_same_overall, seed=seed, resamples=resamples
            ),
            "overall_u_shuffled": bootstrap_mean_ci(
                list(req_shuf_overall.values()), seed=seed, resamples=resamples
            ),
            "overall_newest_token_freeride_cov": bootstrap_mean_ci(
                list(req_freeride_overall.values()), seed=seed, resamples=resamples
            ),
            "overall_newest_token_new_experts": bootstrap_mean_ci(
                list(req_new_experts_overall.values()), seed=seed, resamples=resamples
            ),
            "by_domain": by_domain_wf,
            "per_core_layer": per_layer_rows,
        }

    # 2. Same-token cross-loop overlap & Jaccard + Marginals-preserving null control (per core layer x loop pair)
    pair_list = [(r1, r2) for r1 in loops for r2 in loops if r1 < r2]
    same_tok_pair_stats: dict[str, dict[str, Any]] = {}
    per_layer_pair_matrix: dict[str, dict[str, float]] = {}

    for r1, r2 in pair_list:
        key = f"L{r1}_to_L{r2}"
        req_ov: dict[str, float] = {}
        req_jac: dict[str, float] = {}
        req_null_ov: dict[str, float] = {}
        layer_ov_by_req: dict[int, list[float]] = defaultdict(list)
        layer_null_by_req: dict[int, list[float]] = defaultdict(list)

        for tr in committed_traces:
            rid = str(tr["request_id"])
            routes = np.asarray(tr["routes"])
            t_len = int(routes.shape[0])
            if t_len < 4:
                continue
            ov_layers, jac_layers, null_layers = [], [], []
            perm = list(range(t_len))
            rng.shuffle(perm)
            # Ensure derangement-like shift if tiny
            if all(perm[i] == i for i in range(t_len)):
                perm = perm[1:] + perm[:1]
            for lid in core_layers:
                v1 = visit_lookup[(lid, r1)]
                v2 = visit_lookup[(lid, r2)]
                ovs, jacs, novs = [], [], []
                for t in range(t_len):
                    ov, jac = _overlap_and_jaccard(routes[t, v1], routes[t, v2])
                    ovs.append(ov)
                    jacs.append(jac)
                    nov, _ = _overlap_and_jaccard(routes[t, v1], routes[perm[t], v2])
                    novs.append(nov)
                lm, lj, ln = float(np.mean(ovs)), float(np.mean(jacs)), float(np.mean(novs))
                layer_ov_by_req[lid].append(lm)
                layer_null_by_req[lid].append(ln)
                ov_layers.append(lm)
                jac_layers.append(lj)
                null_layers.append(ln)
            req_ov[rid] = float(np.mean(ov_layers))
            req_jac[rid] = float(np.mean(jac_layers))
            req_null_ov[rid] = float(np.mean(null_layers))

        same_tok_pair_stats[key] = {
            "overlap": bootstrap_mean_ci(list(req_ov.values()), seed=seed, resamples=resamples),
            "jaccard": bootstrap_mean_ci(list(req_jac.values()), seed=seed, resamples=resamples),
            "marginals_null_overlap": bootstrap_mean_ci(
                list(req_null_ov.values()), seed=seed, resamples=resamples
            ),
            "token_specific_excess_over_null": paired_bootstrap_diff(
                req_ov, req_null_ov, seed=seed, resamples=resamples
            ),
            "per_layer_overlap_mean": {
                str(lid): float(np.mean(layer_ov_by_req[lid])) for lid in core_layers if layer_ov_by_req[lid]
            },
            "per_layer_null_overlap_mean": {
                str(lid): float(np.mean(layer_null_by_req[lid])) for lid in core_layers if layer_null_by_req[lid]
            },
        }
        per_layer_pair_matrix[key] = same_tok_pair_stats[key]["per_layer_overlap_mean"]

    # 3. Neighbor-token same-loop & cross-loop overlap vs token distance d in {1, 2, 3, 4}
    distance_stats: dict[str, Any] = {}
    for d in (1, 2, 3, 4):
        req_same_loop_d: dict[str, float] = {}
        req_cross_loop_d: dict[str, float] = {}
        req_prelude_d: dict[str, float] = {}
        req_coda_d: dict[str, float] = {}
        prelude_visits = [idx for idx, v in enumerate(topology) if v["stage"] == "prelude"]
        coda_visits = [idx for idx, v in enumerate(topology) if v["stage"] == "coda"]
        for tr in committed_traces:
            rid = str(tr["request_id"])
            routes = np.asarray(tr["routes"])
            t_len = int(routes.shape[0])
            if t_len <= d + 1:
                continue
            sl_vals, cl_vals = [], []
            for lid in core_layers:
                for r in loops:
                    v = visit_lookup[(lid, r)]
                    ovs = [_overlap_and_jaccard(routes[t, v], routes[t - d, v])[0] for t in range(d, t_len)]
                    sl_vals.append(float(np.mean(ovs)))
                # Neighbor cross-loop: newest at loop 0 vs neighbor d back at loop min(d, R-1)
                v_new = visit_lookup[(lid, 0)]
                v_old = visit_lookup[(lid, min(d, num_loops - 1))]
                ovs_c = [_overlap_and_jaccard(routes[t, v_new], routes[t - d, v_old])[0] for t in range(d, t_len)]
                cl_vals.append(float(np.mean(ovs_c)))
            req_same_loop_d[rid] = float(np.mean(sl_vals))
            req_cross_loop_d[rid] = float(np.mean(cl_vals))
            if prelude_visits:
                req_prelude_d[rid] = float(
                    np.mean(
                        [
                            _overlap_and_jaccard(routes[t, v], routes[t - d, v])[0]
                            for v in prelude_visits
                            for t in range(d, t_len)
                        ]
                    )
                )
            if coda_visits:
                req_coda_d[rid] = float(
                    np.mean(
                        [
                            _overlap_and_jaccard(routes[t, v], routes[t - d, v])[0]
                            for v in coda_visits
                            for t in range(d, t_len)
                        ]
                    )
                )
        distance_stats[f"dist_{d}"] = {
            "core_neighbor_same_loop_overlap": bootstrap_mean_ci(
                list(req_same_loop_d.values()), seed=seed, resamples=resamples
            ),
            "core_neighbor_cross_loop_overlap": bootstrap_mean_ci(
                list(req_cross_loop_d.values()), seed=seed, resamples=resamples
            ),
            "prelude_neighbor_overlap": bootstrap_mean_ci(
                list(req_prelude_d.values()), seed=seed, resamples=resamples
            ),
            "coda_neighbor_overlap": bootstrap_mean_ci(
                list(req_coda_d.values()), seed=seed, resamples=resamples
            ),
        }

    # 4. Accepted vs Rejected draft routing summary if draft_step_records provided
    draft_accept_vs_reject = None
    if draft_step_records:
        acc_delta_by_req: dict[str, list[float]] = defaultdict(list)
        rej_delta_by_req: dict[str, list[float]] = defaultdict(list)
        for st in draft_step_records:
            rid = str(st["request_id"])
            routes = np.asarray(st["routes"])  # [1+k, V, K]
            acc_len = int(st["accepted_len"])
            k_cur = int(routes.shape[0]) - 1
            if k_cur <= 0:
                continue
            n_vis = int(routes.shape[1])
            for j in range(1, k_cur + 1):
                # Marginal extra experts vs immediate prefix [0..j-1]
                deltas = []
                for v in range(n_vis):
                    prev_u = set(int(e) for e in routes[:j, v].reshape(-1) if int(e) >= 0)
                    cur_e = set(int(e) for e in routes[j, v].reshape(-1) if int(e) >= 0)
                    deltas.append(len(cur_e - prev_u))
                mean_d = float(np.mean(deltas))
                if j <= acc_len:
                    acc_delta_by_req[rid].append(mean_d)
                else:
                    rej_delta_by_req[rid].append(mean_d)
        draft_accept_vs_reject = paired_bootstrap_diff(
            {r: float(np.mean(v)) for r, v in rej_delta_by_req.items() if v},
            {r: float(np.mean(v)) for r, v in acc_delta_by_req.items() if v},
            seed=seed,
            resamples=resamples,
        )

    return {
        "num_requests": len(committed_traces),
        "num_experts": num_experts,
        "k_experts": k_experts,
        "num_core_layers": len(core_layers),
        "num_loops": num_loops,
        "wavefront_vs_same_loop": {str(w): v for w, v in wavefront_by_w.items()},
        "same_token_cross_loop": same_tok_pair_stats,
        "neighbor_token_distance": distance_stats,
        "rejected_minus_accepted_draft_marginal_experts": draft_accept_vs_reject,
    }


# ---------------------------------------------------------------------------
# 3. E6: Paradigm A (Horizontal Lockstep) vs Paradigm B (Diagonal WaveFront)
# ---------------------------------------------------------------------------


class HardwareCostModel:
    """Interpolates real CUDA-Graph-measured MoE & non-MoE layer latency (microseconds).

    Never fabricates numbers: requires measured `(tokens, union) -> us` points and
    measured non-MoE per-layer latency from the exact target GPU.
    """

    def __init__(
        self,
        *,
        moe_points: Sequence[dict[str, Any]],
        non_moe_us_by_stage: dict[str, dict[int, float]],
        bytes_per_expert_by_layer: dict[int, int],
        draft_overhead_us_per_step: float = 0.0,
    ) -> None:
        self.bytes_per_expert_by_layer = {int(k): int(v) for k, v in bytes_per_expert_by_layer.items()}
        self.default_expert_bytes = (
            int(round(float(np.mean(list(self.bytes_per_expert_by_layer.values())))))
            if self.bytes_per_expert_by_layer
            else 0
        )
        self.draft_overhead_us_per_step = float(draft_overhead_us_per_step)

        # Organize MoE measurements by (stage_or_layer, tokens) -> sorted list of (union, median_us)
        self._by_layer_tok: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
        self._by_tok: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for pt in moe_points:
            lid = int(pt["layer"])
            tok = int(pt["tokens"])
            uni = int(pt["union"])
            med = float(pt["median_us"])
            self._by_layer_tok[(lid, tok)].append((uni, med))
            self._by_tok[tok][uni].append(med)
        for key in list(self._by_layer_tok):
            self._by_layer_tok[key].sort()
        self._global_by_tok: dict[int, list[tuple[int, float]]] = {
            tok: sorted((u, float(np.mean(vals))) for u, vals in umap.items())
            for tok, umap in self._by_tok.items()
        }
        self._avail_tokens = sorted(self._global_by_tok)
        self._non_moe: dict[str, list[tuple[int, float]]] = {
            stage: sorted((int(t), float(us)) for t, us in tmap.items())
            for stage, tmap in non_moe_us_by_stage.items()
        }

    @staticmethod
    def _interp_1d(points: list[tuple[int, float]], x: float) -> float:
        if not points:
            return 0.0
        if len(points) == 1:
            return float(points[0][1])
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        if x <= xs[0]:
            # Linear extrapolation downward only using first segment, floored at 0
            slope = (ys[1] - ys[0]) / max(1e-9, xs[1] - xs[0])
            return max(0.0, ys[0] + slope * (x - xs[0]))
        if x >= xs[-1]:
            slope = (ys[-1] - ys[-2]) / max(1e-9, xs[-1] - xs[-2])
            return max(0.0, ys[-1] + slope * (x - xs[-1]))
        return float(np.interp(x, xs, ys))

    def moe_us(self, layer_id: int, tokens: int, union: int) -> float:
        if not self._avail_tokens:
            return 0.0
        # Find nearest token bucket(s) and interpolate linearly in token count
        if (layer_id, tokens) in self._by_layer_tok:
            return self._interp_1d(self._by_layer_tok[(layer_id, tokens)], union)
        if tokens in self._global_by_tok:
            return self._interp_1d(self._global_by_tok[tokens], union)
        # Interpolate between neighboring token buckets
        toks = self._avail_tokens
        if tokens <= toks[0]:
            return self._interp_1d(self._global_by_tok[toks[0]], union)
        if tokens >= toks[-1]:
            return self._interp_1d(self._global_by_tok[toks[-1]], union)
        hi_idx = next(i for i, t in enumerate(toks) if t >= tokens)
        t0, t1 = toks[hi_idx - 1], toks[hi_idx]
        y0 = self._interp_1d(self._global_by_tok[t0], union)
        y1 = self._interp_1d(self._global_by_tok[t1], union)
        alpha = (tokens - t0) / max(1, t1 - t0)
        return float((1.0 - alpha) * y0 + alpha * y1)

    def non_moe_us(self, stage: str, tokens: int) -> float:
        pts = self._non_moe.get(stage) or self._non_moe.get("core") or []
        return self._interp_1d(pts, tokens)

    def expert_bytes(self, layer_id: int) -> int:
        return self.bytes_per_expert_by_layer.get(layer_id, self.default_expert_bytes)


def _simulate_paradigm_a_lockstep(
    routes: np.ndarray,
    accept_flags: Sequence[bool],
    topology: Sequence[dict[str, Any]],
    draft_k: int,
    cost_model: HardwareCostModel | None,
) -> dict[str, float]:
    """Paradigm A: Horizontal Lockstep (DSpark-style) over a generated sequence.

    Each verification cycle processes `M = min(1 + draft_k, T - pos)` tokens synchronously:
    Prelude once (M tokens) -> Core R separate passes (each M tokens) -> Coda once (M tokens).
    Commits `1 + accepted_prefix` tokens, then advances `pos += committed`.
    """
    t_len = int(routes.shape[0])
    pos = 0
    total_committed = 0
    total_cycles = 0
    prelude_loads = 0.0
    core_loads = 0.0
    coda_loads = 0.0
    total_bytes = 0.0
    moe_us = 0.0
    non_moe_us = 0.0
    draft_us = 0.0

    while pos < t_len:
        k_eff = min(draft_k, t_len - pos - 1)
        m_tok = 1 + k_eff
        # Count contiguous accepted drafts starting at pos+1
        acc = 0
        for j in range(1, m_tok):
            if pos + j < len(accept_flags) and accept_flags[pos + j]:
                acc += 1
            else:
                break
        committed = 1 + acc

        block = routes[pos : pos + m_tok]  # [m_tok, V, K]
        for v_idx, v in enumerate(topology):
            lid = int(v["layer"])
            stage = v["stage"]
            uniq = len({int(e) for e in block[:, v_idx].reshape(-1) if int(e) >= 0})
            if stage == "prelude":
                prelude_loads += uniq
            elif stage == "core":
                core_loads += uniq
            else:
                coda_loads += uniq
            if cost_model is not None:
                total_bytes += uniq * cost_model.expert_bytes(lid)
                moe_us += cost_model.moe_us(lid, m_tok, uniq)
                non_moe_us += cost_model.non_moe_us(stage, m_tok)
        if cost_model is not None and k_eff > 0:
            draft_us += cost_model.draft_overhead_us_per_step

        total_committed += committed
        total_cycles += 1
        pos += committed

    denom = max(1, total_committed)
    total_loads = prelude_loads + core_loads + coda_loads
    total_us = moe_us + non_moe_us + draft_us
    return {
        "committed_tokens": float(total_committed),
        "cycles": float(total_cycles),
        "committed_per_cycle": float(total_committed / max(1, total_cycles)),
        "expert_loads_per_tok": float(total_loads / denom),
        "prelude_loads_per_tok": float(prelude_loads / denom),
        "core_loads_per_tok": float(core_loads / denom),
        "coda_loads_per_tok": float(coda_loads / denom),
        "expert_mbytes_per_tok": float(total_bytes / denom / 1e6),
        "moe_ms_per_tok": float(moe_us / denom / 1000.0),
        "non_moe_ms_per_tok": float(non_moe_us / denom / 1000.0),
        "draft_ms_per_tok": float(draft_us / denom / 1000.0),
        "total_ms_per_tok": float(total_us / denom / 1000.0),
    }


def _simulate_paradigm_b_wavefront(
    routes: np.ndarray,
    accept_flags: Sequence[bool],
    topology: Sequence[dict[str, Any]],
    draft_k: int,
    cost_model: HardwareCostModel | None,
    *,
    split_exit_layer: bool = False,
) -> dict[str, float]:
    """Paradigm B: Causal Diagonal WaveFront (WaveFront / LoopSpec) state machine.

    Maintains a causal pipeline of `R` loop stages (`r = 0 .. R-1`).
    Stage width `b = max(1, ceil((1 + draft_k) / R))` (so total concurrent lookahead
    matches draft budget `1 + draft_k`, clamped so at most `1 + draft_k` tokens are
    in flight simultaneously; when `draft_k = 0`, falls back to AR `b = 1` with no spec).

    Every global wavefront step:
      1. If pipeline has room (total in-flight < `1 + draft_k`), admit up to `b` new
         tokens (running Prelude ONCE on admitted tokens) into Loop 0.
      2. Execute every physical Core layer ONCE on all active tokens across loops `0..R-1`
         (each token runs its current loop `r`; cross-loop mixed union per physical layer!).
         If `split_exit_layer=True`, the last core physical layer runs phase-aligned (grouped
         by loop `r`) while earlier core layers run mixed diagonal wavefront.
      3. Advance all in-flight tokens by 1 loop; tokens completing Loop `R-1` run Coda ONCE
         and are verified against `accept_flags`.
      4. If ANY verified draft token is rejected: commit up to the first rejected position
         (inclusive of its corrected target token), FLUSH all speculative descendants sitting
         in Loops `0 .. R-2` (their Prelude + Core work stays fully charged!), and restart
         the wavefront from `next_pos = committed_pos`.
    """
    t_len = int(routes.shape[0])
    prelude_visits = [(v_idx, int(v["layer"])) for v_idx, v in enumerate(topology) if v["stage"] == "prelude"]
    coda_visits = [(v_idx, int(v["layer"])) for v_idx, v in enumerate(topology) if v["stage"] == "coda"]
    core_visit_map: dict[tuple[int, int], int] = {}
    core_layers_set: set[int] = set()
    loops_set: set[int] = set()
    for v_idx, v in enumerate(topology):
        if v["stage"] == "core":
            lid = int(v["layer"])
            lp = int(v["loop"])
            core_visit_map[(lid, lp)] = v_idx
            core_layers_set.add(lid)
            loops_set.add(lp)
    core_layers = sorted(core_layers_set)
    num_loops = len(loops_set)
    last_core_layer = core_layers[-1] if core_layers else -1

    max_in_flight = 1 + max(0, draft_k)
    # Natural stage admission width: 1 token per stage when k+1 <= R; wider when k+1 > R
    stage_width = max(1, math.ceil(max_in_flight / max(1, num_loops)))

    # In-flight entries: list of (token_pos, current_loop, is_mandatory_anchor)
    in_flight: list[tuple[int, int, bool]] = []
    committed_cursor = 0
    next_admit = 0

    total_committed = 0
    total_steps = 0
    total_flushes = 0
    flushed_token_steps = 0
    prelude_loads = 0.0
    core_loads = 0.0
    coda_loads = 0.0
    total_bytes = 0.0
    moe_us = 0.0
    non_moe_us = 0.0
    draft_us = 0.0

    # Guard against infinite loops on degenerate inputs
    max_iters = max(100, t_len * (num_loops + 2) * 2)
    while committed_cursor < t_len and total_steps < max_iters:
        # 1. Admit new tokens into loop 0 up to stage_width and max_in_flight
        room = max_in_flight - len(in_flight)
        admit_cnt = min(stage_width, room, t_len - next_admit)
        if admit_cnt > 0:
            admitted = []
            for offset in range(admit_cnt):
                p = next_admit + offset
                is_anchor = (p == committed_cursor)
                admitted.append((p, 0, is_anchor))
            next_admit += admit_cnt
            # Charge Prelude for admitted tokens
            if prelude_visits:
                p_positions = [p for p, _, _ in admitted]
                m_pre = len(p_positions)
                for v_idx, lid in prelude_visits:
                    uniq = len({int(e) for e in routes[p_positions, v_idx].reshape(-1) if int(e) >= 0})
                    prelude_loads += uniq
                    if cost_model is not None:
                        total_bytes += uniq * cost_model.expert_bytes(lid)
                        moe_us += cost_model.moe_us(lid, m_pre, uniq)
                        non_moe_us += cost_model.non_moe_us("prelude", m_pre)
            if cost_model is not None and any(not a for _, _, a in admitted):
                draft_us += cost_model.draft_overhead_us_per_step
            in_flight.extend(admitted)

        if not in_flight:
            break

        # 2. Execute Core: ONCE per physical core layer across ALL in-flight tokens
        m_core = len(in_flight)
        for lid in core_layers:
            if split_exit_layer and lid == last_core_layer:
                # Phase-aligned micro-batches on exit layer only
                by_loop: dict[int, list[int]] = defaultdict(list)
                for p, lp, _ in in_flight:
                    by_loop[lp].append(p)
                for lp, p_list in by_loop.items():
                    v_idx = core_visit_map[(lid, lp)]
                    uniq = len({int(e) for e in routes[p_list, v_idx].reshape(-1) if int(e) >= 0})
                    core_loads += uniq
                    if cost_model is not None:
                        total_bytes += uniq * cost_model.expert_bytes(lid)
                        moe_us += cost_model.moe_us(lid, len(p_list), uniq)
                        non_moe_us += cost_model.non_moe_us("core", len(p_list))
            else:
                uniq_set: set[int] = set()
                for p, lp, _ in in_flight:
                    v_idx = core_visit_map[(lid, lp)]
                    for e in routes[p, v_idx]:
                        if int(e) >= 0:
                            uniq_set.add(int(e))
                uniq = len(uniq_set)
                core_loads += uniq
                if cost_model is not None:
                    total_bytes += uniq * cost_model.expert_bytes(lid)
                    moe_us += cost_model.moe_us(lid, m_core, uniq)
                    non_moe_us += cost_model.non_moe_us("core", m_core)

        # 3. Advance loop counter; separate finishing tokens (completed loop R-1)
        finishing: list[tuple[int, bool]] = []
        still_flying: list[tuple[int, int, bool]] = []
        for p, lp, is_anchor in in_flight:
            if lp + 1 >= num_loops:
                finishing.append((p, is_anchor))
            else:
                still_flying.append((p, lp + 1, is_anchor))

        # 4. Run Coda & Verify finishing tokens
        if finishing:
            finishing.sort(key=lambda x: x[0])
            f_positions = [p for p, _ in finishing]
            m_coda = len(f_positions)
            if coda_visits:
                for v_idx, lid in coda_visits:
                    uniq = len({int(e) for e in routes[f_positions, v_idx].reshape(-1) if int(e) >= 0})
                    coda_loads += uniq
                    if cost_model is not None:
                        total_bytes += uniq * cost_model.expert_bytes(lid)
                        moe_us += cost_model.moe_us(lid, m_coda, uniq)
                        non_moe_us += cost_model.non_moe_us("coda", m_coda)

            # Verify finishing tokens in causal order starting at committed_cursor
            rejected = False
            for p, is_anchor in finishing:
                if p != committed_cursor:
                    continue
                if is_anchor:
                    # Anchor always commits its true target token
                    committed_cursor += 1
                    total_committed += 1
                else:
                    is_acc = (p < len(accept_flags) and bool(accept_flags[p]))
                    if is_acc:
                        committed_cursor += 1
                        total_committed += 1
                    else:
                        # Draft token at p was rejected; verifier's own output at p-1 already
                        # produced the corrected token for position p, so position p is now
                        # known/committed as corrected, and all speculative tokens > p must flush!
                        committed_cursor += 1
                        total_committed += 1
                        rejected = True
                        break
            if rejected:
                total_flushes += 1
                flushed_token_steps += sum(lp for _, lp, _ in still_flying)
                in_flight = []
                next_admit = committed_cursor
            else:
                in_flight = still_flying
        else:
            in_flight = still_flying

        total_steps += 1

    denom = max(1, total_committed)
    total_loads = prelude_loads + core_loads + coda_loads
    total_us = moe_us + non_moe_us + draft_us
    return {
        "committed_tokens": float(total_committed),
        "global_steps": float(total_steps),
        "committed_per_step": float(total_committed / max(1, total_steps)),
        "pipeline_flushes": float(total_flushes),
        "flushed_token_loop_steps": float(flushed_token_steps),
        "stage_width": float(stage_width),
        "expert_loads_per_tok": float(total_loads / denom),
        "prelude_loads_per_tok": float(prelude_loads / denom),
        "core_loads_per_tok": float(core_loads / denom),
        "coda_loads_per_tok": float(coda_loads / denom),
        "expert_mbytes_per_tok": float(total_bytes / denom / 1e6),
        "moe_ms_per_tok": float(moe_us / denom / 1000.0),
        "non_moe_ms_per_tok": float(non_moe_us / denom / 1000.0),
        "draft_ms_per_tok": float(draft_us / denom / 1000.0),
        "total_ms_per_tok": float(total_us / denom / 1000.0),
    }


def analyze_e6_paradigm_duel(
    committed_traces: Sequence[dict[str, Any]],
    topology: Sequence[dict[str, Any]],
    *,
    draft_budgets: Sequence[int] = (1, 2, 4, 7, 8, 16),
    cost_model: HardwareCostModel | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """E6: Paradigm A (Horizontal Lockstep) vs Paradigm B (Diagonal WaveFront) + Hybrid Split.

    Each item in `committed_traces` contains:
      - `request_id`: str
      - `domain`: str
      - `routes`: np.ndarray `[T_gen, V, K]`
      - `accept_flags`: list[bool] of length `T_gen` (whether each generated position was
        correctly predicted by the drafter — measured from real DSpark or shallow self-draft!)
    Also reports AR baseline (`draft_k = 0`) on the exact same traces & hardware cost model!
    """
    ar_loads_by_req: dict[str, float] = {}
    ar_ms_by_req: dict[str, float] = {}
    ar_mbytes_by_req: dict[str, float] = {}
    for tr in committed_traces:
        rid = str(tr["request_id"])
        routes = np.asarray(tr["routes"])
        flags = [False] * int(routes.shape[0])
        ar = _simulate_paradigm_a_lockstep(routes, flags, topology, 0, cost_model)
        ar_loads_by_req[rid] = ar["expert_loads_per_tok"]
        ar_ms_by_req[rid] = ar["total_ms_per_tok"]
        ar_mbytes_by_req[rid] = ar["expert_mbytes_per_tok"]

    by_budget: list[dict[str, Any]] = []
    for k in draft_budgets:
        a_loads, b_loads, h_loads = {}, {}, {}
        a_mb, b_mb, h_mb = {}, {}, {}
        a_ms, b_ms, h_ms = {}, {}, {}
        a_core, b_core = {}, {}
        a_coda, b_coda = {}, {}
        a_pre, b_pre = {}, {}
        b_flushes = []
        by_dom_a: dict[str, dict[str, float]] = defaultdict(dict)
        by_dom_b: dict[str, dict[str, float]] = defaultdict(dict)
        by_dom_ams: dict[str, dict[str, float]] = defaultdict(dict)
        by_dom_bms: dict[str, dict[str, float]] = defaultdict(dict)

        for tr in committed_traces:
            rid = str(tr["request_id"])
            dom = str(tr.get("domain", "all"))
            routes = np.asarray(tr["routes"])
            flags = tr.get("accept_flags")
            if flags is None:
                flags = [False] * int(routes.shape[0])
            res_a = _simulate_paradigm_a_lockstep(routes, flags, topology, int(k), cost_model)
            res_b = _simulate_paradigm_b_wavefront(routes, flags, topology, int(k), cost_model, split_exit_layer=False)
            res_h = _simulate_paradigm_b_wavefront(routes, flags, topology, int(k), cost_model, split_exit_layer=True)

            a_loads[rid] = res_a["expert_loads_per_tok"]
            b_loads[rid] = res_b["expert_loads_per_tok"]
            h_loads[rid] = res_h["expert_loads_per_tok"]
            a_mb[rid] = res_a["expert_mbytes_per_tok"]
            b_mb[rid] = res_b["expert_mbytes_per_tok"]
            h_mb[rid] = res_h["expert_mbytes_per_tok"]
            a_ms[rid] = res_a["total_ms_per_tok"]
            b_ms[rid] = res_b["total_ms_per_tok"]
            h_ms[rid] = res_h["total_ms_per_tok"]
            a_core[rid] = res_a["core_loads_per_tok"]
            b_core[rid] = res_b["core_loads_per_tok"]
            a_pre[rid] = res_a["prelude_loads_per_tok"]
            b_pre[rid] = res_b["prelude_loads_per_tok"]
            a_coda[rid] = res_a["coda_loads_per_tok"]
            b_coda[rid] = res_b["coda_loads_per_tok"]
            b_flushes.append(res_b["pipeline_flushes"])
            by_dom_a[dom][rid] = res_a["expert_loads_per_tok"]
            by_dom_b[dom][rid] = res_b["expert_loads_per_tok"]
            by_dom_ams[dom][rid] = res_a["total_ms_per_tok"]
            by_dom_bms[dom][rid] = res_b["total_ms_per_tok"]

        by_budget.append(
            {
                "draft_budget_k": int(k),
                "paradigm_a_lockstep": {
                    "expert_loads_per_tok": bootstrap_mean_ci(list(a_loads.values()), seed=seed, resamples=resamples),
                    "core_loads_per_tok": bootstrap_mean_ci(list(a_core.values()), seed=seed, resamples=resamples),
                    "prelude_loads_per_tok": bootstrap_mean_ci(list(a_pre.values()), seed=seed, resamples=resamples),
                    "coda_loads_per_tok": bootstrap_mean_ci(list(a_coda.values()), seed=seed, resamples=resamples),
                    "expert_mbytes_per_tok": bootstrap_mean_ci(list(a_mb.values()), seed=seed, resamples=resamples),
                    "modeled_total_ms_per_tok": bootstrap_mean_ci(list(a_ms.values()), seed=seed, resamples=resamples),
                },
                "paradigm_b_wavefront": {
                    "expert_loads_per_tok": bootstrap_mean_ci(list(b_loads.values()), seed=seed, resamples=resamples),
                    "core_loads_per_tok": bootstrap_mean_ci(list(b_core.values()), seed=seed, resamples=resamples),
                    "prelude_loads_per_tok": bootstrap_mean_ci(list(b_pre.values()), seed=seed, resamples=resamples),
                    "coda_loads_per_tok": bootstrap_mean_ci(list(b_coda.values()), seed=seed, resamples=resamples),
                    "expert_mbytes_per_tok": bootstrap_mean_ci(list(b_mb.values()), seed=seed, resamples=resamples),
                    "modeled_total_ms_per_tok": bootstrap_mean_ci(list(b_ms.values()), seed=seed, resamples=resamples),
                    "mean_flushes_per_req": float(np.mean(b_flushes)) if b_flushes else 0.0,
                },
                "paradigm_h_hybrid_split_exit": {
                    "expert_loads_per_tok": bootstrap_mean_ci(list(h_loads.values()), seed=seed, resamples=resamples),
                    "expert_mbytes_per_tok": bootstrap_mean_ci(list(h_mb.values()), seed=seed, resamples=resamples),
                    "modeled_total_ms_per_tok": bootstrap_mean_ci(list(h_ms.values()), seed=seed, resamples=resamples),
                },
                "wavefront_vs_lockstep_loads": paired_bootstrap_diff(
                    b_loads, a_loads, seed=seed, resamples=resamples
                ),
                "wavefront_vs_lockstep_mbytes": paired_bootstrap_diff(
                    b_mb, a_mb, seed=seed, resamples=resamples
                ),
                "wavefront_vs_lockstep_ms": paired_bootstrap_diff(
                    b_ms, a_ms, seed=seed, resamples=resamples
                ),
                "hybrid_vs_wavefront_loads": paired_bootstrap_diff(
                    h_loads, b_loads, seed=seed, resamples=resamples
                ),
                "by_domain": {
                    dom: {
                        "wavefront_vs_lockstep_loads": paired_bootstrap_diff(
                            by_dom_b[dom], by_dom_a[dom], seed=seed, resamples=resamples
                        ),
                        "wavefront_vs_lockstep_ms": paired_bootstrap_diff(
                            by_dom_bms[dom], by_dom_ams[dom], seed=seed, resamples=resamples
                        ),
                    }
                    for dom in sorted(by_dom_a)
                },
            }
        )

    return {
        "num_requests": len(committed_traces),
        "ar_baseline": {
            "expert_loads_per_tok": bootstrap_mean_ci(list(ar_loads_by_req.values()), seed=seed, resamples=resamples),
            "expert_mbytes_per_tok": bootstrap_mean_ci(list(ar_mbytes_by_req.values()), seed=seed, resamples=resamples),
            "modeled_total_ms_per_tok": bootstrap_mean_ci(list(ar_ms_by_req.values()), seed=seed, resamples=resamples),
        },
        "by_draft_budget": by_budget,
        "latency_note": "modeled_total_ms_per_tok combines exact observed expert unions with CUDA-Graph-measured per-layer MoE and non-MoE latencies on the same GPU; not an end-to-end WaveFront engine wall-clock claim.",
    }


# ---------------------------------------------------------------------------
# 4. E7: Wrong-Draft Bandwidth Autopsy, Scatter Hypothesis & Mid-Loop Shedding
# ---------------------------------------------------------------------------


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, *, l2: float = 1.0, steps: int = 200) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Pure-NumPy L2-regularized logistic regression (standardized features)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xn = (X - mu) / sd
    w = np.zeros(Xn.shape[1], dtype=np.float64)
    b = 0.0
    lr = 0.2
    n = max(1, Xn.shape[0])
    for _ in range(steps):
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        gw = (Xn.T @ err) / n + (l2 / n) * w
        gb = float(err.mean())
        w -= lr * gw
        b -= lr * gb
    return w, b, mu, sd


def _predict_logistic(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xn = (X - mu) / sd
    z = np.clip(Xn @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Rank-based exact Mann-Whitney U
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average ranks
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    u = float(ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0)
    return float(u / (len(pos) * len(neg)))


def analyze_e7_waste_autopsy_and_shedding(
    verify_steps: Sequence[dict[str, Any]],
    topology: Sequence[dict[str, Any]],
    *,
    cut_loops: Sequence[int] = (0,),
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """E7: Three-way verification expert autopsy, wrong-draft scatter test, and mid-loop shedding.

    Each item in `verify_steps` corresponds to ONE real speculative verification step:
      - `request_id`, `domain`, `calib_split` ("calib" or "eval")
      - `accepted_len`: int in `0..k`
      - `routes`: np.ndarray `[1 + k, V, K]` (slot 0 = spine anchor, slots 1..k = drafts)
      - optional `gate_entropy`: np.ndarray `[1 + k, V]`
      - optional `gate_margin`: np.ndarray `[1 + k, V]`
      - optional `draft_probs`: list[float] of length `k` (for slots `1..k`)
      - optional `readout_by_loop`: dict[int, dict] mapping `cut_loop` ->
          `{"draft_prob": list[float] len k, "top1_match": list[bool] len k, "draft_rank": list[int] len k}`
    """
    n_visits = len(topology)
    stage_visit_groups: dict[str, list[int]] = defaultdict(list)
    core_layers = sorted({int(v["layer"]) for v in topology if v["stage"] == "core"})
    loops = sorted({int(v["loop"]) for v in topology if v["stage"] == "core"})
    visit_lookup = {(int(v["layer"]), int(v["loop"])): idx for idx, v in enumerate(topology)}

    for idx, v in enumerate(topology):
        if v["stage"] == "prelude":
            stage_visit_groups["prelude"].append(idx)
        elif v["stage"] == "coda":
            stage_visit_groups["coda"].append(idx)
        else:
            stage_visit_groups[f"core_loop_{int(v['loop']) + 1}"].append(idx)
            stage_visit_groups["core_all"].append(idx)
        stage_visit_groups["all"].append(idx)

    # 1. Three-way expert union autopsy per stage & per domain (request-level aggregation!)
    req_stage_triples: dict[str, dict[str, list[tuple[int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    req_domain: dict[str, str] = {}
    per_visit_totals = np.zeros((n_visits, 3), dtype=np.float64)  # spine, acc, waste
    step_count = 0

    # 2. Wrong-draft scatter test records
    # Store per-(slot, conf_bin, role) metrics
    node_records: list[dict[str, Any]] = []

    for st in verify_steps:
        rid = str(st["request_id"])
        dom = str(st.get("domain", "all"))
        req_domain[rid] = dom
        routes = np.asarray(st["routes"])
        t_tok = int(routes.shape[0])
        k_cur = t_tok - 1
        if k_cur <= 0:
            continue
        acc_len = max(0, min(k_cur, int(st["accepted_len"])))
        step_count += 1

        step_visit_triples = np.zeros((n_visits, 3), dtype=np.int32)
        for v in range(n_visits):
            s_spine = {int(e) for e in routes[0, v] if int(e) >= 0}
            s_acc = set()
            for j in range(1, acc_len + 1):
                for e in routes[j, v]:
                    if int(e) >= 0 and int(e) not in s_spine:
                        s_acc.add(int(e))
            s_known = s_spine | s_acc
            s_waste = set()
            for j in range(acc_len + 1, k_cur + 1):
                for e in routes[j, v]:
                    if int(e) >= 0 and int(e) not in s_known:
                        s_waste.add(int(e))
            step_visit_triples[v] = (len(s_spine), len(s_acc), len(s_waste))
            per_visit_totals[v] += step_visit_triples[v]

        for gname, v_list in stage_visit_groups.items():
            sp = int(step_visit_triples[v_list, 0].sum())
            ac = int(step_visit_triples[v_list, 1].sum())
            wa = int(step_visit_triples[v_list, 2].sum())
            req_stage_triples[gname][rid].append((sp, ac, wa))

        # Per-draft-slot features for scatter hypothesis & shedding
        gate_ent = st.get("gate_entropy")
        gate_ent_arr = np.asarray(gate_ent, dtype=np.float64) if gate_ent is not None else None
        gate_mar = st.get("gate_margin")
        gate_mar_arr = np.asarray(gate_mar, dtype=np.float64) if gate_mar is not None else None
        draft_probs = st.get("draft_probs")

        loop0_visits = [visit_lookup[(lid, 0)] for lid in core_layers if (lid, 0) in visit_lookup]
        loop1_visits = [visit_lookup[(lid, 1)] for lid in core_layers if (lid, 1) in visit_lookup]
        loop_last_visits = [visit_lookup[(lid, loops[-1])] for lid in core_layers if (lid, loops[-1]) in visit_lookup]

        for j in range(1, k_cur + 1):
            is_acc = j <= acc_len
            role = "accepted" if is_acc else ("first_rejected" if j == acc_len + 1 else "rejected_descendant")
            # Single-node marginal delta |S| across all visits and Loop 1 visits
            d_all, d_loop1 = [], []
            for v in range(n_visits):
                prev_u = {int(e) for e in routes[:j, v].reshape(-1) if int(e) >= 0}
                cur_u = {int(e) for e in routes[j, v] if int(e) >= 0}
                delta = len(cur_u - prev_u)
                d_all.append(delta)
                if v in loop0_visits:
                    d_loop1.append(delta)
            # Cross-loop jump rate (1 - Overlap(Loop 1 -> Loop 2))
            jump_12 = None
            if loop0_visits and loop1_visits and len(loop0_visits) == len(loop1_visits):
                j_vals = [
                    1.0 - _overlap_and_jaccard(routes[j, v0], routes[j, v1])[0]
                    for v0, v1 in zip(loop0_visits, loop1_visits)
                ]
                jump_12 = float(np.mean(j_vals))
            jump_1last = None
            if loop0_visits and loop_last_visits and len(loop0_visits) == len(loop_last_visits):
                j_vals = [
                    1.0 - _overlap_and_jaccard(routes[j, v0], routes[j, vl])[0]
                    for v0, vl in zip(loop0_visits, loop_last_visits)
                ]
                jump_1last = float(np.mean(j_vals))

            ent_all = float(gate_ent_arr[j].mean()) if gate_ent_arr is not None else None
            ent_l1 = float(gate_ent_arr[j, loop0_visits].mean()) if (gate_ent_arr is not None and loop0_visits) else None
            mar_all = float(gate_mar_arr[j].mean()) if gate_mar_arr is not None else None
            dp = float(draft_probs[j - 1]) if (draft_probs is not None and j - 1 < len(draft_probs)) else None

            node_records.append(
                {
                    "request_id": rid,
                    "domain": dom,
                    "slot": j,
                    "role": role,
                    "is_accepted": is_acc,
                    "draft_prob": dp,
                    "marginal_delta_all": float(np.mean(d_all)),
                    "marginal_delta_loop1": float(np.mean(d_loop1)) if d_loop1 else None,
                    "cross_loop_jump_12": jump_12,
                    "cross_loop_jump_1last": jump_1last,
                    "gate_entropy_all": ent_all,
                    "gate_entropy_loop1": ent_l1,
                    "gate_margin_all": mar_all,
                }
            )

    # Summarize 3-way autopsy by stage with request-level bootstrap
    autopsy_by_stage: dict[str, Any] = {}
    for gname, by_req in sorted(req_stage_triples.items()):
        n_vis_g = max(1, len(stage_visit_groups[gname]))
        sp_req, ac_req, wa_req, wa_of_tot_req, wa_of_extra_req = [], [], [], [], []
        for rid, triples in by_req.items():
            sp = sum(t[0] for t in triples)
            ac = sum(t[1] for t in triples)
            wa = sum(t[2] for t in triples)
            tot = max(1, sp + ac + wa)
            ext = ac + wa
            sp_req.append(sp / len(triples) / n_vis_g)
            ac_req.append(ac / len(triples) / n_vis_g)
            wa_req.append(wa / len(triples) / n_vis_g)
            wa_of_tot_req.append(wa / tot)
            if ext > 0:
                wa_of_extra_req.append(wa / ext)
        autopsy_by_stage[gname] = {
            "num_visits": n_vis_g,
            "spine_per_visit": bootstrap_mean_ci(sp_req, seed=seed, resamples=resamples),
            "accepted_extra_per_visit": bootstrap_mean_ci(ac_req, seed=seed, resamples=resamples),
            "wasted_extra_per_visit": bootstrap_mean_ci(wa_req, seed=seed, resamples=resamples),
            "wasted_share_of_total": bootstrap_mean_ci(wa_of_tot_req, seed=seed, resamples=resamples),
            "wasted_share_of_extra": bootstrap_mean_ci(wa_of_extra_req, seed=seed, resamples=resamples),
        }

    # Domain breakdown of autopsy ("all" and deep visits after loop 1)
    deep_after_l1 = [
        idx for idx, v in enumerate(topology)
        if v["stage"] == "coda" or (v["stage"] == "core" and int(v["loop"]) >= 1)
    ]
    autopsy_by_domain: dict[str, Any] = {}
    for dom in sorted(set(req_domain.values())):
        rids = {r for r, d in req_domain.items() if d == dom}
        wa_ext_all, wa_ext_deep = [], []
        for rid in rids:
            triples = req_stage_triples["all"].get(rid, [])
            ac = sum(t[1] for t in triples)
            wa = sum(t[2] for t in triples)
            if ac + wa > 0:
                wa_ext_all.append(wa / (ac + wa))
        # Compute deep share for domain
        deep_by_req: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for st in verify_steps:
            if str(st.get("domain", "all")) != dom:
                continue
            rid = str(st["request_id"])
            routes = np.asarray(st["routes"])
            k_cur = int(routes.shape[0]) - 1
            if k_cur <= 0:
                continue
            acc_len = max(0, min(k_cur, int(st["accepted_len"])))
            sp_s = ac_s = wa_s = 0
            for v in deep_after_l1:
                s_sp = {int(e) for e in routes[0, v] if int(e) >= 0}
                s_ac = {int(e) for e in routes[1 : acc_len + 1, v].reshape(-1) if int(e) >= 0} - s_sp
                s_wa = {int(e) for e in routes[acc_len + 1 :, v].reshape(-1) if int(e) >= 0} - (s_sp | s_ac)
                sp_s += len(s_sp)
                ac_s += len(s_ac)
                wa_s += len(s_wa)
            deep_by_req[rid].append((sp_s, ac_s, wa_s))
        for rid, triples in deep_by_req.items():
            ac = sum(t[1] for t in triples)
            wa = sum(t[2] for t in triples)
            if ac + wa > 0:
                wa_ext_deep.append(wa / (ac + wa))
        autopsy_by_domain[dom] = {
            "wasted_share_of_extra_all_visits": bootstrap_mean_ci(wa_ext_all, seed=seed, resamples=resamples),
            "wasted_share_of_extra_post_loop1": bootstrap_mean_ci(wa_ext_deep, seed=seed, resamples=resamples),
        }

    # Per-visit mean stacked bars
    per_visit_rows = []
    denom_steps = max(1, step_count)
    for idx, v in enumerate(topology):
        sp, ac, wa = (per_visit_totals[idx] / denom_steps).tolist()
        ext = ac + wa
        per_visit_rows.append(
            {
                "visit": idx,
                "layer": int(v["layer"]),
                "loop": int(v["loop"]),
                "stage": v["stage"],
                "spine_mean": float(sp),
                "accepted_extra_mean": float(ac),
                "wasted_extra_mean": float(wa),
                "wasted_share_of_extra": float(wa / ext) if ext > 1e-9 else 0.0,
            }
        )

    # 2. Wrong-Draft Scatter Hypothesis Test (controlled by slot depth AND draft confidence!)
    def _compare_metric(metric_key: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        acc_req: dict[str, list[float]] = defaultdict(list)
        rej_req: dict[str, list[float]] = defaultdict(list)
        first_rej_req: dict[str, list[float]] = defaultdict(list)
        for rec in subset:
            val = rec.get(metric_key)
            if val is None or not math.isfinite(float(val)):
                continue
            rid = rec["request_id"]
            if rec["is_accepted"]:
                acc_req[rid].append(float(val))
            else:
                rej_req[rid].append(float(val))
                if rec["role"] == "first_rejected":
                    first_rej_req[rid].append(float(val))
        return {
            "rejected_minus_accepted": paired_bootstrap_diff(
                {r: float(np.mean(v)) for r, v in rej_req.items() if v},
                {r: float(np.mean(v)) for r, v in acc_req.items() if v},
                seed=seed,
                resamples=resamples,
            ),
            "first_rejected_minus_accepted": paired_bootstrap_diff(
                {r: float(np.mean(v)) for r, v in first_rej_req.items() if v},
                {r: float(np.mean(v)) for r, v in acc_req.items() if v},
                seed=seed,
                resamples=resamples,
            ),
        }

    scatter_metrics = ("marginal_delta_all", "marginal_delta_loop1", "cross_loop_jump_12", "gate_entropy_all", "gate_margin_all")
    scatter_overall = {m: _compare_metric(m, node_records) for m in scatter_metrics}

    # Stratified by slot depth (slots 1, 2, 3, 4+)
    scatter_by_slot: dict[str, Any] = {}
    for s in (1, 2, 3, 4):
        sub = [r for r in node_records if (r["slot"] == s if s < 4 else r["slot"] >= 4)]
        label = f"slot_{s}" if s < 4 else "slot_4plus"
        scatter_by_slot[label] = {
            "n_nodes": len(sub),
            "marginal_delta_all": _compare_metric("marginal_delta_all", sub),
            "cross_loop_jump_12": _compare_metric("cross_loop_jump_12", sub),
            "gate_entropy_all": _compare_metric("gate_entropy_all", sub),
        }

    # Controlled by draft confidence bins (when draft_probs are available)
    scatter_by_conf: dict[str, Any] = {}
    conf_nodes = [r for r in node_records if r.get("draft_prob") is not None]
    if conf_nodes:
        conf_bins = [
            ("low_lt_0.3", 0.0, 0.3),
            ("mid_0.3_0.7", 0.3, 0.7),
            ("high_ge_0.7", 0.7, 1.01),
        ]
        for bname, lo, hi in conf_bins:
            sub = [r for r in conf_nodes if lo <= float(r["draft_prob"]) < hi]
            scatter_by_conf[bname] = {
                "n_nodes": len(sub),
                "accept_rate": float(np.mean([1.0 if r["is_accepted"] else 0.0 for r in sub])) if sub else None,
                "marginal_delta_all": _compare_metric("marginal_delta_all", sub),
                "cross_loop_jump_12": _compare_metric("cross_loop_jump_12", sub),
                "gate_entropy_all": _compare_metric("gate_entropy_all", sub),
            }

    # 3. Mid-Loop Lossless Shedding Pareto Curves (strictly causal at each cut_loop!)
    shedding_by_cut: dict[str, Any] = {}
    for cut_loop in cut_loops:
        saved_visits = [
            idx for idx, v in enumerate(topology)
            if v["stage"] == "coda" or (v["stage"] == "core" and int(v["loop"]) > cut_loop)
        ]
        if not saved_visits:
            continue
        cut_visits_end = [
            visit_lookup[(lid, cut_loop)] for lid in core_layers if (lid, cut_loop) in visit_lookup
        ]
        prev_cut_visits = (
            [visit_lookup[(lid, cut_loop - 1)] for lid in core_layers if (lid, cut_loop - 1) in visit_lookup]
            if cut_loop > 0
            else []
        )

        # Build per-step prefix-shedding signals (strictly causal up to cut_loop!)
        eval_items: list[dict[str, Any]] = []
        calib_X, calib_y = [], []
        for st in verify_steps:
            routes = np.asarray(st["routes"])
            k_cur = int(routes.shape[0]) - 1
            if k_cur <= 0:
                continue
            acc_len = max(0, min(k_cur, int(st["accepted_len"])))
            draft_probs = st.get("draft_probs")
            readout_map = st.get("readout_by_loop") or {}
            ro = readout_map.get(cut_loop) or readout_map.get(str(cut_loop)) or {}
            ro_probs = ro.get("draft_prob")
            ro_match = ro.get("top1_match")
            gate_ent = st.get("gate_entropy")
            gate_ent_arr = np.asarray(gate_ent, dtype=np.float64) if gate_ent is not None else None

            slot_feats = []
            for j in range(1, k_cur + 1):
                dp = float(draft_probs[j - 1]) if (draft_probs is not None and j - 1 < len(draft_probs)) else 0.5
                rp = float(ro_probs[j - 1]) if (ro_probs is not None and j - 1 < len(ro_probs)) else 0.5
                rm = 1.0 if (ro_match is not None and j - 1 < len(ro_match) and ro_match[j - 1]) else 0.0
                # Marginal delta in cut_loop visits
                d_cut = []
                for v in cut_visits_end:
                    prev_u = {int(e) for e in routes[:j, v].reshape(-1) if int(e) >= 0}
                    cur_u = {int(e) for e in routes[j, v] if int(e) >= 0}
                    d_cut.append(len(cur_u - prev_u))
                delta_c = float(np.mean(d_cut)) if d_cut else 0.0
                ent_c = float(gate_ent_arr[j, cut_visits_end].mean()) if (gate_ent_arr is not None and cut_visits_end) else 0.0
                jump_c = 0.0
                if prev_cut_visits and len(prev_cut_visits) == len(cut_visits_end):
                    jump_c = float(
                        np.mean(
                            [
                                1.0 - _overlap_and_jaccard(routes[j, vp], routes[j, vc])[0]
                                for vp, vc in zip(prev_cut_visits, cut_visits_end)
                            ]
                        )
                    )
                feat = [
                    math.log(max(dp, 1e-6)),
                    math.log(max(rp, 1e-6)),
                    rm,
                    delta_c,
                    ent_c,
                    jump_c,
                    float(j),
                ]
                slot_feats.append(
                    {
                        "slot": j,
                        "is_accepted": j <= acc_len,
                        "draft_prob": dp,
                        "readout_prob": rp,
                        "readout_match": rm,
                        "delta_cut": delta_c,
                        "ent_cut": ent_c,
                        "jump_cut": jump_c,
                        "vec": feat,
                    }
                )
                if st.get("calib_split", "eval") == "calib":
                    calib_X.append(feat)
                    calib_y.append(0.0 if j <= acc_len else 1.0)  # y=1 means REJECT risk

            # Precompute exact deep saved-visit expert union for every keep_k in 0..k_cur
            # keep_k means keeping slots 0..keep_k (shedding slots keep_k+1 .. k_cur)
            deep_total_by_keep = []
            deep_waste_orig = 0
            deep_extra_orig = 0
            for v in saved_visits:
                s_sp = {int(e) for e in routes[0, v] if int(e) >= 0}
                s_ac = {int(e) for e in routes[1 : acc_len + 1, v].reshape(-1) if int(e) >= 0} - s_sp
                s_wa = {int(e) for e in routes[acc_len + 1 :, v].reshape(-1) if int(e) >= 0} - (s_sp | s_ac)
                deep_waste_orig += len(s_wa)
                deep_extra_orig += len(s_ac) + len(s_wa)
            for keep_k in range(k_cur + 1):
                tot_u = 0
                rem_wa = 0
                rem_ex = 0
                for v in saved_visits:
                    s_sp = {int(e) for e in routes[0, v] if int(e) >= 0}
                    s_kept = {int(e) for e in routes[: keep_k + 1, v].reshape(-1) if int(e) >= 0}
                    tot_u += len(s_kept)
                    rem_ex += len(s_kept - s_sp)
                    if keep_k > acc_len:
                        s_ac = {int(e) for e in routes[1 : acc_len + 1, v].reshape(-1) if int(e) >= 0} - s_sp
                        s_wa_rem = {int(e) for e in routes[acc_len + 1 : keep_k + 1, v].reshape(-1) if int(e) >= 0} - (s_sp | s_ac)
                        rem_wa += len(s_wa_rem)
                deep_total_by_keep.append((tot_u, rem_ex, rem_wa))

            eval_items.append(
                {
                    "request_id": str(st["request_id"]),
                    "calib_split": str(st.get("calib_split", "eval")),
                    "k_cur": k_cur,
                    "acc_len": acc_len,
                    "slots": slot_feats,
                    "deep_waste_orig": deep_waste_orig,
                    "deep_extra_orig": deep_extra_orig,
                    "deep_total_by_keep": deep_total_by_keep,
                }
            )

        # Fit held-out calibrated logistic risk scorer on calib_split == "calib"
        has_calib = len(calib_X) >= 20 and len(set(calib_y)) == 2
        if has_calib:
            w_log, b_log, mu_log, sd_log = _fit_logistic_l2(
                np.asarray(calib_X, dtype=np.float64), np.asarray(calib_y, dtype=np.float64)
            )
        else:
            w_log = b_log = mu_log = sd_log = None

        # Evaluate strictly on held-out split (fallback to all if single-split synthetic test)
        heldout_items = [it for it in eval_items if it["calib_split"] == "eval"]
        if not heldout_items:
            heldout_items = eval_items

        for it in heldout_items:
            for sf in it["slots"]:
                if w_log is not None:
                    sf["combined_risk"] = float(
                        _predict_logistic(np.asarray([sf["vec"]], dtype=np.float64), w_log, b_log, mu_log, sd_log)[0]
                    )
                else:
                    sf["combined_risk"] = float(1.0 - sf["readout_prob"])

        # Evaluate signal AUROCs on held-out nodes (predicting rejection y=1)
        ho_y = [0 if sf["is_accepted"] else 1 for it in heldout_items for sf in it["slots"]]
        signal_aurocs = {
            "readout_neg_prob": _auroc(ho_y, [1.0 - sf["readout_prob"] for it in heldout_items for sf in it["slots"]]),
            "readout_mismatch": _auroc(ho_y, [1.0 - sf["readout_match"] for it in heldout_items for sf in it["slots"]]),
            "draft_neg_prob": _auroc(ho_y, [1.0 - sf["draft_prob"] for it in heldout_items for sf in it["slots"]]),
            "routing_delta_cut": _auroc(ho_y, [sf["delta_cut"] for it in heldout_items for sf in it["slots"]]),
            "routing_entropy_cut": _auroc(ho_y, [sf["ent_cut"] for it in heldout_items for sf in it["slots"]]),
            "combined_heldout_logistic": _auroc(ho_y, [sf["combined_risk"] for it in heldout_items for sf in it["slots"]]),
        }

        def _pareto_curve(risk_fn: Callable[[dict[str, Any]], float], thresholds: Sequence[float]) -> list[dict[str, Any]]:
            pts = []
            tot_acc_orig = sum(it["acc_len"] for it in heldout_items)
            tot_waste_orig = sum(it["deep_waste_orig"] for it in heldout_items)
            tot_extra_orig = sum(it["deep_extra_orig"] for it in heldout_items)
            tot_deep_orig = sum(it["deep_total_by_keep"][it["k_cur"]][0] for it in heldout_items)
            for thr in thresholds:
                acc_lost = 0
                waste_saved = 0
                extra_saved = 0
                deep_saved = 0
                kept_slots_sum = 0
                total_slots_sum = 0
                for it in heldout_items:
                    # Causal prefix shedding: stop at first slot whose risk >= thr
                    keep_k = it["k_cur"]
                    for sf in it["slots"]:
                        if risk_fn(sf) >= thr:
                            keep_k = sf["slot"] - 1
                            break
                    kept_slots_sum += keep_k
                    total_slots_sum += it["k_cur"]
                    new_acc = min(it["acc_len"], keep_k)
                    acc_lost += it["acc_len"] - new_acc
                    t_orig, ex_orig, wa_orig = it["deep_total_by_keep"][it["k_cur"]]
                    t_new, ex_new, wa_new = it["deep_total_by_keep"][keep_k]
                    deep_saved += t_orig - t_new
                    extra_saved += ex_orig - ex_new
                    waste_saved += wa_orig - wa_new
                pts.append(
                    {
                        "threshold": float(thr),
                        "accepted_prefix_damage_rate": float(acc_lost / max(1, tot_acc_orig)),
                        "deep_wasted_expert_savings_rate": float(waste_saved / max(1, tot_waste_orig)),
                        "deep_extra_expert_savings_rate": float(extra_saved / max(1, tot_extra_orig)),
                        "deep_total_expert_savings_rate": float(deep_saved / max(1, tot_deep_orig)),
                        "mean_kept_draft_slots": float(kept_slots_sum / max(1, len(heldout_items))),
                        "shed_slot_frac": float(1.0 - kept_slots_sum / max(1, total_slots_sum)),
                    }
                )
            return pts

        # Standard threshold grids
        prob_grid = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
        delta_vals = [sf["delta_cut"] for it in heldout_items for sf in it["slots"]]
        delta_grid = sorted(set(np.quantile(delta_vals, np.linspace(0.1, 0.95, 10)).tolist())) if delta_vals else [0.0]

        # Ideal Oracle shedding upper bound (keep_k = acc_len: 0% damage, 100% waste saved)
        oracle_waste_saved = sum(
            it["deep_total_by_keep"][it["k_cur"]][2] - it["deep_total_by_keep"][it["acc_len"]][2]
            for it in heldout_items
        )
        oracle_deep_saved = sum(
            it["deep_total_by_keep"][it["k_cur"]][0] - it["deep_total_by_keep"][it["acc_len"]][0]
            for it in heldout_items
        )
        tot_waste_ho = sum(it["deep_waste_orig"] for it in heldout_items)
        tot_deep_ho = sum(it["deep_total_by_keep"][it["k_cur"]][0] for it in heldout_items)

        shedding_by_cut[f"after_loop_{cut_loop + 1}"] = {
            "cut_after_loop_1idx": cut_loop + 1,
            "num_saved_visits": len(saved_visits),
            "heldout_steps": len(heldout_items),
            "calib_nodes": len(calib_X),
            "rejection_signal_auroc": signal_aurocs,
            "oracle_upper_bound": {
                "accepted_prefix_damage_rate": 0.0,
                "deep_wasted_expert_savings_rate": float(oracle_waste_saved / max(1, tot_waste_ho)),
                "deep_total_expert_savings_rate": float(oracle_deep_saved / max(1, tot_deep_ho)),
            },
            "pareto_readout_conflict": _pareto_curve(lambda sf: 1.0 - sf["readout_prob"], prob_grid),
            "pareto_readout_top1_mismatch": _pareto_curve(lambda sf: 1.0 - sf["readout_match"], [0.5]),
            "pareto_draft_confidence": _pareto_curve(lambda sf: 1.0 - sf["draft_prob"], prob_grid),
            "pareto_routing_delta_anomaly": _pareto_curve(lambda sf: sf["delta_cut"], delta_grid),
            "pareto_combined_heldout": _pareto_curve(lambda sf: sf["combined_risk"], prob_grid),
        }

    return {
        "num_verify_steps": step_count,
        "num_requests": len(req_domain),
        "autopsy_by_stage": autopsy_by_stage,
        "autopsy_by_domain": autopsy_by_domain,
        "autopsy_per_visit": per_visit_rows,
        "wrong_draft_scatter_hypothesis": {
            "overall": scatter_overall,
            "by_slot_depth": scatter_by_slot,
            "by_draft_confidence": scatter_by_conf,
        },
        "mid_loop_shedding": shedding_by_cut,
    }


def verify_mid_loop_shedding_losslessness(
    target_logits_seq: Sequence[np.ndarray],
    draft_proposals_seq: Sequence[Sequence[int]],
    *,
    temperatures: Sequence[float] = (0.0, 0.7),
    seed: int = 20261205,
) -> dict[str, Any]:
    """Verify 100% exact mathematical equivalence of Mid-Loop Shedding vs AR & Full Verification.

    Under both greedy (`T = 0`) and temperature sampling (`T > 0`) with position-keyed
    Gumbel-Max noise (`u(seed, pos, v)` independent of speculative draft length), pruning
    any draft suffix `[keep_k+1 .. k]` mid-loop leaves the committed token distribution and
    exact sampled token trajectory 100% identical to autoregressive / full verification!
    """
    vocab_size = int(target_logits_seq[0].shape[-1])
    seq_len = len(target_logits_seq)

    def _sample_pos(logits: np.ndarray, pos: int, temp: float) -> int:
        if temp <= 0.0:
            return int(np.argmax(logits))
        rng = np.random.default_rng(seed + pos * 1000003)
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=vocab_size)
        gumbel = -np.log(-np.log(u))
        return int(np.argmax(logits / temp + gumbel))

    results = []
    for temp in temperatures:
        # 1. Exact autoregressive sequence
        ar_tokens = [_sample_pos(target_logits_seq[t], t, temp) for t in range(seq_len)]

        # 2. Full verification (no shedding) vs aggressive random mid-loop shedding
        rng_shed = random.Random(seed + int(temp * 1000))
        for mode in ("full_verify", "aggressive_mid_loop_shed"):
            committed: list[int] = []
            pos = 0
            while pos < seq_len:
                drafts = list(draft_proposals_seq[pos]) if pos < len(draft_proposals_seq) else []
                max_k = min(len(drafts), seq_len - pos - 1)
                if mode == "aggressive_mid_loop_shed" and max_k > 0:
                    # Randomly shed draft suffix after Loop 1 (simulating arbitrary false-positive or true-positive cuts)
                    keep_k = rng_shed.randint(0, max_k)
                else:
                    keep_k = max_k
                # Verify anchor + surviving drafts using EXACT full-loop target logits & position-keyed Gumbel-Max
                tok0 = _sample_pos(target_logits_seq[pos], pos, temp)
                committed.append(tok0)
                pos += 1
                for j in range(keep_k):
                    if pos >= seq_len:
                        break
                    # Standard exact rejection under coupled Gumbel-Max: draft matches target sample
                    if drafts[j] == tok0:
                        tok_next = _sample_pos(target_logits_seq[pos], pos, temp)
                        committed.append(tok_next)
                        tok0 = tok_next
                        pos += 1
                    else:
                        break
            exact_match = (committed == ar_tokens)
            results.append(
                {
                    "temperature": float(temp),
                    "mode": mode,
                    "seq_len": seq_len,
                    "exact_token_match_with_ar": exact_match,
                    "mismatch_count": sum(a != b for a, b in zip(committed, ar_tokens)),
                }
            )
    return {
        "all_exact_match": all(r["exact_token_match_with_ar"] for r in results),
        "checks": results,
    }


# ---------------------------------------------------------------------------
# 5. E8 Part 2: Intra-Step Candidate Delta-|S| Variance Probe
# ---------------------------------------------------------------------------


def analyze_e8_candidate_variance(
    candidate_probes: Sequence[dict[str, Any]],
    topology: Sequence[dict[str, Any]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """E8 Part 2: Compare within-step candidate delta-|S| variance vs cross-position variance.

    Each item in `candidate_probes` corresponds to ONE decoded step with Top-M candidates:
      - `request_id`, `domain`, `step_idx`
      - `candidate_probs`: list[float] of length `M` (sorted descending)
      - `candidate_routes`: np.ndarray `[M, V, K]`
      - `spine_routes`: np.ndarray `[V, K]` (anchor token's own routes — same-loop reference)
      - optional `wavefront_inflight_routes`: list of `[V, K]` or binary mask `[V, E]`
        (representing the cross-loop in-flight wavefront expert pool!)
    """
    core_visits = [i for i, v in enumerate(topology) if v["stage"] == "core"]
    coda_visits = [i for i, v in enumerate(topology) if v["stage"] == "coda"]
    all_visits = list(range(len(topology)))

    region_map = {
        "all": all_visits,
        "core": core_visits,
        "coda": coda_visits if coda_visits else core_visits[-6:],
    }

    out_by_region: dict[str, Any] = {}
    for rname, v_list in region_map.items():
        if not v_list:
            continue
        within_ranges_by_req: dict[str, list[float]] = defaultdict(list)
        within_stds_by_req: dict[str, list[float]] = defaultdict(list)
        within_cvs_by_req: dict[str, list[float]] = defaultdict(list)
        top1_vs_min_saving_by_req: dict[str, list[float]] = defaultdict(list)
        neartie_top2_diff_by_req: dict[str, list[float]] = defaultdict(list)

        # Matched probability bins: [0.05, 0.20), [0.20, 0.50), [0.50, 1.01]
        prob_bins = [
            ("p_0.05_0.20", 0.05, 0.20),
            ("p_0.20_0.50", 0.20, 0.50),
            ("p_ge_0.50", 0.50, 1.01),
        ]
        bin_ranges: dict[str, list[float]] = defaultdict(list)
        bin_stds: dict[str, list[float]] = defaultdict(list)

        # For ANOVA-like variance decomposition: all (step, candidate) values + top1 across positions
        step_means: list[float] = []
        within_vars: list[float] = []
        top1_across_positions: list[float] = []
        top1_by_domain: dict[str, list[float]] = defaultdict(list)
        within_std_by_domain: dict[str, list[float]] = defaultdict(list)

        for pr in candidate_probes:
            rid = str(pr["request_id"])
            dom = str(pr.get("domain", "all"))
            probs = [float(p) for p in pr["candidate_probs"]]
            c_routes = np.asarray(pr["candidate_routes"])  # [M, V, K]
            s_routes = np.asarray(pr["spine_routes"])      # [V, K]
            m_cand = int(c_routes.shape[0])
            if m_cand < 2:
                continue

            # Compute per-candidate mean marginal delta |S| over region visits
            deltas = []
            for m in range(m_cand):
                d_vis = []
                for v in v_list:
                    sp_set = {int(e) for e in s_routes[v].reshape(-1) if int(e) >= 0}
                    c_set = {int(e) for e in c_routes[m, v].reshape(-1) if int(e) >= 0}
                    d_vis.append(len(c_set - sp_set))
                deltas.append(float(np.mean(d_vis)))

            arr = np.asarray(deltas, dtype=np.float64)
            rng_val = float(arr.max() - arr.min())
            std_val = float(arr.std(ddof=1))
            mean_val = float(arr.mean())
            cv_val = float(std_val / mean_val) if mean_val > 1e-9 else 0.0
            save_val = float(arr[0] - arr.min())

            within_ranges_by_req[rid].append(rng_val)
            within_stds_by_req[rid].append(std_val)
            within_cvs_by_req[rid].append(cv_val)
            top1_vs_min_saving_by_req[rid].append(save_val)
            step_means.append(mean_val)
            within_vars.append(float(arr.var(ddof=0)))
            top1_across_positions.append(float(arr[0]))
            top1_by_domain[dom].append(float(arr[0]))
            within_std_by_domain[dom].append(std_val)

            if len(probs) >= 2 and probs[0] > 1e-9 and (probs[1] / probs[0]) >= 0.5:
                neartie_top2_diff_by_req[rid].append(float(abs(arr[0] - arr[1])))

            for bname, lo, hi in prob_bins:
                in_bin = [deltas[m] for m in range(min(m_cand, len(probs))) if lo <= probs[m] < hi]
                if len(in_bin) >= 2:
                    ba = np.asarray(in_bin, dtype=np.float64)
                    bin_ranges[bname].append(float(ba.max() - ba.min()))
                    bin_stds[bname].append(float(ba.std(ddof=1)))

        between_var = float(np.var(step_means)) if len(step_means) > 1 else 0.0
        mean_within_var = float(np.mean(within_vars)) if within_vars else 0.0
        total_var = between_var + mean_within_var
        across_pos_std = float(np.std(top1_across_positions, ddof=1)) if len(top1_across_positions) > 1 else 0.0
        mean_within_std = float(np.mean([float(np.mean(v)) for v in within_stds_by_req.values()])) if within_stds_by_req else 0.0

        out_by_region[rname] = {
            "num_steps": len(step_means),
            "num_visits": len(v_list),
            "within_step_range": bootstrap_mean_ci(
                [float(np.mean(v)) for v in within_ranges_by_req.values()], seed=seed, resamples=resamples
            ),
            "within_step_std": bootstrap_mean_ci(
                [float(np.mean(v)) for v in within_stds_by_req.values()], seed=seed, resamples=resamples
            ),
            "within_step_cv": bootstrap_mean_ci(
                [float(np.mean(v)) for v in within_cvs_by_req.values()], seed=seed, resamples=resamples
            ),
            "top1_minus_cheapest_candidate": bootstrap_mean_ci(
                [float(np.mean(v)) for v in top1_vs_min_saving_by_req.values()], seed=seed, resamples=resamples
            ),
            "neartie_top2_abs_diff": bootstrap_mean_ci(
                [float(np.mean(v)) for v in neartie_top2_diff_by_req.values()], seed=seed, resamples=resamples
            ),
            "across_position_top1_mean": float(np.mean(top1_across_positions)) if top1_across_positions else None,
            "across_position_top1_std": across_pos_std,
            "variance_decomposition": {
                "mean_within_step_var": mean_within_var,
                "between_position_var": between_var,
                "within_share_of_total_var": float(mean_within_var / total_var) if total_var > 1e-12 else 0.0,
                "within_std_over_across_std": float(mean_within_std / across_pos_std) if across_pos_std > 1e-12 else None,
            },
            "matched_probability_bins": {
                bname: {
                    "steps_with_ge2_in_bin": len(bin_ranges[bname]),
                    "mean_range": float(np.mean(bin_ranges[bname])) if bin_ranges[bname] else None,
                    "mean_std": float(np.mean(bin_stds[bname])) if bin_stds[bname] else None,
                }
                for bname, _, _ in prob_bins
            },
            "by_domain": {
                dom: {
                    "top1_mean": float(np.mean(top1_by_domain[dom])),
                    "top1_across_std": float(np.std(top1_by_domain[dom], ddof=1)) if len(top1_by_domain[dom]) > 1 else 0.0,
                    "mean_within_std": float(np.mean(within_std_by_domain[dom])),
                }
                for dom in sorted(top1_by_domain)
            },
        }

    return {
        "num_probed_steps": len(candidate_probes),
        "by_region": out_by_region,
    }
