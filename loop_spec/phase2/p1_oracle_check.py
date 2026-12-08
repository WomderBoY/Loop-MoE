"""P1 offline routing-oracle ceilings on saved, trusted Phase 1 artifacts."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np

from ..cli import report, write
from ..config import PROFILES, topology
from ..phase1.stats import HardwareCostModel
from .p1_predictors import RoutingPredictors


WIDTHS = (2, 3, 4)
WARM_MULTIPLIERS = (1.0, 1.5, 2.0, 2.5)
WARM = "warm_microbench_us"
COLD = "cold_hbm_and_e1_calibrated_us"


@dataclass
class Trace:
    request_id: str
    domain: str
    split: str
    generated: np.ndarray
    committed: np.ndarray
    steps: dict


@dataclass
class Probe:
    trace: Trace
    cursor: int
    step_idx: int
    ids: np.ndarray
    probs: np.ndarray
    routes: np.ndarray  # anchor followed by the eight candidates
    hits: np.ndarray
    continuation: int
    top1_matches_original: bool


@dataclass
class Acceptance:
    hit: np.ndarray
    exact_tokens: np.ndarray
    expected_hit: np.ndarray
    expected_tokens: np.ndarray


def _check_routes(routes, n_visits, profile):
    shape = (n_visits, profile["k"])
    if (routes.ndim < 2 or routes.shape[-2:] != shape
            or routes.dtype.kind not in "iu"
            or np.any(routes < 0) or np.any(routes >= profile["experts"])):
        raise ValueError(f"Invalid expert routes, expected integer [..., {shape[0]}, {shape[1]}]")
    return routes


def trace_from_payload(payload, model):
    """Map verify step IDs to their anchor offsets and validate accepted prefixes."""
    rid = str(payload["request_id"])
    if payload.get("model", model) != model:
        raise ValueError(f"{rid}: expected a {model} trace")
    generated = np.asarray(payload["generated_token_ids"])
    profile = PROFILES[model]
    n_visits = len(topology(model))
    committed = _check_routes(np.asarray(payload["committed_routes"]), n_visits, profile)
    steps = {}
    cursor = 0
    for step in payload["verify_steps"]:
        idx = int(step["step_idx"])
        draft = np.asarray(step["draft_tokens"])
        accepted = int(step["accepted_len"])
        if (steps and idx <= max(steps)) or not 0 <= accepted <= len(draft):
            raise ValueError(f"{rid}/{idx}: invalid verification order or accepted length")
        routes = _check_routes(np.asarray(step["routes"]), n_visits, profile)
        if routes.ndim != 3 or routes.shape[0] < accepted + 1:
            raise ValueError(f"{rid}/{idx}: missing accepted route rows")
        end = min(len(generated), cursor + 1 + accepted)
        observed = generated[cursor + 1:end]
        if not np.array_equal(observed, draft[:len(observed)]):
            raise ValueError(f"{rid}/{idx}: generated tokens disagree with the accepted draft prefix")
        target = int(generated[cursor + 1]) if cursor + 1 < len(generated) else None
        if target is None and accepted:
            target = int(draft[0])
        if target is not None and len(draft) and bool(target == draft[0]) != bool(accepted):
            raise ValueError(f"{rid}/{idx}: slot-1 target disagrees with acceptance")
        steps[idx] = (cursor, target, accepted, int(draft[0]) if len(draft) else None, routes)
        cursor += 1 + accepted
    # At a generation cap, the last bonus token may have no committed routing
    # row and a native verify step may include routes past the returned sequence.
    return Trace(rid, str(payload["domain"]), str(payload.get("calib_split", "")),
                 generated, committed[:len(generated)], steps)


def split_requests(traces, seed):
    """Keep the saved request split where possible and balance it per model."""
    def order(trace):
        digest = sha256(f"{seed}:{trace.request_id}".encode()).digest()
        return trace.split != "calib", digest
    if len(traces) < 2:
        raise ValueError("At least two requests are required for a held-out split")
    for i, trace in enumerate(sorted(traces.values(), key=order)):
        trace.split = "calib" if i < len(traces) // 2 else "eval"


def join_probes(payloads, traces, model):
    profile, n_visits = PROFILES[model], len(topology(model))
    joined, seen = [], set()
    censored = 0
    anchor_recalls = []
    for row in payloads:
        rid, idx = str(row["request_id"]), int(row["step_idx"])
        if (rid, idx) in seen or rid not in traces or idx not in traces[rid].steps:
            raise ValueError(f"Duplicate or unjoined {model} probe {rid}/{idx}")
        seen.add((rid, idx))
        trace = traces[rid]
        if row["domain"] != trace.domain:
            raise ValueError(f"{rid}/{idx}: probe and trace domain mismatch")
        cursor, target, accepted, draft, verify_routes = trace.steps[idx]
        ids = np.asarray(row["candidate_ids"])
        probs = np.asarray(row["candidate_probs"], dtype=float)
        if (ids.shape != (8,) or ids.dtype.kind not in "iu" or len(set(ids)) != 8
                or probs.shape != (8,) or not np.isfinite(probs).all()
                or (probs < 0).any() or (np.diff(probs) > 1e-7).any()
                or probs.sum() > 1.000001):
            raise ValueError(f"{rid}/{idx}: invalid sorted top-8 candidates")
        routes = np.concatenate([np.asarray(row["spine_routes"])[None],
                                 np.asarray(row["candidate_routes"])])
        _check_routes(routes, n_visits, profile)
        if routes.shape != (9, n_visits, profile["k"]):
            raise ValueError(f"{rid}/{idx}: expected one anchor and eight routes")
        anchor_recalls.append(float((expert_mask(routes[0], profile["experts"])
                                     & expert_mask(verify_routes[0], profile["experts"])).sum()
                                    / (n_visits * profile["k"])))
        if target is None or cursor >= len(trace.generated):
            censored += 1
            continue
        hits = ids == target
        joined.append(Probe(trace, cursor, idx, ids, probs, routes, hits,
                            accepted if ids[0] == draft else int(hits[0]),
                            bool(ids[0] == draft)))
    if not joined:
        raise ValueError(f"No scorable {model} probes")
    return joined, {
        "joined_probes": len(seen), "scorable_probes": len(joined),
        "censored_slot1_targets": censored,
        "top1_matches_original_draft_steps": sum(p.top1_matches_original for p in joined),
        "mean_probe_trace_anchor_expert_recall": float(np.mean(anchor_recalls)),
    }


def expert_mask(routes, experts):
    return np.eye(experts, dtype=bool)[routes].any(axis=-2)


def single_deltas(masks):
    return (masks[1:] & ~masks[0]).sum(axis=-1)


def tree_deltas(masks, subsets):
    # OR across branches at each visit before subtracting the fixed anchor.
    return (masks[1:][subsets].any(axis=1) & ~masks[0]).sum(axis=-1)


def _region_indices(visits):
    return {"all": np.arange(len(visits)), **{
        region: np.array([i for i, v in enumerate(visits) if v["stage"] == region], dtype=int)
        for region in ("prelude", "core", "coda")
    }}


def _layer_values(hardware, visits):
    sizes = {int(k): float(v) for k, v in hardware["bytes_per_expert_by_layer"].items()}
    measured = {int(k): float(v) for k, v in hardware["layer_slope_us_at_t8"].items()}
    if not measured:
        raise ValueError("Hardware artifact has no warm expert slopes")
    # Fill unbenchmarked layers using the average of measured layers with the
    # same expert size. Inkling's heavy Coda therefore keeps its own slope.
    layers = [v["layer"] for v in visits]
    slopes = [measured[layer] if layer in measured else np.mean([
        slope for sampled, slope in measured.items() if sizes[sampled] == sizes[layer]
    ]) for layer in layers]
    slopes, sizes = np.asarray(slopes), np.array([sizes[layer] for layer in layers])
    if not np.all(np.isfinite(slopes) & (slopes > 0)) or not np.all(sizes > 0):
        raise ValueError("Hardware artifact has invalid/missing expert bytes or slopes")
    return slopes, sizes


def _prefix_unions(calibration, experts):
    """Paired k=1..7 prefixes of the same k=7 verification blocks."""
    blocks = [routes for t in calibration for _, _, _, _, routes in t.steps.values()
              if len(routes) == 8]
    if not blocks:
        raise ValueError("Inkling calibration needs full k=7 verification blocks")
    sums = np.zeros((7, blocks[0].shape[1]))
    for routes in blocks:
        masks = expert_mask(routes, experts)
        unions = np.logical_or.accumulate(masks, axis=0)
        sums += (unions[1:] & ~masks[0]).sum(axis=-1)
    return sums / len(blocks), len(blocks)


def inkling_calibration(e1, prefix_extras, sizes):
    telemetry = {k: e1["modes"][f"dspark_k{k}"]["accept_summary"] for k in (1, 2, 4, 7)}
    verify = {k: 1000 * telemetry[k]["mean_verify_ms"] for k in telemetry}
    total = {k: 1000 * telemetry[k]["mean_step_total_ms"] for k in telemetry}
    byte_weights = sizes / sizes[0]
    weighted_extras = prefix_extras @ byte_weights
    verify_delta = verify[7] - verify[1]
    expert_delta = weighted_extras[6] - weighted_extras[0]
    if verify_delta <= 0 or expert_delta <= 0:
        raise ValueError("E1 marginal calibration needs positive verify and union deltas")
    slope = verify_delta / expert_delta
    return {
        "ar_ms_per_token": e1["ar_tpot_ms_overall"],
        "verify_us_by_k": verify, "total_us_by_k": total,
        "draft_us_by_k": {k: 1000 * telemetry[k]["mean_draft_ms"] for k in telemetry},
        "mean_weighted_extra_experts_by_k": dict(enumerate(weighted_extras.tolist(), 1)),
        "verify_k7_minus_k1_us": verify_delta,
        "weighted_extra_experts_k7_minus_k1": float(expert_delta),
        "e1_us_per_light_expert": float(slope),
        "effective_bytes_per_us": float(sizes[0] / slope),
    }


def _inkling_base(e1, prefix_extras, slopes):
    totals = e1["total_us_by_k"]
    # Chain holds the non-slot-1 work fixed at the measured k=7 regime.
    # Tree fixed cost is anchored at matched token count, with k=3 interpolated.
    fixed = {"chain": float(totals[7] - prefix_extras[0] @ slopes)}
    for width in WIDTHS:
        total = np.interp(width, sorted(totals), [totals[k] for k in sorted(totals)])
        fixed[width] = float(total - prefix_extras[width - 1] @ slopes)
    return fixed


def _ifm_base(hardware, visits, top_k):
    hw = HardwareCostModel(
        moe_points=hardware["moe_points"],
        non_moe_us_by_stage=hardware["non_moe_us_by_stage"],
        bytes_per_expert_by_layer=hardware["bytes_per_expert_by_layer"],
        draft_overhead_us_per_step=hardware["draft_overhead_us_per_step"],
    )
    fixed = {
        w: hw.draft_overhead_us_per_step + sum(
            hw.non_moe_us(v["stage"], w + 1) + hw.moe_us(v["layer"], w + 1, top_k)
            for v in visits
        ) for w in (7, *WIDTHS)
    }
    fixed["chain"] = fixed.pop(7)
    return fixed


def _acceptance_calibration(probes):
    calib = [p for p in probes if p.trace.split == "calib"]
    if not calib:
        raise ValueError("At least one calibration probe is required")
    masses, truth = [], []
    for probe in calib:
        top1, other = probe.probs[0], probe.probs[1:].sum()
        masses.append((top1, other, max(0.0, 1 - top1 - other)))
        truth.append((probe.hits[0], probe.hits[1:].any(), not probe.hits.any()))
    # Group prior correction for Top-1, remaining Top-8 and missed mass. One
    # pseudo-observation per group prevents zero scales on the small split.
    scales = (np.sum(truth, axis=0) + 1) / (np.sum(masses, axis=0) + 1)
    hits = [p.continuation for p in calib if p.hits[0] and p.top1_matches_original]
    return {
        "group_scales": scales.tolist(), "top1_chain_tokens_given_hit": float(np.mean(hits)) if hits else 1.0,
        "calibration_probes": len(calib), "top1_continuation_samples": len(hits),
    }


def _calibrated_probs(probs, scales):
    residual = np.maximum(0.0, 1.0 - probs.sum(axis=1))
    scaled = probs * np.asarray([scales[0]] + [scales[1]] * 7)
    return scaled / (scaled.sum(axis=1) + residual * scales[2])[:, None]


def _chain_choices(probs, cost):
    rows = np.arange(len(probs))
    policies = {"baseline_top1": np.zeros(len(probs), dtype=int)}
    for delta in (0.05, 0.10, 0.20):
        policies[f"oracle_neartie_top2_{delta:.2f}"] = np.where(
            probs[:, 0] - probs[:, 1] <= delta + 1e-12, cost[:, :2].argmin(axis=1), 0,
        )
    policies["oracle_ev_top8"] = ((1 + probs) / cost).argmax(axis=1)
    policies["oracle_cheapest_top8"] = cost.argmin(axis=1)
    return {name: (rows, chosen) for name, chosen in policies.items()}


class RequestBootstrap:
    """Paired bootstrap that keeps every sampled request's steps together."""

    def __init__(self, request_ids, seed, resamples):
        requests, self.index = np.unique(request_ids, return_inverse=True)
        self.n = len(requests)
        if not self.n or resamples < 1:
            raise ValueError("Bootstrap requires requests and at least one resample")
        self.draws = np.random.default_rng(seed).integers(0, self.n, (resamples, self.n))

    def compare(self, before, after, tokens_before, tokens_after):
        base_tpot = before.sum() / tokens_before.sum()
        new_tpot = after.sum() / tokens_after.sum()
        totals = [np.bincount(self.index, weights=x)[self.draws].sum(axis=1)
                  for x in (before, after, tokens_before, tokens_after)]
        draws = 100 * (1 - (totals[1] / totals[3]) / (totals[0] / totals[2]))
        return {
            "ms_per_token_before": float(base_tpot / 1000), "ms_per_token_after": float(new_tpot / 1000),
            "net_wall_clock_gain_pct": float(100 * (1 - new_tpot / base_tpot)),
            "ci95": {
                "low": float(np.quantile(draws, .025)), "high": float(np.quantile(draws, .975)),
                "resamples": len(draws), "requests": self.n, "unit": "request",
            },
            "max_allowable_predictor_latency_us": float(max(0, base_tpot * tokens_after.mean() - after.mean())),
            "break_even_predictor_latency_us_signed": float(base_tpot * tokens_after.mean() - after.mean()),
        }


def _metric_pair(bootstrap, before_cost, after_cost, before, after, eval_mask):
    expected = bootstrap["eval"].compare(
        before_cost[eval_mask], after_cost[eval_mask],
        before.expected_tokens[eval_mask], after.expected_tokens[eval_mask],
    )
    return {
        "exact": bootstrap["all"].compare(before_cost, after_cost, before.exact_tokens, after.exact_tokens),
        "heldout_exact": bootstrap["eval"].compare(
            before_cost[eval_mask], after_cost[eval_mask],
            before.exact_tokens[eval_mask], after.exact_tokens[eval_mask],
        ),
        "calibrated_expected_heldout": expected,
        "exact_slot1_acceptance": float(after.hit.mean()),
        "heldout_exact_slot1_acceptance": float(after.hit[eval_mask].mean()),
        "heldout_calibrated_expected_slot1_acceptance": float(after.expected_hit[eval_mask].mean()),
        "mean_us_saved_per_step": float(np.mean(before_cost - after_cost)),
    }


def _chain_analysis(probs, calibrated, hits, continuation, deltas, slopes, base, regions,
                    bootstrap, eval_mask):
    weighted = deltas @ slopes
    cost = base + weighted
    accepted = hits.astype(float)
    accepted[:, 0] = continuation.exact
    expected = calibrated.copy()
    expected[:, 0] *= continuation.expected_given_hit
    choices = _chain_choices(probs, cost)
    baseline = choices["baseline_top1"]
    def selection(pick):
        return Acceptance(hits[pick], 1 + accepted[pick], calibrated[pick], 1 + expected[pick])

    baseline_acceptance = selection(baseline)
    results = {}
    for name, pick in choices.items():
        res = _metric_pair(
            bootstrap, cost[baseline], cost[pick], baseline_acceptance, selection(pick), eval_mask,
        )
        res.update({
            "swapped_steps": int(np.count_nonzero(pick[1])),
            "mean_exact_accepted_draft_tokens": float(accepted[pick].mean()),
            "mean_calibrated_accepted_draft_tokens_heldout": float(expected[pick][eval_mask].mean()),
            "mean_delta_cost_us": {
                region: float((deltas[pick][:, idx] @ slopes[idx]).mean()) for region, idx in regions.items()
            },
            "mean_us_saved_per_step_by_region": {
                region: float(((deltas[baseline][:, idx] - deltas[pick][:, idx]) @ slopes[idx]).mean())
                for region, idx in regions.items()
            },
        })
        results[name] = res
    return results


@dataclass
class Continuation:
    exact: np.ndarray
    expected_given_hit: float


@dataclass
class Trees:
    subsets: np.ndarray
    deltas: np.ndarray
    probability: np.ndarray
    calibrated_probability: np.ndarray
    hits: np.ndarray
    baseline_idx: np.ndarray


def _trees(masks, probs, calibrated, hits, width):
    subsets = np.array(list(combinations(range(8), width)))
    return Trees(
        subsets,
        np.stack([tree_deltas(m, subsets) for m in masks]),
        probs[:, subsets].sum(axis=-1),
        calibrated[:, subsets].sum(axis=-1),
        hits[:, subsets].any(axis=-1),
        np.zeros(len(masks), dtype=int),  # (0, ..., W-1), first lexicographic subset
    )


def _tree_choices(trees, costs):
    return ((1 + trees.probability) / costs).argmax(axis=1)


def _tree_analysis(trees, slopes, base, regions, anchor_counts, bootstrap, eval_mask):
    rows = np.arange(len(trees.deltas))
    costs = base + trees.deltas @ slopes
    before = rows, trees.baseline_idx
    after = rows, _tree_choices(trees, costs)
    def selection(pick):
        hit = trees.hits[pick]
        expected_hit = trees.calibrated_probability[pick]
        return Acceptance(hit, 1 + hit, expected_hit, 1 + expected_hit)

    baseline_acceptance = selection(before)
    results = {}
    for name, pick in (("baseline_topW_prob", before), ("oracle_cost_aware_tree", after)):
        res = _metric_pair(
            bootstrap, costs[before], costs[pick], baseline_acceptance, selection(pick), eval_mask,
        )
        res["changed_subsets"] = int(np.count_nonzero(pick[1] != before[1]))
        res["visit_union"] = {}
        for region, idx in regions.items():
            baseline_extras = float(trees.deltas[before][:, idx].sum(axis=1).mean())
            chosen_extras = float(trees.deltas[pick][:, idx].sum(axis=1).mean())
            baseline_union = float(anchor_counts[:, idx].sum(axis=1).mean()) + baseline_extras
            res["visit_union"][region] = {
                "mean_marginal_experts_before": baseline_extras,
                "mean_marginal_experts_after": chosen_extras,
                "mean_union_expert_reduction": baseline_extras - chosen_extras,
                "union_expert_reduction_pct": (
                    100 * (baseline_extras - chosen_extras) / baseline_union if baseline_union else None
                ),
                "mean_us_saved": float(
                    ((trees.deltas[before][:, idx] - trees.deltas[pick][:, idx]) @ slopes[idx]).mean()
                ),
            }
        results[name] = res
    return results


def _rank(values):
    """Average ranks for ties, along the candidate axis."""
    less = (values[:, :, None] > values[:, None, :]).sum(axis=-1)
    ties = (values[:, :, None] == values[:, None, :]).sum(axis=-1)
    return less + (ties + 1) / 2


def ranking_metrics(actual, predicted):
    a, p = _rank(actual), _rank(predicted)
    a -= a.mean(axis=1, keepdims=True)
    p -= p.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(p, axis=1)
    valid = denom > 0
    rho = (a[valid] * p[valid]).sum(axis=1) / denom[valid]
    cheapest = actual == actual.min(axis=1, keepdims=True)
    chosen = predicted.argmin(axis=1)
    ties = predicted == predicted.min(axis=1, keepdims=True)
    return {
        "mae": float(np.abs(actual - predicted).mean()),
        "within_step_spearman_rho": float(rho.mean()) if len(rho) else None,
        "spearman_defined_steps": int(valid.sum()),
        "cheapest_candidate_top1_accuracy": float(cheapest[np.arange(len(chosen)), chosen].mean()),
        "cheapest_candidate_tie_averaged_accuracy": float(((ties & cheapest).sum(axis=1) / ties.sum(axis=1)).mean()),
    }


def _e3_analysis(probes, calibration, visits, profile, masks, trees, slopes, base, regions,
                 eval_mask, eval_bootstrap):
    # The current anchor has not been routed before entry. Only earlier
    # committed token routes and the anchor/candidate IDs are available then.
    eval_probes = [p for p in probes if p.trace.split == "eval"]
    predictor = RoutingPredictors(calibration, visits, profile["experts"], profile["k"])
    actual_routes = np.stack([p.routes for p in eval_probes])
    predicted = {}
    for probe in eval_probes:
        previous = probe.trace.committed[probe.cursor - 1] if probe.cursor else None
        ids = np.concatenate([[probe.trace.generated[probe.cursor]], probe.ids])
        for name, routes in predictor.predict_all(ids, previous, probe.routes[:, predictor.shallow]).items():
            predicted.setdefault(name, []).append(routes)

    results = {}
    actual_masks = masks[eval_mask]
    actual_deltas = np.stack([single_deltas(m) for m in actual_masks])
    deep = np.arange(predictor.shallow[-1] + 1, len(visits))
    eval_regions = {**regions, "after_loop1": deep, "deep_core": np.intersect1d(regions["core"], deep)}
    for name, routes in predicted.items():
        candidate_routes = np.asarray(routes)[:, 1:]
        candidate_matches = (candidate_routes[..., None] == actual_routes[:, 1:, :, None, :]).any(axis=-1)
        predicted_masks = expert_mask(np.asarray(routes), profile["experts"])
        deltas = np.stack([single_deltas(m) for m in predicted_masks])
        result = {
            "delta_experts_per_visit": {
                region: ranking_metrics(actual_deltas[..., idx].mean(axis=-1), deltas[..., idx].mean(axis=-1))
                for region, idx in eval_regions.items()
            },
            "e1_calibrated_marginal_us": ranking_metrics(actual_deltas @ slopes, deltas @ slopes),
            "l17_deep_loop_expert_recall": float(candidate_matches[:, :, predictor.l17].mean()),
            "l17_expert_recall_by_destination_loop": {
                visits[i]["loop"] + 1: float(candidate_matches[:, :, i].mean()) for i in predictor.l17
            },
            "coda_expert_recall_l18_to_l23": {
                visits[i]["layer"]: float(candidate_matches[:, :, i].mean()) for i in predictor.coda
            },
            "tree_gain_recovery": {},
        }
        for width, candidates in trees.items():
            # Select using predicted union cost, then charge the actual union
            # and score actual hits, exactly as for the paired oracle.
            pred_cost = base[width] + np.stack([
                tree_deltas(m, candidates.subsets) for m in predicted_masks
            ]) @ slopes
            actual_cost = base[width] + candidates.deltas[eval_mask] @ slopes
            probability = candidates.probability[eval_mask]
            hits = candidates.hits[eval_mask]
            rows = np.arange(len(hits))
            original = rows, candidates.baseline_idx[eval_mask]
            perfect = rows, ((1 + probability) / actual_cost).argmax(axis=1)
            chosen = rows, ((1 + probability) / pred_cost).argmax(axis=1)
            exact = eval_bootstrap.compare(actual_cost[original], actual_cost[chosen],
                                           1 + hits[original], 1 + hits[chosen])
            oracle = eval_bootstrap.compare(actual_cost[original], actual_cost[perfect],
                                            1 + hits[original], 1 + hits[perfect])
            result["tree_gain_recovery"][str(width)] = {
                "predicted_policy": exact, "oracle_policy": oracle,
                "fraction_recovered": (
                    exact["net_wall_clock_gain_pct"] / oracle["net_wall_clock_gain_pct"]
                    if oracle["ci95"]["low"] > 0 else None
                ),
            }
        results[name] = result

    true_l17 = actual_routes[:, 1:, predictor.l17, :]
    missed_by_copy = ~(true_l17[..., None] == np.asarray(
        predicted["loop1_direct_copy"]
    )[:, 1:, predictor.l17, None, :]).any(axis=-1)
    found_by_transition = (true_l17[..., None] == np.asarray(
        predicted["loop1_transition_matrix"]
    )[:, 1:, predictor.l17, None, :]).any(axis=-1)
    return {
        "eval_steps": len(eval_probes),
        "fit_calib_requests": len(calibration),
        "predictors": results,
        "l17_flip_correction": {
            "deep_experts_missed_by_direct_copy": int(missed_by_copy.sum()),
            "recovered_by_transition": int((missed_by_copy & found_by_transition).sum()),
            "fraction_recovered": float(found_by_transition[missed_by_copy].mean()) if missed_by_copy.any() else None,
        },
        "protocol": {
        "pre_entry": "Anchor and candidate IDs plus the last routed committed token before the anchor. All predictors share the combined anchor estimate for their decision stage.",
            "after_loop1": "Oracle-observed Prelude and Loop-1 routes for all eight candidates and anchor. No deeper eval route is an input. Selection is an offline benchmark before charging the cost of probing eight shallow branches.",
            "direct_copy_coda": "Pre-entry combined fallback. Coda has no homologous Loop-1 layer.",
            "coda_transition": "Predict each Coda visit from the same token's Loop-1 physical L17.",
            "recovery_is_reported_when": "Eval oracle CI lower bound is positive.",
        },
    }


def _model_arrays(model, probes, seed, resamples):
    probs = np.stack([p.probs for p in probes])
    hits = np.stack([p.hits for p in probes])
    masks = expert_mask(np.stack([p.routes for p in probes]), PROFILES[model]["experts"])
    eval_mask = np.asarray([p.trace.split == "eval" for p in probes])
    ids = np.asarray([p.trace.request_id for p in probes])
    bootstrap = {"all": RequestBootstrap(ids, seed, resamples),
                 "eval": RequestBootstrap(ids[eval_mask], seed, resamples)}
    accept_fit = _acceptance_calibration(probes)
    calibrated = _calibrated_probs(probs, accept_fit["group_scales"])
    continuation = Continuation(np.asarray([p.continuation for p in probes]),
                                accept_fit["top1_chain_tokens_given_hit"])
    return probs, hits, masks, calibrated, continuation, eval_mask, bootstrap, accept_fit


def _candidate_rows(probes, deltas, warm, cold, regions):
    by_region = {
        region: {
            "delta_experts": deltas[..., idx].sum(axis=-1),
            WARM: deltas[..., idx] @ warm[idx],
            COLD: deltas[..., idx] @ cold[idx],
        } for region, idx in regions.items()
    }
    return [{
        "request_id": p.trace.request_id, "step_idx": p.step_idx, "split": p.trace.split,
        "candidate_ids": p.ids.tolist(), "candidate_probs": p.probs.tolist(),
        "slot1_hit": p.hits.tolist(),
        "by_region": {
            region: {name: values[i].tolist() for name, values in quantities.items()}
            for region, quantities in by_region.items()
        },
    } for i, p in enumerate(probes)]


def _load_model_inputs(spec, model, seed):
    import torch

    trace_dir = Path(os.path.expandvars(spec["trace_dir"])).expanduser()
    traces = {}
    for path in sorted(trace_dir.glob("*.pt")):
        trace = trace_from_payload(torch.load(path, map_location="cpu", weights_only=False), model)
        if trace.request_id in traces:
            raise ValueError(f"Duplicate {model} request {trace.request_id} in {trace_dir}")
        traces[trace.request_id] = trace
    if len(traces) != spec["expected_requests"]:
        raise ValueError(f"{model}: expected {spec['expected_requests']} traces at {trace_dir}, got {len(traces)}")
    split_requests(traces, seed)
    probe_path = Path(os.path.expandvars(spec["probes"])).expanduser()
    payloads = torch.load(probe_path, map_location="cpu", weights_only=False)
    if len(payloads) != spec["expected_probes"]:
        raise ValueError(f"{model}: expected {spec['expected_probes']} probes at {probe_path}, got {len(payloads)}")
    probes, diagnostics = join_probes(payloads, traces, model)
    diagnostics["request_ids_by_split"] = {
        split: sorted(t.request_id for t in traces.values() if t.split == split)
        for split in ("calib", "eval")
    }
    diagnostics["probed_steps_by_split"] = {
        split: sum(p.trace.split == split for p in probes) for split in ("calib", "eval")
    }
    return traces, probes, _read_json(spec["hardware"]), diagnostics


def _read_json(path):
    return json.loads(Path(os.path.expandvars(path)).expanduser().read_text())


def go_nogo(chain_gain, tree_gain):
    if chain_gain >= 3.0:
        return "GO"
    return "KEEP_TREE_ONLY" if tree_gain >= 5.0 else "CLOSE_INTRA_STEP_SELECTION"


def run_phase2_p1_oracle(cfg, out_dir):
    spec = cfg["phase2_p1"]
    seed, resamples = cfg["seed"], spec.get("bootstrap_resamples", 1500)
    models = ("inkling", "ifm_ouro", "ifm_huginn")
    inputs = {}
    report("load_inputs", total=len(models))
    for done, model in enumerate(models, 1):
        inputs[model] = _load_model_inputs(spec["models"][model], model, seed)
        report("load_inputs", done, len(models))
    e1 = _read_json(spec["inkling_e1_summary"])
    inkling_calib = [t for t in inputs["inkling"][0].values() if t.split == "calib"]
    prefix_extras, calibration_steps = _prefix_unions(inkling_calib, PROFILES["inkling"]["experts"])
    _, inkling_bytes = _layer_values(inputs["inkling"][2], topology("inkling"))
    e1_fit = inkling_calibration(e1, prefix_extras, inkling_bytes)
    e1_fit["paired_k7_calibration_steps"] = calibration_steps
    e1_fit["method"] = "Measured E1 B=1 verify k7-k1 time divided by paired k7-k1 weighted union difference on full Inkling calibration trace blocks."

    report("oracle_analysis", total=len(models))
    results = {}
    for done, model in enumerate(models, 1):
        _, probes, hardware, diagnostics = inputs[model]
        visits = topology(model)
        profile = PROFILES[model]
        regions = _region_indices(visits)
        warm, sizes = _layer_values(hardware, visits)
        cold = sizes / e1_fit["effective_bytes_per_us"]
        probs, hits, masks, calibrated, continuation, eval_mask, bootstrap, accept_fit = _model_arrays(
            model, probes, seed, resamples
        )
        deltas = np.stack([single_deltas(m) for m in masks])
        anchor_counts = masks[:, 0].sum(axis=-1)
        trees = {w: _trees(masks, probs, calibrated, hits, w) for w in WIDTHS}
        if model != "inkling":
            ifm_base = _ifm_base(hardware, visits, profile["k"])
        regimes = {}
        all_slopes = {WARM: warm, COLD: cold, **{
            f"warm_x{m:.1f}": warm * m for m in WARM_MULTIPLIERS if m != 1.0
        }}
        for regime, slopes in all_slopes.items():
            base = _inkling_base(e1_fit, prefix_extras, slopes) if model == "inkling" else ifm_base
            if min(base.values()) <= 0:
                raise ValueError(f"{model}/{regime}: nonpositive fixed step cost")
            regimes[regime] = {
                "us_per_extra_expert_by_visit": slopes.tolist(), "base_step_us": base["chain"],
                "base_tree_us_by_width": {w: base[w] for w in WIDTHS},
                "chain": _chain_analysis(probs, calibrated, hits, continuation, deltas, slopes,
                                         base["chain"], regions, bootstrap, eval_mask),
                "trees": {str(w): _tree_analysis(trees[w], slopes, base[w], regions, anchor_counts,
                                                bootstrap, eval_mask) for w in WIDTHS},
            }
        if model == "inkling":
            e3_inputs = (probes, inkling_calib, visits, profile, masks, trees, cold,
                         _inkling_base(e1_fit, prefix_extras, cold), regions, eval_mask, bootstrap["eval"])
        results[model] = {
            "join": diagnostics, "acceptance_calibration": accept_fit, "regimes": regimes,
            "warm_sensitivity_multipliers": WARM_MULTIPLIERS,
            "warm_sensitivity_bandwidth_gb_s_by_multiplier": {
                str(m): [float(x) for x in (np.min(sizes / (warm * m)), np.max(sizes / (warm * m)))]
                for m in WARM_MULTIPLIERS
            },
            "oracle_candidate_costs": _candidate_rows(probes, deltas, warm, cold, regions),
        }
        report("oracle_analysis", done, len(models))

    report("e3_benchmark")
    e3 = _e3_analysis(*e3_inputs)
    report("e3_benchmark", 1)

    report("summarize")
    inkling = results["inkling"]["regimes"][COLD]
    chain_policy, chain_result = max(
        ((name, result["exact"]) for name, result in inkling["chain"].items() if name != "baseline_top1"),
        key=lambda item: item[1]["net_wall_clock_gain_pct"],
    )
    chain_gain = chain_result["net_wall_clock_gain_pct"]
    tree_gains = {
        w: inkling["trees"][str(w)]["oracle_cost_aware_tree"]["exact"]["net_wall_clock_gain_pct"]
        for w in WIDTHS
    }
    verdict = go_nogo(chain_gain, max(tree_gains.values()))
    headline = {
        "chain_oracle_net_gain_pct": chain_gain,
        **{f"tree_w{w}_oracle_net_gain_pct": gain for w, gain in tree_gains.items()},
    }
    summary = {
        **headline, "go_nogo_verdict": verdict,
        "gate_basis": {
            "model": "inkling", "cost_regime": COLD, "acceptance": "exact_all_probed_requests",
            "chain_policy": chain_policy, "tree_width": max(tree_gains, key=tree_gains.get),
        },
        "e1_calibration": e1_fit, "models": results, "e3_inkling": e3,
        "method": {
            "wall_clock": "Offline modeled change in ratio of total step time to total credited tokens. Request bootstrap resamples paired requests. E1 Inkling timing anchors include verify, draft and other measured work.",
            "chain": "Slot-1 marginal costs are relative to the anchor. Unchanged Top-1 gets observed continuation; swapped tokens get at most one. Remaining k=7 work is fixed.",
            "tree": "Each W counts candidates in addition to the mandatory anchor. An exact slot-1 hit gives one additional token. Inkling tree constants use E1 chain timings at the same node count (k=3 interpolated), with expert unions adjusted to the tree.",
            "ifm": "Timing uses Phase 1 kernel estimates and measured shallow-draft overhead. The cold expert slope transfers the effective Inkling E1 byte rate to IFM as a sensitivity assumption.",
            "calibrated_acceptance": "Group prior correction fit only on calibration probes; expected acceptance and its timing scored on held-out requests. Oracle selection uses original draft probabilities.",
        },
    }
    write(Path(out_dir) / "p1_oracle_summary.json", summary)
    report("summarize", 1, **headline, go_nogo_verdict={"CLOSE_INTRA_STEP_SELECTION": 0,
                                                       "KEEP_TREE_ONLY": 1, "GO": 2}[verdict])
    return summary
