"""H3/H5 common-candidate counterfactual replay. Never emits measured speedup."""

from __future__ import annotations
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from .core import Node, Cost, admit, union_routes
from .metrics import summarize, paired_ci


def route(d):
    return {str(k): frozenset(v) for k, v in d.items()}


def actual_reward(raw_nodes, chosen):
    # Count only one correct path, not every positive-looking sibling or all labels.
    children = {(n["parent"], n["token"]): n for n in raw_nodes if n["id"] in chosen}
    parent, accepted = -1, 0
    while True:
        match = next(
            (
                n
                for (p, _), n in children.items()
                if p == parent and n["token"] == n["teacher_token"]
            ),
            None,
        )
        if match is None:
            return 1 + accepted
        accepted += 1
        parent = match["id"]


def run(events_path, costs_path, cfg):
    measured = json.loads(Path(costs_path).read_text())
    cost = Cost(**measured["cost"])
    # Explicit provenance; synthetic numbers may test arithmetic, never research conclusions.
    provenance = measured.get("provenance", "unspecified")
    policies = [
        "ar",
        "fixed",
        "probability",
        "ours",
        "no_screen",
        "renorm_screen",
        "no_expert_cost",
        "oracle_routes",
        "exhaustive",
    ]
    values = {p: [] for p in policies}
    screening_counts = {}
    events = [
        json.loads(x) for x in Path(events_path).read_text().splitlines() if x.strip()
    ]
    for event in events:
        base_est, base_true = (
            route(event["base_estimated"]),
            route(event["base_actual"]),
        )
        for policy in policies:
            if policy in {"ours", "renorm_screen"} and not event["screen_available"]:
                continue  # No screen head is not reported as a successful screening experiment.
            variant = (
                "renorm" if policy == "renorm_screen" else "noren"
            ) + f"_q{cfg['screen']['default_quota']}"
            nodes = [
                Node(
                    n["id"],
                    n["parent"],
                    n["token"],
                    n["conditional_p"],
                    route(n["estimated"]),
                    route(n["actual"]),
                    n["screen"].get(variant, True) and n["generation_pass"],
                )
                for n in event["nodes"]
            ]
            if policy == "ar":
                chosen = set()
                effective = replace(cost, proposal_us=0, screen_us=0, recompute_us=0)
            else:
                effective = (
                    cost
                    if policy in {"ours", "renorm_screen", "no_expert_cost"}
                    else replace(cost, screen_us=0, recompute_us=0)
                )
                name = {
                    "fixed": "fixed",
                    "probability": "probability",
                    "no_expert_cost": "probability",
                    "exhaustive": "exhaustive",
                }.get(policy, "union")
                chosen = admit(
                    nodes,
                    base_est,
                    effective,
                    policy=name,
                    cap=cfg["replay"]["cap"],
                    threshold=cfg["replay"]["probability_threshold"],
                    oracle=policy == "oracle_routes",
                    screened=policy in {"ours", "renorm_screen", "no_expert_cost"},
                )
            earned = actual_reward(event["nodes"], chosen)
            # Actual union evaluated only AFTER selection; never admitted using evaluator fields.
            true_us = effective.time(base_true, nodes, chosen, oracle=True)
            union = union_routes(
                [base_true] + [n.actual for n in nodes if n.id in chosen]
            )
            values[policy].append(
                dict(
                    request_id=event["request_id"],
                    domain=event["domain"],
                    position=event["position"],
                    selected=sorted(chosen),
                    committed=earned,
                    modeled_us=true_us,
                    expert_visit_count=sum(map(len, union.values())),
                    modeled_tokens_per_us=earned / true_us,
                )
            )
        # Evaluate recall only on nodes whose entire teacher path is correct.
        correct = {-1: True}
        retained = {}
        for n in event["nodes"]:
            correct[n["id"]] = correct[n["parent"]] and n["token"] == n["teacher_token"]
            for variant, passed in n["screen"].items():
                seen = retained.setdefault(variant, {-1: True})
                passed = passed and seen[n["parent"]]
                seen[n["id"]] = passed
                c = screening_counts.setdefault(variant, dict(tp=0, fp=0, tn=0, fn=0))
                c[
                    ("tp" if passed else "fn")
                    if correct[n["id"]]
                    else ("fp" if passed else "tn")
                ] += 1
    output = {}
    request_rates_by_policy = {}
    for policy, rows in values.items():
        if not rows:
            output[policy] = {"status": "not_evaluated_no_screen_head"}
            continue
        # Aggregate reward/time per request, then pair requests for uncertainty.
        request_rates = []
        request_rates_by_policy[policy] = {}
        for request_id in sorted({r["request_id"] for r in rows}):
            subset = [r for r in rows if r["request_id"] == request_id]
            rate = sum(r["committed"] for r in subset) / sum(
                r["modeled_us"] for r in subset
            )
            request_rates.append(rate)
            request_rates_by_policy[policy][request_id] = rate
        output[policy] = {
            "modeled_throughput": summarize(request_rates),
            "events": rows,
            "expert_visits_per_committed_token": sum(
                r["expert_visit_count"] for r in rows
            )
            / sum(r["committed"] for r in rows),
            "modeled_us_per_committed_token": sum(r["modeled_us"] for r in rows)
            / sum(r["committed"] for r in rows),
        }
    for variant, c in screening_counts.items():
        c.update(
            correct_retention_recall=c["tp"] / (c["tp"] + c["fn"])
            if c["tp"] + c["fn"]
            else None,
            retained_precision=c["tp"] / (c["tp"] + c["fp"])
            if c["tp"] + c["fp"]
            else None,
            incorrect_filter_rate=c["tn"] / (c["tn"] + c["fp"])
            if c["tn"] + c["fp"]
            else None,
        )

    # Route-predictor recovery relative to *same* candidate and cost accounting.
    def totals(policy):
        rows = values[policy]
        return (
            sum(r["committed"] for r in rows) / sum(r["modeled_us"] for r in rows)
            if rows
            else None
        )

    ar, estimated, oracle = [totals(p) for p in ["ar", "no_screen", "oracle_routes"]]
    recovery = (
        (estimated - ar) / (oracle - ar)
        if None not in (ar, estimated, oracle) and oracle > ar
        else None
    )
    comparisons = {}
    for left, right in [("ours", "ar"), ("ours", "fixed"), ("ours", "probability")]:
        if left in request_rates_by_policy and right in request_rates_by_policy:
            common = sorted(
                set(request_rates_by_policy[left]) & set(request_rates_by_policy[right])
            )
            comparisons[left + "_minus_" + right] = paired_ci(
                [request_rates_by_policy[left][r] for r in common],
                [request_rates_by_policy[right][r] for r in common],
                seed=cfg["seed"],
            )
    return {
        "kind": "offline_counterfactual_cost_model",
        "paired_request_CI": comparisons,
        "provenance": provenance,
        "candidate_sha256": hashlib.sha256(Path(events_path).read_bytes()).hexdigest(),
        "policies": output,
        "screening": screening_counts,
        "route_predictor_gain_recovery": recovery,
        "warning": "Not measured wall-clock speedup. Not a WaveFront/LoopSpec/LoopAhead reproduction. Incurred proposal/screen/recompute costs remain even for empty admission.",
    }
