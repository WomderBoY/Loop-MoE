"""CPU reference: candidate trees, causal probability accounting and admission.

This is an offline reference solver, never a GPU latency implementation.
Cost keys are *execution groups* (e.g. logical visits), not just physical layers:
weights shared across loops are not assumed to stay in SRAM between launches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import Iterable

Route = dict[str, frozenset[int]]


@dataclass(frozen=True)
class Node:
    id: int
    parent: int  # -1 is the verified prefix, not a draft token
    token: int
    conditional_p: float  # P(this token | its ancestor path is correct)
    estimated: Route = field(default_factory=dict)
    actual: Route = field(
        default_factory=dict
    )  # evaluator only, NEVER passed to online policy
    screen_pass: bool = True


def validate_tree(nodes: list[Node]) -> None:
    seen = {-1}
    sibling_mass: dict[int, float] = {}
    for n in nodes:
        if n.id in seen or n.parent not in seen or n.id < 0:
            raise ValueError(
                "Nodes must have unique nonnegative IDs and parent-first order"
            )
        if not math.isfinite(n.conditional_p) or not 0 <= n.conditional_p <= 1:
            raise ValueError("Invalid probability")
        if any(
            p.parent == n.parent and p.token == n.token for p in nodes if p.id in seen
        ):
            raise ValueError("Duplicate child: merge sources before admission")
        sibling_mass[n.parent] = sibling_mass.get(n.parent, 0.0) + n.conditional_p
        if sibling_mass[n.parent] > 1 + 1e-6:
            raise ValueError("Sibling conditional probabilities must sum to <= 1")
        seen.add(n.id)


def path_probabilities(nodes: list[Node]) -> dict[int, float]:
    validate_tree(nodes)
    out = {-1: 1.0}
    for n in nodes:
        out[n.id] = out[n.parent] * n.conditional_p
    return out


def ancestors(nodes: list[Node], node_id: int) -> set[int]:
    by_id = {n.id: n for n in nodes}
    out = set()
    while node_id != -1:
        out.add(node_id)
        node_id = by_id[node_id].parent
    return out


def is_closed(nodes: list[Node], selected: set[int]) -> bool:
    return all(
        n.parent == -1 or n.parent in selected for n in nodes if n.id in selected
    )


def union_routes(routes: Iterable[Route]) -> Route:
    result: dict[str, set[int]] = {}
    for route in routes:
        for key, ids in route.items():
            result.setdefault(key, set()).update(ids)
    return {key: frozenset(ids) for key, ids in result.items()}


@dataclass(frozen=True)
class Cost:
    fixed_us: float
    beta_us: dict[str, float]
    node_us: float = 0.0  # compute/KV dispatch incremental cost per node
    proposal_us: float = 0.0  # already incurred, even when admission brakes
    screen_us: float = 0.0
    recompute_us: float = 0.0  # approx -> exact restart, if applicable
    buckets: dict[str, dict] | None = (
        None  # optional measured fixed-M curves, M includes mandatory token
    )

    def __post_init__(self):
        vals = [
            self.fixed_us,
            self.node_us,
            self.proposal_us,
            self.screen_us,
            self.recompute_us,
            *self.beta_us.values(),
        ]
        if self.fixed_us <= 0 or any(not math.isfinite(v) or v < 0 for v in vals):
            raise ValueError("Costs must be finite and nonnegative; fixed_us > 0")

    def time(
        self, base: Route, nodes: list[Node], selected: set[int], *, oracle=False
    ) -> float:
        joined = union_routes(
            [base]
            + [n.actual if oracle else n.estimated for n in nodes if n.id in selected]
        )
        fixed, beta = self.fixed_us, self.beta_us
        if self.buckets:
            feasible = sorted(
                int(k) for k in self.buckets if int(k) >= 1 + len(selected)
            )
            if not feasible:
                raise ValueError("Selection exceeds calibrated token buckets")
            table = self.buckets[str(feasible[0])]
            fixed, beta = table["fixed_us"], table["beta_us"]
            if fixed <= 0 or any(v < 0 for v in beta.values()):
                raise ValueError("Invalid measured bucket curve")
        unknown = set(joined) - set(beta)
        if unknown:
            raise ValueError(
                f"Missing hardware slopes for execution groups: {sorted(unknown)}"
            )
        return (
            fixed
            + self.proposal_us
            + self.screen_us
            + (self.recompute_us if selected else 0.0)
            + self.node_us * len(selected)
            + sum(beta[k] * len(v) for k, v in joined.items())
        )


def throughput(
    nodes: list[Node], selected: set[int], base: Route, cost: Cost, *, oracle=False
) -> float:
    if not is_closed(nodes, selected):
        raise ValueError("Selection is not ancestor closed")
    probs = path_probabilities(nodes)
    # Mutually exclusive siblings; path probability includes *all* ancestors.
    # The +1 is the mandatory verifier token (correction/bonus), not a free draft.
    return (1 + sum(probs[i] for i in selected)) / cost.time(
        base, nodes, selected, oracle=oracle
    )


def admit(
    nodes: list[Node],
    base: Route,
    cost: Cost,
    *,
    policy="union",
    cap=16,
    threshold=0.5,
    oracle=False,
    screened=True,
) -> set[int]:
    probs = path_probabilities(nodes)
    available = {n.id for n in nodes if not screened or n.screen_pass}
    available = {i for i in available if ancestors(nodes, i) <= available}
    chosen: set[int] = set()
    if policy not in {"union", "fixed", "probability", "exhaustive"}:
        raise ValueError(policy)
    if policy == "exhaustive":
        if len(nodes) > 16:
            raise ValueError("Exact offline reference capped at 16 candidates")
        best = throughput(nodes, set(), base, cost, oracle=oracle)
        ids = sorted(available)
        for size in range(1, min(cap, len(ids)) + 1):
            for ids_ in combinations(ids, size):
                trial = set(ids_)
                if is_closed(nodes, trial):
                    score = throughput(nodes, trial, base, cost, oracle=oracle)
                    if score > best:
                        best, chosen = score, trial
        return chosen
    while len(chosen) < cap:
        options = []
        for i in sorted(available - chosen):
            # Include missing ancestors as a package. A cheap child can justify its parent.
            trial = chosen | ancestors(nodes, i)
            if len(trial) > cap:
                continue
            if policy == "probability" and probs[i] < threshold:
                continue
            score = (
                throughput(nodes, trial, base, cost, oracle=oracle)
                if policy == "union"
                else sum(probs[j] for j in trial - chosen) / len(trial - chosen)
            )
            options.append((score, -i, trial))
        if not options:
            break
        score, _, trial = max(options, key=lambda v: (v[0], v[1]))
        if policy == "union" and score <= throughput(
            nodes, chosen, base, cost, oracle=oracle
        ):
            break
        chosen = trial
    return chosen


def tree_mask(nodes: list[Node], prefix_len: int) -> list[list[bool]]:
    validate_tree(nodes)
    return [
        [True] * prefix_len + [p.id in ancestors(nodes, n.id) for p in nodes]
        for n in nodes
    ]


def suffix_candidates(
    history: list[int],
    *,
    anchors: list[int] | None = None,
    min_match=1,
    max_match=4,
    max_depth=4,
    cap=16,
) -> list[tuple[int, ...]]:
    """Causal suffix lookup, optionally after a newly proposed anchor (+Requery).

    No access to continuation after the committed prefix. The copied continuation
    must already exist in history, and must not cross its end.
    """
    query = history + (anchors or [])
    found: list[tuple[int, ...]] = []
    for length in range(min(max_match, len(query)), min_match - 1, -1):
        suffix = query[-length:]
        for end in range(len(history) - 1, length - 1, -1):
            if history[end - length : end] == suffix:
                continuation = tuple(history[end : min(end + max_depth, len(history))])
                if continuation and continuation not in found:
                    found.append(continuation)
                    if len(found) >= cap:
                        return found
    return found


def merge_paths(
    paths: Iterable[tuple[int, ...]], *, cap=16
) -> list[tuple[int, int, int]]:
    nodes: list[tuple[int, int, int]] = []
    edges: dict[tuple[int, int], int] = {}
    for path in paths:
        parent = -1
        for token in path:
            key = (parent, token)
            if key not in edges:
                if len(nodes) >= cap:
                    break
                edges[key] = len(nodes)
                nodes.append((len(nodes), parent, token))
            parent = edges[key]
    return nodes
