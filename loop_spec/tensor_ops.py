"""Bounded tensor admission, tree masks and draft-only routing.

All tensor shapes/static loop counts are bucket constants. No GPU->CPU reads,
nonzero(), dynamic slicing or Python per-expert dispatch in captured operations.
"""

from __future__ import annotations
import torch


def ancestor_matrix(parents: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    n = parents.numel()
    safe = parents.clamp_min(0)
    closure = torch.eye(n, dtype=torch.bool, device=parents.device)
    # Parent-first input is checked on the host when packing a tree.
    for _ in range(n):
        closure = closure | (closure.index_select(0, safe) & (parents >= 0)[:, None])
    return closure & valid[:, None] & valid[None, :]


def attention_mask(
    closure: torch.Tensor, valid: torch.Tensor, prefix_len: int
) -> torch.Tensor:
    prefix = valid[:, None].expand(-1, prefix_len)
    return torch.cat((prefix, closure & valid[:, None] & valid[None, :]), dim=1)


def path_probability(
    conditional_p: torch.Tensor, closure: torch.Tensor
) -> torch.Tensor:
    return torch.where(closure, conditional_p[None, :], 1.0).prod(dim=1)


def select_tensor(
    conditional_p: torch.Tensor,
    closure: torch.Tensor,
    routes: torch.Tensor,
    base: torch.Tensor,
    beta: torch.Tensor,
    eligible: torch.Tensor,
    *,
    cap: int,
    fixed_us: float,
    node_us=0.0,
    overhead_us=0.0,
    recompute_us=0.0,
    policy="union",
    threshold=0.5,
) -> torch.Tensor:
    """routes [N,V,E], base [V,E], beta [V]; returns ancestor-closed [N].

    Greedy package addition, not a globally optimal submodular-ratio solver.
    Empty selection is allowed. Mandatory verifier work is represented in base.
    """
    if policy not in {"union", "fixed", "probability"}:
        raise ValueError(policy)
    n = conditional_p.numel()
    probs = path_probability(conditional_p, closure)
    selected = torch.zeros(n, dtype=torch.bool, device=routes.device)
    for _ in range(n):
        trials = selected[None, :] | closure
        # Each trial includes the candidate and every missing ancestor.
        trial_routes = (trials[:, :, None, None] & routes[None, :, :, :]).any(
            dim=1
        ) | base
        times = (
            fixed_us
            + overhead_us
            + node_us * trials.sum(dim=1)
            + recompute_us * trials.any(dim=1)
            + (trial_routes.sum(dim=-1) * beta).sum(dim=-1)
        )
        scores = (1 + (trials * probs).sum(dim=1)) / times
        feasible = (
            eligible
            & ~selected
            & (trials.sum(dim=1) <= cap)
            & ((~trials) | eligible).all(dim=1)
        )
        current_routes = (selected[:, None, None] & routes).any(dim=0) | base
        current_time = (
            fixed_us
            + overhead_us
            + node_us * selected.sum()
            + recompute_us * selected.any()
            + (current_routes.sum(dim=-1) * beta).sum()
        )
        current = (1 + (selected * probs).sum()) / current_time
        if policy == "probability":
            feasible = feasible & (probs >= threshold)
        if policy != "union":
            added = trials & ~selected
            scores = (added * probs).sum(dim=1) / added.sum(dim=1).clamp_min(1)
        scores = scores.masked_fill(~feasible, -torch.inf)
        best = scores.argmax()
        update = feasible.any()
        if policy == "union":
            update = update & (scores.gather(0, best.view(1)).squeeze(0) > current)
        selected = torch.where(
            update, trials.index_select(0, best.view(1))[0], selected
        )
    return selected


def screen_native_intersection(
    ids: torch.Tensor,
    weights: torch.Tensor,
    spine_ids: torch.Tensor,
    num_experts: int,
    *,
    quota=0,
    noise=0.0,
    gamma=1.0,
    renormalize=False,
):
    """Draft-only conservative variant: intersect native top-K with the pool.

    Pool elasticity is SHARED by every screen row, not quota per token.
    We never force an unrelated expert; an empty intersection returns zero weights.
    Does not assert SRAM residency or physical zero-byte traffic.
    """
    pool = torch.zeros(num_experts, dtype=torch.bool, device=ids.device)
    pool.scatter_(0, spine_ids.reshape(-1).long(), True)
    if quota:
        utility = torch.zeros(num_experts, dtype=torch.float32, device=ids.device)
        utility.scatter_add_(
            0, ids.reshape(-1).long(), weights.float().square().reshape(-1)
        )
        utility = utility.masked_fill(pool, -torch.inf)
        order = torch.argsort(utility, descending=True, stable=True)
        chosen = torch.zeros_like(pool).scatter(0, order[:quota], True)
        pool = pool | chosen
    keep = pool[ids.long()] & (weights > noise)
    out = weights * keep
    if renormalize:
        out = out * (
            weights.sum(-1, keepdim=True) / out.sum(-1, keepdim=True).clamp_min(1e-12)
        )
    else:
        out = out * gamma
    return keep, out, pool
