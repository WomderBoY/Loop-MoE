"""Slow correctness reference, with no approximate-state promotion.

Every node is recomputed from its *own* ancestor path by an exact evaluator.
This deliberately does not benchmark performance or pretend to be WaveFront.
The actual engine's KV/conv-state transactional integration is a later gate.
"""

from __future__ import annotations
import hashlib
import math
import random
from dataclasses import dataclass
from typing import Callable
from .core import Node, validate_tree


def sample(logits, *, seed: int, request_id: str, position: int, temperature=0.0):
    if temperature < 0:
        raise ValueError("Negative temperature")
    if temperature == 0:
        return max(range(len(logits)), key=logits.__getitem__)
    # A position-specific stream is independent of tree order, pruning and retries.
    key = hashlib.sha256(f"{seed}:{request_id}:{position}".encode()).digest()
    rng = random.Random(int.from_bytes(key[:16], "big"))
    gumbels = [
        -math.log(-math.log(max(1e-15, min(1 - 1e-15, rng.random())))) for _ in logits
    ]
    return max(range(len(logits)), key=lambda i: logits[i] / temperature + gumbels[i])


@dataclass(frozen=True)
class ExactResult:
    logits: list[float]
    # Opaque serialized reference state; must include *all* per-loop KV and conv state.
    state: object = None


def verify_tree(
    prefix: list[int],
    nodes: list[Node],
    selected: set[int],
    evaluate: Callable[[list[int]], ExactResult],
    *,
    seed=0,
    request_id="test",
    temperature=0.0,
    max_tokens=1000,
    eos_token: int | None = None,
):
    validate_tree(nodes)
    from .core import is_closed

    if not is_closed(nodes, selected):
        raise ValueError("Cannot verify a non-closed tree")
    committed = []
    parent = -1
    accepted = 0
    while len(committed) < max_tokens:
        exact = evaluate(prefix + committed)
        token = sample(
            exact.logits,
            seed=seed,
            request_id=request_id,
            position=len(prefix) + len(committed),
            temperature=temperature,
        )
        child = next(
            (
                n
                for n in nodes
                if n.parent == parent and n.token == token and n.id in selected
            ),
            None,
        )
        committed.append(token)
        if child is not None:
            accepted += 1
        if eos_token is not None and token == eos_token:
            break
        if child is None:
            break
        parent = child.id
    # The final emitted token is not processed yet; caches belong to prefix+out[:-1].
    return {
        "tokens": committed,
        "accepted_drafts": accepted,
        "state": exact.state if committed else None,
    }
