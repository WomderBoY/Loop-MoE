"""Model-backed *reference* check; production packed verification is not certified."""

from __future__ import annotations
import json
from pathlib import Path
from .core import Node, merge_paths, suffix_candidates
from .reference import ExactResult, sample, verify_tree


def check(adapter, prompts, cfg):
    rows = [json.loads(x) for x in Path(prompts).read_text().splitlines() if x.strip()]
    minimum = cfg["correctness"]["requests"]
    if len(rows) < minimum:
        raise ValueError(
            f"Need {minimum} complete requests for the reference correctness gate"
        )
    details = []
    for row in rows[:minimum]:
        prefix = adapter.encode_prompt(row)
        for temperature in cfg["correctness"]["temperatures"]:
            reference = []
            for _ in range(cfg["correctness"]["max_new_tokens"]):
                token = sample(
                    adapter.next_logits(prefix + reference),
                    seed=cfg["seed"],
                    request_id=row["id"],
                    position=len(prefix) + len(reference),
                    temperature=temperature,
                )
                reference.append(token)
                if token == adapter.eos:
                    break
            candidate = []
            while len(candidate) < len(reference):
                history = prefix + candidate
                paths = suffix_candidates(
                    history, max_depth=cfg["head"]["horizon"], cap=cfg["replay"]["cap"]
                )
                nodes = [
                    Node(i, p, t, 0.0)
                    for i, p, t in merge_paths(paths, cap=cfg["replay"]["cap"])
                ]
                result = verify_tree(
                    history,
                    nodes,
                    {n.id for n in nodes},
                    lambda ids: ExactResult(adapter.next_logits(ids)),
                    seed=cfg["seed"],
                    request_id=row["id"],
                    temperature=temperature,
                    max_tokens=len(reference) - len(candidate),
                    eos_token=adapter.eos,
                )
                candidate.extend(result["tokens"])
                if candidate[-1] == adapter.eos:
                    break
            match = candidate == reference
            details.append(
                dict(
                    request_id=row["id"],
                    temperature=temperature,
                    match=match,
                    tokens=len(reference),
                )
            )
            if not match:
                raise RuntimeError(
                    f"Reference verification failed for {row['id']}, temperature={temperature}"
                )
    return {
        "requests": minimum,
        "results": details,
        "reference_token_match": True,
        "production_packed_kv_conv_rollback_certified": False,
        "fp32_tf32_off_certificate": False,
        "note": "Native model dtype, isolated full-prefix recomputation. Does NOT certify packed tree KV/conv rollback or BF16/NVFP4 distribution equivalence.",
    }
