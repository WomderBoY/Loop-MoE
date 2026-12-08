from __future__ import annotations
import json
from pathlib import Path

PROFILES = {
    "inkling": dict(
        repo="thinkingmachines/Inkling-2-Mini",
        layers=24,
        start=6,
        end=18,
        loops=3,
        experts=128,
        k=8,
        hidden=2304,
        intermediate=1152,
    ),
    "ifm_ouro": dict(
        repo="IFM/LoopedLM-P1-moe-ouro-500b",
        layers=28,
        start=0,
        end=28,
        loops=4,
        experts=25,
        k=2,
        hidden=None,
        intermediate=None,
    ),
    "ifm_huginn": dict(
        repo="IFM/LoopedLM-P1-moe-huginn-500b",
        layers=28,
        start=8,
        end=20,
        loops=8,
        experts=25,
        k=2,
        hidden=None,
        intermediate=None,
    ),
}


def topology(profile):
    p = PROFILES[profile]
    return (
        [dict(layer=i, loop=0, stage="prelude") for i in range(p["start"])]
        + [
            dict(layer=i, loop=r, stage="core")
            for r in range(p["loops"])
            for i in range(p["start"], p["end"])
        ]
        + [dict(layer=i, loop=0, stage="coda") for i in range(p["end"], p["layers"])]
    )


def load(path):
    cfg = json.loads(Path(path).read_text())
    if cfg["model"] not in PROFILES:
        raise ValueError("Unknown model")
    if cfg.get("verification_early_exit", False):
        raise ValueError(
            "Dynamic stopping is draft-only; verification must run all loops"
        )
    if cfg.get("stage") == "phase2_p1_oracle":
        return cfg
    if cfg.get("node_buckets") != sorted(set(cfg.get("node_buckets", []))):
        raise ValueError("Buckets must be sorted and unique")
    if not cfg["node_buckets"] or cfg["node_buckets"][0] != 1:
        raise ValueError("Buckets must include the single-token fallback")
    if max(cfg["node_buckets"]) > 16:
        raise ValueError("Reference small-tree solver supports <=16 nodes")
    if cfg["head"]["width"] % cfg["head"]["heads"]:
        raise ValueError("Head width must be divisible by attention heads")
    if cfg["head"]["depth"] not in [1, 2]:
        raise ValueError("Use the planned 1-2 layer dense head")
    profile = PROFILES[cfg["model"]]
    if any(not 0 <= lid < profile["layers"] for lid in cfg["h1"]["layers"]):
        raise ValueError("H1 physical layer outside this model")
    if not 0 <= cfg["head"]["shallow_depth"] < profile["loops"]:
        raise ValueError("Shallow depth outside model loop range")
    if cfg["replay"]["cap"] + 1 > max(cfg["node_buckets"]):
        raise ValueError("Bucket must fit draft candidates plus one mandatory token")
    return cfg
