#!/usr/bin/env python3
"""Export fixed-token bucket MoE cost curves from H1, never fabricated timings.

Attention/KV/conv and candidate work need separately measured costs before any
whole-model interpretation. Without them the export stays explicitly MoE-only.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from loop_spec.config import load, topology

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h1", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--condition", choices=["warm", "l2_evicted"], default="warm")
    p.add_argument("--proposal-us", type=float, required=True)
    p.add_argument("--screen-us", type=float, required=True)
    p.add_argument("--recompute-us", type=float, required=True)
    args = p.parse_args()
    cfg = load(args.config)
    rows = json.loads(Path(args.h1).read_text())
    topo = topology(cfg["model"])
    by_key = {
        (r["layer"], r["tokens"]): r for r in rows if r["condition"] == args.condition
    }
    buckets = {}
    for tokens in cfg["node_buckets"]:
        fixed = 0.0
        beta = {}
        for visit, v in enumerate(topo):
            r = by_key.get((v["layer"], tokens))
            if r is None:
                raise ValueError(
                    f"Missing measured layer {v['layer']}, token bucket {tokens}. Run full H1; no unmeasured layer extrapolation."
                )
            fit = r["fit"]
            if tokens == 1:
                # Only one feasible U=K: use the measured full-token time as intercept.
                fixed += r["rows"][0]["median"]
                beta[str(visit)] = 0.0
            else:
                if not fit["usable_linear_cost"]:
                    raise ValueError(
                        f"Nonpositive/invalid fit: layer={v['layer']}, M={tokens}; inspect H1 before choosing a different model"
                    )
                fixed += fit["fixed_us"]
                beta[str(visit)] = fit["beta_us"]
        buckets[str(tokens)] = {"fixed_us": fixed, "beta_us": beta}
    output = {
        "provenance": f"measured H1 fixed-M MoE-only curves: {args.h1}, condition={args.condition}",
        "scope": "MoE-only cost model; not whole-model speedup. Repeated logical visits charged separately.",
        "cost": dict(
            fixed_us=buckets["1"]["fixed_us"],
            beta_us=buckets["1"]["beta_us"],
            buckets=buckets,
            proposal_us=args.proposal_us,
            screen_us=args.screen_us,
            recompute_us=args.recompute_us,
        ),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as fp:
        json.dump(output, fp, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    main()
