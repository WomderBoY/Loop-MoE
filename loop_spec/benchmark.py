"""H1/H6 GPU timing. No eager-loop latency results are emitted."""

from __future__ import annotations
import random
import torch
from .metrics import summarize


def balanced_routes(tokens: int, k: int, union: int, experts: int, *, seed=0):
    if not k <= union <= min(tokens * k, experts):
        raise ValueError(f"Impossible union={union} for M={tokens}, K={k}, E={experts}")
    # Every token has K distinct experts; all U experts occur, loads differ by <=1.
    rng = random.Random(seed)
    pool = rng.sample(range(experts), union)
    return [[pool[(t * k + j) % union] for j in range(k)] for t in range(tokens)]


def capture(fn, warmup=10):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    return graph, output


def time_graphs(graphs, *, repeats=30, seed=0, cold=False, flush_mib=256):
    rng = random.Random(seed)
    # Optional L2 eviction is outside the measured graph interval, on the same stream.
    flush = (
        torch.empty(flush_mib * 1024 * 1024, dtype=torch.uint8, device="cuda")
        if cold
        else None
    )
    samples = {key: [] for key in graphs}
    for _ in range(repeats):
        order = list(graphs)
        rng.shuffle(order)  # interleave policies/route patterns; avoid grouped drift
        for key in order:
            if flush is not None:
                flush.zero_()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1000)
    return {
        str(key): {**summarize(vals), "samples_us": vals}
        for key, vals in samples.items()
    }


def fit_union_cost(rows):
    # Fit separately for fixed token count, layer, dtype and cache condition.
    # Diagnostics only: a good fit is a hypothesis, not proof of HBM traffic.
    x = [float(r["union"]) for r in rows]
    y = [float(r["median"]) for r in rows]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    var = sum((v - mx) ** 2 for v in x)
    if not var:
        return {"fixed_us": None, "beta_us": None, "r2": None}
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / var
    intercept = my - slope * mx
    total = sum((v - my) ** 2 for v in y)
    error = sum((b - intercept - slope * a) ** 2 for a, b in zip(x, y))
    return {
        "fixed_us": intercept,
        "beta_us": slope,
        "r2": 1 - error / total if total else None,
        "max_over_min": max(y) / min(y),
        "usable_linear_cost": slope >= 0 and intercept > 0,
    }


def benchmark_union(adapter, cfg):
    results = []
    done = 0
    total = len(cfg["h1"]["layers"]) * len(cfg["h1"]["tokens"]) * 2
    for lid in cfg["h1"]["layers"]:
        for tokens in cfg["h1"]["tokens"]:
            graphs = {}
            fns = []  # retain closures and their static forced-route buffers
            impossible = []
            upper = min(adapter.experts, tokens * adapter.k)
            grid = sorted(set([adapter.k, upper] + cfg["h1"]["union_grid"]))
            for union in grid:
                if not adapter.k <= union <= upper:
                    impossible.append(union)
                    continue
                ids = torch.tensor(
                    balanced_routes(
                        tokens,
                        adapter.k,
                        union,
                        adapter.experts,
                        seed=cfg["seed"] + union,
                    ),
                    device="cuda",
                    dtype=torch.int32,
                )
                fn = adapter.union_callable(lid, tokens, ids)
                graph, output = capture(fn, cfg["h1"]["warmup"])
                # Retain output; compare route coverage before calling this a controlled benchmark.
                assert int(torch.unique(ids).numel()) == union
                graphs[union] = graph
                fns.append((fn, output))
            for condition in ["warm", "l2_evicted"]:
                measured = time_graphs(
                    graphs,
                    repeats=cfg["h1"]["repeats"],
                    seed=cfg["seed"],
                    cold=condition == "l2_evicted",
                    flush_mib=cfg["h1"]["flush_mib"],
                )
                rows = [
                    dict(
                        layer=lid, tokens=tokens, union=int(u), condition=condition, **m
                    )
                    for u, m in measured.items()
                ]
                results.append(
                    dict(
                        layer=lid,
                        tokens=tokens,
                        condition=condition,
                        rows=rows,
                        fit=fit_union_cost(rows),
                        skipped_impossible=impossible,
                        kernel=adapter.kernel_name,
                        traffic_metric="unique expert union proxy; not measured DRAM bytes",
                    )
                )
                done += 1
                import json

                metric = fit_union_cost(rows).get("max_over_min")
                print(
                    "::orx:: "
                    + json.dumps(
                        {
                            "phase": "h1",
                            "step": done,
                            "of": total,
                            "m": {"union_ratio": metric} if metric is not None else {},
                        }
                    ),
                    flush=True,
                )
            del graphs, fns
    return results


def benchmark_scheduler(cfg, profile):
    import json

    from .tensor_ops import ancestor_matrix, attention_mask, select_tensor

    results = []
    # Full logical-visit dimension makes scheduler cost comparable to actual replay.
    from .config import topology

    visits, experts = len(topology(cfg["model"])), profile["experts"]
    for bucket in cfg["node_buckets"]:
        parent = torch.tensor([-1] + list(range(bucket - 1)), device="cuda")
        valid = torch.ones(bucket, dtype=torch.bool, device="cuda")
        p = torch.full((bucket,), 0.8, device="cuda")
        routes = (
            torch.rand(bucket, visits, experts, device="cuda") < profile["k"] / experts
        )
        base = routes[0].clone()
        beta = torch.ones(visits, device="cuda")

        def fn():
            closure = ancestor_matrix(parent, valid)
            selected = select_tensor(
                p, closure, routes, base, beta, valid, cap=bucket, fixed_us=100.0
            )
            return selected, attention_mask(closure, valid, cfg["h6"]["prefix_len"])

        graph, out = capture(fn, cfg["h1"]["warmup"])
        measured = time_graphs({bucket: graph}, repeats=cfg["h1"]["repeats"])
        results.append(
            dict(
                bucket=bucket,
                **measured[str(bucket)],
                includes="closure + package admission + dense ancestor mask",
                excludes="candidate extraction, model execution and KV/conv rollback",
                threshold_us=150,
                pass_median=measured[str(bucket)]["median"] < 150,
            )
        )
        print(
            "::orx:: "
            + json.dumps(
                dict(
                    row="buckets",
                    m=dict(
                        bucket=bucket,
                        scheduler_us=results[-1]["median"],
                        iqr_us=results[-1]["iqr"],
                        threshold_us=150,
                    ),
                )
            ),
            flush=True,
        )
        print(
            "::orx:: "
            + json.dumps(
                dict(
                    phase="h6",
                    step=len(results),
                    of=len(cfg["node_buckets"]),
                    unit="buckets",
                    m=dict(scheduler_us=results[-1]["median"]),
                )
            ),
            flush=True,
        )
    return results


def benchmark_head(checkpoint, cfg):
    from .heads import load_head

    head, _ = load_head(checkpoint)
    x = torch.randn(1, cfg["head"]["context_window"] + 1, head.hidden, device="cuda")

    def fn():
        logits, states = head(x, last_only=True)
        candidates = logits[..., 0, :].argmax(-1)
        gate = head.acceptance_logits(states[..., 0, :], candidates, logits[..., 0, :])
        return logits, torch.sigmoid(gate / head.gate_temperature)

    with torch.inference_mode():
        graph, output = capture(fn, cfg["h1"]["warmup"])
        result = time_graphs({"head_gate": graph}, repeats=cfg["h1"]["repeats"])
    return {
        **result["head_gate"],
        "scope": "dense head + gate only, fixed shallow features; excludes suffix lookup and backbone screening",
    }
