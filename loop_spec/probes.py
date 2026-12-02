from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
import torch
from .config import PROFILES
from .metrics import split_for_request, summarize, rank_correlation


def collect(adapter, prompts, out_dir, cfg):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in Path(prompts).read_text().splitlines()
        if line.strip()
    ]
    fingerprints = set()
    saved = []
    for processed, row in enumerate(rows, 1):
        canonical = json.dumps(
            row.get("messages", row.get("prompt")), ensure_ascii=False, sort_keys=True
        )
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError("Duplicate prompt would leak across request splits")
        fingerprints.add(fingerprint)
        ids = adapter.encode_prompt(row)
        if len(ids) + cfg["collect"]["max_new_tokens"] + 1 > cfg["max_model_len"]:
            raise ValueError(
                f"Prompt {row['id']} exceeds model length; no silent truncation"
            )
        continuation = adapter.generate(ids, cfg["collect"]["max_new_tokens"])
        if len(continuation) <= cfg["head"]["horizon"]:
            print(
                "::orx:: "
                + json.dumps(
                    dict(
                        phase="collect",
                        step=processed,
                        of=len(rows),
                        m=dict(requests=len(saved)),
                    )
                ),
                flush=True,
            )
            print(
                json.dumps(
                    {
                        "skip": row["id"],
                        "reason": "continuation shorter than head horizon",
                    }
                ),
                flush=True,
            )
            continue
        data = adapter.trace(ids + continuation)
        data.update(
            generated_start=len(ids),
            request_id=row["id"],
            group=fingerprint,
            split=row.get("split", split_for_request(fingerprint, cfg["seed"])),
            domain=row["domain"],
            vocab_size=adapter.vocab,
            model=cfg["model"],
            seed=cfg["seed"],
            source=row.get("source"),
        )
        agreement = (
            (data["final_top1"][len(ids) - 1 : -1] == data["token_ids"][len(ids) :])
            .float()
            .mean()
        )
        data["cached_generation_vs_full_prefix_agreement"] = float(agreement)
        path = out / f"{fingerprint[:24]}.pt"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite trace: {path}")
        torch.save(data, path)
        metadata = {
            k: data[k]
            for k in [
                "request_id",
                "group",
                "split",
                "domain",
                "generated_start",
                "feature_kind",
            ]
        }
        metadata.update(file=path.name, generated_tokens=len(continuation))
        path.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        )
        saved.append(metadata)
        print(
            "::orx:: "
            + json.dumps(
                dict(
                    phase="collect",
                    step=processed,
                    of=len(rows),
                    m=dict(requests=len(saved)),
                )
            ),
            flush=True,
        )
        print(
            json.dumps(
                {"collected": len(saved), "requests": len(rows), **metadata},
                ensure_ascii=False,
            ),
            flush=True,
        )
    return {
        "requests": len(saved),
        "splits": {
            s: sum(m["split"] == s for m in saved)
            for s in ["train", "calibration", "eval"]
        },
        "note": "Generated trajectories, eager instrumentation; no latency claims",
    }


def route_prediction(trace_dir, cfg):
    profile = PROFILES[cfg["model"]]
    coverage, shuffled, marginal_error, pred_cost, actual_cost = [], [], [], [], []
    by_loop = {str(r): [] for r in range(1, profile["loops"])}
    rng = random.Random(cfg["seed"])
    per_request = []
    for path in sorted(Path(trace_dir).glob("*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=True)
        # Evaluate H4 on held-out requests only, including causal, generated positions.
        if data["split"] != "eval":
            continue
        if data.get("model", cfg["model"]) != cfg["model"]:
            raise ValueError("Trace belongs to another model")
        routes = data["routes"]
        lookup = {(v["layer"], v["loop"]): i for i, v in enumerate(data["topology"])}
        positions = list(
            range(max(1, data["generated_start"] - 1), len(data["token_ids"]) - 1)
        )[: cfg["h4"]["positions_per_request"]]
        for pos in positions:
            for lid in range(profile["start"], profile["end"]):
                early = set(routes[lookup[(lid, 0)], pos].tolist())
                future = set()
                other_pos = rng.choice([p for p in positions if p != pos] or positions)
                random_early = set(routes[lookup[(lid, 0)], other_pos].tolist())
                for r in range(1, profile["loops"]):
                    actual = set(routes[lookup[(lid, r)], pos].tolist())
                    future.update(actual)
                    by_loop[str(r)].append(len(early & actual) / len(actual))
                    # Conditional diagnostic: exact mandatory spine route available at this visit.
                    spine = set(routes[lookup[(lid, r)], pos - 1].tolist())
                    predicted, true = len(early - spine), len(actual - spine)
                    pred_cost.append(predicted)
                    actual_cost.append(true)
                    marginal_error.append(abs(predicted - true))
                coverage.append(len(early & future) / len(future))
                shuffled.append(len(random_early & future) / len(future))
        per_request.append(
            {
                "request_id": data["request_id"],
                "domain": data["domain"],
                "positions": len(positions),
            }
        )
    if not per_request:
        raise ValueError("H4 requires held-out eval traces")
    return {
        "requests": per_request,
        "future_union_recall": summarize(coverage),
        "shuffled_token_control": summarize(shuffled),
        "uniform_independent_expected_recall": profile["k"] / profile["experts"],
        "per_loop_overlap": {r: summarize(x) for r, x in by_loop.items()},
        "marginal_expert_mae": sum(marginal_error) / len(marginal_error)
        if marginal_error
        else None,
        "marginal_rank_correlation": rank_correlation(pred_cost, actual_cost),
        "note": "Oracle-gain recovery is evaluated separately in common-candidate replay; overlap alone is not speedup",
    }


def head_prediction(head, data, position, hc):
    begin = max(0, position - hc["context_window"])
    features = (
        data["features"][hc["shallow_depth"], begin : position + 1]
        .float()
        .cuda()
        .unsqueeze(0)
    )
    logits, state = head(features, last_only=True)
    return logits[0, -1], state[0, -1]


def cost_routes(data, position, *, predicted, history=None):
    lookup = {(v["layer"], v["loop"]): i for i, v in enumerate(data["topology"])}
    result = {}
    for i, v in enumerate(data["topology"]):
        if predicted and v["stage"] != "core" and history is not None:
            # Nonrecurrent layers have no shallow loop counterpart. Use previous
            # committed-prefix routing, never the candidate's future coda route.
            ids = history["routes"][i, -1]
        else:
            visit = lookup[(v["layer"], 0)] if predicted and v["stage"] == "core" else i
            ids = data["routes"][visit, position]
        result[str(i)] = [int(e) for e in ids.tolist()]
    return result


@torch.inference_mode()
def build_events(adapter, trace_dir, output, cfg, *, checkpoint=None):
    """Fully materialize fixed candidate sets once; policies only replay this file.

    Off-path candidates get *their own* causal teacher evaluation. Teacher routes
    and correctness labels are evaluator-only fields, never scheduler features.
    Shallow exact-route extraction here is expensive offline instrumentation.
    """
    from .heads import load_head
    from .core import suffix_candidates, merge_paths

    head, _ = load_head(checkpoint) if checkpoint else (None, None)
    if head is not None and head.hidden != adapter.hidden:
        raise ValueError("Head/model hidden dimensions differ")
    events = []
    for path in sorted(Path(trace_dir).glob("*.pt")):
        trace = torch.load(path, map_location="cpu", weights_only=True)
        if trace["split"] != "eval":
            continue
        start = trace["generated_start"]
        stop = min(
            len(trace["token_ids"]) - 1, start + cfg["replay"]["positions_per_request"]
        )
        for at in range(start, stop, cfg["replay"]["stride"]):
            prefix = trace["token_ids"][:at].tolist()
            paths = suffix_candidates(
                prefix, max_depth=cfg["head"]["horizon"], cap=cfg["replay"]["cap"]
            )
            base = adapter.trace(prefix)
            if head is not None:
                logits, _ = head_prediction(head, base, len(prefix) - 1, cfg["head"])
                primary = tuple(logits.argmax(-1).cpu().tolist())
                paths.append(primary)
                for token in (
                    logits[0].topk(cfg["replay"]["root_width"]).indices.cpu().tolist()
                ):
                    paths.append((token,))
                    paths.extend(
                        (token,) + tail
                        for tail in suffix_candidates(
                            prefix,
                            anchors=[token],
                            max_depth=cfg["head"]["horizon"] - 1,
                        )
                    )
            topology = merge_paths(paths, cap=cfg["replay"]["cap"])
            ancestor_tokens = {-1: []}
            nodes = []
            for node_id, parent, token in topology:
                ancestor_tokens[node_id] = ancestor_tokens[parent] + [token]
                branch = ancestor_tokens[node_id]
                # Scratch exact request per candidate branch. No sibling visibility/state reuse.
                exact = adapter.trace(prefix + branch)
                parent_pos = len(prefix) + len(branch) - 2
                node_pos = parent_pos + 1
                logit, state = (
                    head_prediction(head, exact, parent_pos, cfg["head"])
                    if head
                    else (None, None)
                )
                siblings = sum(p == parent for _, p, _ in topology)
                probability = (
                    float(
                        torch.sigmoid(
                            head.acceptance_logits(
                                state[0], torch.tensor(token, device="cuda"), logit[0]
                            )
                            / head.gate_temperature
                        )
                    )
                    if head
                    else 0.5 / siblings
                )
                screening = (
                    {"full": int(logit[0].argmax()) == token}
                    if head is not None
                    else {}
                )
                if head is not None:
                    for renorm in [False, True]:
                        for quota in cfg["screen"]["quotas"]:
                            variant = f"{'renorm' if renorm else 'noren'}_q{quota}"
                            approx = adapter.trace(
                                prefix + branch,
                                screen=dict(
                                    prefix_len=len(prefix),
                                    quota=quota,
                                    noise=cfg["screen"]["noise"],
                                    renorm=renorm,
                                    gamma=1.0,
                                ),
                            )
                            prediction, _ = head_prediction(
                                head, approx, parent_pos, cfg["head"]
                            )
                            screening[variant] = int(prediction[0].argmax()) == token
                nodes.append(
                    dict(
                        id=node_id,
                        parent=parent,
                        token=token,
                        conditional_p=probability,
                        estimated=cost_routes(
                            exact, node_pos, predicted=True, history=base
                        ),
                        actual=cost_routes(exact, node_pos, predicted=False),
                        teacher_token=int(exact["final_top1"][parent_pos]),
                        screen=screening,
                        generation_pass=probability
                        >= cfg["replay"]["generation_threshold"],
                    )
                )
            # Independent sigmoid gates do not define a normalized sibling distribution.
            # Project mass to <=1; preserve rankings and record raw values for calibration audit.
            for n in nodes:
                n["raw_gate_probability"] = n["conditional_p"]
            for parent in {-1, *[n["id"] for n in nodes]}:
                children = [n for n in nodes if n["parent"] == parent]
                mass = sum(n["conditional_p"] for n in children)
                for n in children:
                    n["conditional_p"] /= max(1.0, mass)
            event = dict(
                request_id=trace["request_id"],
                domain=trace["domain"],
                position=at,
                base_estimated=cost_routes(base, len(prefix) - 1, predicted=True),
                base_actual=cost_routes(base, len(prefix) - 1, predicted=False),
                fallback_token=int(base["final_top1"][-1]),
                nodes=nodes,
                generated_prefix_len=len(prefix),
                probability_source="trained_gate_projected"
                if head
                else "uncalibrated_suffix_control",
                screen_available=head is not None,
            )
            events.append(event)
            print(
                json.dumps(
                    {
                        "candidate_event": len(events),
                        "request": trace["request_id"],
                        "nodes": len(nodes),
                    }
                ),
                flush=True,
            )
    if not events:
        raise ValueError("No eval events generated")
    with Path(output).open("x") as fp:
        for event in events:
            fp.write(json.dumps(event, ensure_ascii=False) + "\n")
    return {
        "events": len(events),
        "candidate_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        "note": "Offline common candidates; actual expert sets and teacher tokens are evaluator only",
    }
