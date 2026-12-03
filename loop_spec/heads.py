"""Frozen-backbone dense multi-token head and candidate-conditioned gate (H2).

Head train, gate train, temperature calibration and final evaluation use disjoint
request groups. BCE is a training loss, not a guarantee of calibration.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import torch
from torch import nn
from .metrics import binary_metrics


def _report(phase, step, total, **metrics):
    print("::orx:: " + json.dumps(dict(phase=phase, step=step, of=total, unit="requests", m=metrics)), flush=True)


class DraftHead(nn.Module):
    def __init__(self, hidden, vocab, cfg):
        super().__init__()
        self.cfg, self.hidden, self.vocab = cfg, hidden, vocab
        width = cfg["width"]
        self.input = nn.Linear(hidden, width)
        layer = nn.TransformerEncoderLayer(
            width,
            cfg["heads"],
            4 * width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.trunk = nn.TransformerEncoder(
            layer, cfg["depth"], enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(width)
        self.horizon = nn.Parameter(torch.empty(cfg["horizon"], width))
        nn.init.normal_(self.horizon, std=0.02)
        self.readout = nn.Linear(width, vocab, bias=False)  # shared across offsets
        self.gate = nn.Sequential(
            nn.Linear(2 * width + 3, cfg["gate_width"]),
            nn.GELU(),
            nn.Linear(cfg["gate_width"], 1),
        )
        self.register_buffer("gate_temperature", torch.ones(()))

    def states(self, features):
        x = self.input(features)
        length = x.shape[1]
        causal = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        return self.norm(self.trunk(x, mask=causal))

    def forward(self, features, *, last_only=False):
        states = self.states(features)
        if last_only:
            states = states[:, -1:]
        states = self.norm(states.unsqueeze(2) + self.horizon[None, None, :, :])
        return self.readout(states), states

    def acceptance_logits(self, states, candidates, logits):
        # Candidate embedding is tied to the vocabulary readout, not the teacher.
        emb = nn.functional.embedding(candidates, self.readout.weight)
        prob = logits.softmax(-1)
        top2 = prob.topk(2, dim=-1).values
        candidate_prob = prob.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
        competitor = torch.where(candidates == logits.argmax(-1), top2[..., 1], top2[..., 0])
        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1)
        scalar = torch.stack((candidate_prob, candidate_prob - competitor, entropy), -1)
        return self.gate(torch.cat((states, emb, scalar), -1)).squeeze(-1)


def load_head(path, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    head = DraftHead(
        checkpoint["hidden"], checkpoint["vocab"], checkpoint["head_config"]
    )
    head.load_state_dict(checkpoint["state"])
    return head.to(device).eval(), checkpoint


def trace_files(trace_dir, split):
    paths = []
    for path in sorted(Path(trace_dir).glob("*.pt")):
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["split"] == split:
            paths.append(path)
    return paths


def _windows(path, cfg, device):
    from .head_data import window_batches

    data = torch.load(path, map_location="cpu", weights_only=True)
    depth = cfg["shallow_depth"]
    features, ids = data["features"][depth], data["token_ids"]
    for positions in window_batches(data["generated_start"], len(ids), cfg["horizon"],
                                    cfg["context_window"], cfg["train_window"]):
        x = torch.stack([features[max(0, at - cfg["context_window"]):at + 1]
                         for at in positions]).float().to(device)
        targets = torch.stack([torch.stack([ids[at + h] for h in range(1, cfg["horizon"] + 1)])
                               for at in positions]).to(device)
        teacher = data["final_top1"][positions].to(device)
        yield x, targets, teacher, 0


def train_heads(trace_dir, output, cfg, *, device="cuda"):
    from .head_data import request_groups

    torch.manual_seed(cfg["seed"])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    hc = cfg["head"]
    external_eval = cfg.get("inputs", {}).get("eval_trace_dir")
    groups = request_groups(trace_dir, os.path.expandvars(external_eval) if external_eval else None)
    train, gate_train, gate_calib, evaluate = [
        groups[key] for key in ["train", "gate_train", "gate_calibration", "eval"]
    ]
    manifests = {key: [str(path) for path in paths] for key, paths in groups.items()}
    Path(output).with_name("head_request_splits.json").write_text(json.dumps(manifests, indent=2) + "\n")
    first = torch.load(train[0], map_location="cpu", weights_only=True)
    audit_paths = train + gate_train + gate_calib + evaluate
    generation_alignment = {key: [] for key in ("train", "calibration", "eval")}
    _report("head_audit", 0, len(audit_paths))
    for done, path in enumerate(audit_paths, 1):
        meta_data = torch.load(path, map_location="cpu", weights_only=True)
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if (
            meta_data.get("model", cfg["model"]) != cfg["model"]
            or meta_data["feature_kind"] != first["feature_kind"]
            or meta_data["group"] != sidecar["group"]
            or meta_data["split"] != sidecar["split"]
            or meta_data["vocab_size"] != first["vocab_size"]
            or meta_data["features"].shape[-1] != first["features"].shape[-1]
        ):
            raise ValueError("Mixed model or feature definitions in head data")
        generation_alignment[meta_data["split"]].append(float(meta_data["cached_generation_vs_full_prefix_agreement"]))
        _report("head_audit", done, len(audit_paths))
        del meta_data
    print(json.dumps({"head_data_requests": {k: len(v) for k, v in groups.items()}, "initialization": "random dense head; backbone frozen"}), flush=True)
    head = DraftHead(first["features"].shape[-1], first["vocab_size"], hc).to(device)
    feature_kind = first["feature_kind"]
    del first
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=hc["learning_rate"], weight_decay=0.01
    )
    updates = 0
    _report("head_train", 0, hc["epochs"] * len(train))
    for epoch in range(hc["epochs"]):
        head.train()
        losses = []
        order = torch.randperm(len(train)).tolist()
        for completed, index in enumerate(order, 1):
            path = train[index]
            request_losses = []
            for x, targets, _, _ in _windows(path, hc, device):
                logits, _ = head(x, last_only=True)
                logits = logits[:, 0]
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, head.vocab), targets.reshape(-1)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                updates += 1
                request_losses.append(float(loss.detach()))
            losses.extend(request_losses)
            values = {"head_ce": sum(request_losses) / len(request_losses)} if request_losses else {}
            _report("head_train", epoch * len(train) + completed, hc["epochs"] * len(train), **values)
        if not losses:
            raise ValueError(
                "No valid training windows; increase generated tokens beyond head horizon"
            )
        print(
            json.dumps({"head_epoch": epoch + 1, "ce": sum(losses) / len(losses)}),
            flush=True,
        )
    del optimizer
    for param in head.parameters():
        param.requires_grad_(False)
    for param in head.gate.parameters():
        param.requires_grad_(True)
    head.eval()
    optimizer = torch.optim.AdamW(head.gate.parameters(), lr=hc["gate_learning_rate"])
    _report("gate_train", 0, hc["gate_epochs"] * len(gate_train))
    for epoch in range(hc["gate_epochs"]):
        for completed, path in enumerate(gate_train, 1):
            losses = []
            for x, _, teacher, _ in _windows(path, hc, device):
                with torch.no_grad():
                    logits, state = head(x, last_only=True)
                    logits, state = logits[:, 0, 0], state[:, 0, 0]
                    candidates = logits.topk(2, -1).indices
                for rank in range(2):
                    candidate = candidates[:, rank]
                    pred = head.acceptance_logits(state, candidate, logits)
                    target = (candidate == teacher).float()
                    loss = nn.functional.binary_cross_entropy_with_logits(pred, target)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
            values = {"gate_bce": sum(losses) / len(losses)} if losses else {}
            _report("gate_train", epoch * len(gate_train) + completed, hc["gate_epochs"] * len(gate_train), **values)
    del optimizer
    # Temperature scaling by held-out BCE; cannot promise ECE before measuring it.
    gate_logits, gate_labels = [], []
    _report("gate_calibration", 0, len(gate_calib))
    with torch.no_grad():
        for completed, path in enumerate(gate_calib, 1):
            for x, _, teacher, _ in _windows(path, hc, device):
                logits, state = head(x, last_only=True)
                logits, state = logits[:, 0, 0], state[:, 0, 0]
                # Calibrate the same top-1 candidate distribution used in H2 eval.
                # Top-2 training negatives are not silently mixed into calibration.
                candidate = logits.argmax(-1)
                gate_logits.append(head.acceptance_logits(state, candidate, logits))
                gate_labels.append((candidate == teacher).float())
            _report("gate_calibration", completed, len(gate_calib))
    if not gate_logits:
        raise ValueError("No gate calibration windows")
    g, y = torch.cat(gate_logits), torch.cat(gate_labels)
    temps = torch.logspace(-1, 1, 81, device=device)
    loss = nn.functional.binary_cross_entropy_with_logits(
        g[None, :] / temps[:, None], y[None, :].expand(len(temps), -1), reduction="none"
    ).mean(-1)
    head.gate_temperature.copy_(temps[loss.argmin()])
    _report("gate_calibration", len(gate_calib), len(gate_calib), gate_temperature=float(head.gate_temperature))
    summary = evaluate_heads(head, evaluate, hc, output=Path(output).with_name("h2_eval_predictions.jsonl"), device=device)
    summary.update(
        parameter_count=sum(p.numel() for p in head.parameters()),
        train_requests=len(train),
        gate_train_requests=len(gate_train),
        gate_calibration_requests=len(gate_calib),
        eval_requests=len(evaluate),
        temperature=float(head.gate_temperature),
        head_optimizer_updates=updates,
        cached_generation_vs_full_prefix_agreement_by_split={
            key: sum(values) / len(values) for key, values in generation_alignment.items()
        },
        initialization="random dense head; no backbone weight updates",
        official_dspark_accuracy="not measured in this custom-head pilot; independent control pending",
        budget_scope="First fixed-budget pilot; a low score does not falsify larger-data or pretrained-head alternatives",
        note="Teacher-trajectory multi-offset agreement; not autoregressive draft acceptance or measured speedup",
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": head.cpu().state_dict(),
            "head_config": hc,
            "hidden": head.hidden,
            "vocab": head.vocab,
            "model": cfg["model"],
            "feature_kind": feature_kind,
            "summary": summary,
        },
        output,
    )
    return summary


@torch.inference_mode()
def evaluate_heads(head, paths, cfg, *, output=None, device="cuda"):
    labels, gate_probs = [], []
    correct, total = [0] * cfg["horizon"], [0] * cfg["horizon"]
    per_request = []
    predictions = []
    _report("h2_eval", 0, len(paths))
    for completed, path in enumerate(paths, 1):
        meta = json.loads(path.with_suffix(".json").read_text())
        req_labels, req_probs = [], []
        req_correct, req_total = [0] * cfg["horizon"], 0
        for x, targets, teacher, _ in _windows(path, cfg, device):
            logits, state = head(x, last_only=True)
            logits, state = logits[:, 0], state[:, 0]
            pred = logits.argmax(-1)
            for h in range(cfg["horizon"]):
                matches = int((pred[:, h] == targets[:, h]).sum())
                correct[h] += matches
                req_correct[h] += matches
                total[h] += targets.shape[0]
            req_total += targets.shape[0]
            req_labels.extend((pred[:, 0] == teacher).int().cpu().tolist())
            req_probs.extend(
                torch.sigmoid(
                    head.acceptance_logits(state[:, 0], pred[:, 0], logits[:, 0])
                    / head.gate_temperature
                )
                .cpu()
                .tolist()
            )
        labels.extend(req_labels)
        gate_probs.extend(req_probs)
        if req_labels:
            per_request.append(dict(request_id=meta["request_id"], domain=meta["domain"],
                                    positions=req_total, correct_by_offset=req_correct,
                                    gate=binary_metrics(req_probs, req_labels)))
            predictions.append(dict(request_id=meta["request_id"], domain=meta["domain"],
                                    gate_probabilities=req_probs, gate_labels=req_labels))
        _report("h2_eval", completed, len(paths))
    if not labels:
        raise ValueError("No held-out generated positions")
    if output is not None:
        Path(output).write_text("".join(json.dumps(row) + "\n" for row in predictions))
    gate = binary_metrics(gate_probs, labels)
    agreement = [a / b if b else None for a, b in zip(correct, total)]
    measured = {f"offset_{h + 1}": value for h, value in enumerate(agreement) if value is not None}
    measured.update(gate_ece=gate["ece"], gate_brier=gate["brier"], teacher_agreement=gate["agreement"])
    if gate["auroc"] is not None:
        measured["gate_auroc"] = gate["auroc"]
    _report("h2_eval", len(paths), len(paths), **measured)
    domains = {}
    for domain in sorted({row["domain"] for row in per_request}):
        rows = [r for r in per_request if r["domain"] == domain]
        n = sum(r["positions"] for r in rows)
        raw = [r for r in predictions if r["domain"] == domain]
        domains[domain] = dict(requests=len(rows), positions=n,
                               offset_agreement=[sum(r["correct_by_offset"][h] for r in rows) / n for h in range(cfg["horizon"])],
                               gate=binary_metrics([p for r in raw for p in r["gate_probabilities"]],
                                                   [y for r in raw for y in r["gate_labels"]]))
    return {
        "offset_agreement": agreement,
        "positions_by_offset": total,
        "gate": gate,
        "by_domain": domains,
        "per_request": per_request,
        "excluded_no_windows": len(paths) - len(per_request),
    }
