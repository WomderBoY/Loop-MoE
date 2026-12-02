"""Frozen-backbone dense multi-token head and candidate-conditioned gate (H2).

Head train, gate train, temperature calibration and final evaluation use disjoint
request groups. BCE is a training loss, not a guarantee of calibration.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from .metrics import binary_metrics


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
        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1)
        scalar = torch.stack((top2[..., 0], top2[..., 0] - top2[..., 1], entropy), -1)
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
    data = torch.load(path, map_location="cpu", weights_only=True)
    depth = cfg["shallow_depth"]
    features, ids = data["features"][depth], data["token_ids"]
    start, stop = max(0, data["generated_start"] - 1), len(ids) - cfg["horizon"]
    for at in range(start, stop, cfg["train_window"]):
        end = min(stop, at + cfg["train_window"])
        begin = max(0, at - cfg["context_window"])
        # All supervised positions are on the model-generated trajectory.
        x = features[begin:end].float().to(device).unsqueeze(0)
        targets = torch.stack(
            [ids[at + h : end + h] for h in range(1, cfg["horizon"] + 1)], -1
        ).to(device)
        teacher = data["final_top1"][at:end].to(device)
        yield x, targets, teacher, at - begin


def train_heads(trace_dir, output, cfg):
    torch.manual_seed(cfg["seed"])
    hc = cfg["head"]
    train, calibration, evaluate = [
        trace_files(trace_dir, split) for split in ["train", "calibration", "eval"]
    ]
    # Calibration request groups split again: never fit temperature on gate train examples.
    gate_train = [
        p
        for p in calibration
        if int(hashlib.sha256(p.name.encode()).hexdigest()[:8], 16) % 2 == 0
    ]
    gate_calib = [p for p in calibration if p not in gate_train]
    if any(not split for split in [train, gate_train, gate_calib, evaluate]):
        raise ValueError(
            "Need nonempty disjoint head-train, gate-train, gate-calibration and eval request groups; collect more prompts"
        )
    first = torch.load(train[0], map_location="cpu", weights_only=True)
    for path in train + calibration + evaluate:
        meta_data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            meta_data.get("model", cfg["model"]) != cfg["model"]
            or meta_data["feature_kind"] != first["feature_kind"]
        ):
            raise ValueError("Mixed model or feature definitions in head data")
    head = DraftHead(first["features"].shape[-1], first["vocab_size"], hc).cuda()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=hc["learning_rate"], weight_decay=0.01
    )
    for epoch in range(hc["epochs"]):
        head.train()
        losses = []
        for path in train:
            for x, targets, _, offset in _windows(path, hc, "cuda"):
                logits, _ = head(x)
                logits = logits[0, offset:]
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, head.vocab), targets.reshape(-1)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
        if not losses:
            raise ValueError(
                "No valid training windows; increase generated tokens beyond head horizon"
            )
        print(
            json.dumps({"head_epoch": epoch + 1, "ce": sum(losses) / len(losses)}),
            flush=True,
        )
    for param in head.parameters():
        param.requires_grad_(False)
    for param in head.gate.parameters():
        param.requires_grad_(True)
    head.eval()
    optimizer = torch.optim.AdamW(head.gate.parameters(), lr=hc["gate_learning_rate"])
    for epoch in range(hc["gate_epochs"]):
        for path in gate_train:
            for x, _, teacher, offset in _windows(path, hc, "cuda"):
                with torch.no_grad():
                    logits, state = head(x)
                    logits, state = logits[0, offset:, 0], state[0, offset:, 0]
                    candidates = logits.topk(2, -1).indices
                for rank in range(2):
                    candidate = candidates[:, rank]
                    pred = head.acceptance_logits(state, candidate, logits)
                    target = (candidate == teacher).float()
                    loss = nn.functional.binary_cross_entropy_with_logits(pred, target)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
    # Temperature scaling by held-out BCE; cannot promise ECE before measuring it.
    gate_logits, gate_labels = [], []
    with torch.no_grad():
        for path in gate_calib:
            for x, _, teacher, offset in _windows(path, hc, "cuda"):
                logits, state = head(x)
                logits, state = logits[0, offset:, 0], state[0, offset:, 0]
                for candidate in logits.topk(2, -1).indices.unbind(-1):
                    gate_logits.append(head.acceptance_logits(state, candidate, logits))
                    gate_labels.append((candidate == teacher).float())
    if not gate_logits:
        raise ValueError("No gate calibration windows")
    g, y = torch.cat(gate_logits), torch.cat(gate_labels)
    temps = torch.logspace(-1, 1, 81, device="cuda")
    loss = nn.functional.binary_cross_entropy_with_logits(
        g[None, :] / temps[:, None], y[None, :].expand(len(temps), -1), reduction="none"
    ).mean(-1)
    head.gate_temperature.copy_(temps[loss.argmin()])
    summary = evaluate_heads(head, evaluate, hc)
    summary.update(
        parameter_count=sum(p.numel() for p in head.parameters()),
        train_requests=len(train),
        gate_train_requests=len(gate_train),
        gate_calibration_requests=len(gate_calib),
        eval_requests=len(evaluate),
        temperature=float(head.gate_temperature),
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
            "feature_kind": first["feature_kind"],
            "summary": summary,
        },
        output,
    )
    return summary


@torch.inference_mode()
def evaluate_heads(head, paths, cfg):
    labels, gate_probs = [], []
    correct, total = [0] * cfg["horizon"], [0] * cfg["horizon"]
    for path in paths:
        for x, targets, teacher, offset in _windows(path, cfg, "cuda"):
            logits, state = head(x)
            logits, state = logits[0, offset:], state[0, offset:]
            pred = logits.argmax(-1)
            for h in range(cfg["horizon"]):
                correct[h] += int((pred[:, h] == targets[:, h]).sum())
                total[h] += targets.shape[0]
            labels.extend((pred[:, 0] == teacher).int().cpu().tolist())
            gate_probs.extend(
                torch.sigmoid(
                    head.acceptance_logits(state[:, 0], pred[:, 0], logits[:, 0])
                    / head.gate_temperature
                )
                .cpu()
                .tolist()
            )
    if not labels:
        raise ValueError("No held-out generated positions")
    return {
        "offset_agreement": [a / b if b else None for a, b in zip(correct, total)],
        "gate": binary_metrics(gate_probs, labels),
    }
