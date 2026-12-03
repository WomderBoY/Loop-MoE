"""Request-level H2 split audit, independent of Torch and model execution."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path


def window_batches(generated_start, length, horizon, context_window, batch_size):
    """Batch anchors with equal context length; never pad or see a future token.

    Each anchor uses exactly the same <=context_window+1 inputs as online
    head_prediction, including after the first anchor in a training batch.
    """
    if not 1 <= generated_start <= length or min(horizon, batch_size) < 1 or context_window < 0:
        raise ValueError("Invalid generated region or head window")
    for at in range(generated_start - 1, length - horizon, batch_size):
        groups = {}
        for position in range(at, min(length - horizon, at + batch_size)):
            size = min(context_window + 1, position + 1)
            groups.setdefault(size, []).append(position)
        yield from groups.values()


def request_groups(trace_dir, eval_trace_dir=None):
    groups = {key: [] for key in ("train", "gate_train", "gate_calibration", "eval")}
    seen = {}
    directories = [Path(trace_dir)]
    if eval_trace_dir is not None and Path(eval_trace_dir).resolve() != directories[0].resolve():
        directories.append(Path(eval_trace_dir))
    for directory in directories:
        if not directory.is_dir():
            raise ValueError(f"Trace directory is unavailable: {directory}")
        for path in sorted(directory.glob("*.pt")):
            meta = json.loads(path.with_suffix(".json").read_text())
            split, fingerprint = meta["split"], meta["group"]
            if split not in {"train", "calibration", "eval"} or not fingerprint:
                raise ValueError(f"Invalid request metadata: {path}")
            if directory != directories[0] and split != "eval":
                raise ValueError("External evaluation directory must contain eval requests only")
            if fingerprint in seen:
                raise ValueError(f"Duplicate request group across traces: {path} and {seen[fingerprint]}")
            seen[fingerprint] = str(path)
            if split == "calibration":
                parity = int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16) % 2
                split = "gate_train" if parity == 0 else "gate_calibration"
            groups[split].append(path)
    if any(not paths for paths in groups.values()):
        raise ValueError("Need nonempty disjoint head-train, gate-train, gate-calibration and eval request groups")
    return groups
