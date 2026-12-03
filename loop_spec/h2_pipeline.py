"""Collect training-only traces, then train in a fresh process after vLLM exits.

The existing H4 evaluation requests remain evaluation-only. All GPU operations
are child stages of the tracked run and retain the ordinary idle-GPU guard.
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def run(args, cfg):
    from .cli import report, write

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = cfg["inputs"]
    evaluate = Path(os.path.expandvars(inputs["eval_trace_dir"]))
    evaluation = sorted(evaluate.glob("*.pt"))
    if not evaluation:
        raise ValueError("H2 requires the completed H4 evaluation traces")
    fingerprints = set()
    metadata_digests = {}
    for path in evaluation:
        sidecar = path.with_suffix(".json")
        meta = json.loads(sidecar.read_text())
        if meta["split"] != "eval" or meta["group"] in fingerprints:
            raise ValueError("External H4 requests must be unique and eval-only")
        fingerprints.add(meta["group"])
        metadata_digests[path.name] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    prompts = out / "training_prompts.jsonl"
    report("data", total=len(cfg["data"]["domains"]))
    subprocess.run(
        [sys.executable, "scripts/prepare_loop_spec_prompts.py", "--only-train",
         "--domains", *cfg["data"]["domains"], "--train-per-domain",
         str(cfg["data"]["train_per_domain"]), "--output", str(prompts)],
        check=True,
    )
    rows = [json.loads(line) for line in prompts.read_text().splitlines() if line.strip()]
    for row in rows:
        canonical = json.dumps(row.get("messages", row.get("prompt")), ensure_ascii=False, sort_keys=True)
        group = hashlib.sha256(canonical.encode()).hexdigest()
        if row["split"] not in {"train", "calibration"} or group in fingerprints:
            raise ValueError("Training prompts overlap held-out evaluation or repeat another request")
        fingerprints.add(group)
    from .readiness import check

    readiness = check(
        cfg, args.model_dir, prompts, tensor_checks=True, head_check=True,
        progress=lambda done, total: report("readiness", done, total),
    )
    write(out / "readiness.json", readiness)
    write(out / "trace_inputs.json", {
        "training_prompts_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "new_requests": len(rows),
        "external_eval_trace_dir": str(evaluate),
        "external_eval_requests": len(evaluation),
        "eval_metadata_sha256": metadata_digests,
        "evaluation_policy": "H4 eval-only data reused unchanged; no eval request enters any fitting group",
        "training_budget": cfg["head"],
        "collect_max_new_tokens": cfg["collect"]["max_new_tokens"],
    })
    common = [sys.executable, "-m", "loop_spec.cli", "--config", args.config,
              "--model-dir", args.model_dir, "--out-dir", str(out),
              "--trace-dir", str(out / "traces")]
    if args.xllm_loop_dir:
        common.extend(["--xllm-loop-dir", args.xllm_loop_dir])
    subprocess.run([*common, "--stage", "collect", "--prompts", str(prompts)], check=True)
    # The collect process has exited, releasing all backbone weights/KV memory.
    # A new training process owns its own GPU reservation and optimizer.
    subprocess.run([*common, "--stage", "train"], check=True)
