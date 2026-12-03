"""H2 input checks that never load a backbone or initialize a CUDA context.

Run on the server with --tensor-checks to inspect cached evaluation tensors and
Safetensors headers on CPU, including while every GPU is occupied.
"""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import io
import os
import platform
import subprocess
import sys
from pathlib import Path
import tempfile

from .config import PROFILES, load, topology


def _exercise_head_worker():
    """Run a tiny synthetic CPU integration check on Linux, never on the Mac.

    Uses the production training/calibration/evaluation functions. Its data,
    checkpoint and diagnostic metrics are discarded, never shown as research
    measurements. It does not use target weights or a CUDA device.
    """
    if platform.system() != "Linux":
        raise RuntimeError("Synthetic head training checks are server-only; do not run on the Mac")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU head worker requires GPUs hidden before importing Torch")
    import torch
    from .heads import train_heads, load_head

    cuda_before = torch.cuda.is_initialized()
    if cuda_before or torch.cuda.is_available():
        raise RuntimeError("CPU head worker can see or has initialized a CUDA device")

    cfg = dict(seed=17, model="inkling", head=dict(
        width=8, heads=2, depth=1, horizon=2, gate_width=4,
        shallow_depth=0, context_window=3, train_window=2,
        epochs=1, learning_rate=1e-4, gate_epochs=1, gate_learning_rate=1e-3,
    ))
    with tempfile.TemporaryDirectory(prefix="loop-spec-head-api-check-") as folder:
        root = Path(folder)
        traces = root / "traces"
        traces.mkdir()
        names = [("head", "train"), ("eval", "eval")]
        for parity in (0, 1):
            name = next(f"cal-{i}" for i in range(100)
                        if int(hashlib.sha256(f"cal-{i}.pt".encode()).hexdigest()[:8], 16) % 2 == parity)
            names.append((name, "calibration"))
        for name, split in names:
            path = traces / f"{name}.pt"
            data = dict(
                request_id=name, group=name, split=split, domain="synthetic",
                model="inkling", vocab_size=16, feature_kind="synthetic-cpu-api-check",
                features=torch.arange(64, dtype=torch.float32).reshape(1, 8, 8) / 64,
                token_ids=torch.arange(8, dtype=torch.int64), final_top1=torch.arange(1, 9, dtype=torch.int64),
                generated_start=4, cached_generation_vs_full_prefix_agreement=1.0,
            )
            torch.save(data, path)
            path.with_suffix(".json").write_text(json.dumps({key: data[key] for key in ("request_id", "group", "split", "domain")}))
        # Suppress synthetic losses and progress so the real run's card never
        # mistakes this functional test for H2 training or held-out scores.
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with redirect_stdout(io.StringIO()):
                summary = train_heads(traces, root / "head.pt", cfg, device="cpu")
                head, checkpoint = load_head(root / "head.pt", device="cpu")
        finally:
            torch.set_num_threads(previous_threads)
        if summary["head_optimizer_updates"] != 2 or summary["eval_requests"] != 1:
            raise RuntimeError("Synthetic head path did not complete the expected updates/evaluation")
        if checkpoint["summary"] != summary or head.hidden != 8 or head.vocab != 16:
            raise RuntimeError("Synthetic head checkpoint failed to round-trip")
        if not (root / "h2_eval_predictions.jsonl").is_file():
            raise RuntimeError("Synthetic evaluation did not save predictions")
        if any(parameter.device.type != "cpu" for parameter in head.parameters()):
            raise RuntimeError("Synthetic head parameters are not all on CPU")
    if torch.cuda.is_initialized() != cuda_before:
        raise RuntimeError("Synthetic CPU check unexpectedly initialized CUDA")
    return dict(status="passed", cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                cuda_available=False, cuda_initialized=False, worker_pid=os.getpid(),
                head_optimizer_updates=summary["head_optimizer_updates"],
                checkpoint_roundtrip=True,
                scope="synthetic CPU functional check; no scientific scores")


def exercise_head():
    """Run the CPU check in a fresh interpreter with all GPUs hidden.

    Pinned Torch2.14 AdamW checks the current accelerator stream even for CPU
    parameters (Optimizer._accelerator_graph_capture_health_check). Supplying
    device='cpu' alone therefore does not guarantee a context-free process.
    The mask must be applied before Torch imports, without altering the parent
    or the subsequent real training process's visible devices.
    """
    if platform.system() != "Linux":
        raise RuntimeError("Synthetic head training checks are server-only; do not run on the Mac")
    worker_env = dict(os.environ)
    worker_env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    completed = subprocess.run(
        [sys.executable, "-m", "loop_spec.readiness", "--exercise-head-worker"],
        env=worker_env, capture_output=True, text=True, timeout=120,
    )
    if completed.returncode:
        sys.stderr.write(completed.stderr)
        raise RuntimeError("Isolated CPU head functional check failed; see worker traceback above")
    result = json.loads(completed.stdout)
    if (result.get("status") != "passed" or result.get("cuda_visible_devices") != ""
            or result.get("cuda_available") is not False or result.get("cuda_initialized") is not False):
        raise RuntimeError("CPU head worker did not certify GPU isolation")
    return result


def check(cfg, model_dir, prompts, *, tensor_checks=False, head_check=False, progress=None):
    progress = progress or (lambda *args: None)
    expected = cfg.get("readiness", {}).get("eval_requests", 64)
    total, done = 3 + (expected if tensor_checks else 0) + int(head_check), 0
    progress(done, total)
    for key in ("horizon", "train_window", "context_window", "epochs", "gate_epochs"):
        if cfg["head"][key] < 1:
            raise ValueError(f"head.{key} must be positive")
    model_path = Path(model_dir) / cfg["local_dir"]
    json.loads((model_path / "config.json").read_text())
    indices = sorted(model_path.glob("*.safetensors.index.json"))
    if indices:
        names = set()
        for index in indices:
            names.update(json.loads(index.read_text())["weight_map"].values())
        weights = [model_path / name for name in sorted(names)]
    else:
        weights = sorted(model_path.glob("*.safetensors"))
    if not weights or any(not path.is_file() or path.stat().st_size == 0 for path in weights):
        raise ValueError("Model cache has no complete set of nonempty weight shards")
    done += 1
    progress(done, total)
    eval_dir = Path(os.path.expandvars(cfg["inputs"]["eval_trace_dir"]))
    paths = sorted(eval_dir.glob("*.pt"))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} held-out traces; found {len(paths)}")
    seen, eval_metadata = set(), {}
    for path in paths:
        raw = path.with_suffix(".json").read_bytes()
        meta = json.loads(raw)
        if meta["split"] != "eval" or meta["group"] in seen:
            raise ValueError("Evaluation requests must be unique and eval-only")
        if meta["generated_tokens"] <= cfg["head"]["horizon"] or path.stat().st_size == 0:
            raise ValueError("Held-out trace lacks usable generated positions")
        seen.add(meta["group"])
        eval_metadata[path.name] = hashlib.sha256(raw).hexdigest()
    done += 1
    progress(done, total)
    prompt_path = Path(prompts)
    rows = [json.loads(line) for line in prompt_path.read_text().splitlines() if line.strip()]
    wanted = len(cfg["data"]["domains"]) * cfg["data"]["train_per_domain"]
    if len(rows) != wanted:
        raise ValueError(f"Expected {wanted} training-source prompts; found {len(rows)}")
    fitting = {key: 0 for key in ("train", "gate_train", "gate_calibration")}
    for row in rows:
        canonical = json.dumps(row.get("messages", row.get("prompt")), ensure_ascii=False, sort_keys=True)
        group = hashlib.sha256(canonical.encode()).hexdigest()
        if row["split"] not in {"train", "calibration"} or group in seen:
            raise ValueError("Training-source prompts repeat or overlap evaluation")
        seen.add(group)
        split = row["split"]
        if split == "calibration":
            name = group[:24] + ".pt"
            parity = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 2
            split = "gate_train" if parity == 0 else "gate_calibration"
        fitting[split] += 1
    if not all(fitting.values()):
        raise ValueError("Prompt selection leaves an empty fitting group")
    # Prove the run output directory supports atomic file creation before GPU work.
    with tempfile.TemporaryFile(dir=prompt_path.parent) as fp:
        fp.write(b"loop-spec-readiness\n")
    done += 1
    progress(done, total)
    tensor_summary = None
    if tensor_checks:
        import torch
        from safetensors import safe_open

        cuda_before = torch.cuda.is_initialized()
        for path in weights:
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                if not shard.keys():
                    raise ValueError("Empty model weight shard")
        profile = PROFILES[cfg["model"]]
        for path in paths:
            data = torch.load(path, map_location="cpu", weights_only=True)
            ids, features, routes = data["token_ids"], data["features"], data["routes"]
            meta = json.loads(path.with_suffix(".json").read_text())
            if data["model"] != cfg["model"] or data["group"] != meta["group"] or data["split"] != "eval":
                raise ValueError("Evaluation tensor and metadata identity mismatch")
            if data["topology"] != topology(cfg["model"]) or ids.ndim != 1:
                raise ValueError("Evaluation tensor has the wrong model topology or token axis")
            expected_hidden = profile["hidden"] or features.shape[-1]
            if list(features.shape) != [profile["loops"], len(ids), expected_hidden]:
                raise ValueError("Evaluation feature axes do not match the head input")
            if list(routes.shape) != [len(data["topology"]), len(ids), profile["k"]]:
                raise ValueError("Evaluation route axes do not match the native model")
            if data["final_top1"].shape != ids.shape or not 1 <= data["generated_start"] < len(ids):
                raise ValueError("Evaluation labels are not aligned with token positions")
            if ids.dtype != torch.int64 or data["final_top1"].dtype != torch.int64:
                raise ValueError("Evaluation token and teacher labels must be int64")
            if len(ids) - data["generated_start"] != meta["generated_tokens"]:
                raise ValueError("Evaluation generation lengths disagree with metadata")
            if not 0 <= data["cached_generation_vs_full_prefix_agreement"] <= 1:
                raise ValueError("Evaluation generation/full-prefix comparison is invalid")
            if not bool(((ids >= 0) & (ids < data["vocab_size"])).all()):
                raise ValueError("Evaluation token IDs exceed the model vocabulary")
            current = (data["vocab_size"], features.shape[-1], data["feature_kind"])
            if tensor_summary is not None and current != tensor_summary:
                raise ValueError("Evaluation traces have mixed vocabulary or feature definitions")
            tensor_summary = current
            done += 1
            progress(done, total)
    functional = exercise_head() if head_check else None
    if head_check:
        done += 1
        progress(done, total)
    if tensor_checks and torch.cuda.is_initialized() != cuda_before:
        raise RuntimeError("CPU readiness checks unexpectedly initialized CUDA")
    return dict(
        status="ready", tensor_checks=tensor_checks, gpu_operations=0,
        training_prompts=len(rows), fitting_prompt_groups=fitting,
        eval_requests=len(paths), eval_metadata_sha256=eval_metadata,
        prompt_sha256=hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        model_shards={path.name: path.stat().st_size for path in weights},
        eval_tensor_definition=tensor_summary,
        head_functional_check=functional,
        scope="Input integrity and CPU interfaces; GPU kernels, memory capacity and head training still require their run",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--model-dir")
    parser.add_argument("--prompts")
    parser.add_argument("--tensor-checks", action="store_true")
    parser.add_argument("--exercise-head", action="store_true", help="Tiny synthetic head train/calibrate/eval check; Linux server only")
    parser.add_argument("--output")
    parser.add_argument("--exercise-head-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.exercise_head_worker:
        print(json.dumps(_exercise_head_worker()))
        return
    if not args.model_dir or not args.prompts:
        parser.error("--model-dir and --prompts are required for input readiness checks")
    result = check(load(args.config), args.model_dir, args.prompts, tensor_checks=args.tensor_checks, head_check=args.exercise_head)
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
