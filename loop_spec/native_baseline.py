"""Optional production AR/official DSpark baseline; no custom sparse verifier.

Run only after notification of free GPUs, through the same fixed run entry.
Each mode gets a fresh worker to avoid stale captured graphs and cache state.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from .metrics import summarize


def run(cfg, model_path, trace_dir, out_dir):
    if cfg["model"] != "inkling":
        raise ValueError("Official DSpark baseline is Inkling only")
    jobs = [
        (block, mode)
        for block in range(cfg["baseline"]["blocks"])
        for mode in ["ar", "dspark"]
    ]
    random.Random(cfg["seed"]).shuffle(jobs)
    config_path = Path(out_dir) / "baseline-effective-config.json"
    config_path.write_text(json.dumps(cfg))
    paths = []
    for block, mode in jobs:
        path = Path(out_dir) / f"native-{mode}-{block}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "loop_spec.native_baseline",
                "--worker",
                mode,
                "--config",
                str(config_path),
                "--model",
                str(model_path),
                "--traces",
                str(trace_dir),
                "--output",
                str(path),
            ],
            check=True,
        )
        paths.append(path)
    result = {
        "kind": "native_vllm_wall_clock_baselines",
        "workers": [json.loads(p.read_text()) for p in paths],
        "note": "AR vs official DSpark, native verifier experts unchanged. No custom method speedup implied.",
    }
    # Paired token equality is a diagnostic in quantized dtype, not a FP32 proof.
    reference = {}
    equality = []
    for worker in result["workers"]:
        for row in worker["rows"]:
            key = (row["batch"], row["context"])
            if key not in reference:
                reference[key] = row["tokens"]
            equality.append(
                dict(
                    mode=worker["mode"],
                    batch=key[0],
                    context=key[1],
                    same_tokens=row["tokens"] == reference[key],
                )
            )
    result["paired_token_equality"] = equality
    return result


def worker(args):
    import os

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams

    cfg = json.loads(Path(args.config).read_text())
    data = []
    for path in sorted(Path(args.traces).glob("*.pt")):
        trace = torch.load(path, map_location="cpu", weights_only=True)
        if trace["split"] == "eval":
            data.append(trace["token_ids"].tolist())
    if not data:
        raise ValueError("Native baseline requires held-out traces")
    spec = (
        dict(method="dspark", num_speculative_tokens=cfg["baseline"]["dspark_tokens"])
        if args.worker == "dspark"
        else None
    )
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        enforce_eager=False,
        enable_prefix_caching=False,
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        max_model_len=cfg["max_model_len"],
        max_num_seqs=max(cfg["baseline"]["batches"]),
        limit_mm_per_prompt={"image": 0},
        speculative_config=spec,
        seed=cfg["seed"],
        compilation_config={
            "cudagraph_capture_sizes": cfg["baseline"]["capture_sizes"]
        },
    )
    runtime = llm.llm_engine.vllm_config.compilation_config
    if "NONE" == str(runtime.cudagraph_mode).split(".")[-1]:
        raise RuntimeError("CUDA graphs disabled; baseline speed measurement refused")
    sampler = SamplingParams(
        temperature=0, max_tokens=cfg["baseline"]["new_tokens"], ignore_eos=True
    )
    rows = []
    shapes = [
        (b, p) for b in cfg["baseline"]["batches"] for p in cfg["baseline"]["contexts"]
    ]
    random.Random(cfg["seed"]).shuffle(shapes)
    for batch, context in shapes:
        if context + cfg["baseline"]["new_tokens"] >= cfg["max_model_len"]:
            raise ValueError("Set max_model_len above largest context + decode length")
        inputs = []
        for i in range(batch):
            bank = data[i % len(data)]
            ids = (bank * ((context + len(bank) - 1) // len(bank)))[:context]
            inputs.append({"prompt_token_ids": ids})
        for _ in range(cfg["baseline"]["warmup"]):
            llm.generate(inputs, sampler, use_tqdm=False)
        total_ms, ttft_ms, tpot_ms = [], [], []
        outputs = None
        for _ in range(cfg["baseline"]["repeats"]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = llm.generate(inputs, sampler, use_tqdm=False)
            torch.cuda.synchronize()
            total_ms.append((time.perf_counter() - start) * 1000)
            for output in outputs:
                metrics = output.metrics
                if (
                    metrics
                    and metrics.first_token_time is not None
                    and metrics.last_token_time is not None
                ):
                    ttft_ms.append(
                        (metrics.first_token_time - metrics.arrival_time) * 1000
                    )
                    count = len(output.outputs[0].token_ids)
                    if count > 1:
                        tpot_ms.append(
                            (metrics.last_token_time - metrics.first_token_time)
                            * 1000
                            / (count - 1)
                        )
        rows.append(
            dict(
                batch=batch,
                context=context,
                e2e_ms=summarize(total_ms),
                ttft_ms=summarize(ttft_ms),
                tpot_ms=summarize(tpot_ms),
                tokens=[list(o.outputs[0].token_ids) for o in outputs],
                tokens_per_second=batch
                * cfg["baseline"]["new_tokens"]
                / (summarize(total_ms)["median"] / 1000),
            )
        )
    result = dict(
        mode=args.worker,
        rows=rows,
        cudagraph_mode=str(runtime.cudagraph_mode),
        capture_sizes=list(runtime.cudagraph_capture_sizes),
        work_scope="synthetic length-controlled prompts from held-out traces; not task accuracy",
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["ar", "dspark"], required=True)
    for name in ["config", "model", "traces", "output"]:
        p.add_argument("--" + name, required=True)
    worker(p.parse_args())
