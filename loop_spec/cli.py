"""Entry point. validate/replay/h4 do not import or run a model."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from .config import load, PROFILES, topology


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def report(phase, step=0, total=1, **metrics):
    print(
        "::orx:: " + json.dumps(dict(phase=phase, step=step, of=total, m=metrics)),
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/loop_spec/inkling.json")
    p.add_argument(
        "--stage",
        choices=[
            "validate",
            "stage0",
            "h1",
            "collect",
            "routes",
            "h4",
            "h6",
            "train",
            "candidates",
            "replay",
            "correctness",
            "native_baseline",
            "phase1_e1",
            "phase1_inkling_trace",
            "phase1_inkling_e8",
            "phase1_ifm",
            "phase2_ifm",
            "phase3_ifm_draft_head",
            "phase3_ifm_cudagraph",
        ],
    )
    p.add_argument("--model-dir", default="models")
    p.add_argument("--xllm-loop-dir")
    p.add_argument("--out-dir", default="runs/loop-spec")
    p.add_argument("--trace-dir")
    p.add_argument("--head")
    p.add_argument("--prompts")
    p.add_argument("--events")
    p.add_argument("--costs")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = load(args.config)
    # Later experiment children change committed input paths, not the fixed run command.
    import os

    for field in ["trace_dir", "head", "prompts", "events", "costs", "xllm_loop_dir"]:
        value = cfg.get("inputs", {}).get(field)
        if getattr(args, field) is None and value is not None:
            setattr(args, field, os.path.expandvars(value))
    stage = args.stage or cfg["stage"]
    if stage == "validate":
        print(
            json.dumps(
                dict(
                    status="valid",
                    model=cfg["model"],
                    logical_visits=len(topology(cfg["model"])),
                    stage=cfg["stage"],
                    launches_started=0,
                    verification_early_exit=False,
                ),
                indent=2,
            )
        )
        return
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(args.trace_dir) if args.trace_dir else out / "traces"
    if stage == "routes" and cfg.get("data", {}).get("prepare_eval"):
        import subprocess
        import sys

        dataset = cfg["data"]
        report("data", total=len(dataset["domains"]))
        args.prompts = str(out / "prompts.jsonl")
        subprocess.run(
            [
                sys.executable,
                "scripts/prepare_loop_spec_prompts.py",
                "--only-eval",
                "--domains",
                *dataset["domains"],
                "--eval-per-domain",
                str(dataset["eval_per_domain"]),
                "--output",
                args.prompts,
            ],
            check=True,
        )
    if stage == "replay":
        if not args.events or not args.costs:
            raise ValueError(
                "replay requires --events and --costs; costs are not fabricated"
            )
        from .replay import run

        write(out / "replay.json", run(args.events, args.costs, cfg))
        return
    if stage == "h4":
        from .probes import route_prediction

        write(out / "h4.json", route_prediction(trace_dir, cfg))
        return
    from .preflight import reserve_gpu, provenance

    with reserve_gpu(cfg) as device:
        import torch

        torch.manual_seed(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        metadata = provenance(cfg)
        metadata["gpu"] = device
        if cfg["model"] == "inkling" and stage not in {"train", "h6"}:
            if torch.cuda.get_device_capability() not in [(10, 0), (12, 0), (12, 1)]:
                raise RuntimeError(
                    "Inkling masked router requires SM100/SM120; use the PRO5000 server. IFM is the A800 auxiliary path."
                )
            from .preflight import inkling_capabilities

            metadata["private_api_sources"] = inkling_capabilities()
        model_path = Path(args.model_dir) / cfg["local_dir"]
        manifest = model_path / "loop-spec-asset.json"
        metadata["weights"] = (
            json.loads(manifest.read_text())
            if manifest.exists()
            else {
                "local_directory": str(model_path),
                "revision_status": "unversioned local cache; not asserted pinned",
            }
        )
        write(out / "provenance.json", metadata)
        if stage == "h6":
            from .benchmark import benchmark_scheduler

            write(out / "h6.json", benchmark_scheduler(cfg, PROFILES[cfg["model"]]))
            return
        if stage == "train":
            from .heads import train_heads

            summary = train_heads(trace_dir, out / "draft_head.pt", cfg)
            from .benchmark import benchmark_head

            summary["head_cuda_graph"] = benchmark_head(out / "draft_head.pt", cfg)
            write(out / "h2.json", summary)
            return
        if stage == "native_baseline":
            from .native_baseline import run

            write(
                out / "native_baselines.json",
                run(cfg, Path(args.model_dir) / cfg["local_dir"], trace_dir, out),
            )
            return
        if stage == "phase1_e1":
            from .phase1.inkling_e1 import run_phase1_e1

            run_phase1_e1(cfg, Path(args.model_dir) / cfg["local_dir"], out)
            return
        if stage == "phase1_inkling_trace":
            from .phase1.inkling_trace import run_phase1_inkling_trace

            run_phase1_inkling_trace(cfg, Path(args.model_dir) / cfg["local_dir"], out)
            return
        if stage == "phase1_inkling_e8":
            from .phase1.inkling_e8 import run_phase1_inkling_e8

            run_phase1_inkling_e8(cfg, Path(args.model_dir) / cfg["local_dir"], out)
            return
        if stage == "phase1_ifm":
            from .phase1.ifm_phase1 import run_phase1_ifm

            if not args.xllm_loop_dir:
                raise ValueError("phase1_ifm requires --xllm-loop-dir")
            run_phase1_ifm(
                cfg,
                Path(args.model_dir) / cfg["local_dir"],
                Path(args.xllm_loop_dir),
                out,
            )
            return
        if stage == "phase2_ifm":
            from .phase2.ifm_phase2 import run_phase2_ifm

            if not args.xllm_loop_dir:
                raise ValueError("phase2_ifm requires --xllm-loop-dir")
            run_phase2_ifm(
                cfg,
                Path(args.model_dir) / cfg["local_dir"],
                Path(args.xllm_loop_dir),
                out,
            )
            return
        if stage == "phase3_ifm_draft_head":
            from .phase3.ifm_draft_head import run_phase3_ifm_draft_head

            if not args.xllm_loop_dir:
                raise ValueError("phase3_ifm_draft_head requires --xllm-loop-dir")
            run_phase3_ifm_draft_head(
                cfg,
                Path(args.model_dir) / cfg["local_dir"],
                Path(args.xllm_loop_dir),
                out,
            )
            return
        if stage == "phase3_ifm_cudagraph":
            from .phase3.ifm_cuda_graph_engine import run_phase3_ifm_cudagraph

            if not args.xllm_loop_dir:
                raise ValueError("phase3_ifm_cudagraph requires --xllm-loop-dir")
            run_phase3_ifm_cudagraph(
                cfg,
                Path(args.model_dir) / cfg["local_dir"],
                Path(args.xllm_loop_dir),
                out,
            )
            return
        from .runtime import create_adapter

        report("load_model")
        adapter = create_adapter(
            Path(args.model_dir) / cfg["local_dir"], cfg, args.xllm_loop_dir
        )
        report("load_model", 1)
        if stage in ["stage0", "h1"]:
            from .benchmark import benchmark_union

            report("h1")
            write(out / "route_parity.json", adapter.verify_route())
            write(out / "h1.json", benchmark_union(adapter, cfg))
        if stage in ["stage0", "collect", "routes"]:
            from .probes import collect

            report("collect")
            write(
                out / "collection.json",
                collect(adapter, args.prompts or cfg["prompts"], trace_dir, cfg),
            )
        if stage in ["stage0", "routes"]:
            from .probes import route_prediction

            report("h4")
            prediction = route_prediction(trace_dir, cfg)
            write(out / "h4.json", prediction)
            metrics = dict(
                future_recall=prediction["future_union_recall"]["median"],
                shuffled_recall=prediction["shuffled_token_control"]["median"],
                marginal_mae=prediction["marginal_expert_mae"],
                marginal_rank=prediction["marginal_rank_correlation"],
            )
            report("h4", 1, **{k: v for k, v in metrics.items() if v is not None})
        if stage == "stage0":
            from .benchmark import benchmark_scheduler

            report("h6")
            scheduling = benchmark_scheduler(cfg, PROFILES[cfg["model"]])
            write(out / "h6.json", scheduling)
            report("h6", 1, scheduler_us=max(s["median"] for s in scheduling))
        if stage == "candidates":
            from .probes import build_events

            if args.head:
                from .heads import load_head

                _, checkpoint = load_head(args.head, device="cpu")
                if checkpoint["model"] != cfg["model"]:
                    raise ValueError("Head checkpoint belongs to a different model")
            write(
                out / "candidates_summary.json",
                build_events(
                    adapter,
                    trace_dir,
                    args.events or out / "events.jsonl",
                    cfg,
                    checkpoint=args.head,
                ),
            )
        if stage == "correctness":
            from .correctness import check

            write(
                out / "reference_correctness.json",
                check(adapter, args.prompts or cfg["prompts"], cfg),
            )


if __name__ == "__main__":
    main()
