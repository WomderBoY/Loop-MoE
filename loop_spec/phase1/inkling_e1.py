"""Phase 1 — Experiment E1 on Inkling-2-Mini:
Native AR vs Official DSpark (CUDA Graphs ON), Break-Even Phase Diagram,
and Batch 1-16 Phase Transition.

Each vLLM engine configuration runs inside a fresh worker subprocess so CUDA Graphs
and KV caches never leak across modes (`ar`, `dspark_k1`, `dspark_k2`, `dspark_k4`,
`dspark_k7`, `ar_prob`, `dspark_k7_prob`, `hw_microbench`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import format_prompt_for_inkling, load_phase1_prompts
from .stats import (
    DEFAULT_BOOTSTRAP_SEED,
    analyze_e1_break_even,
    bootstrap_mean_ci,
    paired_bootstrap_diff,
)


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def _build_speculative_config(mode: str, max_batch: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return `(vllm_speculative_config, metadata)` respecting Inkling2's checkpoint block_size=8."""
    if mode in ("ar", "ar_prob"):
        return None, {
            "method": "none",
            "block_size": 1,
            "anchor_slots": 1,
            "checkpoint_max_draft_tokens": 0,
            "scheduled_draft_tokens": 0,
            "draft_sample_method": "none",
        }
    is_prob = mode.endswith("_prob")
    base = mode[:-5] if is_prob else mode
    if not base.startswith("dspark_k"):
        raise ValueError(f"Unknown E1 mode: {mode}")
    k = int(base.split("dspark_k", 1)[1])
    if not (1 <= k <= 7):
        raise ValueError(f"Inkling2 DSpark checkpoint has block_size=8 (max 7 draft tokens), got k={k}")
    spec: dict[str, Any] = {
        "method": "dspark",
        "num_speculative_tokens": 7,
    }
    if k < 7:
        spec["num_speculative_tokens_per_batch_size"] = [(1, max(16, int(max_batch)), k)]
    if is_prob:
        spec["draft_sample_method"] = "probabilistic"
    meta = {
        "method": "dspark",
        "block_size": 8,
        "anchor_slots": 1,
        "checkpoint_max_draft_tokens": 7,
        "scheduled_draft_tokens": k,
        "draft_sample_method": "probabilistic" if is_prob else "greedy",
    }
    return spec, meta


def _worker_wallclock(args: argparse.Namespace) -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams
    from .inkling_common import extract_model_runner

    cfg = json.loads(Path(args.config).read_text())
    e1_cfg = cfg["e1"]
    mode = str(args.mode)
    is_prob = mode.endswith("_prob")
    temperature = float(e1_cfg.get("sample_temperature", 0.6)) if is_prob else 0.0
    max_new_tokens = int(e1_cfg.get("max_new_tokens", 128))
    per_domain = int(e1_cfg.get("per_domain_prob", 16) if is_prob else e1_cfg.get("per_domain", 32))
    batches = [int(b) for b in (e1_cfg.get("batches_prob", [1]) if is_prob else e1_cfg.get("batches", [1, 2, 4, 8, 16]))]
    if mode in ("dspark_k1", "dspark_k2"):
        batches = [b for b in batches if b <= int(e1_cfg.get("short_k_max_batch", 8))]
    max_batch = max(batches) if batches else 1

    spec_cfg, spec_meta = _build_speculative_config(mode, max_batch)
    capture_sizes = sorted(
        {
            1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 256
        }
    )

    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=1,
        trust_remote_code=False,
        enforce_eager=False,
        enable_prefix_caching=False,
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.78)),
        max_model_len=int(cfg.get("max_model_len", 2048)),
        max_num_seqs=max(16, max_batch),
        limit_mm_per_prompt={"image": 0},
        speculative_config=spec_cfg,
        seed=int(cfg.get("seed", 20261205)),
        compilation_config={"cudagraph_capture_sizes": capture_sizes},
    )
    comp_cfg = llm.llm_engine.vllm_config.compilation_config
    cg_mode = str(comp_cfg.cudagraph_mode)
    if cg_mode.split(".")[-1] == "NONE":
        raise RuntimeError("CUDA Graphs disabled; E1 wall-clock timing refused.")

    tokenizer = llm.get_tokenizer()
    runner = extract_model_runner(llm)
    vocab_size = int(runner.model.model.config.vocab_size)

    prompts = load_phase1_prompts(
        cfg.get("prompts_path"),
        domains=("math", "code", "text"),
        per_domain=per_domain,
        split_seed=int(cfg.get("seed", 20261205)),
    )
    encoded_prompts = [
        {
            **row,
            "prompt_token_ids": format_prompt_for_inkling(tokenizer, row, vocab_size=vocab_size),
        }
        for row in prompts
    ]

    # SamplingParams: greedy or target-distribution-preserving sampling
    def _make_sp(n_tok: int, *, ignore_eos: bool = False, seed_offset: int = 0) -> SamplingParams:
        if temperature > 0.0:
            return SamplingParams(
                temperature=temperature,
                top_p=1.0,
                max_tokens=n_tok,
                ignore_eos=ignore_eos,
                seed=int(cfg.get("seed", 20261205)) + seed_offset,
            )
        return SamplingParams(
            temperature=0.0,
            max_tokens=n_tok,
            ignore_eos=ignore_eos,
        )

    # ------------------------------------------------------------------
    # Part A: CLEAN UNINSTRUMENTED B=1 Wall-Clock Benchmark (CUDA Graphs ON)
    # ------------------------------------------------------------------
    warmup_n = min(3, len(encoded_prompts))
    for i in range(warmup_n):
        llm.generate(
            [{"prompt_token_ids": encoded_prompts[i]["prompt_token_ids"]}],
            _make_sp(16, ignore_eos=True, seed_offset=i),
            use_tqdm=False,
        )
    torch.cuda.synchronize()

    b1_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(encoded_prompts):
        inp = [{"prompt_token_ids": row["prompt_token_ids"]}]
        # Separate clean prefill timing (max_tokens=1) so pure decode time is exact
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        llm.generate(inp, _make_sp(1, ignore_eos=True, seed_offset=idx), use_tqdm=False)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        # Full generation (natural stopping)
        torch.cuda.synchronize()
        t_0 = time.perf_counter()
        outs = llm.generate(inp, _make_sp(max_new_tokens, ignore_eos=False, seed_offset=idx), use_tqdm=False)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_0) * 1000.0

        gen_ids = list(outs[0].outputs[0].token_ids)
        n_gen = len(gen_ids)
        # First token came from prefill step; remaining (n_gen - 1) committed during decode
        decode_ms = max(0.05, total_ms - prefill_ms)
        decode_toks = max(1, n_gen - 1)
        b1_rows.append(
            {
                "request_id": row["id"],
                "domain": row["domain"],
                "prompt_len": len(row["prompt_token_ids"]),
                "committed_tokens": n_gen,
                "decode_tokens": decode_toks,
                "prefill_ms": prefill_ms,
                "total_ms": total_ms,
                "decode_ms": decode_ms,
                "decode_ms_per_tok": decode_ms / decode_toks,
                "e2e_ms_per_tok": total_ms / max(1, n_gen),
                "token_ids": gen_ids,
            }
        )

    # ------------------------------------------------------------------
    # Part B: CLEAN UNINSTRUMENTED Batch 1..16 Phase Transition Sweep
    # ------------------------------------------------------------------
    batch_rows: list[dict[str, Any]] = []
    batch_repeats = int(e1_cfg.get("batch_repeats", 3))
    for b in batches:
        # Take deterministic balanced slices of size b from natural prompts
        b_prompts = [{"prompt_token_ids": encoded_prompts[i % len(encoded_prompts)]["prompt_token_ids"]} for i in range(b)]
        # Warmup this batch size
        llm.generate(b_prompts, _make_sp(16, ignore_eos=True, seed_offset=1000 + b), use_tqdm=False)
        torch.cuda.synchronize()

        prefill_list, total_list, decode_list = [], [], []
        tot_tok_list = []
        for rep in range(batch_repeats):
            start_off = (rep * b) % len(encoded_prompts)
            cur_inps = [
                {"prompt_token_ids": encoded_prompts[(start_off + i) % len(encoded_prompts)]["prompt_token_ids"]}
                for i in range(b)
            ]
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            llm.generate(cur_inps, _make_sp(1, ignore_eos=True, seed_offset=2000 + rep), use_tqdm=False)
            torch.cuda.synchronize()
            p_ms = (time.perf_counter() - tp0) * 1000.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm.generate(cur_inps, _make_sp(max_new_tokens, ignore_eos=True, seed_offset=2000 + rep), use_tqdm=False)
            torch.cuda.synchronize()
            e_ms = (time.perf_counter() - t0) * 1000.0

            gen_cnt = sum(len(o.outputs[0].token_ids) for o in outs)
            dec_cnt = max(1, gen_cnt - b)
            d_ms = max(0.05, e_ms - p_ms)
            prefill_list.append(p_ms)
            total_list.append(e_ms)
            decode_list.append(d_ms)
            tot_tok_list.append(dec_cnt)

        med_prefill = float(np.median(prefill_list))
        med_total = float(np.median(total_list))
        med_decode = float(np.median(decode_list))
        med_dec_toks = float(np.median(tot_tok_list))
        batch_rows.append(
            {
                "batch_size": b,
                "repeats": batch_repeats,
                "max_new_tokens": max_new_tokens,
                "prefill_ms_median": med_prefill,
                "decode_ms_median": med_decode,
                "total_ms_median": med_total,
                "decode_tokens_total": med_dec_toks,
                "decode_ms_per_committed_tok": med_decode / max(1.0, med_dec_toks),
                "per_req_decode_ms_per_tok": med_decode / max(1.0, med_dec_toks / b),
                "decode_throughput_tok_s": med_dec_toks / (med_decode / 1000.0),
                "e2e_throughput_tok_s": (med_dec_toks + b) / (med_total / 1000.0),
            }
        )

    # ------------------------------------------------------------------
    # Part C: Lightweight CUDA-Event Step Telemetry (CUDA Graphs STILL ON!)
    # Measures exact per-step draft_ms, verify_ms, other_ms, accepted_len, reject_pos
    # ------------------------------------------------------------------
    step_telemetry: list[dict[str, Any]] = []
    if spec_cfg is not None:
        telem_n = min(len(encoded_prompts), int(e1_cfg.get("step_telemetry_requests", 48)))
        orig_exec = runner.execute_model
        orig_sample = runner.sample
        orig_sample_tokens = runner.sample_tokens
        orig_propose = runner.speculator.propose if getattr(runner, "speculator", None) is not None else None

        state: dict[str, Any] = {
            "active": False,
            "req_id": "",
            "domain": "",
            "step_idx": 0,
            "cur": None,
        }

        def wrapped_exec(scheduler_output, *a, **kw):
            if not state["active"]:
                return orig_exec(scheduler_output, *a, **kw)
            t_wall0 = time.perf_counter()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = orig_exec(scheduler_output, *a, **kw)
            ev1.record()
            sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            n_draft = sum(len(v) for v in sched_spec.values())
            state["cur"] = {
                "t_wall0": t_wall0,
                "ev_v0": ev0,
                "ev_v1": ev1,
                "ev_d0": None,
                "ev_d1": None,
                "n_draft": int(n_draft),
                "num_sampled": 0,
                "num_rejected": 0,
            }
            return out

        def wrapped_sample(hidden_states, input_batch, grammar_output):
            res = orig_sample(hidden_states, input_batch, grammar_output)
            if state["active"] and state["cur"] is not None:
                _so, n_samp, n_rej = res
                state["cur"]["num_sampled"] = int(n_samp[0].item()) if n_samp is not None and n_samp.numel() > 0 else 1
                state["cur"]["num_rejected"] = int(n_rej[0].item()) if n_rej is not None and n_rej.numel() > 0 else 0
                if getattr(input_batch, "num_draft_tokens", 0) > 0:
                    state["cur"]["n_draft"] = int(input_batch.num_draft_tokens)
            return res

        def wrapped_propose(*a, **kw):
            if not state["active"] or state["cur"] is None:
                return orig_propose(*a, **kw)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = orig_propose(*a, **kw)
            ev1.record()
            state["cur"]["ev_d0"] = ev0
            state["cur"]["ev_d1"] = ev1
            return out

        def wrapped_sample_tokens(*a, **kw):
            out = orig_sample_tokens(*a, **kw)
            if state["active"] and state["cur"] is not None:
                cur = state["cur"]
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - cur["t_wall0"]) * 1000.0
                verify_ms = float(cur["ev_v0"].elapsed_time(cur["ev_v1"]))
                draft_ms = (
                    float(cur["ev_d0"].elapsed_time(cur["ev_d1"]))
                    if (cur["ev_d0"] is not None and cur["ev_d1"] is not None)
                    else 0.0
                )
                other_ms = max(0.0, wall_ms - verify_ms - draft_ms)
                n_draft = int(cur["n_draft"])
                n_samp = max(1, int(cur["num_sampled"]))
                n_rej = int(cur["num_rejected"])
                is_decode = (state["step_idx"] > 0) and (n_draft > 0)
                if is_decode:
                    acc_len = max(0, min(n_draft, n_draft - n_rej))
                    reject_pos = acc_len if acc_len < n_draft else -1
                    step_telemetry.append(
                        {
                            "request_id": state["req_id"],
                            "domain": state["domain"],
                            "step_idx": state["step_idx"],
                            "draft_k": n_draft,
                            "accepted_len": acc_len,
                            "committed_len": n_samp,
                            "num_rejected": n_rej,
                            "reject_pos": reject_pos,
                            "step_verify_ms": verify_ms,
                            "step_draft_ms": draft_ms,
                            "step_other_ms": other_ms,
                            "step_total_ms": wall_ms,
                        }
                    )
                state["step_idx"] += 1
                state["cur"] = None
            return out

        runner.execute_model = wrapped_exec
        runner.sample = wrapped_sample
        runner.sample_tokens = wrapped_sample_tokens
        if orig_propose is not None:
            runner.speculator.propose = wrapped_propose

        try:
            for idx in range(telem_n):
                row = encoded_prompts[idx]
                state["active"] = True
                state["req_id"] = row["id"]
                state["domain"] = row["domain"]
                state["step_idx"] = 0
                state["cur"] = None
                llm.generate(
                    [{"prompt_token_ids": row["prompt_token_ids"]}],
                    _make_sp(max_new_tokens, ignore_eos=False, seed_offset=idx),
                    use_tqdm=False,
                )
                state["active"] = False
        finally:
            runner.execute_model = orig_exec
            runner.sample = orig_sample
            runner.sample_tokens = orig_sample_tokens
            if orig_propose is not None:
                runner.speculator.propose = orig_propose

    # Summarize acceptance statistics from step telemetry
    accept_summary: dict[str, Any] = {}
    if step_telemetry:
        k_sched = int(spec_meta["scheduled_draft_tokens"])
        acc_lens = [r["accepted_len"] for r in step_telemetry]
        comm_lens = [r["committed_len"] for r in step_telemetry]
        slot_acc = [
            float(np.mean([1.0 if r["accepted_len"] >= s else 0.0 for r in step_telemetry]))
            for s in range(1, k_sched + 1)
        ]
        rej_hist = {
            str(pos): int(sum(1 for r in step_telemetry if r["reject_pos"] == pos))
            for pos in (list(range(k_sched)) + [-1])
        }
        by_dom_acc: dict[str, Any] = {}
        for dom in ("math", "code", "text"):
            sub = [r for r in step_telemetry if r["domain"] == dom]
            if sub:
                by_dom_acc[dom] = {
                    "steps": len(sub),
                    "mean_accepted_len": float(np.mean([r["accepted_len"] for r in sub])),
                    "mean_committed_len": float(np.mean([r["committed_len"] for r in sub])),
                    "mean_verify_ms": float(np.mean([r["step_verify_ms"] for r in sub])),
                    "mean_draft_ms": float(np.mean([r["step_draft_ms"] for r in sub])),
                    "mean_other_ms": float(np.mean([r["step_other_ms"] for r in sub])),
                    "mean_step_total_ms": float(np.mean([r["step_total_ms"] for r in sub])),
                }
        accept_summary = {
            "steps": len(step_telemetry),
            "mean_accepted_len": float(np.mean(acc_lens)),
            "mean_committed_len": float(np.mean(comm_lens)),
            "acceptance_rate_by_slot": slot_acc,
            "reject_pos_histogram": rej_hist,
            "mean_verify_ms": float(np.mean([r["step_verify_ms"] for r in step_telemetry])),
            "mean_draft_ms": float(np.mean([r["step_draft_ms"] for r in step_telemetry])),
            "mean_other_ms": float(np.mean([r["step_other_ms"] for r in step_telemetry])),
            "mean_step_total_ms": float(np.mean([r["step_total_ms"] for r in step_telemetry])),
            "by_domain": by_dom_acc,
        }

    result = {
        "mode": mode,
        "temperature": temperature,
        "spec_meta": spec_meta,
        "cudagraph_mode": cg_mode,
        "capture_sizes": list(comp_cfg.cudagraph_capture_sizes),
        "b1_rows": b1_rows,
        "batch_rows": batch_rows,
        "step_telemetry": step_telemetry,
        "accept_summary": accept_summary,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def _worker_hw_microbench(args: argparse.Namespace) -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import shutil
    import torch
    from vllm import LLM
    from .inkling_common import benchmark_inkling_hw_cost_model, extract_model_runner

    cfg = json.loads(Path(args.config).read_text())
    e1_cfg = cfg["e1"]
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=1,
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=1,
        max_model_len=int(cfg.get("max_model_len", 2048)),
        max_num_batched_tokens=int(cfg.get("max_model_len", 2048)),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.72)),
        limit_mm_per_prompt={"image": 0},
        seed=int(cfg.get("seed", 20261205)),
    )
    runner = extract_model_runner(llm)
    hw = benchmark_inkling_hw_cost_model(
        runner.model,
        layers=e1_cfg.get("hw_layers", [0, 6, 11, 17, 23]),
        token_buckets=e1_cfg.get("hw_token_buckets", [1, 2, 3, 5, 8, 12, 16, 32, 64, 128]),
        union_grid=e1_cfg.get("hw_union_grid", [8, 12, 16, 20, 24, 32, 48, 64, 96, 120]),
        warmup=int(e1_cfg.get("hw_warmup", 8)),
        repeats=int(e1_cfg.get("hw_repeats", 25)),
        seed=int(cfg.get("seed", 20261205)),
    )
    # Probe whether hardware performance counters (ncu) are available without sudo
    ncu_bin = shutil.which("ncu")
    hw["hardware_counters_probe"] = {
        "ncu_path": ncu_bin,
        "dram_l2_counter_status": (
            "ncu_present_requires_cap_sys_admin_check"
            if ncu_bin
            else "ncu_not_installed_using_union_and_measured_latency"
        ),
    }
    Path(args.output).write_text(json.dumps(hw, ensure_ascii=False, indent=2) + "\n")


def run_phase1_e1(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    """Orchestrate all E1 workers sequentially on the reserved GPU and synthesize E1 report JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    e1_cfg = cfg["e1"]
    eff_cfg_path = out_dir / "e1-effective-config.json"
    eff_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    modes = list(
        e1_cfg.get(
            "modes",
            ["ar", "dspark_k1", "dspark_k2", "dspark_k4", "dspark_k7", "ar_prob", "dspark_k7_prob"],
        )
    )
    total_workers = len(modes) + 1
    _report("e1_workers", step=0, total=total_workers)

    resume_dir_raw = e1_cfg.get("resume_workers_from_dir")
    resume_dir = Path(os.path.expandvars(str(resume_dir_raw))) if resume_dir_raw else None
    worker_outputs: dict[str, dict[str, Any]] = {}
    for idx, mode in enumerate(modes, start=1):
        out_path = out_dir / f"e1_worker_{mode}.json"
        cached_path = (resume_dir / f"e1_worker_{mode}.json") if resume_dir else None
        if cached_path is not None and cached_path.is_file():
            print(f"[phase1-e1] Reusing completed worker {idx}/{len(modes)} from {cached_path}", flush=True)
            out_path.write_text(cached_path.read_text())
        else:
            print(f"[phase1-e1] Launching clean worker {idx}/{len(modes)}: mode={mode}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "loop_spec.phase1.inkling_e1",
                    "--worker",
                    "wallclock",
                    "--mode",
                    mode,
                    "--config",
                    str(eff_cfg_path),
                    "--model",
                    str(model_path),
                    "--output",
                    str(out_path),
                ],
                check=True,
            )
        data = json.loads(out_path.read_text())
        worker_outputs[mode] = data
        b1_med = float(np.median([r["decode_ms_per_tok"] for r in data["b1_rows"]])) if data["b1_rows"] else 0.0
        acc_mean = data.get("accept_summary", {}).get("mean_accepted_len")
        metrics_msg: dict[str, Any] = {"worker_decode_ms_per_tok": b1_med}
        if acc_mean is not None:
            metrics_msg["worker_mean_accepted_len"] = float(acc_mean)
        _report("e1_workers", step=idx, total=total_workers, **metrics_msg)

    # Hardware SM120 MoE + non-MoE microbenchmark worker
    hw_path = out_dir / "e1_inkling_hw_cost_model.json"
    print(f"[phase1-e1] Launching SM120 hardware kernel microbenchmark worker", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "loop_spec.phase1.inkling_e1",
            "--worker",
            "hw_microbench",
            "--mode",
            "hw_microbench",
            "--config",
            str(eff_cfg_path),
            "--model",
            str(model_path),
            "--output",
            str(hw_path),
        ],
        check=True,
    )
    hw_model = json.loads(hw_path.read_text())
    _report("e1_workers", step=total_workers, total=total_workers)

    # ------------------------------------------------------------------
    # Synthesize E1 Summary (Greedy + Sampling + Break-Even + Batch 1..16)
    # ------------------------------------------------------------------
    _report("e1_analyze", step=0, total=1)
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))

    ar_data = worker_outputs["ar"]
    ar_by_req = {r["request_id"]: float(r["decode_ms_per_tok"]) for r in ar_data["b1_rows"]}
    ar_tokens_by_req = {r["request_id"]: r["token_ids"] for r in ar_data["b1_rows"]}
    ar_tpot_overall = float(np.mean(list(ar_by_req.values())))
    ar_tpot_by_domain = {}
    for dom in ("math", "code", "text"):
        vals = [r["decode_ms_per_tok"] for r in ar_data["b1_rows"] if r["domain"] == dom]
        if vals:
            ar_tpot_by_domain[dom] = float(np.mean(vals))

    mode_summaries: dict[str, Any] = {}
    break_even_by_mode: dict[str, Any] = {}
    for mode, data in worker_outputs.items():
        b1_rows = data["b1_rows"]
        ref_mode = "ar_prob" if mode.endswith("_prob") and "ar_prob" in worker_outputs else "ar"
        ref_data = worker_outputs[ref_mode]
        ref_by_req = {r["request_id"]: float(r["decode_ms_per_tok"]) for r in ref_data["b1_rows"]}
        cur_by_req = {r["request_id"]: float(r["decode_ms_per_tok"]) for r in b1_rows}
        # Speedup = ref_decode_ms_per_tok / cur_decode_ms_per_tok
        paired = paired_bootstrap_diff(ref_by_req, cur_by_req, seed=seed)

        # Greedy token parity vs AR
        exact_req_match = None
        token_match_rate = None
        if not mode.endswith("_prob") and mode != "ar":
            exact_cnt = 0
            tok_eq = 0
            tok_tot = 0
            for r in b1_rows:
                ref_toks = ar_tokens_by_req.get(r["request_id"])
                if ref_toks is None:
                    continue
                if r["token_ids"] == ref_toks:
                    exact_cnt += 1
                m_len = min(len(r["token_ids"]), len(ref_toks))
                tok_eq += sum(a == b for a, b in zip(r["token_ids"][:m_len], ref_toks[:m_len]))
                tok_tot += max(len(r["token_ids"]), len(ref_toks))
            exact_req_match = float(exact_cnt / max(1, len(b1_rows)))
            token_match_rate = float(tok_eq / max(1, tok_tot))

        # Per-domain breakdown
        by_domain_sum: dict[str, Any] = {}
        for dom in ("math", "code", "text"):
            d_rows = [r for r in b1_rows if r["domain"] == dom]
            if not d_rows:
                continue
            d_cur = {r["request_id"]: float(r["decode_ms_per_tok"]) for r in d_rows}
            d_ref = {r["request_id"]: ref_by_req[r["request_id"]] for r in d_rows if r["request_id"] in ref_by_req}
            by_domain_sum[dom] = {
                "decode_ms_per_tok": bootstrap_mean_ci([r["decode_ms_per_tok"] for r in d_rows], seed=seed),
                "prefill_ms": bootstrap_mean_ci([r["prefill_ms"] for r in d_rows], seed=seed),
                "speedup_vs_ref": paired_bootstrap_diff(d_ref, d_cur, seed=seed),
            }

        mode_summaries[mode] = {
            "spec_meta": data["spec_meta"],
            "temperature": data["temperature"],
            "cudagraph_mode": data["cudagraph_mode"],
            "n_requests": len(b1_rows),
            "decode_ms_per_tok": bootstrap_mean_ci([r["decode_ms_per_tok"] for r in b1_rows], seed=seed),
            "prefill_ms": bootstrap_mean_ci([r["prefill_ms"] for r in b1_rows], seed=seed),
            "e2e_ms_per_tok": bootstrap_mean_ci([r["e2e_ms_per_tok"] for r in b1_rows], seed=seed),
            "speedup_vs_ref": paired,
            "greedy_exact_request_match": exact_req_match,
            "greedy_token_match_rate": token_match_rate,
            "accept_summary": data.get("accept_summary", {}),
            "by_domain": by_domain_sum,
            "batch_sweep": data["batch_rows"],
        }

        if data.get("step_telemetry"):
            ref_tpot_dom = (
                {
                    dom: float(np.mean([r["decode_ms_per_tok"] for r in ref_data["b1_rows"] if r["domain"] == dom]))
                    for dom in ("math", "code", "text")
                    if any(r["domain"] == dom for r in ref_data["b1_rows"])
                }
                if mode.endswith("_prob")
                else ar_tpot_by_domain
            )
            ref_tpot_all = float(np.mean(list(ref_by_req.values())))
            break_even_by_mode[mode] = analyze_e1_break_even(
                data["step_telemetry"],
                ref_tpot_dom,
                ar_tpot_ms_overall=ref_tpot_all,
                num_visits=48,
                seed=seed,
            )

    # Batch 1..16 Speedup vs AR table
    ar_batch_map = {int(r["batch_size"]): r for r in ar_data["batch_rows"]}
    batch_speedup_table: list[dict[str, Any]] = []
    for mode in modes:
        if mode in ("ar", "ar_prob") or mode.endswith("_prob"):
            continue
        for row in worker_outputs[mode]["batch_rows"]:
            b = int(row["batch_size"])
            ar_b = ar_batch_map.get(b)
            sp = (
                float(ar_b["decode_ms_per_committed_tok"] / max(row["decode_ms_per_committed_tok"], 1e-9))
                if ar_b
                else None
            )
            batch_speedup_table.append(
                {
                    "mode": mode,
                    "scheduled_draft_k": int(worker_outputs[mode]["spec_meta"]["scheduled_draft_tokens"]),
                    "batch_size": b,
                    "ar_decode_tok_s": ar_b["decode_throughput_tok_s"] if ar_b else None,
                    "dspark_decode_tok_s": row["decode_throughput_tok_s"],
                    "ar_decode_ms_per_tok": ar_b["decode_ms_per_committed_tok"] if ar_b else None,
                    "dspark_decode_ms_per_tok": row["decode_ms_per_committed_tok"],
                    "speedup_vs_ar": sp,
                }
            )

    summary = {
        "experiment": "phase1_e1_inkling_ar_vs_dspark",
        "model": "thinkingmachines/Inkling-2-Mini",
        "ar_tpot_ms_overall": ar_tpot_overall,
        "ar_tpot_ms_by_domain": ar_tpot_by_domain,
        "modes": mode_summaries,
        "break_even_phase_diagram": break_even_by_mode,
        "batch_phase_transition_wallclock": batch_speedup_table,
        "hw_cost_model_path": str(hw_path),
        "hw_mean_bytes_per_expert": hw_model.get("mean_bytes_per_expert"),
        "hw_layer_slope_us_at_t8": hw_model.get("layer_slope_us_at_t8"),
    }
    (out_dir / "e1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    # Emit headline signals to orx card
    k7 = mode_summaries.get("dspark_k7", {})
    k7_sp = (k7.get("speedup_vs_ref") or {}).get("ratio_of_means")
    k7_acc = (k7.get("accept_summary") or {}).get("mean_accepted_len")
    k7_neg = (break_even_by_mode.get("dspark_k7", {}).get("overall") or {}).get("negative_speedup_step_frac")
    k7_tpot = (k7.get("decode_ms_per_tok") or {}).get("mean")
    headline = {
        "ar_decode_ms_per_tok": ar_tpot_overall,
        "dspark_k7_decode_ms_per_tok": k7_tpot,
        "dspark_k7_speedup": k7_sp,
        "dspark_k7_mean_accepted_len": k7_acc,
        "dspark_k7_neg_step_frac": k7_neg,
    }
    _report("e1_analyze", step=1, total=1, **{k: v for k, v in headline.items() if v is not None})
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["wallclock", "hw_microbench"], required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    cli_args = p.parse_args()
    if cli_args.worker == "wallclock":
        _worker_wallclock(cli_args)
    else:
        _worker_hw_microbench(cli_args)
