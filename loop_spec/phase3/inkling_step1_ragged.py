"""Phase 3 Step 1.3: B=2/4 ragged token-bucket compaction with matched baselines."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from ..phase1.prompts import format_prompt_for_inkling, load_phase1_prompts
from ..phase2.inkling_two_stage_engine import (
    InklingTwoStageCUDAGraphController, _report, install_coupled_gumbel_dspark,
    train_zero_overhead_loop1_probe,
)
from .inkling_step1 import build_llm_kwargs, compare_token_rows, write_json
from .ragged_engine import (MarginalRaggedProbe, RaggedTwoStageController, fit_marginal_cost,
                            token_buckets, exact_bucket_costs, populate_diverse_stage_b)

GREEDY_MODES = ("ar", "dspark_k4", "dspark_k7", "ragged_shed_k4", "ragged_shed_k4_cs125", "ragged_shed_k7", "uniform_shed_k4")
DIAGNOSTIC_MODES = ("dspark_k3_b4_parity", "ragged_shed_k3_b4_parity")
MODES = GREEDY_MODES + ("dspark_k4_gumbel", "ragged_shed_k4_gumbel") + DIAGNOSTIC_MODES
PHASES = ("setup", "train_probe", "eval_modes", "summarize")


def balanced_eval_prompts(prompts: list[dict[str, Any]], count: int = 24) -> list[dict[str, Any]]:
    if count % 3 or count <= 0:
        raise ValueError("Prompt count must be divisible by three")
    domains = ("math", "code", "text")
    groups = {d: [r for r in prompts if r["calib_split"] == "eval" and r["domain"] == d] for d in domains}
    if any(len(rows) < count // 3 for rows in groups.values()):
        raise ValueError("Insufficient held-out prompts for balanced mixed-domain evaluation")
    return [groups[d][i] for i in range(count // 3) for d in domains]


def ragged_llm_kwargs(mode: str, cfg: dict[str, Any], model_path: Path) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown ragged mode: {mode}")
    p = cfg["phase3_step1b"]
    base = "ar" if mode == "ar" else ("dspark_k4" if "k4" in mode else "dspark_k7")
    if mode.endswith("_gumbel") and base != "dspark_k4":
        raise ValueError("Gumbel quick check currently requires k=4")
    adapted = {**cfg, "phase3_step1a": p}
    # dspark_k4_gumbel uses the exact k4 speculative configuration too.
    kwargs = build_llm_kwargs(base, adapted, model_path)
    if "k3" in mode:
        kwargs["speculative_config"]["num_speculative_tokens_per_batch_size"] = [[1, int(p.get("spec_max_b", 16)), 3]]
    return kwargs


def load_ragged_probe(path: Path, q_a: int, device: Any, *, rectangular: bool = False) -> MarginalRaggedProbe:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    probe = MarginalRaggedProbe(int(ck["hidden_dim"]), q_a - 1, rectangular=rectangular)
    excluded = {"slot_idx_1based", "bucket_keep_k", "bucket_step_cost_ms"}
    learned = {k: v for k, v in ck["state_dict"].items() if k not in excluded}
    missing, unexpected = probe.load_state_dict(learned, strict=False)
    if unexpected or set(missing) != excluded | {"batch_fixed_ms", "batch_c_tok_ms", "exact_bucket_tokens", "exact_bucket_step_ms"}:
        raise RuntimeError(f"Unexpected probe checkpoint layout: {missing}, {unexpected}")
    return probe.to(device).eval()


def cold_l2_ragged_calibration(ctrl: Any, *, cost_scale: float = 1.0,
                               draft_ms: float = 2.74) -> dict[str, Any]:
    """All (B,T) curves measured live; 256 MiB flush is outside timed events."""
    from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
    from vllm.v1.worker.gpu.input_batch import InputBatch
    start_wall = time.perf_counter()
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=ctrl.device)
    r = ctrl.runner
    def measure(graph):
        values = []
        for idx in range(18):
            flush.zero_()
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            z.record()
            z.synchronize()
            if idx >= 3:
                values.append(float(a.elapsed_time(z)))
        return dict(median_ms=float(np.median(values)), samples_ms=values)
    result = {}
    for b in ctrl.capture_batch_sizes:
        moments = ctrl.warmup_carry_moments.get(b, [])
        if len(moments) < 2:
            raise RuntimeError(f"B={b} diverse calibration requires >=2 real Stage-A warmup samples")
        rms = {name: float(np.median([row[name] for row in moments])) for name in moments[0]}
        prepare_inputs_to_capture(b, b * ctrl.q_a, r.model_state, r.input_buffers,
                                 r.block_tables, r.attn_groups, r.kv_cache_config,
                                 full_cudagraph=True, max_query_len=ctrl.q_a)
        # Diverse deterministic embeddings for the Stage-A timing as well.
        gen = torch.Generator(device=ctrl.device).manual_seed(1701 + b + ctrl.q_a)
        r.input_buffers.input_ids[:b * ctrl.q_a].random_(1, min(int(r.vocab_size), 32000), generator=gen)
        stage_a = measure(ctrl.stage_a_graphs[(b, ctrl.q_a)])
        curve, activation_stats = {}, {}
        for total in token_buckets(b, ctrl.q_a):
            prepare_inputs_to_capture(b, b * ctrl.q_a, r.model_state, r.input_buffers,
                                     r.block_tables, r.attn_groups, r.kv_cache_config,
                                     full_cudagraph=True, max_query_len=ctrl.q_a)
            dummy = InputBatch.make_dummy(b, b * ctrl.q_a, r.input_buffers, max_query_len=ctrl.q_a)
            layout = next(x for x in ctrl._layouts if len(x.keep_k) == b and x.total_tokens == total)
            ctrl.compact_ragged(dummy, layout.keep_k)
            activation_stats[total] = populate_diverse_stage_b(ctrl, total, rms,
                                                             seed=19001 + 101 * b + 17 * ctrl.q_a)
            curve[total] = measure(ctrl.stage_b_graphs[(b, total)])
        measured = {t: v["median_ms"] for t, v in curve.items()}
        fit = fit_marginal_cost(b, ctrl.q_a, stage_a["median_ms"], measured,
                                draft_ms=draft_ms, cost_scale=cost_scale)
        exact = exact_bucket_costs(b, ctrl.q_a, stage_a["median_ms"], measured,
                                   draft_ms=draft_ms, cost_scale=cost_scale)
        ctrl.probe.set_batch_costs(fit)  # diagnostic/explicit legacy policy only
        ctrl.probe.set_exact_costs(exact)  # default decision uses this entire curve
        result[str(b)] = dict(stage_a=stage_a, stage_b=curve, marginal_fit=fit,
                              exact_costs=exact, activation_stats=activation_stats,
                              real_warmup_carry_moments=moments)
    torch.cuda.synchronize()
    del flush
    return dict(by_batch=result, flush_mib=256, warmup=3, repeats=15,
                elapsed_seconds=time.perf_counter() - start_wall)


def _timed_batch(llm: Any, ctrl: Any, rows: list[dict[str, Any]], *, b: int, rep: int,
                 ignore_eos: bool, temperature: float, seed: int,
                 max_new_tokens: int, indices: dict[str, int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from vllm import SamplingParams
    params = [SamplingParams(temperature=temperature, max_tokens=max_new_tokens, ignore_eos=ignore_eos,
                             seed=seed + indices[row["id"]] * 17, logprobs=None) for row in rows]
    before = Counter(getattr(ctrl, "ragged_bucket_counts", {}))
    before_uniform = Counter(ctrl.bucket_counts)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ctrl.ev_ttft, ctrl.pending_ttft_arm = None, True
    torch.cuda.synchronize()
    start.record()
    output = llm.generate([{"prompt_token_ids": row["prompt_token_ids"]} for row in rows], params, use_tqdm=False)
    end.record()
    end.synchronize()
    if ctrl.ev_ttft is None:
        raise RuntimeError("No prefill completion event for batched timing")
    total_ms = float(start.elapsed_time(end))
    prefill_ms = float(start.elapsed_time(ctrl.ev_ttft))
    tokens = []
    for row, out in zip(rows, output):
        tokens.append(dict(request_id=f"B{b}:rep{rep}:{row['id']}", source_request_id=row["id"],
                           domain=row["domain"], prompt_len=len(row["prompt_token_ids"]),
                           token_ids=list(map(int, out.outputs[0].token_ids)),
                           seed=seed + indices[row["id"]] * 17, ignore_eos=ignore_eos,
                           finish_reason=getattr(out.outputs[0], "finish_reason", None),
                           stop_reason=getattr(out.outputs[0], "stop_reason", None)))
    if len(output) != b:
        raise RuntimeError("Batched generation returned a different request count")
    decode_tokens = sum(max(0, len(row["token_ids"]) - 1) for row in tokens)
    decode_ms = max(0.0, total_ms - prefill_ms)
    after = Counter(getattr(ctrl, "ragged_bucket_counts", {}))
    counts = dict(after - before)
    uniform = dict(Counter(ctrl.bucket_counts) - before_uniform)
    return dict(batch_size=b, repetition=rep, request_ids=[r["request_id"] for r in tokens],
                total_ms=total_ms, prefill_ms=prefill_ms, decode_ms=decode_ms,
                decode_tokens=decode_tokens,
                decode_ms_per_committed_tok=decode_ms / decode_tokens if decode_tokens else None,
                ignore_eos=ignore_eos, generated_lengths=[len(r["token_ids"]) for r in tokens],
                finish_reason_counts=dict(Counter(str(r["finish_reason"]) for r in tokens)),
                ragged_bucket_counts=counts, uniform_bucket_counts=uniform), tokens


def run_ragged_worker(mode: str, cfg: dict[str, Any], model_path: Path,
                      prompts: list[dict[str, Any]], probe_path: Path, out_json: Path) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from ..phase1.inkling_common import extract_model_runner
    p, seed = cfg["phase3_step1b"], int(cfg["seed"])
    gumbel, ragged = mode.endswith("_gumbel"), mode.startswith("ragged_")
    uniform = mode.startswith("uniform_")
    diagnostic = mode in DIAGNOSTIC_MODES
    q_a = int(re.search(r"k([347])", mode).group(1)) + 1 if mode != "ar" else 8
    temperature = float(p.get("gumbel_temperature", 0.6)) if gumbel else 0.0
    llm = LLM(**ragged_llm_kwargs(mode, cfg, model_path))
    runner, tokenizer = extract_model_runner(llm), llm.get_tokenizer()
    if str(llm.llm_engine.vllm_config.compilation_config.cudagraph_mode).split(".")[-1] == "NONE":
        raise RuntimeError("FULL CUDA Graphs are required")
    if gumbel:
        install_coupled_gumbel_dspark(runner)
        if runner.sampler.use_flashinfer:
            raise RuntimeError("Gumbel quick check must use the exact native sampler")
    encoded = [{**row, "prompt_token_ids": format_prompt_for_inkling(tokenizer, row, vocab_size=runner.vocab_size)} for row in prompts]
    if gumbel or diagnostic:
        encoded = encoded[:int(p.get("diagnostic_prompts", 8) if diagnostic else p.get("gumbel_prompts", 8))]
    batches = (4,) if diagnostic else tuple(p.get("batch_sizes", [2, 4]))
    if any(len(encoded) % b for b in batches):
        raise ValueError("Prompt count must be divisible by each tested batch size")
    probe = load_ragged_probe(probe_path, q_a, runner.device) if ragged or uniform else None
    if probe is not None:
        # Python policy branches are frozen during capture. Choose the branch
        # before capture; live calibration subsequently updates only its buffers.
        probe.policy_mode = p.get("probe_policy_mode", "exact_bucket_tpot")
        if p.get("survival_threshold") is not None:
            probe.policy_mode = "survival_threshold"
            probe.survival_threshold.fill_(float(p["survival_threshold"]))
    live = None
    if ragged or uniform:
        # Use a real ragged controller for calibration in both modes, then for
        # the rectangular ablation retain its full-width A/B storage but replace
        # the controller only after calibration (see below).
        ctrl = RaggedTwoStageController(runner, probe=probe, q_a=q_a, capture_batch_sizes=batches)
        ctrl.collect_warmup_moments = True
    else:
        ctrl = InklingTwoStageCUDAGraphController(runner, mode=mode, capture_batch_sizes=())
    # Warm every B before timing; all requests retain identical seeds per mode.
    for b in batches:
        for repeat in range(2):
            llm.generate([{"prompt_token_ids": row["prompt_token_ids"]} for row in encoded[repeat * b:(repeat + 1) * b]],
                         SamplingParams(temperature=temperature, max_tokens=24, ignore_eos=True, seed=seed, logprobs=None),
                         use_tqdm=False)
    if ragged or uniform:
        ctrl.collect_warmup_moments = False
        cost_scale = 1.25 if mode.endswith("_cs125") else float(p.get("cost_scale", 1.0))
        live = cold_l2_ragged_calibration(ctrl, cost_scale=cost_scale,
                                         draft_ms=float(p.get("draft_ms", 2.74)))
        if uniform:
            ctrl.enable_uniform_ablation()
        # Finish warmup AFTER calibration, so all live costs and metadata are
        # in their actual timing configuration, including the uniform ablation.
        for b in batches:
            llm.generate([{"prompt_token_ids": row["prompt_token_ids"]} for row in encoded[:b]],
                SamplingParams(temperature=temperature, max_tokens=24, ignore_eos=True, seed=seed, logprobs=None), use_tqdm=False)
    ctrl.bucket_counts = {q: 0 for q in ctrl.q_b_buckets}
    ctrl.shed_steps_total = 0
    if ragged or uniform:
        ctrl.ragged_bucket_counts.clear()
        ctrl.native_fallback_counts.clear()
        ctrl.zero_copy_full_counts.clear()
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
    result = dict(mode=mode, llm_kwargs=ragged_llm_kwargs(mode, cfg, model_path), regimes={},
                  live_cold_l2_calib=live, ragged_parity_max_diff=getattr(ctrl, "ragged_parity_max_diff", None),
                  ragged_parity_by_case=getattr(ctrl, "ragged_parity_by_case", {}),
                  eos_diagnostics=dict(tokenizer_eos_token_id=getattr(tokenizer, "eos_token_id", None),
                      im_end_token_id=im_end, stop_token_ids_override=None,
                      policy="native_vllm_generation_config_unchanged"),
                  capture_audit=getattr(ctrl, "capture_audit", []))
    indices = {row["id"]: i for i, row in enumerate(encoded)}
    repeats = int(p.get("diagnostic_repeats", 1) if diagnostic else (p.get("gumbel_repeats", 1) if gumbel else p.get("batch_repeats", 2)))
    for fixed in (False, True):
        regime = "fixed" if fixed else "eos"
        result["regimes"][regime] = {}
        for b in batches:
            batch_rows, token_rows = [], []
            for rep in range(repeats):
                for start in range(0, len(encoded), b):
                    timing, tokens = _timed_batch(llm, ctrl, encoded[start:start + b], b=b, rep=rep,
                        ignore_eos=fixed, temperature=temperature, seed=seed,
                        max_new_tokens=int(p.get("max_new_tokens", 128)), indices=indices)
                    batch_rows.append(timing)
                    token_rows.extend(tokens)
            result["regimes"][regime][str(b)] = dict(batch_rows=batch_rows, token_rows=token_rows)
            write_json(out_json, result)  # retain partial/negative results
    result["ragged_bucket_counts"] = getattr(ctrl, "ragged_bucket_counts", {})
    result["native_fallback_counts"] = getattr(ctrl, "native_fallback_counts", {})
    result["zero_copy_full_counts"] = getattr(ctrl, "zero_copy_full_counts", {})
    write_json(out_json, result)
    if ragged or uniform:
        live_counts = ctrl.ragged_bucket_counts if ragged else ctrl.bucket_counts
        for b in batches:
            if not any(str(name).startswith(f"B{b}_") and count > 0 for name, count in live_counts.items()):
                raise RuntimeError(f"No B={b} live shedding graph steps in {mode}; refusing silent static baseline fallback")
    del llm
    return result


def aggregate_batches(payload: dict[str, Any], b: int, q_a: int | None = None) -> dict[str, Any]:
    rows = payload["batch_rows"]
    ms, tokens = sum(r["decode_ms"] for r in rows), sum(r["decode_tokens"] for r in rows)
    buckets = Counter()
    uniform = Counter()
    for row in rows:
        buckets.update(row.get("ragged_bucket_counts", {}))
        uniform.update(row.get("uniform_bucket_counts", {}))
    active_steps = sum(n for key, n in buckets.items() if key.startswith(f"B{b}_"))
    interior = sum(n for key, n in buckets.items() if key.startswith(f"B{b}_") and int(key.split("_T")[1]) < b * q_a) if q_a else 0
    steps = sum(buckets.values())
    lengths = [len(row["token_ids"]) for row in payload.get("token_rows", [])]
    finish = Counter(str(row.get("finish_reason")) for row in payload.get("token_rows", []))
    stop_reasons = Counter(str(row.get("stop_reason")) for row in payload.get("token_rows", []))
    ignore_values = sorted({bool(row["ignore_eos"]) for row in rows if "ignore_eos" in row})
    return dict(decode_ms=ms, decode_tokens=tokens, decode_ms_per_committed_tok=ms / tokens if tokens else None,
                decode_throughput_tok_s=1000.0 * tokens / ms if ms else None,
                ragged_bucket_counts=dict(buckets), bucket_distribution={k: n / steps for k, n in buckets.items()} if steps else {},
                uniform_bucket_counts=dict(uniform), target_batch_ragged_steps=active_steps,
                ignore_eos_values=ignore_values, finish_reason_counts=dict(finish),
                stop_reason_counts=dict(stop_reasons),
                generated_length_distribution=dict(Counter(lengths)),
                generated_length_min=min(lengths) if lengths else None,
                generated_length_max=max(lengths) if lengths else None,
                generated_length_mean=float(np.mean(lengths)) if lengths else None,
                target_batch_interior_steps=interior, interior_bucket_gate=bool(interior))


def summarize_ragged(payloads: dict[str, Any]) -> dict[str, Any]:
    summary = dict(regimes={}, gumbel={}, calibration={}, startup_checks={}, tile_diagnostic={}, eos_diagnostics={})
    for regime in ("eos", "fixed"):
        summary["regimes"][regime] = {}
        for b in (2, 4):
            key = str(b)
            modes = {m: aggregate_batches(p["regimes"][regime][key], b,
                       5 if "k4" in m else 8) for m, p in payloads.items()
                     if not m.endswith("_gumbel") and m not in DIAGNOSTIC_MODES}
            rows = {m: p["regimes"][regime][key]["token_rows"] for m, p in payloads.items()
                    if not m.endswith("_gumbel") and m not in DIAGNOSTIC_MODES}
            parity = {}
            pairs = [(m, "dspark_k4" if "k4" in m else "dspark_k7") for m in rows
                     if m.startswith(("ragged_", "uniform_"))]
            pairs += [(m, "ar") for m in rows if m != "ar"]
            for ours, ref in pairs:
                if ours in rows:
                    parity[ours + "_vs_" + ref] = compare_token_rows(rows[ref], rows[ours])
            for mode, value in modes.items():
                own = value["decode_ms_per_committed_tok"]
                for ref in ("ar", "dspark_k4", "dspark_k7"):
                    base = modes[ref]["decode_ms_per_committed_tok"]
                    value["speedup_vs_" + ref] = base / own if base and own else None
                    value["gain_vs_" + ref + "_pct"] = 100.0 * (base / own - 1) if base and own else None
                if mode.startswith("ragged_"):
                    comparison = mode + "_vs_dspark_" + ("k4" if "k4" in mode else "k7")
                    exact = parity[comparison]["exact_prompt_match_rate"] == 1.0 and parity[comparison]["exact_token_match_rate"] == 1.0
                    value["hard_acceptance_gate"] = bool(exact and value["interior_bucket_gate"]
                        and (value["gain_vs_dspark_k4_pct"] or 0) > 0 and (value["gain_vs_dspark_k7_pct"] or 0) > 0)
            summary["regimes"][regime][key] = dict(modes=modes, parity=parity)
            ar = payloads["dspark_k4_gumbel"]["regimes"][regime][key]["token_rows"]
            ours = payloads["ragged_shed_k4_gumbel"]["regimes"][regime][key]["token_rows"]
            summary["gumbel"].setdefault(regime, {})[key] = compare_token_rows(ar, ours)
        if all(mode in payloads for mode in DIAGNOSTIC_MODES):
            baseline, ours = DIAGNOSTIC_MODES
            d = {m: payloads[m]["regimes"][regime]["4"] for m in DIAGNOSTIC_MODES}
            summary["tile_diagnostic"][regime] = dict(
                batch_size=4, draft_k=3, q_a=4, max_decode_tokens_in_step=16,
                parity=compare_token_rows(d[baseline]["token_rows"], d[ours]["token_rows"]),
                modes={m: aggregate_batches(data, 4, 4) for m, data in d.items()},
                interpretation="below-tile-boundary control; supports or falsifies a hardware-shape hypothesis, not standalone causation")
    for mode, p in payloads.items():
        summary["eos_diagnostics"][mode] = p.get("eos_diagnostics", {})
        if p.get("live_cold_l2_calib"):
            summary["calibration"][mode] = p["live_cold_l2_calib"]
            summary["startup_checks"][mode] = dict(ragged_parity_max_diff=p["ragged_parity_max_diff"],
                ragged_parity_by_case=p["ragged_parity_by_case"], capture_audit=p["capture_audit"],
                native_fallback_counts=p.get("native_fallback_counts", {}))
            summary["startup_checks"][mode]["zero_copy_full_counts"] = p.get("zero_copy_full_counts", {})
    return summary


def ragged_headlines(summary: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for b in (2, 4):
        row = summary["regimes"]["fixed"][str(b)]
        for k in (4, 7):
            mode = f"ragged_shed_k{k}"
            m = row["modes"][mode]
            result[f"b{b}_ragged_k{k}_ms"] = m["decode_ms_per_committed_tok"]
            result[f"b{b}_ragged_k{k}_gain_vs_k4_pct"] = m["gain_vs_dspark_k4_pct"]
            result[f"b{b}_ragged_k{k}_gain_vs_k7_pct"] = m["gain_vs_dspark_k7_pct"]
            result[f"b{b}_parity_ragged_k{k}"] = row["parity"][f"{mode}_vs_dspark_k{k}"]["exact_prompt_match_rate"]
            result[f"b{b}_ragged_k{k}_interior_steps"] = m["target_batch_interior_steps"]
            result[f"b{b}_ragged_k{k}_accepted"] = int(m["hard_acceptance_gate"])
        for label, regime in (("eos", "eos"), ("fixed", "fixed")):
            result[f"b{b}_gumbel_parity_{label}"] = summary["gumbel"][regime][str(b)]["exact_prompt_match_rate"]
        cs = row["modes"].get("ragged_shed_k4_cs125")
        if cs:
            result[f"b{b}_cs125_gain_vs_k4_pct"] = cs["gain_vs_dspark_k4_pct"]
            result[f"b{b}_cs125_parity"] = row["parity"]["ragged_shed_k4_cs125_vs_dspark_k4"]["exact_prompt_match_rate"]
    if summary.get("tile_diagnostic"):
        for regime in ("eos", "fixed"):
            result[f"b4_k3_parity_{regime}"] = summary["tile_diagnostic"][regime]["parity"]["exact_prompt_match_rate"]
    return {key: value for key, value in result.items() if value is not None}


def compact_log_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Every table cell on stdout; omit only repeated raw calibration samples."""
    calibration = {}
    for mode, value in summary["calibration"].items():
        calibration[mode] = {}
        for b, curve in value["by_batch"].items():
            calibration[mode][b] = dict(stage_a_ms=curve["stage_a"]["median_ms"],
                stage_b_ms_by_total_tokens={t: entry["median_ms"] for t, entry in curve["stage_b"].items()},
                marginal_fit=curve["marginal_fit"], exact_costs=curve.get("exact_costs"),
                activation_stats=curve.get("activation_stats"),
                real_warmup_carry_moments=curve.get("real_warmup_carry_moments"))
    return dict(regimes=summary["regimes"], gumbel=summary["gumbel"],
                calibration=calibration, startup_checks=summary["startup_checks"],
                tile_diagnostic=summary.get("tile_diagnostic", {}), eos_diagnostics=summary.get("eos_diagnostics", {}))


def run_phase3_step1b_ragged(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p, seed = cfg["phase3_step1b"], int(cfg["seed"])
    _report("setup", 0, 1)
    all_prompts = load_phase1_prompts(cfg.get("prompts_path"), per_domain=int(p.get("per_domain", 32)), split_seed=seed)
    prompts = balanced_eval_prompts(all_prompts, int(p.get("eval_prompts", 24)))
    prompt_file, cfg_file = out_dir / "ragged_prompts.json", out_dir / "ragged_worker_config.json"
    write_json(prompt_file, prompts)
    write_json(cfg_file, cfg)
    _report("setup", 1, 1)
    _report("train_probe", 0, 1)
    cold = json.loads(Path(p["p0a_summary_path"]).read_text())["cold_l2_hw_calib"]
    probe, meta = train_zero_overhead_loop1_probe(Path(p["inkling_trace_dir"]), seed=seed, device=torch.device("cpu"),
        stage_b_ms_by_keep_k={int(k): float(v) for k, v in cold["calibrated_cg_stage_b_ms_by_keep_k"].items()},
        fixed_step_ms=2.74 + float(cold["calibrated_cg_stage_a_q8_ms"]), epochs=int(p.get("probe_epochs", 24)))
    probe_path = out_dir / "ragged_probe.pt"
    torch.save(dict(hidden_dim=probe.hidden_dim, state_dict={k: v.detach().cpu() for k, v in probe.state_dict().items()}, meta=meta), probe_path)
    del probe
    write_json(out_dir / "ragged_probe_meta.json", meta)
    _report("train_probe", 1, 1, probe_clean_auroc=meta["eval_clean_auroc"])
    payloads = {}
    _report("eval_modes", 0, len(MODES))
    for idx, mode in enumerate(MODES, 1):
        output = out_dir / f"ragged_{mode}.json"
        subprocess.run([sys.executable, "-m", "loop_spec.phase3.inkling_step1_ragged", "--worker", "--mode", mode,
            "--model-path", str(model_path), "--prompts-file", str(prompt_file), "--probe-ckpt", str(probe_path),
            "--cfg-file", str(cfg_file), "--out-json", str(output)], check=True)
        payloads[mode] = json.loads(output.read_text())
        metric = aggregate_batches(payloads[mode]["regimes"]["fixed"]["4"], 4)["decode_ms_per_committed_tok"]
        _report("eval_modes", idx, len(MODES), **({"worker_b4_decode_ms": metric} if metric else {}))
    _report("summarize", 0, 1)
    summary = summarize_ragged(payloads)
    summary["probe_meta"] = meta
    write_json(out_dir / "phase3_step1b_ragged_summary.json", summary)
    _report("summarize", 1, 1, **ragged_headlines(summary))
    print("ragged_summary_path=" + str(out_dir / "phase3_step1b_ragged_summary.json"), flush=True)
    print(json.dumps({"phase3_step1b_ragged": compact_log_summary(summary)},
                     ensure_ascii=False, allow_nan=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worker", required=True, action="store_true")
    parser.add_argument("--mode", choices=MODES, required=True)
    for name in ("model-path", "prompts-file", "probe-ckpt", "cfg-file", "out-json"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    run_ragged_worker(args.mode, json.loads(Path(args.cfg_file).read_text()), Path(args.model_path),
        json.loads(Path(args.prompts_file).read_text()), Path(args.probe_ckpt), Path(args.out_json))


if __name__ == "__main__":
    main()
