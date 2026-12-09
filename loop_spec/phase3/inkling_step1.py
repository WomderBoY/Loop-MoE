"""Inkling Step 1.1/1.2: aligned baselines, seven buckets, dual stops and L sweep.

GPU execution is confined to isolated mode workers. Helpers are CPU-testable.
A worker loads vLLM once, evaluates both stopping regimes, then the context
sweep. Divergence diagnostics are untimed, teacher-forced AR post-passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from ..phase1.prompts import format_prompt_for_inkling, load_phase1_prompts
from ..phase2.inkling_two_stage_engine import (
    InklingTwoStageCUDAGraphController, ZeroOverheadLoop1Probe,
    STAGE_B_KEEP_BUCKETS_COARSE, STAGE_B_KEEP_BUCKETS_FINE,
    UNIFIED_CUDAGRAPH_CAPTURE_SIZES, _report, install_coupled_gumbel_dspark,
    train_zero_overhead_loop1_probe,
)

GREEDY_MODES = ("ar", "dspark_k7", "dspark_k4", "mid_loop_shedding_coarse4", "mid_loop_shedding_fine7")
GUMBEL_MODES = ("ar_gumbel", "dspark_k7_gumbel", "mid_loop_shedding_fine7_gumbel")
ALL_MODES = GREEDY_MODES + GUMBEL_MODES
PHASES = ("setup", "train_probe", "eval_modes", "summarize")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def build_llm_kwargs(mode: str, cfg: dict[str, Any], model_path: Path) -> dict[str, Any]:
    """Identical native scheduling, memory and capture settings for all eight modes."""
    if mode not in ALL_MODES:
        raise ValueError(f"Unknown Phase 3 mode {mode}")
    p3 = cfg["phase3_step1a"]
    max_b = int(p3.get("spec_max_b", 16))
    spec = None if mode.startswith("ar") else {"method": "dspark", "num_speculative_tokens": 7}
    if mode == "dspark_k4":
        spec["num_speculative_tokens_per_batch_size"] = [[1, max_b, 4]]
    return dict(
        model=str(model_path), tensor_parallel_size=1, trust_remote_code=False,
        enforce_eager=False, enable_prefix_caching=False, enable_chunked_prefill=True,
        async_scheduling=bool(p3.get("async_scheduling", True)),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.78)),
        max_model_len=int(cfg.get("max_model_len", 4608)), max_num_seqs=max_b,
        # B=1 inputs fit one prefill chunk, even at L=4096. Mixed steps are
        # independently guarded by the controller if the scheduler ever splits.
        max_num_batched_tokens=max(8192, int(cfg.get("max_model_len", 4608))),
        speculative_config=spec, limit_mm_per_prompt={"image": 0},
        seed=int(cfg["seed"]),
        compilation_config={"cudagraph_capture_sizes": list(UNIFIED_CUDAGRAPH_CAPTURE_SIZES)},
    )


def _contains(seq: list[int], sub: list[int]) -> bool:
    return bool(sub) and any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))


def build_context_length_prompts(
    calib_prompts: list[dict[str, Any]], eval_prompts: list[dict[str, Any]], tokenizer: Any,
    target_lengths: tuple[int, ...] = (256, 1024, 2048, 4096),
    prompts_per_length: int = 6, vocab_size: int | None = None,
) -> list[dict[str, Any]]:
    """Prepend ONLY calibration tokens; retain the entire eval chat at the tail.

    Construction operates on token IDs (no decode/re-encode length drift). Reject
    overlap, including an eval question already present in a calibration prompt.
    The same six eval requests are used at every length, in domain-balanced order.
    """
    if prompts_per_length < 3 or prompts_per_length % 3:
        raise ValueError("prompts_per_length must be a positive multiple of three")
    if any(r["calib_split"] != "calib" for r in calib_prompts):
        raise ValueError("Context sources must be strictly calib split")
    if any(r["calib_split"] != "eval" for r in eval_prompts):
        raise ValueError("Questions must be strictly eval split")
    eval_ids = {r["id"] for r in eval_prompts}
    eval_texts = [r["prompt"] for r in eval_prompts]
    if eval_ids & {r["id"] for r in calib_prompts}:
        raise ValueError("Calibration/evaluation request overlap")
    raw_eval_ids = [list(tokenizer.encode(t, add_special_tokens=False)) for t in eval_texts]
    backgrounds = []
    for r in sorted(calib_prompts, key=lambda x: str(x["id"])):
        ids = list(tokenizer.encode(r["prompt"] + "\n\n", add_special_tokens=False))
        if any(t in r["prompt"] for t in eval_texts) or any(_contains(ids, t) for t in raw_eval_ids):
            continue
        if ids:
            backgrounds.append((r["id"], ids))
    if not backgrounds:
        raise ValueError("No uncontaminated calibration context available")
    selected = []
    # Ensure the complete evaluation question fits the shortest target without
    # truncation; deterministic selection of two eligible prompts per domain.
    for dom in ("math", "code", "text"):
        eligible = []
        for r in eval_prompts:
            if r["domain"] == dom:
                ids = format_prompt_for_inkling(tokenizer, r, vocab_size=vocab_size)
                if len(ids) <= min(target_lengths):
                    eligible.append((r, ids))
        if len(eligible) < prompts_per_length // 3:
            raise ValueError(f"Insufficient {dom} eval questions fitting L={min(target_lengths)}")
        selected.extend(eligible[:prompts_per_length // 3])
    result = []
    for length in target_lengths:
        for idx, (row, tail) in enumerate(selected):
            need = length - len(tail)
            prefix: list[int] = []
            sources = []
            j = idx
            while len(prefix) < need:
                rid, ids = backgrounds[j % len(backgrounds)]
                prefix.extend(ids[:need - len(prefix)])
                sources.append(rid)
                j += 1
            if any(_contains(prefix, t) for t in raw_eval_ids):
                raise ValueError("Eval question leaked across context concatenation boundaries")
            tokens = prefix + tail
            if vocab_size is not None and any(t < 0 or t >= vocab_size for t in tokens):
                raise ValueError("Context contains out-of-vocabulary token IDs")
            assert len(tokens) == length and tokens[need:] == tail
            result.append({**row, "id": f"ctx{length}:{row['id']}", "source_eval_id": row["id"],
                           "context_length": length, "prefix_length": need,
                           "background_source_ids": sources, "prompt_token_ids": tokens,
                           "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()})
    return result


def compare_token_rows(ar_rows: list[dict[str, Any]], other_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact positional token matches, charging missing/extra tokens as mismatches."""
    ar = {r["request_id"]: r for r in ar_rows}
    other = {r["request_id"]: r for r in other_rows}
    if len(ar) != len(ar_rows) or len(other) != len(other_rows):
        raise ValueError("Duplicate request IDs")
    if ar.keys() != other.keys():
        raise ValueError("Parity requires the exact same request set")
    exact, matching_tokens, token_count = 0, 0, 0
    autopsy = []
    for rid, row in ar.items():
        a, b = row["token_ids"], other[rid]["token_ids"]
        exact += a == b
        matching_tokens += sum(x == y for x, y in zip(a, b))
        token_count += max(len(a), len(b))
        if a != b:
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            autopsy.append(dict(request_id=rid, domain=row["domain"], prompt_len=row["prompt_len"],
                                first_mismatch_pos=pos, token_ar=a[pos] if pos < len(a) else None,
                                token_other=b[pos] if pos < len(b) else None,
                                ar_len=len(a), other_len=len(b)))
    return dict(prompt_count=len(ar), exact_prompt_count=exact,
                exact_prompt_match_rate=exact / len(ar) if ar else None,
                exact_token_match_rate=matching_tokens / token_count if token_count else (1.0 if ar else None),
                matching_tokens=matching_tokens, compared_tokens=token_count,
                divergence_autopsy=autopsy)


def three_way_parity(rows_by_mode: dict[str, list[dict[str, Any]]], *, gumbel: bool = False) -> dict[str, Any]:
    suffix = "_gumbel" if gumbel else ""
    ar, k7 = "ar" + suffix, "dspark_k7" + suffix
    ours = [m for m in rows_by_mode if m.startswith("mid_loop_shedding")]
    result = {"k7_vs_ar": compare_token_rows(rows_by_mode[ar], rows_by_mode[k7])}
    if "dspark_k4" in rows_by_mode:
        result["k4_vs_ar"] = compare_token_rows(rows_by_mode[ar], rows_by_mode["dspark_k4"])
    for mode in ours:
        result[mode + "_vs_k7"] = compare_token_rows(rows_by_mode[k7], rows_by_mode[mode])
        result[mode + "_vs_ar"] = compare_token_rows(rows_by_mode[ar], rows_by_mode[mode])
    return result


def calibrate_cold_l2(ctrl: InklingTwoStageCUDAGraphController) -> dict[str, Any]:
    """Single-replay CUDA Events; flush outside each timed interval, all buckets."""
    start_wall = time.perf_counter()
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=ctrl.device)

    def measure(graph: Any) -> dict[str, Any]:
        samples = []
        for i in range(18):
            flush.zero_()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if i >= 3:
                samples.append(float(start.elapsed_time(end)))
        return {"median_ms": float(np.median(samples)), "samples_ms": samples}

    ctrl.runner.input_buffers.query_start_loc[:2].copy_(ctrl._const_qsl[(1, ctrl.q_a)])
    ctrl.runner.input_buffers.seq_lens[:1].fill_(ctrl.q_a)
    stage_a = measure(ctrl.stage_a_graphs[(1, ctrl.q_a)])
    stage_b = {}
    for q in ctrl.q_b_buckets:
        ctrl.runner.input_buffers.query_start_loc[:2].copy_(ctrl._const_qsl[(1, q)])
        ctrl.runner.input_buffers.seq_lens[:1].fill_(q)
        stage_b[q - 1] = measure(ctrl.stage_b_graphs[(1, q)])
    ctrl.runner.input_buffers.query_start_loc[:2].copy_(ctrl._const_qsl[(1, ctrl.q_a)])
    ctrl.runner.input_buffers.seq_lens[:1].fill_(ctrl.q_a)
    costs = {k: v["median_ms"] for k, v in stage_b.items()}
    fixed = 2.74 + stage_a["median_ms"]
    ctrl.probe.set_bucket_costs(fixed, costs)
    torch.cuda.synchronize()
    del flush
    return dict(stage_a_ms=stage_a["median_ms"], stage_b_ms_by_keep_k=costs,
                fixed_step_ms=fixed, stage_a=stage_a, stage_b=stage_b,
                flush_mib=256, warmup=3, repeats=15,
                elapsed_seconds=time.perf_counter() - start_wall)


def _load_probe(path: Path, buckets: tuple[int, ...], device: Any) -> ZeroOverheadLoop1Probe:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    probe = ZeroOverheadLoop1Probe(int(ck["hidden_dim"]), int(ck["draft_k"]), bucket_keep_k=buckets)
    # Learned weights and normalization are identical across coarse/fine policies;
    # each worker replaces its bucket costs using live hardware measurements.
    state = {k: v for k, v in ck["state_dict"].items() if k not in ("bucket_keep_k", "bucket_step_cost_ms")}
    missing, unexpected = probe.load_state_dict(state, strict=False)
    assert set(missing) == {"bucket_keep_k", "bucket_step_cost_ms"} and not unexpected
    return probe.to(device).eval()


def _timed_rows(llm: Any, ctrl: Any, rows: list[dict[str, Any]], *, temperature: float,
                ignore_eos: bool, seed: int, max_tokens: int) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    result = []
    for idx_p, row in enumerate(rows):
        # Identical index and seed for every mode and both stopping regimes.
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                            ignore_eos=ignore_eos, seed=seed + idx_p * 17,
                            logprobs=None)
        before = dict(ctrl.bucket_counts)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ctrl.ev_ttft, ctrl.pending_ttft_arm = None, True
        start.record()
        out = llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}], sp, use_tqdm=False)[0]
        end.record()
        end.synchronize()
        if ctrl.ev_ttft is None:
            raise RuntimeError("Missing prefill completion event; decode timing is invalid")
        total_ms = float(start.elapsed_time(end))
        prefill_ms = float(start.elapsed_time(ctrl.ev_ttft))
        tokens = list(map(int, out.outputs[0].token_ids))
        decode_ms, decode_tokens = max(0.0, total_ms - prefill_ms), max(0, len(tokens) - 1)
        result.append(dict(request_id=row["id"], domain=row["domain"], calib_split="eval",
                           prompt_len=len(row["prompt_token_ids"]), token_ids=tokens,
                           decode_ms=decode_ms, decode_tokens=decode_tokens,
                           prefill_ms=prefill_ms, total_ms=total_ms,
                           decode_ms_per_tok=decode_ms / decode_tokens if decode_tokens else None,
                           seed=seed + idx_p * 17, ignore_eos=ignore_eos,
                           context_length=row.get("context_length"),
                           bucket_counts={q: ctrl.bucket_counts[q] - before.get(q, 0) for q in ctrl.bucket_counts}))
    return result


def _diagnose_ar_margins(llm: Any, rows: list[dict[str, Any]], encoded: dict[str, Any],
                         requests: list[dict[str, Any]], seed: int, *, runner: Any,
                         gumbel_temperature: float = 0.6) -> list[dict[str, Any]]:
    """Untimed AR replay with logprobs=5 and an exact raw-logit gap tap.

    Replay the original prompt, seed, stopping regime and temperature. Unlike
    prefilling prompt+generated-prefix, this retains the original AR kernel path.
    Raw logits are tapped only in this diagnostic pass; logprob gaps alone can
    be temperature-scaled and must not be mistaken for raw logit margins.
    """
    from vllm import SamplingParams
    lookup = {(r["regime"], r["request_id"]): r for r in rows}
    answers = []
    for req in requests[:10]:
        ar = lookup[(req["regime"], req["request_id"])]
        pos = req["first_mismatch_pos"]
        if pos >= len(ar["token_ids"]):
            answers.append({**req, "top1_top2_logit_margin": None, "reason": "AR stopped before this position"})
            continue
        original_compute = runner.model_state.compute_sample_logits
        captured: dict[str, Any] = {}
        step = 0

        def tap(hidden_states):
            nonlocal step
            logits = original_compute(hidden_states)
            if step == pos:
                if logits.shape[0] != 1:
                    raise RuntimeError("AR B=1 diagnostic expected exactly one logits row")
                top = logits[0].float().topk(2)
                captured["margin"] = float((top.values[0] - top.values[1]).item())
                captured["top1_token"] = int(top.indices[0].item())
            step += 1
            return logits

        runner.model_state.compute_sample_logits = tap
        temperature = gumbel_temperature if req["regime"].startswith("gumbel") else 0.0
        try:
            out = llm.generate([{"prompt_token_ids": encoded[req["request_id"]]["prompt_token_ids"]}],
                               SamplingParams(temperature=temperature, max_tokens=pos + 1,
                                              ignore_eos=ar["ignore_eos"],
                                              seed=ar.get("seed", seed), logprobs=5), use_tqdm=False)[0]
        finally:
            runner.model_state.compute_sample_logits = original_compute
        replay = out.outputs[0]
        if "margin" not in captured or len(replay.logprobs) <= pos:
            raise RuntimeError("AR replay did not reach the requested mismatch position")
        lp = replay.logprobs[pos]
        top_lp = sorted((float(v.logprob) for v in lp.values()), reverse=True)
        if len(top_lp) < 2:
            raise RuntimeError("AR autopsy requires at least two returned logprobs")
        answers.append({**req, "top1_top2_logit_margin": captured["margin"],
                        "top1_top2_returned_logprob_margin": top_lp[0] - top_lp[1],
                        "margin_method": "untimed_original_AR_replay_logprobs5_raw_logit_tap",
                        "diagnostic_top1_token": captured["top1_token"],
                        "replay_matches_timed_ar_prefix": list(replay.token_ids)[:pos + 1] == ar["token_ids"][:pos + 1]})
    return answers


def run_mode_worker(mode: str, cfg: dict[str, Any], model_path: Path, prompts: list[dict[str, Any]],
                    probe_path: Path, out_json: Path, diagnostics: Path | None = None) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from ..phase1.inkling_common import extract_model_runner
    p3, seed = cfg["phase3_step1a"], int(cfg["seed"])
    gumbel = mode.endswith("_gumbel")
    temperature = float(p3.get("gumbel_temperature", 0.6)) if gumbel else 0.0
    kwargs = build_llm_kwargs(mode, cfg, model_path)
    llm = LLM(**kwargs)  # exactly ONE initialization in this mode worker
    runner, tokenizer = extract_model_runner(llm), llm.get_tokenizer()
    if str(llm.llm_engine.vllm_config.compilation_config.cudagraph_mode).split(".")[-1] == "NONE":
        raise RuntimeError("CUDA graphs disabled; refusing benchmark")
    if gumbel:
        install_coupled_gumbel_dspark(runner)  # also sets AR use_flashinfer=False
        assert runner.sampler.use_flashinfer is False
    vocab_size = int(runner.model.model.config.vocab_size)
    eval_prompts = [r for r in prompts if r["calib_split"] == "eval"]
    encoded = [{**r, "prompt_token_ids": format_prompt_for_inkling(tokenizer, r, vocab_size=vocab_size)} for r in eval_prompts]
    contexts = [] if gumbel else build_context_length_prompts(
        [r for r in prompts if r["calib_split"] == "calib"], eval_prompts, tokenizer,
        target_lengths=tuple(p3.get("context_lengths", [256, 1024, 2048, 4096])),
        prompts_per_length=int(p3.get("prompts_per_length", 6)), vocab_size=vocab_size)
    shedding = mode.startswith("mid_loop_shedding")
    buckets = STAGE_B_KEEP_BUCKETS_COARSE if "coarse4" in mode else STAGE_B_KEEP_BUCKETS_FINE
    probe = _load_probe(probe_path, buckets, runner.device) if shedding else None
    if probe is not None:
        probe.policy_mode = p3.get("probe_policy_mode", "bayes_tpot")
        probe.survival_threshold.fill_(float(p3.get("probe_survival_threshold", 0.20)))
    ctrl = InklingTwoStageCUDAGraphController(
        runner, mode="mid_loop_shedding_only" if shedding else mode,
        probe=probe, brake=None, capture_batch_sizes=(1,) if shedding else (),
        q_a=8 if mode != "dspark_k4" else 5,
        q_b_buckets=tuple(k + 1 for k in buckets), gumbel_exact=gumbel,
        verify_parity_on_capture=True)
    live = calibrate_cold_l2(ctrl) if shedding else None
    if shedding:
        expected_buckets = {f"1,{k + 1}" for k in buckets}
        if set(ctrl.parity_by_bucket) != expected_buckets or ctrl.parity_max_diff != 0.0:
            raise RuntimeError("Startup parity did not cover every Stage-B bucket exactly")
    # Explicitly warm every context length as well as the normal eval path.
    warm = [encoded[0]] + ([next(r for r in contexts if r["context_length"] == length)
                             for length in p3.get("context_lengths", [256, 1024, 2048, 4096])] if contexts else [])
    for row in warm:
        for _ in range(2):
            llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}],
                         SamplingParams(temperature=temperature, max_tokens=24, ignore_eos=True, seed=seed, logprobs=None),
                         use_tqdm=False)
    torch.cuda.synchronize()
    ctrl.bucket_counts = {q: 0 for q in ctrl.q_b_buckets}
    ctrl.shed_steps_total = 0
    regimes = {}
    prefix = "gumbel" if gumbel else "greedy"
    for fixed in (False, True):
        key = prefix + ("_fixed" if fixed else "_eos")
        regimes[key] = _timed_rows(llm, ctrl, encoded, temperature=temperature,
                                  ignore_eos=fixed, seed=seed, max_tokens=int(p3.get("max_new_tokens", 128)))
    context_rows = _timed_rows(llm, ctrl, contexts, temperature=0.0, ignore_eos=True, seed=seed,
                               max_tokens=int(p3.get("max_new_tokens", 128))) if contexts else []
    payload = dict(mode=mode, llm_kwargs=kwargs, regimes=regimes, context_rows=context_rows,
                   parity_max_diff=ctrl.parity_max_diff, parity_by_bucket=ctrl.parity_by_bucket,
                   live_cold_l2_calib=live, cold_l2_hw_calib=p3.get("cold_l2_hw_calib"),
                   bucket_counts=ctrl.bucket_counts, shed_steps_total=ctrl.shed_steps_total,
                   context_manifest=[{k: r[k] for k in ("id", "source_eval_id", "context_length", "prefix_length", "background_source_ids", "prompt_sha256")} for r in contexts])
    write_json(out_json, payload)  # persist timed evidence before optional diagnostic pass
    if shedding and ctrl.shed_steps_total == 0:
        raise RuntimeError("No live Stage-A/B decode steps executed; refusing a silent native fallback benchmark")
    if mode.startswith("ar") and diagnostics is not None:
        # AR workers run last in each temperature family, after speculative output
        # JSONs exist; no second vLLM startup is needed for mismatch diagnostics.
        requests = json.loads(diagnostics.read_text())
        all_rows = [{**r, "regime": key} for key, rows in regimes.items() for r in rows]
        all_rows.extend({**r, "regime": "context"} for r in context_rows)
        lookup = {r["id"]: r for r in encoded + contexts}
        candidates = collect_ar_divergences(payload, requests)
        payload["margin_diagnostics"] = _diagnose_ar_margins(
            llm, all_rows, lookup, candidates, seed, runner=runner,
            gumbel_temperature=float(p3.get("gumbel_temperature", 0.6)))
        write_json(out_json, payload)
    del llm
    return payload


def collect_ar_divergences(ar_payload: dict[str, Any], others: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result, seen = [], set()
    for payload in others:
        if payload["mode"].startswith("ar"):
            continue
        pairs = [(key, rows, payload["regimes"][key]) for key, rows in ar_payload["regimes"].items() if key in payload["regimes"]]
        if ar_payload.get("context_rows") and payload.get("context_rows"):
            pairs.append(("context", ar_payload["context_rows"], payload["context_rows"]))
        for key, a, b in pairs:
            for d in compare_token_rows(a, b)["divergence_autopsy"]:
                sig = (key, d["request_id"], d["first_mismatch_pos"])
                if sig not in seen:
                    result.append({**d, "regime": key})
                    seen.add(sig)
    return result


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = sum(r["decode_tokens"] for r in rows)
    ms = sum(r["decode_ms"] for r in rows)
    counts: dict[str, int] = {}
    for r in rows:
        for q, count in r.get("bucket_counts", {}).items():
            counts[str(q)] = counts.get(str(q), 0) + count
    steps = sum(counts.values())
    return dict(prompt_count=len(rows), decode_ms=ms, decode_tokens=tokens,
                decode_ms_per_tok=ms / tokens if tokens else None,
                bucket_counts=counts, bucket_distribution={q: n / steps if steps else 0.0 for q, n in counts.items()})


def summarize_step1(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"regimes": {}, "context_lengths": {}, "divergence_autopsy": []}
    for regime in ("greedy_eos", "greedy_fixed", "gumbel_eos", "gumbel_fixed"):
        rows = {m: p["regimes"][regime] for m, p in payloads.items() if regime in p["regimes"]}
        parity = three_way_parity(rows, gumbel=regime.startswith("gumbel"))
        metrics = {m: aggregate_rows(r) for m, r in rows.items()}
        ar = "ar_gumbel" if regime.startswith("gumbel") else "ar"
        k7 = "dspark_k7_gumbel" if regime.startswith("gumbel") else "dspark_k7"
        _relative_metrics(metrics, ar, k7)
        result["regimes"][regime] = dict(modes=metrics, parity=parity)
    lengths = sorted({r["context_length"] for p in payloads.values() for r in p.get("context_rows", [])})
    for length in lengths:
        rows = {m: [r for r in p["context_rows"] if r["context_length"] == length]
                for m, p in payloads.items() if p.get("context_rows")}
        metrics = {m: aggregate_rows(r) for m, r in rows.items()}
        _relative_metrics(metrics, "ar", "dspark_k7")
        result["context_lengths"][str(length)] = dict(modes=metrics, parity=three_way_parity(rows))
    diagnostics = [r for p in payloads.values() for r in p.get("margin_diagnostics", [])]
    margins = {(r["regime"], r["request_id"], r["first_mismatch_pos"]): r for r in diagnostics}
    for ar_mode in ("ar", "ar_gumbel"):
        for other in payloads.values():
            if other["mode"].startswith("ar"):
                continue
            family = other["mode"].endswith("_gumbel")
            if family != ar_mode.endswith("_gumbel"):
                continue
            for d in collect_ar_divergences(payloads[ar_mode], [other]):
                key = (d["regime"], d["request_id"], d["first_mismatch_pos"])
                margin = margins.get(key)
                result["divergence_autopsy"].append({**d, "other_mode": other["mode"],
                    "top1_top2_logit_margin": margin.get("top1_top2_logit_margin") if margin else None,
                    "margin_method": margin.get("margin_method") if margin else None,
                    "replay_matches_timed_ar_prefix": margin.get("replay_matches_timed_ar_prefix") if margin else None,
                    "margin_status": "measured" if margin and margin.get("top1_top2_logit_margin") is not None else "unavailable_or_diagnostic_cap"})
    result["margin_diagnostics"] = diagnostics
    result["calibration"] = {m: {k: p.get(k) for k in ("live_cold_l2_calib", "cold_l2_hw_calib", "parity_max_diff", "parity_by_bucket")} for m, p in payloads.items()}
    return result


def _relative_metrics(metrics: dict[str, Any], ar: str, k7: str) -> None:
    for value in metrics.values():
        ms = value["decode_ms_per_tok"]
        value["speedup_vs_ar"] = metrics[ar]["decode_ms_per_tok"] / ms if ms else None
        for key, ref in (("k7", k7), ("k4", "dspark_k4")):
            if ref in metrics:
                base = metrics[ref]["decode_ms_per_tok"]
                value[f"gain_vs_{key}_pct"] = 100.0 * (base / ms - 1.0) if ms and base else None
                value[f"latency_reduction_vs_{key}_pct"] = 100.0 * (1.0 - ms / base) if ms and base else None


def headline_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    eos = summary["regimes"]["greedy_eos"]
    fine = eos["modes"]["mid_loop_shedding_fine7"]
    ge = summary["regimes"]["gumbel_eos"]["parity"]
    gf = summary["regimes"]["gumbel_fixed"]["parity"]
    result = dict(ar_eos_ms=eos["modes"]["ar"]["decode_ms_per_tok"],
                  dspark_k7_eos_ms=eos["modes"]["dspark_k7"]["decode_ms_per_tok"],
                  dspark_k4_eos_ms=eos["modes"]["dspark_k4"]["decode_ms_per_tok"],
                  fine7_eos_ms=fine["decode_ms_per_tok"], fine7_gain_vs_k7_pct=fine["gain_vs_k7_pct"],
                  fine7_gain_vs_k4_pct=fine["gain_vs_k4_pct"],
                  parity_ours_vs_k7_eos=eos["parity"]["mid_loop_shedding_fine7_vs_k7"]["exact_prompt_match_rate"],
                  parity_k7_vs_ar_eos=eos["parity"]["k7_vs_ar"]["exact_prompt_match_rate"],
                  parity_ours_vs_ar_eos=eos["parity"]["mid_loop_shedding_fine7_vs_ar"]["exact_prompt_match_rate"],
                  gumbel_parity_ours_vs_k7=min(ge["mid_loop_shedding_fine7_gumbel_vs_k7"]["exact_prompt_match_rate"], gf["mid_loop_shedding_fine7_gumbel_vs_k7"]["exact_prompt_match_rate"]),
                  divergence_count=len(summary["divergence_autopsy"]))
    for label, regime in (("fixed", "greedy_fixed"), ("gumbel_eos", "gumbel_eos"), ("gumbel_fixed", "gumbel_fixed")):
        p = summary["regimes"][regime]["parity"]
        mode = "mid_loop_shedding_fine7" + ("_gumbel" if label.startswith("gumbel") else "")
        result[f"parity_ours_vs_k7_{label}"] = p[mode + "_vs_k7"]["exact_prompt_match_rate"]
        result[f"parity_k7_vs_ar_{label}"] = p["k7_vs_ar"]["exact_prompt_match_rate"]
    ctx = summary["context_lengths"].get("4096")
    if ctx:
        result["ctx4096_gain_vs_k7_pct"] = ctx["modes"]["mid_loop_shedding_fine7"]["gain_vs_k7_pct"]
        result["ctx4096_parity_ours_vs_k7"] = ctx["parity"]["mid_loop_shedding_fine7_vs_k7"]["exact_prompt_match_rate"]
    return {k: v for k, v in result.items() if v is not None}


def run_phase3_step1a(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p3, seed = cfg["phase3_step1a"], int(cfg["seed"])
    _report("setup", 0, 1)
    prompts = load_phase1_prompts(cfg.get("prompts_path"), per_domain=int(p3.get("per_domain", 32)), split_seed=seed)
    if p3.get("eval_split_only", "eval") != "eval":
        raise ValueError("Phase 3 timing questions must be held-out eval only")
    eval_count = sum(r["calib_split"] == "eval" for r in prompts)
    if eval_count != int(p3.get("expected_eval_prompts", 48)):
        raise ValueError(f"Expected 48 held-out eval prompts, found {eval_count}")
    cold = json.loads(Path(p3["p0a_summary_path"]).read_text())["cold_l2_hw_calib"]
    p3["cold_l2_hw_calib"] = cold
    prompt_file, cfg_file = out_dir / "step1a_prompts.json", out_dir / "step1a_worker_config.json"
    write_json(prompt_file, prompts)
    write_json(cfg_file, cfg)
    _report("setup", 1, 1, eval_prompts=eval_count)
    _report("train_probe", 0, 1)
    # Offline four-bucket costs are used only for the training report. All
    # deployment costs (including the three new buckets) are measured live.
    offline = {int(k): float(v) for k, v in cold["calibrated_cg_stage_b_ms_by_keep_k"].items()}
    probe, meta = train_zero_overhead_loop1_probe(
        Path(p3["inkling_trace_dir"]), stage_b_ms_by_keep_k=offline,
        fixed_step_ms=2.74 + float(cold["calibrated_cg_stage_a_q8_ms"]),
        seed=seed, device=torch.device("cpu"), epochs=int(p3.get("probe_epochs", 24)))
    probe_path = out_dir / "step1a_probe.pt"
    torch.save(dict(hidden_dim=probe.hidden_dim, draft_k=probe.draft_k,
                    state_dict={k: v.detach().cpu() for k, v in probe.state_dict().items()}, meta=meta), probe_path)
    write_json(out_dir / "step1a_probe_meta.json", meta)
    del probe
    _report("train_probe", 1, 1, probe_clean_auroc=meta["eval_clean_auroc"])
    # Spec modes first, AR last within each family. AR can perform the capped
    # mismatch post-pass without loading a second model or contaminating timing.
    modes = [m for m in ALL_MODES if not m.startswith("ar")] + ["ar", "ar_gumbel"]
    payloads = {}
    _report("eval_modes", 0, len(modes))
    for idx, mode in enumerate(modes, 1):
        output = out_dir / f"step1a_{mode}.json"
        cmd = [sys.executable, "-m", "loop_spec.phase3.inkling_step1", "--worker", "--mode", mode,
               "--model-path", str(model_path), "--prompts-file", str(prompt_file),
               "--probe-ckpt", str(probe_path), "--cfg-file", str(cfg_file), "--out-json", str(output)]
        if mode.startswith("ar"):
            diagnostic_file = out_dir / f"step1a_diagnostics_{mode}.json"
            write_json(diagnostic_file, [p for m, p in payloads.items() if m.endswith("_gumbel") == mode.endswith("_gumbel")])
            cmd.extend(["--diagnostics", str(diagnostic_file)])
        subprocess.run(cmd, check=True)
        payloads[mode] = json.loads(output.read_text())
        first = next(iter(payloads[mode]["regimes"].values()))
        metric = aggregate_rows(first)["decode_ms_per_tok"]
        _report("eval_modes", idx, len(modes), **({"worker_decode_ms_per_tok": metric} if metric else {}))
    _report("summarize", 0, 1)
    summary = summarize_step1(payloads)
    summary["probe_meta"] = meta
    write_json(out_dir / "phase3_step1a_summary.json", summary)
    _report("summarize", 1, 1, **headline_metrics(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--mode", choices=ALL_MODES, required=True)
    for name in ("model-path", "prompts-file", "probe-ckpt", "cfg-file", "out-json"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--diagnostics")
    args = parser.parse_args()
    run_mode_worker(args.mode, json.loads(Path(args.cfg_file).read_text()), Path(args.model_path),
                    json.loads(Path(args.prompts_file).read_text()), Path(args.probe_ckpt),
                    Path(args.out_json), Path(args.diagnostics) if args.diagnostics else None)


if __name__ == "__main__":
    main()
