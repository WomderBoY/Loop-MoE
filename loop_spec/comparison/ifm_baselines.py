"""IFM B=1 greedy comparison and strict correctness diagnostics.

No model runs on import. CLI requires CUDA and uses only local assets. Historical
Phase3's fixed-draft diagonal verifier is NOT the author's WaveFront scheduler.
The author scheduler adapters are provided below, on the same eager IFM kernels.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import torch

from ..phase1.prompts import format_prompt_for_ifm, load_phase1_prompts
from ..phase3.ifm_cuda_graph_engine import IFMInGraphLoopProbe, StaticKVIFMEngine
from ..phase3.ifm_draft_head import (
    StaticKVDraftRunner, extract_frozen_lm_head, freeze_target_model,
    inspect_ifm_model_spec, load_draft_head_checkpoint,
)


def first_divergence(reference: Sequence[int], actual: Sequence[int]) -> dict[str, Any]:
    for i in range(max(len(reference), len(actual))):
        a = int(reference[i]) if i < len(reference) else None
        b = int(actual[i]) if i < len(actual) else None
        if a != b:
            return {"exact": False, "index": i, "reference": a, "actual": b,
                    "reference_length": len(reference), "actual_length": len(actual)}
    return {"exact": True, "index": None, "reference_length": len(reference),
            "actual_length": len(actual)}


def compare_logits(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, Any]:
    if reference.shape != actual.shape:
        raise ValueError(f"Different logit shapes: {reference.shape} / {actual.shape}")
    ref, got = reference.float(), actual.float()
    eq = reference.argmax(-1) == actual.argmax(-1)
    bad = (~eq).nonzero(as_tuple=False).flatten().tolist()
    top2 = ref.topk(2, dim=-1).values
    return {"top1_exact": bool(eq.all()), "first_top1_divergence": bad[0] if bad else None,
            "max_abs": float((ref - got).abs().max()),
            "min_reference_margin": float((top2[:, 0] - top2[:, 1]).min()),
            "reference_top1": reference.argmax(-1).tolist(), "actual_top1": actual.argmax(-1).tolist()}


def _sync(engine: StaticKVIFMEngine) -> None:
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)


@contextlib.contextmanager
def rowwise_linear(enabled: bool):
    """Diagnostic intervention only: hold F.linear's M dimension at one.

    It tests one possible source of shape dependence. It is not a demonstrated
    fix, and does not intercept custom matmul/quantized projections.
    """
    if not enabled:
        yield
        return
    original = torch.nn.functional.linear
    def linear(x, weight, bias=None):
        rows = x.reshape(-1, x.shape[-1])
        if len(rows) <= 1:
            return original(x, weight, bias)
        return torch.cat([original(rows[i:i+1], weight, bias) for i in range(len(rows))], 0).reshape(
            *x.shape[:-1], weight.shape[0])
    torch.nn.functional.linear = linear
    try:
        yield
    finally:
        torch.nn.functional.linear = original


@torch.inference_mode()
def generate_current(
    engine: StaticKVIFMEngine, prompt_ids: Sequence[int], *, method: str = "ar",
    max_new_tokens: int = 128, draft_k: int = 7, eos_ids: Sequence[int] = (),
    draft_runner: StaticKVDraftRunner | None = None, probe: IFMInGraphLoopProbe | None = None,
    cut_loop: int = 1, force_q_b: int | None = None,
) -> dict[str, Any]:
    """Greedy AR / same-head lockstep / current shedding with explicit ledgers.

    All committed tokens include prefill's first token. decode_tokens excludes
    that token; request wall time and TTFT include prefill. Every replay, draft
    sync, decision, rollback and host synchronization is inside the decode timer.
    """
    if method not in ("ar", "lockstep", "current"):
        raise ValueError(method)
    if max_new_tokens < 0 or draft_k < 1:
        raise ValueError("nonnegative generation limit and positive draft_k required")
    if not prompt_ids:
        raise ValueError("empty prompt")
    if len(prompt_ids) + max_new_tokens + draft_k + 1 > engine.static_kv_max_len:
        raise ValueError("L + G + k + 1 exceeds static KV capacity")
    if max_new_tokens == 0:
        return {"tokens": [], "steps": [], "decode_tokens": 0, "decode_wall_ms": 0.0}
    _sync(engine)
    t0 = time.perf_counter()
    pre = engine.prefill_with_hidden(prompt_ids)
    anchor = int(pre["logits"][-1].argmax())
    cur_h = pre["h_final"][-1].clone()
    tokens, steps = [anchor], []
    # Target-prefix alignment: draft position p contains (h_target[p], token[p+1]).
    # Sync work belongs to request setup/TTFT, subsequent sync belongs to decode.
    if draft_runner is not None and method != "ar":
        draft_runner.reset_kv()
        if len(prompt_ids) > 1:
            draft_runner.sync_target_prefix(pre["h_final"][:-1], prompt_ids[1:], start_pos=0)
    _sync(engine)
    ttft = (time.perf_counter() - t0) * 1000
    td = time.perf_counter()
    ev0 = torch.cuda.Event(enable_timing=True) if engine.device.type == "cuda" else None
    ev1 = torch.cuda.Event(enable_timing=True) if ev0 is not None else None
    if ev0 is not None:
        ev0.record()
    eos = set(int(t) for t in eos_ids)
    while len(tokens) < max_new_tokens and tokens[-1] not in eos:
        base = engine.cache_len
        if method == "ar":
            logits, _ = engine.run_monolithic([anchor])
            nxt = int(logits[0].argmax())
            tokens.append(nxt)
            steps.append({"base": base, "q_a": 1, "q_b": 1, "accepted": 0, "committed": [nxt]})
            anchor = nxt
            continue
        if draft_runner is None:
            raise ValueError("same-head comparison requires a draft_runner")
        k = min(draft_k, max_new_tokens - len(tokens))
        draft, probs = draft_runner.draft_k_cudagraph(cur_h, anchor, k)
        block = [anchor] + draft
        if method == "current":
            logits, hidden, qb = engine.run_two_stage(
                block, probs, cut_loop=cut_loop, probe=probe,
                force_q_b=min(force_q_b, len(block)) if force_q_b is not None else None)
        else:
            logits, hidden = engine.run_monolithic(block)
            qb = len(block)
        predictions = logits.argmax(-1).tolist()
        accepted = 0
        while accepted < qb - 1 and draft[accepted] == predictions[accepted]:
            accepted += 1
        committed = predictions[:accepted + 1]
        # Truncate at the first *committed* EOS, never a rejected draft EOS.
        emitted = []
        for tok in committed:
            if len(tokens) >= max_new_tokens:
                break
            tokens.append(int(tok))
            emitted.append(int(tok))
            if int(tok) in eos:
                break
        consumed = len(emitted)
        engine.rollback_kv(base + consumed)
        steps.append({"base": base, "q_a": len(block), "q_b": qb,
                      "accepted": accepted, "committed": emitted,
                      "cache_after": engine.cache_len})
        if tokens[-1] in eos or len(tokens) >= max_new_tokens:
            break
        sync_h = torch.cat([cur_h[None], hidden[:accepted]], 0)
        draft_runner.sync_target_prefix(sync_h, [anchor] + draft[:accepted],
                                        start_pos=draft_runner.cache_len)
        cur_h = hidden[accepted].clone()
        anchor = emitted[-1]
    if ev1 is not None:
        ev1.record()
    _sync(engine)
    wall = (time.perf_counter() - td) * 1000
    return {"method": method, "tokens": tokens, "steps": steps,
            "decode_tokens": max(0, len(tokens)-1), "decode_wall_ms": wall,
            "decode_device_ms": float(ev0.elapsed_time(ev1)) if ev0 is not None else None,
            "request_wall_ms": (time.perf_counter()-t0)*1000, "ttft_ms": ttft,
            "decode_ms_per_token": wall / (len(tokens)-1) if len(tokens)>1 else None}


@torch.inference_mode()
def fixed_prefix_diagnostic(engine: StaticKVIFMEngine, prompt_ids: Sequence[int], *,
                            q_values: Sequence[int], cut_loops: Sequence[int]) -> dict[str, Any]:
    """No tolerance-based success: every surviving top-1 and every token counts.

    Fixed teacher inputs separate drift caused by shape/depth from free-running
    exposure. Exact logits are recorded independently from exact argmaxes.
    """
    qmax = min(max(q_values), len(prompt_ids)-1)
    prefix, block = list(prompt_ids[:-qmax]), list(prompt_ids[-qmax:])
    full = engine.prefill_with_hidden(prompt_ids)["logits"][-qmax:].clone()
    engine.prefill_with_hidden(prefix)
    base = engine.cache_len
    ref = engine.run_monolithic(block)[0].clone()
    results = {"prefix_len": base, "block_ids": block,
               "full_prefix_vs_block": compare_logits(full, ref), "by_q": {}}
    for q in sorted(set(int(q) for q in q_values if q <= qmax)):
        engine.prefill_with_hidden(prefix)
        small = engine.run_monolithic(block[:q])[0].clone()
        engine.prefill_with_hidden(prefix)
        serial = torch.cat([engine.run_monolithic([t])[0].clone() for t in block[:q]], 0)
        record = {"block_vs_q": compare_logits(ref[:q], small),
                  "q_vs_serial": compare_logits(small, serial), "splits": {}}
        for cut in cut_loops:
            engine.prefill_with_hidden(prefix)
            split = engine.run_two_stage(block, [0.5]*(len(block)-1), cut_loop=cut,
                                         force_q_b=q)[0].clone()
            record["splits"][str(cut)] = compare_logits(ref[:q], split)
        # Poison rejected future positions, crop, then overwrite true inputs.
        engine.prefill_with_hidden(prefix)
        engine.run_monolithic(list(reversed(block)))
        engine.rollback_kv(base)
        after = engine.run_monolithic(block[:q])[0].clone()
        record["rollback_vs_clean"] = compare_logits(small, after)
        results["by_q"][str(q)] = record
    if engine.arch == "huginn":
        pos = torch.arange(base, base+qmax, device=engine.device)
        emb = engine.model.embed(torch.tensor([block], device=engine.device))
        native = engine.model.initialize_recurrent_state(emb, cache_len=base)
        table = engine._init_huginn_state(emb, pos)
        chunks = torch.cat([engine.model.initialize_recurrent_state(emb[:,i:i+1], cache_len=base+i)
                            for i in range(qmax)], 1)
        repeat = engine.model.initialize_recurrent_state(emb, cache_len=base)
        results["recurrent_init"] = {"absolute_start": base,
            "table_native_max_abs": float((native-table).abs().max()),
            "chunk_native_max_abs": float((native-chunks).abs().max()),
            "repeat_max_abs": float((native-repeat).abs().max())}
    return results


def load_runtime(args):
    from loop_research.ifm_runtime import bootstrap_xllm, load_ifm_model_for_autograd
    if not torch.cuda.is_available():
        raise RuntimeError("Real IFM diagnostics require remote CUDA; no local inference")
    bootstrap_xllm(args.xllm_loop_dir, attention_backend="sdpa")
    model, tokenizer, _ = load_ifm_model_for_autograd(args.model_path, device="cuda:0", attention_backend="sdpa")
    freeze_target_model(model)
    engine = StaticKVIFMEngine(model, args.model, static_kv_max_len=args.capacity,
                               max_q_capture=max(args.q_values))
    runner = None
    if args.draft_head:
        head, checkpoint = load_draft_head_checkpoint(args.draft_head, device=engine.device, dtype=engine.dtype)
        vocab = checkpoint.get("draft_vocab_ids")
        readout = extract_frozen_lm_head(model, inspect_ifm_model_spec(model, args.model), vocab) if vocab is not None else None
        runner = StaticKVDraftRunner(head, model, readout=readout, max_seq_len=min(args.capacity,head.max_seq_len), device=engine.device)
    if args.backend == "graph":
        for q in range(1,max(args.q_values)+1):
            engine.capture_monolithic_graph(q)
        # Force-bucket diagnostics never need a learned probe or historical costs.
        for q in range(1,max(args.q_values)+1):
            dummy = IFMInGraphLoopProbe(engine.model_dim, draft_k=max(1,q-1),q_b_buckets=range(1,q+1)).to(engine.device)
            for cut in args.cut_loops:
                engine.capture_two_stage_graphs(q_a=q,cut_loop=cut,q_b_buckets=range(1,q+1),probe=dummy)
        if runner is not None:
            for k in range(1,args.draft_k+1):
                runner.capture_draft_graph(k)
    return engine, tokenizer, runner


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("ifm_ouro","ifm_huginn"),required=True)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--xllm-loop-dir",type=Path,required=True)
    p.add_argument("--draft-head",type=Path)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--prompts",type=Path)
    p.add_argument("--requests",type=int,default=3)
    p.add_argument("--capacity",type=int,default=1024)
    p.add_argument("--max-new-tokens",type=int,default=32)
    p.add_argument("--draft-k",type=int,default=7)
    p.add_argument("--q-values",type=int,nargs="+",default=[1,2,3,4,6,8])
    p.add_argument("--cut-loops",type=int,nargs="+",default=[1])
    p.add_argument("--backend",choices=("eager","graph"),default="eager")
    p.add_argument("--linear-mode",choices=("native","rowwise"),default="native")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    with rowwise_linear(args.linear_mode=="rowwise"):
        engine,tokenizer,runner = load_runtime(args)
        rows=load_phase1_prompts(args.prompts,per_domain=64)
        eligible=[r for r in rows if r["calib_split"]=="eval"]
        grouped={d:[r for r in eligible if r['domain']==d] for d in ('math','code','text')}
        rows=[]
        for i in range(max(map(len,grouped.values()))):
            rows.extend(grouped[d][i] for d in grouped if i<len(grouped[d]))
        rows=rows[:args.requests]
        eos=getattr(tokenizer,"eos_id",getattr(tokenizer,"eos_token_id",None))
        eos_ids=[] if eos is None else ([eos] if isinstance(eos,int) else list(eos))
        report={"model":args.model,"backend":args.backend,"linear_mode":args.linear_mode,
                "purpose":"development_diagnostic_not_speed_claim","requests":[]}
        for row in rows:
            ids=format_prompt_for_ifm(tokenizer,row)
            item={"id":row["id"],"domain":row["domain"],"prompt_token_ids":ids,
                  "prompt_sha256":hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
            item["fixed_prefix"]=fixed_prefix_diagnostic(engine,ids,q_values=args.q_values,cut_loops=args.cut_loops)
            item["generation"]={}
            for eos_mode,stops in (("natural",eos_ids),("fixed",[])):
                modes=[("ar",None)]
                if runner is not None:
                    modes += [("lockstep",None)]+[("current",q) for q in args.q_values]
                outputs={}
                for method,qb in modes:
                    label=method if qb is None else f"current_q{qb}"
                    outputs[label]=generate_current(engine,ids,method=method,max_new_tokens=args.max_new_tokens,
                        eos_ids=stops,draft_k=args.draft_k,draft_runner=runner,
                        cut_loop=args.cut_loops[0],force_q_b=qb)
                for label,out in outputs.items():
                    out["vs_ar"]=first_divergence(outputs["ar"]["tokens"],out["tokens"])
                    if "lockstep" in outputs:
                        out["vs_lockstep"]=first_divergence(outputs["lockstep"]["tokens"],out["tokens"])
                item["generation"][eos_mode]=outputs
            report["requests"].append(item)
            (args.out_dir/"ifm_diagnostic.json").write_text(json.dumps(report,indent=2))
            print(json.dumps({"request":item["id"],"generation":{
                m:{k:v["vs_ar"] for k,v in outs.items()} for m,outs in item["generation"].items()}}),flush=True)
    return report


if __name__ == "__main__":
    main()
