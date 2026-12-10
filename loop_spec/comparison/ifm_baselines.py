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
import copy
import importlib
import subprocess
import sys
import time
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

from ..phase1.prompts import format_prompt_for_ifm, load_phase1_prompts
from ..phase3.ifm_cuda_graph_engine import IFMInGraphLoopProbe, StaticKVIFMEngine
from ..phase3.ifm_draft_head import (
    StaticKVDraftRunner, extract_frozen_lm_head, freeze_target_model,
    inspect_ifm_model_spec, load_draft_head_checkpoint, _finish_logits,
)
from ..phase3.ifm_cuda_graph_engine import _index_freqs_cis
from ..phase1.ifm_phase1 import _ifm_route_with_stats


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
    linear._ifm_base_linear = getattr(original,"_ifm_base_linear",original)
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


@torch.inference_mode()
def localize_q_dependence(engine:StaticKVIFMEngine,prompt_ids:Sequence[int],*,q_max:int=8,cut_loop:int=1):
    """Local equal-input operator intervention plus visit/route first divergence.

    Each F.linear is evaluated normally and again on its IDENTICAL first input
    row. The diagnostic result never replaces normal output. This directly tests
    shape-dependent arithmetic; it does not equate it with acceptable generation.
    No model weights or full hidden states are serialized.
    """
    if len(prompt_ids)<=q_max:
        raise ValueError("localization needs prompt longer than q_max")
    prefix,block=list(prompt_ids[:-q_max]),list(prompt_ids[-q_max:])
    names={p.data_ptr():name for name,p in engine.model.named_parameters()}
    traces={};operator_events={}
    for case in ("monolithic_qmax","monolithic_q1","split_q1"):
        engine.prefill_with_hidden(prefix)
        visits={};events=[];context={"visit":None}
        original_visit=engine._run_static_layer_visit
        original_attention=engine._run_static_attention_visit
        original_moe=engine._run_moe_sync_free
        original_linear=torch.nn.functional.linear
        def cpu_first(tensor):
            return tensor.reshape(-1,tensor.shape[-1])[:1].detach().float().cpu().clone()
        def linear(x,weight,bias=None):
            out=original_linear(x,weight,bias)
            rows=x.reshape(-1,x.shape[-1])
            if len(rows)>1:
                single=original_linear(rows[:1],weight,bias)
                ref=out.reshape(-1,out.shape[-1])[:1]
                diff=float((ref.float()-single.float()).abs().max())
                events.append({"visit":context["visit"],"parameter":names.get(weight.data_ptr(),"unregistered_view"),
                    "input_shape":list(x.shape),"input_stride":list(x.stride()),
                    "weight_shape":list(weight.shape),"dtype":str(x.dtype),
                    "same_input_row_max_abs":diff,
                    "same_input_row_argmax_equal":bool((ref.argmax(-1)==single.argmax(-1)).all())})
            return out
        def visit(v_idx,layer_id,hidden,*args,**kwargs):
            context["visit"]=int(v_idx)
            rec=visits.setdefault(int(v_idx),{"layer":int(layer_id)})
            rec["input"]=cpu_first(hidden)
            out=original_visit(v_idx,layer_id,hidden,*args,**kwargs)
            rec["output"]=cpu_first(out)
            return out
        def attention(v_idx,layer_id,hidden,*args,**kwargs):
            out=original_attention(v_idx,layer_id,hidden,*args,**kwargs)
            visits.setdefault(int(v_idx),{"layer":int(layer_id)})["attention"]=cpu_first(out)
            return out
        def moe(layer_id,x,idx,weights):
            out=original_moe(layer_id,x,idx,weights)
            rec=visits[context["visit"]]
            rec["route_ids"]=idx[:1].detach().cpu().clone()
            rec["route_weights"]=weights[:1].detach().float().cpu().clone()
            rec["expert"]=cpu_first(out)
            return out
        engine._run_static_layer_visit=visit
        engine._run_static_attention_visit=attention
        engine._run_moe_sync_free=moe
        torch.nn.functional.linear=linear
        try:
            with engine._install_static_kv_hook():
                if case.startswith("monolithic"):
                    tokens=block if case.endswith("qmax") else block[:1]
                    out=engine.forward_static_eager(tokens)["logits"].clone()
                else:
                    engine.cg_tok_in[0,:q_max].copy_(torch.tensor(block,device=engine.device))
                    engine.cg_pos_in[:q_max].copy_(torch.arange(len(prefix),len(prefix)+q_max,device=engine.device))
                    engine._forward_stage_a_body(q_max,cut_loop,None)
                    engine._forward_stage_b_body(cut_loop,1)
                    out=engine.cg_out_logits[0,:1].clone()
        finally:
            engine._run_static_layer_visit=original_visit
            engine._run_static_attention_visit=original_attention
            engine._run_moe_sync_free=original_moe
            torch.nn.functional.linear=original_linear
        traces[case]=(visits,out)
        operator_events[case]={"calls":events,
            "first_shape_dependent_linear":next((r for r in events if r["same_input_row_max_abs"]>0),None)}
    ref_visits,ref_logits=traces["monolithic_qmax"]
    comparisons={}
    for case in ("monolithic_q1","split_q1"):
        other,logits=traces[case]
        rows=[]
        for v in sorted(ref_visits):
            a,b=ref_visits[v],other[v]
            row={"visit":v,"layer":a["layer"],"topology":engine.topo[v],
                 "route_equal":bool(torch.equal(a["route_ids"],b["route_ids"]))}
            for component in ("input","attention","expert","output","route_weights"):
                row[component+"_max_abs"]=float((a[component]-b[component]).abs().max())
            rows.append(row)
        comparisons[case]={"logits":compare_logits(ref_logits[:1],logits[:1]),"visits":rows,
            "first_hidden_difference":next((r for r in rows if r["output_max_abs"]>0),None),
            "first_route_difference":next((r for r in rows if not r["route_equal"]),None)}
    return {"prefix_length":len(prefix),"block_ids":block,"execution":"eager_instrumented",
            "equal_input_linear_interventions":operator_events,"comparisons":comparisons}


@torch.inference_mode()
def native_fullprefix_fidelity(engine:StaticKVIFMEngine,token_ids:Sequence[int],*,tail:int=8):
    """Native xLLM vs two executors on the EXACT SAME full-prefix path.

    Native generate_native recomputes full prefixes. Its Huginn model.forward
    has no native cache return and initializes recurrent state at offset zero;
    it must not be presented as an incremental AR reference. This check instead
    holds the complete input shape fixed and tests target/executor fidelity.
    """
    from ..phase2.ifm_phase2 import FastIFMPhase2Engine
    tokens=torch.tensor([list(token_ids)],dtype=torch.long,device=engine.device)
    active_linear=torch.nn.functional.linear
    # A controlled rowwise intervention must not silently change the supposedly
    # original native reference itself. Keep the original F.linear for this arm.
    torch.nn.functional.linear=getattr(active_linear,"_ifm_base_linear",active_linear)
    try:
        native=engine.model(tokens,multi_segments=False,cache=None)
    finally:
        torch.nn.functional.linear=active_linear
    while isinstance(native,(tuple,list)):
        native=native[0]
    if not isinstance(native,torch.Tensor) or native.ndim!=3:
        raise TypeError("native model did not return [1,L,V] logits")
    native=native[0,-tail:].clone()
    static=engine.prefill_with_hidden(token_ids)["logits"][-tail:].clone()
    dynamic=FastIFMPhase2Engine(engine.model,engine.model_kind,moe_chunk_size=engine.moe_chunk_size)
    dynamic.reset()
    dynamic_logits=dynamic.forward_full(token_ids,capture_routing=False)["logits"][-tail:].clone()
    return {"path":"same_full_prefix_no_incremental_equivalence_claim",
            "native_linear":"original_F.linear_without_rowwise_intervention",
            "input_length":len(token_ids),"compared_tail":min(tail,len(token_ids)),
            "native_vs_static":compare_logits(native,static),
            "native_vs_dynamic":compare_logits(native,dynamic_logits),
            "dynamic_vs_static":compare_logits(dynamic_logits,static)}


AUTHOR_COMMITS = {
    "wavefront": "434520932897fcc1e26898891c7e2feaa6ab099f",
    "loopspec": "41aa710ed7c9ce908cffa03597be5d1df19d7b56",
}


def load_author(name: str, root: str | Path):
    """Import the unmodified pinned control plane, without its dense model stack.

    WaveFront imports its dataclasses, policy and sampler. LoopSpec's pipeline
    has no SGLang dependency. We do not load an incompatible author environment.
    """
    root = Path(root).resolve()
    commit = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if commit != AUTHOR_COMMITS[name]:
        raise RuntimeError(f"{name} source is {commit}; expected {AUTHOR_COMMITS[name]}")
    control_path="src/decoding" if name=="wavefront" else "sglang_recurrent/loopspec"
    if subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--",control_path],check=False).returncode:
        raise RuntimeError(f"{name} pinned control sources have local edits")
    return _import_author(name,root)


def _import_author(name:str,root:Path):
    """Separate import mechanics so copied pinned control sources can be CPU tested."""
    subdir = root / ("src/decoding" if name == "wavefront" else "sglang_recurrent/loopspec")
    alias = f"_ifm_pinned_{name}"
    loaded = sys.modules.get(alias)
    if loaded is not None and loaded.__path__ != [str(subdir)]:
        raise RuntimeError("Conflicting author source roots in one interpreter")
    if loaded is None:
        package = types.ModuleType(alias)
        package.__path__ = [str(subdir)]
        sys.modules[alias] = package
    return importlib.import_module(alias + (".scheduler" if name == "wavefront" else ".pipeline"))


@dataclass(eq=False)
class IFMLane:
    """One token's independent recurrent state and sparse branch-local KV rows."""
    token: int
    position: int
    parent: "IFMLane | None" = None
    depth: int = 0
    hidden: torch.Tensor | None = None
    injection: torch.Tensor | None = None
    dense_pre: torch.Tensor | None = None
    final_hidden: torch.Tensor | None = None
    kv: dict[Any, tuple[torch.Tensor,torch.Tensor]] = field(default_factory=dict)


class ComparisonIFMBackend:
    """Incremental, forkable IFM P/R/C backend shared by all eager baselines.

    Each token stores only its own KV rows. An ancestor chain defines its causal
    context. Attention hydrates ancestor rows for that *visit*, then writes the
    current row. Thus alternative q1/q2 tokens at one position never overwrite
    each other's storage. Core hidden/KV are reused, not recomputed from a prefix.
    Mixed-depth lanes share each physical layer's MoE call. Coda readout uses a
    copy of recurrent hidden, and writes the shared coda timeline just as the
    pinned WaveFront Huginn blocks do; final visits overwrite shallow rows.

    This eager reference pays explicit sparse row-copy overhead. It must be
    compared with AR/current using this same class; graph timings are separate.
    """
    def __init__(self,engine: StaticKVIFMEngine):
        self.engine,self.model = engine,engine.model
        self.device = engine.device
        self.recurrences = engine.num_loops
        self.prefix_len = 0
        self.stable_len = 0
        self.post_depths:tuple[int,...]|None=None
        self.post_banks:dict[tuple[int,int],tuple[torch.Tensor,torch.Tensor]]={}
        self.nodes: list[IFMLane] = []
        self.calls = {"core_ticks":0,"prelude_tokens":0,"readout_tokens":0}

    def configure_post_depths(self,depths:Sequence[int]|None):
        """LoopSpec post attention has an independent timeline per endpoint.

        WaveFront's pinned Huginn block instead shares coda slots across depths.
        Ouro has no coda, so this choice has no effect on its computation.
        """
        self.post_depths=tuple(sorted(set(depths))) if depths and self.engine.coda_visits else None
        if self.post_depths and (self.recurrences not in self.post_depths or any(d<1 or d>self.recurrences for d in self.post_depths)):
            raise ValueError("endpoint depths must include final and lie within recurrence range")

    @torch.inference_mode()
    def prefill(self,prompt_ids: Sequence[int]):
        self.nodes=[]
        self.calls = dict.fromkeys(self.calls,0)
        self.prefix_len=len(prompt_ids)
        self.stable_len=self.prefix_len
        self.engine.reset_static_kv()
        tokens=torch.tensor([list(prompt_ids)],dtype=torch.long,device=self.device)
        positions=torch.arange(self.prefix_len,dtype=torch.long,device=self.device)
        with self.engine._install_static_kv_hook():
            hidden,logits,cuts=self.engine._forward_monolithic_body(tokens,positions,
                capture_cut_loops=sorted(set([1]+list(self.post_depths or ()))))
        self.engine.cache_len=self.prefix_len
        self.pre={"logits":logits[0],"h_final":hidden[0]}
        # Core state before coda, deliberately unnormalized. LAD's verified
        # target norm_fn is applied by its bridge, not guessed here.
        self.prompt_r1_hidden=cuts[1][0]
        self.post_banks={}
        if self.post_depths:
            # Save final prompt KV before computing shallow post-prefills.
            # This matches pinned LoopSpec request.prefill, which runs post
            # attention independently at every endpoint on that depth's state.
            for depth in self.post_depths:
                for visit,_ in self.engine.coda_visits:
                    k=torch.zeros_like(self.engine.k_cache[visit])
                    v=torch.zeros_like(self.engine.v_cache[visit])
                    if depth==self.recurrences:
                        k[:,:,:self.prefix_len].copy_(self.engine.k_cache[visit,:,:,:self.prefix_len])
                        v[:,:,:self.prefix_len].copy_(self.engine.v_cache[visit,:,:,:self.prefix_len])
                    self.post_banks[(depth,visit)]=(k,v)
            with self.engine._install_static_kv_hook():
                for depth in self.post_depths:
                    if depth==self.recurrences: continue
                    h=cuts[depth]
                    f=_index_freqs_cis(self.engine.freqs_table,positions)
                    for visit,lid in self.engine.coda_visits:
                        h=self.engine._run_static_layer_visit(visit,lid,h,f,positions)
                        k,v=self.post_banks[(depth,visit)]
                        k[:,:,:self.prefix_len].copy_(self.engine.k_cache[visit,:,:,:self.prefix_len])
                        v[:,:,:self.prefix_len].copy_(self.engine.v_cache[visit,:,:,:self.prefix_len])
            for visit,_ in self.engine.coda_visits:
                k,v=self.post_banks[(self.recurrences,visit)]
                self.engine.k_cache[visit,:,:,:self.prefix_len].copy_(k[:,:,:self.prefix_len])
                self.engine.v_cache[visit,:,:,:self.prefix_len].copy_(v[:,:,:self.prefix_len])
        return self.pre["logits"][-1]

    def _hydrate(self,node: IFMLane,visit: Any):
        physical=visit[1] if isinstance(visit,tuple) else visit
        if isinstance(visit,tuple):
            k,v=self.post_banks[visit]
            self.engine.k_cache[physical,:,:,:self.stable_len].copy_(k[:,:,:self.stable_len])
            self.engine.v_cache[physical,:,:,:self.stable_len].copy_(v[:,:,:self.stable_len])
        ancestors=[]
        prev=node.parent
        while prev is not None and prev.position>=self.stable_len:
            ancestors.append(prev)
            prev=prev.parent
        ancestors.reverse()
        if ancestors and ancestors[0].position != self.stable_len:
            raise RuntimeError("branch lost its prompt boundary")
        positions=[]; keys=[]; values=[]
        for ancestor in ancestors:
            if visit not in ancestor.kv:
                raise RuntimeError(f"missing causal KV at pos={ancestor.position},visit={visit}")
            positions.append(ancestor.position)
            k,v=ancestor.kv[visit]
            keys.append(k);values.append(v)
        if positions:
            pos=torch.tensor(positions,dtype=torch.long,device=self.device)
            self.engine.k_cache[physical].index_copy_(2,pos,torch.cat(keys,dim=2))
            self.engine.v_cache[physical].index_copy_(2,pos,torch.cat(values,dim=2))

    def commit_through(self,node:IFMLane):
        """Promote only fully verified input rows into the common immutable KV.

        Bounded speculative ancestry then costs O(R) token rows, rather than
        retaining a separate copy of the entire generated history in every lane.
        """
        path=[]
        n=node
        while n is not None and n.position>=self.stable_len:
            path.append(n)
            n=n.parent
        for n in reversed(path):
            if n.position!=self.stable_len or n.depth!=self.recurrences:
                raise RuntimeError("only a contiguous full-depth prefix can commit")
            coda={v for v,_ in self.engine.coda_visits}
            required=set(range(self.engine.num_visits))-coda
            if self.post_depths:
                required.update((d,v) for d in self.post_depths for v in coda)
            else:
                required.update(coda)
            if not required.issubset(n.kv):
                raise RuntimeError("cannot commit incomplete per-visit KV")
            for visit,(k,v) in n.kv.items():
                if isinstance(visit,tuple):
                    bank_k,bank_v=self.post_banks[visit]
                    bank_k[:,:,n.position:n.position+1].copy_(k)
                    bank_v[:,:,n.position:n.position+1].copy_(v)
                    if visit[0]!=self.recurrences: continue
                    physical=visit[1]
                else: physical=visit
                self.engine.k_cache[physical,:,:,n.position:n.position+1].copy_(k)
                self.engine.v_cache[physical,:,:,n.position:n.position+1].copy_(v)
            self.stable_len+=1
            n.kv.clear()
            n.parent=None
        self.nodes=[n for n in self.nodes if n.position>=self.stable_len]

    def _save(self,node: IFMLane,visit: Any):
        p=node.position
        physical=visit[1] if isinstance(visit,tuple) else visit
        node.kv[visit]=(self.engine.k_cache[physical,:,:,p:p+1].clone(),
                        self.engine.v_cache[physical,:,:,p:p+1].clone())

    def _position(self,node: IFMLane):
        return torch.tensor([node.position],dtype=torch.long,device=self.device)

    @torch.inference_mode()
    def prelude(self,token: int,position: int,parent: IFMLane | None=None) -> IFMLane:
        if not self.prefix_len <= position < self.engine.static_kv_max_len:
            raise ValueError("decode position outside prompt/capacity")
        if position != (parent.position+1 if parent is not None else self.prefix_len):
            raise ValueError("noncontiguous token ancestry")
        n=IFMLane(int(token),int(position),parent)
        pos=self._position(n)
        h=self.model.embed(torch.tensor([[token]],dtype=torch.long,device=self.device))
        f=_index_freqs_cis(self.engine.freqs_table,pos)
        with self.engine._install_static_kv_hook():
            for visit,lid in self.engine.prelude_visits:
                self._hydrate(n,visit)
                h=self.engine._run_static_layer_visit(visit,lid,h,f,pos)
                self._save(n,visit)
        if self.engine.arch=="huginn":
            n.injection=self.model._recurrence_input(h)
            n.hidden=self.engine._init_huginn_state(n.injection,pos)
        else:
            n.injection=h
            n.hidden=h
        self.nodes.append(n)
        self.calls["prelude_tokens"]+=1
        return n

    @torch.inference_mode()
    def advance(self,lanes: Sequence[IFMLane],ticks: int=1):
        for _ in range(ticks):
            if any(n.depth>=self.recurrences for n in lanes):
                raise ValueError("cannot advance a full-depth lane")
            for n in lanes:
                if self.engine.arch=="huginn":
                    if self.model.input_injection is not None:
                        n.hidden=self.model.input_injection(n.hidden,n.injection)
                elif self.model.loop_input_injection_module is not None:
                    n.hidden=self.model.loop_input_injection_module(n.hidden,n.injection)
            with self.engine._install_static_kv_hook():
                for lid in self.engine.core_layers:
                    ys=[]
                    # Older tokens run attention first when a block has several
                    # tokens at the same depth, so its child sees the new row.
                    for n in sorted(lanes,key=lambda n:n.position):
                        if self.engine.arch=="transformer" and self.model.dense_prelude_input_injection_module is not None and lid in self.model.dense_prelude_input_layers:
                            n.hidden=self.model.dense_prelude_input_injection_module(n.hidden,n.dense_pre)
                        visit=self.engine.core_visit_lookup[(lid,n.depth)]
                        self._hydrate(n,visit)
                        pos=self._position(n)
                        f=_index_freqs_cis(self.engine.freqs_table,pos)
                        y=self.engine._run_static_attention_visit(visit,lid,n.hidden,f,pos)
                        self._save(n,visit)
                        ys.append((n,y))
                    if not ys:
                        continue
                    # Same optimized norm/router/expert/residual operators as
                    # StaticKVIFMEngine, across mixed recurrent visits.
                    moe=self.model.layers[lid].moe
                    y=torch.cat([y for _,y in ys],dim=1)
                    x=moe.norm(y)
                    shared=moe.fc2(torch.nn.functional.silu(moe.fc1(x))*moe.fc3(x)) if moe.fc1 is not None else None
                    x2=x.reshape(-1,self.engine.model_dim).contiguous()
                    idx,weights,_,_=_ifm_route_with_stats(x2,self.engine.rparams[lid])
                    expert=self.engine._run_moe_sync_free(lid,x2,idx,weights).reshape_as(y)
                    out=expert if shared is None else shared+expert
                    out=moe.residual(out,y,c=out)
                    for i,(n,_) in enumerate(ys):
                        n.hidden=out[:,i:i+1]
                        if self.engine.arch=="transformer" and self.model.dense_prelude_input_injection_module is not None and lid==self.model.dense_prelude_source_layer:
                            n.dense_pre=n.hidden
            for n in lanes:
                n.depth+=1
            self.calls["core_ticks"]+=1

    @torch.inference_mode()
    def readout(self,lanes: Sequence[IFMLane]) -> list[torch.Tensor]:
        outputs=[]
        with self.engine._install_static_kv_hook():
            for n in sorted(lanes,key=lambda n:n.position):
                if n.depth<1:
                    raise ValueError("readout requires a recurrent step")
                # Coda never mutates n.hidden: R must continue from core state.
                h=n.hidden
                pos=self._position(n)
                f=_index_freqs_cis(self.engine.freqs_table,pos)
                for visit,lid in self.engine.coda_visits:
                    key=(n.depth,visit) if self.post_depths else visit
                    self._hydrate(n,key)
                    h=self.engine._run_static_layer_visit(visit,lid,h,f,pos)
                    self._save(n,key)
                if n.depth==self.recurrences:
                    n.final_hidden=h
                outputs.append((n,_finish_logits(self.model,h)[0,0]))
                self.calls["readout_tokens"]+=1
        by_node={id(n):v for n,v in outputs}
        return [by_node[id(n)] for n in lanes]


class AuthorWaveFrontBlocks:
    """Duck-typed RecursiveBlocks for the pinned author's dynamic scheduler."""
    def __init__(self,backend: ComparisonIFMBackend,author_root: Path):
        self.backend=backend
        self.scheduler=load_author("wavefront",author_root)
        alias=self.scheduler.__package__
        self.state_mod=importlib.import_module(alias+".state")
        self.policy_mod=importlib.import_module(alias+".policy")
        self.by_position={}

    def prefill(self,input_ids,T_total,T_draft):
        ids=input_ids.flatten().tolist()
        logits=self.backend.prefill(ids)
        self.by_position={}
        state=self.state_mod.WavefrontState(prefix_len=len(ids),kv_cache=self,
                                            T_total=T_total,T_draft=T_draft)
        return state,logits

    def drop_positions_at_and_after(self,position):
        self.by_position={p:n for p,n in self.by_position.items() if p<position}

    def P_dyn(self,state):
        for t in state.active_p:
            parent=self.by_position.get(t.position-1)
            node=self.backend.prelude(t.token_id,t.position,parent)
            t._ifm_node=node
            t.step=0
            self.by_position[t.position]=node
            state.active_r.append(t)
        state.active_p=[]
        return state,True

    def R_dyn(self,state):
        active=[t for t in state.active_r if t.is_alive]
        self.backend.advance([t._ifm_node for t in active])
        survivors=[]
        for t in active:
            t.step=t._ifm_node.depth
            if t.step==state.T_total:
                t.role="verify"
                state.active_c.append(t)
            else:
                survivors.append(t)
                if t.step==state.T_draft:
                    snapshot=copy.copy(t)
                    snapshot.role="draft"
                    state.active_c.append(snapshot)
        state.active_r=survivors
        return state,bool(state.active_c)

    def C_multi_dyn(self,state):
        verifies=sorted([t for t in state.active_c if t.role=="verify"],key=lambda t:t.position)
        drafts=[t for t in state.active_c if t.role=="draft"]
        ordered=verifies+drafts
        logits=self.backend.readout([t._ifm_node for t in ordered])
        for t in verifies:
            self.backend.commit_through(t._ifm_node)
        return state,len(verifies),logits


class AuthorLoopSpecExecutor:
    """Branch-aware executor for unmodified pinned continue_pipelined (greedy)."""
    def __init__(self,backend: ComparisonIFMBackend,pipeline,*,step_size:int,second_step:int|None,eos_ids:Sequence[int]):
        self.backend,self.pipeline=backend,pipeline
        self.schedule=pipeline.PipelineSchedule(backend.recurrences,step_size,second_step)
        self.nodes={}
        self.eos=set(eos_ids)
        self.metrics={"q1_proposals":0,"q2_proposals":0,"q1_accepted":0,"q2_accepted":0,"final_corrections":0}
        self.last_final=None

    def forward(self,lanes):
        nodes=[]
        for lane in lanes:
            if lane.branch not in self.nodes:
                parent=self.nodes.get(lane.parent_branch)
                self.nodes[lane.branch]=self.backend.prelude(lane.token,self.backend.prefix_len+lane.index-1,parent)
            n=self.nodes[lane.branch]
            if n.depth!=lane.stage:
                raise RuntimeError("scheduler and recurrent depth disagree")
            nodes.append(n)
        self.backend.advance(nodes,self.schedule.step_size)
        read=[n for n in nodes if n.depth-1 in self.schedule.endpoint_kinds]
        predictions={id(n):int(logits.argmax()) for n,logits in zip(read,self.backend.readout(read))}
        results=[]
        for lane,n in zip(lanes,nodes):
            kind=self.schedule.endpoint_kinds.get(n.depth-1)
            prediction=predictions.get(id(n),0)
            proposed=kind=="q1" or (kind=="q2" and prediction!=lane.first_token)
            accepted=None
            if kind=="q1": self.metrics["q1_proposals"]+=1
            if kind=="q2" and proposed: self.metrics["q2_proposals"]+=1
            if kind=="final":
                self.last_final=n
                if lane.first_token is not None and prediction==lane.first_token:
                    accepted=self.schedule.proposal_stage
                    self.metrics["q1_accepted"]+=1
                elif lane.second_token is not None and prediction==lane.second_token:
                    accepted=self.schedule.second_stage
                    self.metrics["q2_accepted"]+=1
                else: self.metrics["final_corrections"]+=1
            results.append(self.pipeline.PipelineResult(state=lane.branch,prediction=prediction,
                proposed=proposed,accepted_stage=accepted,proposal_action="argmax" if kind=="q2" and proposed else None))
        return results

    def retain_branches(self,lanes,accepted_stage=None):
        # Historical nodes are ancestor objects, not live work. Keeping them
        # does not advance rejected branches; references are released per request.
        if self.last_final is not None:
            self.backend.commit_through(self.last_final)
            self.last_final=None
        keep={lane.branch if lane.branch in self.nodes else lane.parent_branch for lane in lanes}
        self.nodes={b:n for b,n in self.nodes.items() if b in keep}

    def should_stop(self,tokens):
        return bool(tokens and tokens[-1] in self.eos)


@torch.inference_mode()
def generate_author(backend:ComparisonIFMBackend,prompt_ids:Sequence[int],*,method:str,
                    author_root:Path,max_new_tokens:int=128,draft_depth:int=1,
                    second_step:int|None=None,eos_ids:Sequence[int]=()) -> dict[str,Any]:
    if method not in AUTHOR_COMMITS:
        raise ValueError(method)
    if max_new_tokens<=0:
        return {"tokens":[],"decode_tokens":0,"decode_wall_ms":0.0}
    if len(prompt_ids)+max_new_tokens+1>backend.engine.static_kv_max_len:
        raise ValueError("L + G + 1 exceeds KV capacity")
    # Source verification/import is setup, never per-request model latency.
    blocks=AuthorWaveFrontBlocks(backend,author_root) if method=="wavefront" else None
    pipeline=load_author("loopspec",author_root) if method=="loopspec" else None
    _sync(backend.engine)
    t0=time.perf_counter()
    ev0=torch.cuda.Event(enable_timing=True) if backend.device.type=="cuda" else None
    ev1=torch.cuda.Event(enable_timing=True) if ev0 else None
    if method=="wavefront":
        backend.configure_post_depths(None)
        timing={}
        policy=blocks.policy_mod.SsdPolicy(T_total=backend.recurrences,T_draft=draft_depth,mode="greedy")
        base_sampler=policy.make_sampler()
        class TimedSampler:
            def __call__(self,logits,position):
                result=base_sampler(logits,position)
                if "decode_start" not in timing:
                    _sync(backend.engine)
                    timing["decode_start"]=time.perf_counter()
                    if ev0: ev0.record()
                return result
            def draft(self,*args,**kwargs):
                return base_sampler.draft(*args,**kwargs)
            def verify(self,*args,**kwargs):
                return base_sampler.verify(*args,**kwargs)
        policy.make_sampler=lambda:TimedSampler()
        if len(eos_ids)>1:
            raise ValueError("pinned WaveFront takes one EOS ID; provide the model's primary EOS")
        tokens,trace=blocks.scheduler.generate_wavefront_dynamic(blocks,
            torch.tensor(prompt_ids,device=backend.device),max_new_tokens,policy,
            eos_token_id=eos_ids[0] if eos_ids else None)
        detail=asdict(trace)
        td=timing["decode_start"]
    else:
        schedule=pipeline.PipelineSchedule(backend.recurrences,draft_depth,second_step)
        backend.configure_post_depths([stage+1 for stage in schedule.endpoint_stages])
        first=int(backend.prefill(prompt_ids).argmax())
        executor=AuthorLoopSpecExecutor(backend,pipeline,step_size=draft_depth,
                                      second_step=second_step,eos_ids=eos_ids)
        _sync(backend.engine)
        td=time.perf_counter()
        if ev0: ev0.record()
        if first in set(eos_ids): tokens=[first]
        else: tokens=pipeline.continue_pipelined(first,max_new_tokens,executor)
        detail=executor.metrics
    if ev1: ev1.record()
    _sync(backend.engine)
    end=time.perf_counter()
    return {"method":method,"tokens":list(tokens),"decode_tokens":max(0,len(tokens)-1),
            "decode_wall_ms":(end-td)*1000,"request_wall_ms":(end-t0)*1000,
            "decode_device_ms":float(ev0.elapsed_time(ev1)) if ev0 else None,
            "ttft_ms":(td-t0)*1000,"author_commit":AUTHOR_COMMITS[method],
            "backend":"eager_sparse_branch_reference","draft_mechanism":"native_shallow_readout",
            "detail":detail,"calls":dict(backend.calls)}


@torch.inference_mode()
def generate_matched(backend:ComparisonIFMBackend,prompt_ids:Sequence[int],*,method:str="ar",
                     max_new_tokens:int=128,draft_k:int=7,eos_ids:Sequence[int]=(),
                     draft_runner:StaticKVDraftRunner|None=None,cut_loop:int=1,
                     probe:IFMInGraphLoopProbe|None=None,force_q_b:int|None=None)->dict[str,Any]:
    """AR/lockstep/current on the identical sparse-branch eager P/R/C backend.

    `current` requires the saved learned probe, or a forced diagnostic bucket.
    No random or uncalibrated probe silently stands in for the current method.
    """
    if method not in ("ar","lockstep","current"):
        raise ValueError(method)
    if max_new_tokens<=0:
        return {"tokens":[],"decode_tokens":0,"decode_wall_ms":0.0}
    if len(prompt_ids)+max_new_tokens+draft_k+1>backend.engine.static_kv_max_len:
        raise ValueError("L + G + k + 1 exceeds capacity")
    if method=="current" and probe is None and force_q_b is None:
        raise ValueError("current method requires a learned A800-calibrated probe; force_q_b is diagnostic only")
    _sync(backend.engine)
    t0=time.perf_counter()
    backend.configure_post_depths(None)
    first=int(backend.prefill(prompt_ids).argmax())
    tokens=[first]
    parent=None
    cur_h=backend.pre["h_final"][-1].clone()
    if method!="ar":
        if draft_runner is None:
            raise ValueError("draft_runner required")
        draft_runner.reset_kv()
        if len(prompt_ids)>1:
            draft_runner.sync_target_prefix(backend.pre["h_final"][:-1],prompt_ids[1:],start_pos=0)
    _sync(backend.engine)
    td=time.perf_counter()
    ev0=torch.cuda.Event(enable_timing=True) if backend.device.type=="cuda" else None
    ev1=torch.cuda.Event(enable_timing=True) if ev0 else None
    if ev0: ev0.record()
    steps=[]
    eos=set(eos_ids)
    while len(tokens)<max_new_tokens and tokens[-1] not in eos:
        position=backend.prefix_len+len(tokens)-1
        if method=="ar":
            lane=backend.prelude(tokens[-1],position,parent)
            backend.advance([lane],backend.recurrences)
            logits=backend.readout([lane])[0]
            tokens.append(int(logits.argmax()))
            backend.commit_through(lane)
            parent=lane
            continue
        k=min(draft_k,max_new_tokens-len(tokens))
        # This comparison lane is eager for both target and learned draft.
        # Avoid first-use capture/JIT or a graph/eager backend mismatch in timing.
        drafts,probs=draft_runner.draft_k_eager(cur_h,tokens[-1],k)
        lanes=[]
        prev=parent
        for i,tok in enumerate([tokens[-1]]+drafts):
            prev=backend.prelude(tok,position+i,prev)
            lanes.append(prev)
        qa=len(lanes)
        qb=qa
        if method=="current":
            backend.advance(lanes,cut_loop)
            if force_q_b is not None:
                qb=min(force_q_b,qa)
            elif k==probe.draft_k:
                cut_h=torch.cat([n.hidden for n in lanes],dim=1)
                prob_tensor=torch.tensor(probs,dtype=torch.float32,device=backend.device)
                decision=torch.zeros(1,dtype=torch.int32,device=backend.device)
                probe.decide_q_b_in_graph(cut_h,prob_tensor,decision)
                qb=int(decision.item())
            if not 1<=qb<=qa:
                raise RuntimeError("invalid selected bucket")
            lanes=lanes[:qb]
            backend.advance(lanes,backend.recurrences-cut_loop)
        else:
            backend.advance(lanes,backend.recurrences)
        logits=backend.readout(lanes)
        pred=[int(l.argmax()) for l in logits]
        accepted=0
        while accepted<qb-1 and drafts[accepted]==pred[accepted]:
            accepted+=1
        emitted=[]
        for tok in pred[:accepted+1]:
            if len(tokens)>=max_new_tokens: break
            tokens.append(tok); emitted.append(tok)
            if tok in eos: break
        last_input=lanes[len(emitted)-1]
        backend.commit_through(last_input)
        steps.append({"q_a":qa,"q_b":qb,"accepted":accepted,"emitted":emitted})
        if tokens[-1] in eos or len(tokens)>=max_new_tokens: break
        accepted_hidden=[lanes[i].final_hidden[0,0] for i in range(accepted)]
        sync_h=torch.stack([cur_h]+accepted_hidden,dim=0)
        draft_runner.sync_target_prefix(sync_h,[lanes[0].token]+drafts[:accepted],start_pos=draft_runner.cache_len)
        cur_h=lanes[accepted].final_hidden[0,0].clone()
        parent=lanes[accepted]
    if ev1: ev1.record()
    _sync(backend.engine)
    end=time.perf_counter()
    return {"method":method,"tokens":tokens,"steps":steps,"decode_tokens":len(tokens)-1,
            "decode_wall_ms":(end-td)*1000,"request_wall_ms":(end-t0)*1000,
            "ttft_ms":(td-t0)*1000,"decode_device_ms":float(ev0.elapsed_time(ev1)) if ev0 else None,
            "backend":"eager_sparse_branch_reference","calls":dict(backend.calls),
            "forced_bucket_diagnostic":force_q_b is not None}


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
    p.add_argument("--task",choices=("diagnostic","generate","localize"),default="diagnostic")
    p.add_argument("--methods",nargs="+",choices=("ar","lockstep","current","wavefront","loopspec"),
                   default=["ar","lockstep","wavefront","loopspec"])
    p.add_argument("--author-root",type=Path,default=Path(os.environ.get("LOOP_COMPARE_ROOT",str(Path.home()/"loop-compare-a800")))/"upstream")
    p.add_argument("--draft-depth",type=int,default=1)
    p.add_argument("--second-step",type=int)
    p.add_argument("--fixed-length",action="store_true")
    p.add_argument("--force-q-b",type=int)
    p.add_argument("--probe-checkpoint",type=Path)
    p.add_argument("--native-reference",action="store_true")
    p.add_argument("--config",type=Path)
    return p


def balanced_requests(rows:Sequence[dict],count:int)->list[dict]:
    groups={d:[r for r in rows if r["domain"]==d] for d in ("math","code","text")}
    selected=[]
    for i in range(max((len(v) for v in groups.values()),default=0)):
        for domain in ("math","code","text"):
            if i<len(groups[domain]) and len(selected)<count:
                selected.append(groups[domain][i])
    if len(selected)<count:
        raise ValueError(f"requested {count} requests but only {len(selected)} available")
    return selected


def configured_args(argv=None):
    preliminary=argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config",type=Path)
    known,_=preliminary.parse_known_args(argv)
    p=parser()
    if known.config:
        config=json.loads(known.config.read_text())
        actions={a.dest:a for a in p._actions}
        unknown=set(config)-set(actions)
        if unknown: p.error(f"unknown config keys: {sorted(unknown)}")
        for key,value in config.items():
            if isinstance(value,str): config[key]=os.path.expandvars(os.path.expanduser(value))
            actions[key].required=False
        p.set_defaults(**config)
    return p.parse_args(argv)


def _write_json(path:Path,payload):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(payload,indent=2))
    tmp.replace(path)


def _progress(**values):
    print(json.dumps({"event":"ifm_comparison_progress",**values}),flush=True)


def main(argv=None):
    args = configured_args(argv)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    if args.task=="generate" and args.backend!="eager":
        raise ValueError("author adapters currently require matched eager backend; graph-vs-eager ranking is forbidden")
    if args.task=="generate" and "current" in args.methods and args.force_q_b is None and args.probe_checkpoint is None:
        raise ValueError("current requires --probe-checkpoint (A800 calibrated), or diagnostic --force-q-b")
    with rowwise_linear(args.linear_mode=="rowwise"):
        _progress(stage="load_model",model=args.model,backend=args.backend,task=args.task)
        engine,tokenizer,runner = load_runtime(args)
        rows=load_phase1_prompts(args.prompts,per_domain=64)
        rows=balanced_requests([r for r in rows if r["calib_split"]=="eval"],args.requests)
        eos=getattr(tokenizer,"eos_id",getattr(tokenizer,"eos_token_id",None))
        eos_ids=[] if eos is None else ([eos] if isinstance(eos,int) else list(eos))
        if args.task=="localize":
            report={"model":args.model,"linear_mode":args.linear_mode,"requests":[],
                    "purpose":"equal_input_operator_localization_not_a_fidelity_waiver"}
            for row in rows:
                _progress(stage="localize",request=row["id"],domain=row["domain"])
                ids=format_prompt_for_ifm(tokenizer,row)
                result=localize_q_dependence(engine,ids,q_max=max(args.q_values),cut_loop=args.cut_loops[0])
                if args.native_reference:
                    result["native_fullprefix_fidelity"]=native_fullprefix_fidelity(engine,ids,tail=max(args.q_values))
                report["requests"].append({"id":row["id"],"domain":row["domain"],"localization":result})
                _write_json(args.out_dir/"ifm_operator_localization.json",report)
            return report
        if args.task=="generate":
            backend=ComparisonIFMBackend(engine)
            probe=None
            if args.probe_checkpoint:
                checkpoint=torch.load(args.probe_checkpoint,map_location=engine.device,weights_only=False)
                if "calibration" not in checkpoint:
                    raise ValueError("probe checkpoint must record its A800 calibration provenance")
                probe=IFMInGraphLoopProbe(**checkpoint["config"]).to(engine.device)
                probe.load_state_dict(checkpoint["state_dict"])
                probe.eval()
            report={"model":args.model,"backend":"eager_sparse_branch_reference",
                "linear_mode":args.linear_mode,"purpose":"strict_greedy_pilot_before_formal_benchmark",
                "fixed_length":args.fixed_length,"requests":[],"author_commits":AUTHOR_COMMITS}
            for row in rows:
                ids=row.get("prompt_token_ids") or format_prompt_for_ifm(tokenizer,row)
                item={"id":row["id"],"domain":row["domain"],"prompt_token_ids":ids,
                      "prompt_sha256":hashlib.sha256(json.dumps(ids).encode()).hexdigest(),"outputs":{}}
                item['static_q1_ar_reference']=generate_current(engine,ids,method='ar',
                    max_new_tokens=args.max_new_tokens,eos_ids=[] if args.fixed_length else eos_ids)
                report["requests"].append(item)
                for method in args.methods:
                    _progress(stage="generate",request=row["id"],domain=row["domain"],method=method)
                    if method in AUTHOR_COMMITS:
                        result=generate_author(backend,ids,method=method,author_root=args.author_root/method,
                            max_new_tokens=args.max_new_tokens,draft_depth=args.draft_depth,
                            second_step=args.second_step,eos_ids=[] if args.fixed_length else eos_ids)
                    else:
                        result=generate_matched(backend,ids,method=method,max_new_tokens=args.max_new_tokens,
                            draft_k=args.draft_k,draft_runner=runner,cut_loop=args.cut_loops[0],
                            eos_ids=[] if args.fixed_length else eos_ids,probe=probe,
                            force_q_b=args.force_q_b if method=="current" else None)
                    label=f"current_forced_q{args.force_q_b}_diagnostic" if method=="current" and args.force_q_b else method
                    item["outputs"][label]=result
                    result['vs_static_q1_ar']=first_divergence(item['static_q1_ar_reference']['tokens'],result['tokens'])
                    if "ar" in item["outputs"]:
                        for output in item["outputs"].values():
                            output["vs_ar"]=first_divergence(item["outputs"]["ar"]["tokens"],output["tokens"])
                    _write_json(args.out_dir/"ifm_author_pilot.json",report)
                    _progress(stage="method_complete",request=row["id"],method=label,
                              decode_wall_ms=result["decode_wall_ms"],vs_ar=result.get("vs_ar"))
            report["greedy_exact_vs_ar"]=all(v.get("vs_ar",{}).get("exact",False)
                for item in report["requests"] for v in item["outputs"].values())
            _write_json(args.out_dir/"ifm_author_pilot.json",report)
            _progress(stage="complete",greedy_exact_vs_ar=report["greedy_exact_vs_ar"])
            return report
        report={"model":args.model,"backend":args.backend,"linear_mode":args.linear_mode,
                "purpose":"development_diagnostic_not_speed_claim","requests":[]}
        for row in rows:
            _progress(stage="fixed_prefix",request=row["id"],domain=row["domain"])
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
                    _progress(stage="diagnostic_generation",request=row["id"],method=label,eos_mode=eos_mode)
                    outputs[label]=generate_current(engine,ids,method=method,max_new_tokens=args.max_new_tokens,
                        eos_ids=stops,draft_k=args.draft_k,draft_runner=runner,
                        cut_loop=args.cut_loops[0],force_q_b=qb)
                for label,out in outputs.items():
                    out["vs_ar"]=first_divergence(outputs["ar"]["tokens"],out["tokens"])
                    if "lockstep" in outputs:
                        out["vs_lockstep"]=first_divergence(outputs["lockstep"]["tokens"],out["tokens"])
                item["generation"][eos_mode]=outputs
            report["requests"].append(item)
            _write_json(args.out_dir/"ifm_diagnostic.json",report)
            print(json.dumps({"request":item["id"],"generation":{
                m:{k:v["vs_ar"] for k,v in outs.items()} for m,outs in item["generation"].items()}}),flush=True)
    return report


if __name__ == "__main__":
    main()
