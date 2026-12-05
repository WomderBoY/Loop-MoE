"""Phase 1 — Unified Native Incremental Trajectory Collector & Analyzer on Inkling-2-Mini.

In a single GPU run, collects:
  1. 96 cross-domain (math, code, text) native incremental trajectories under official DSpark
     (block_size=8, num_speculative_tokens=7) with per-visit (48 visits) Top-8 expert IDs,
     routing weights, gate entropy, top8-9 margin, DSpark draft probabilities, exact verification
     labels (spine / accepted_draft / first_rejected / rejected_descendant), and intermediate
     readouts after Prelude, Loop 1, Loop 2, Loop 3 (+ compact Loop 1 hidden states for Phase 2).
  2. Batch 1..16 verification routing saturation & draft free-ride hit rate (for E1 phase transition).
  3. E8 Part 2 intra-step Top-8 candidate delta-|S| variance probes on real prefixes.
  4. Compact Inkling SM120 NVFP4/MXFP8 MoE + non-MoE CUDA-Graph hardware cost model (for E6).
  5. Exact E7 mathematical losslessness check (greedy + position-keyed Gumbel-Max T=0.7).

Then executes full CPU scientific analysis for E2, E6 (Inkling), E7 (Inkling), E8 Part 2 (Inkling),
and E1 Batch Saturation, writing structured JSON reports and reusable `.pt` unified trajectories.
"""

from __future__ import annotations

import json
import os
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROFILES, topology
from .prompts import format_prompt_for_inkling, load_phase1_prompts
from .stats import (
    DEFAULT_BOOTSTRAP_SEED,
    HardwareCostModel,
    analyze_e1_batch_phase_transition,
    analyze_e2_routing_structure,
    analyze_e6_paradigm_duel,
    analyze_e7_waste_autopsy_and_shedding,
    analyze_e8_candidate_variance,
    verify_mid_loop_shedding_losslessness,
)


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def run_phase1_inkling_trace(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    """Run unified Inkling native incremental trajectory collection + E2/E6/E7/E8 analysis."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
    from .inkling_common import (
        benchmark_inkling_hw_cost_model,
        compute_inkling_gate_stats,
        extract_model_runner,
        project_inkling_readout,
        summarize_readout_for_drafts,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    p1_cfg = cfg["phase1_trace"]
    per_domain = int(p1_cfg.get("per_domain", 32))
    max_new_tokens = int(p1_cfg.get("max_new_tokens", 128))
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    topo = topology("inkling")
    profile = PROFILES["inkling"]
    n_visits = len(topo)  # 48
    expected_layer_seq = [int(v["layer"]) for v in topo]

    _report("load_model", step=0, total=1)
    max_model_len = int(cfg.get("max_model_len", 2048))
    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=1,
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=16,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(8192, max_model_len * 8),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.72)),
        limit_mm_per_prompt={"image": 0},
        speculative_config={"method": "dspark", "num_speculative_tokens": 7},
        seed=seed,
    )
    runner = extract_model_runner(llm)
    outer = runner.model
    model = outer.model
    speculator = runner.speculator
    tokenizer = llm.get_tokenizer()
    vocab_size = int(model.config.vocab_size)
    softcap = float(getattr(model.config, "final_logit_softcapping", 30.0) or 0.0)
    _report("load_model", step=1, total=1)

    prompts = load_phase1_prompts(
        cfg.get("prompts_path"),
        domains=("math", "code", "text"),
        per_domain=per_domain,
        split_seed=seed,
    )
    encoded_prompts = [
        {
            **row,
            "prompt_token_ids": format_prompt_for_inkling(tokenizer, row, vocab_size=vocab_size),
        }
        for row in prompts
    ]

    # ------------------------------------------------------------------
    # Instrumentation hooks (active only when `hook_state["mode"]` is set)
    # ------------------------------------------------------------------
    hook_state: dict[str, Any] = {
        "mode": None,  # None | "b1_trace" | "batch_sat" | "e8_probe"
        "capture_step": False,
        "visit_ids": [],
        "visit_weights": [],
        "visit_entropy": [],
        "visit_margin": [],
        "visit_layers": [],
        "mid_hidden": {},  # key -> Tensor [T, H]
        "pending_draft_probs": [],
        "pending_top8_ids": None,
        "pending_top8_probs": None,
        "step_idx": 0,
        "req_verify_steps": [],
        "req_committed_routes": [],
        "req_committed_flags": [],
        "req_candidate_snapshots": [],
        "req_lossless_logits": [],
        "req_lossless_drafts": [],
        "batch_sat_rows": [],
        "batch_size_cur": 1,
        "e8_last_indices": None,
        "e8_expected_cids": [],
        "e8_actual_cids": [],
        "e8_captured_routes": [],
        "cur_req_meta": None,
        "cur_committed_tokens": [],
        "draft_times_us": [],
    }

    # 1. Hook all 24 Inkling2MoE modules to capture exact routing + gate entropy/margin
    moe_handles = []
    for lid, layer in enumerate(model.layers):
        def _make_moe_hook(layer_id: int):
            def _hook(module, inputs, output):
                mode = hook_state["mode"]
                if mode is None or not hook_state["capture_step"]:
                    return
                x = inputs[0]
                if mode == "b1_trace":
                    ids, w, ent, mar = compute_inkling_gate_stats(module, x)
                    hook_state["visit_ids"].append(ids)
                    hook_state["visit_weights"].append(w)
                    hook_state["visit_entropy"].append(ent)
                    hook_state["visit_margin"].append(mar)
                    hook_state["visit_layers"].append(layer_id)
                elif mode == "batch_sat":
                    x_c = x.contiguous()
                    ids = module.routed_expert_ids(x_c).detach().cpu().to(torch.int16)
                    hook_state["visit_ids"].append(ids)
                    hook_state["visit_layers"].append(layer_id)
                elif mode == "e8_probe":
                    idxs = hook_state["e8_last_indices"]
                    if idxs is not None and x.shape[0] > max(idxs):
                        x_sel = x[idxs].contiguous()
                        ids = module.routed_expert_ids(x_sel).detach().cpu().to(torch.int16)
                        hook_state["e8_captured_routes"].append(ids)
                        hook_state["visit_layers"].append(layer_id)
            return _hook
        moe_handles.append(layer.mlp.register_forward_hook(_make_moe_hook(lid)))

    # 2. Wrap Inkling2LoopModel._run_layer to capture intermediate AttnRes readouts
    orig_run_layer = model._run_layer

    def _wrapped_run_layer(self_m, i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan):
        new_num_blocks, outputs = orig_run_layer(
            i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan
        )
        if hook_state["mode"] == "b1_trace" and hook_state["capture_step"]:
            # Capture after Prelude (5, 0), Loop 1 (17, 0), Loop 2 (17, 1), Loop 3 (17, 2)
            key = None
            if i == 5 and pass_idx == 0:
                key = "prelude"
            elif i == 17 and pass_idx == 0:
                key = "loop_0"
            elif i == 17 and pass_idx == 1:
                key = "loop_1"
            elif i == 17 and pass_idx == 2:
                key = "loop_2"
            if key is not None and new_num_blocks >= 1:
                h_n = attn_res(
                    stack[:new_num_blocks],
                    stack[new_num_blocks],
                    None,
                    self_m.attn_res.output_query,
                    self_m.norm.weight,
                    self_m.norm.eps,
                    self_m.normalize_values,
                )
                if h_n.ndim == 3:
                    h_n = h_n[0]
                hook_state["mid_hidden"][key] = h_n.detach().clone()
        return new_num_blocks, outputs

    model._run_layer = types.MethodType(_wrapped_run_layer, model)

    # 3. Wrap Inkling2DSparkSpeculator._sample_sequential to capture draft probs & Top-8 candidates
    orig_sample_seq = speculator._sample_sequential

    def _wrapped_sample_seq(self_s, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if hook_state["mode"] != "b1_trace" or num_reqs != 1:
            return orig_sample_seq(num_reqs, head_hidden)
        t0 = time.perf_counter()
        n_spec = self_s.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self_s.sample_indices[:num_sample]]
        base_logits = self_s.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        context = self_s.model.model.markov_head.context(hidden, self_s.f_rnn[:num_reqs])
        idx_map = self_s.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self_s.sample_pos[:num_sample].view(num_reqs, n_spec)
        state = hidden.new_zeros(num_reqs, self_s.model.config.markov_rank)
        prev = self_s.input_buffers.input_ids[self_s._anchor_idx[:num_reqs]]
        probs_list: list[float] = []
        top8_ids = None
        top8_probs = None
        for i in range(n_spec):
            state, bias = self_s.model.markov_step(state, prev, context[i])
            logits = self_s.model.markov_logits(base_logits[:, i], bias)
            if self_s.draft_logits is None:
                prev = logits.argmax(dim=-1)
            else:
                prev = self_s._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self_s.draft_tokens[:num_reqs, i] = prev
            # Extract exact DSpark probabilities for chosen draft & slot-0 Top-8 candidates
            p_vec = torch.softmax(logits[0].float(), dim=-1)
            chosen_id = int(prev[0].item())
            probs_list.append(float(p_vec[chosen_id].item()) if 0 <= chosen_id < p_vec.numel() else 0.0)
            if i == 0:
                tk_vals, tk_idx = torch.topk(p_vec, k=8, dim=-1)
                top8_ids = [int(x) for x in tk_idx.detach().cpu().tolist()]
                top8_probs = [float(x) for x in tk_vals.detach().cpu().tolist()]
        hook_state["pending_draft_probs"] = probs_list
        hook_state["pending_top8_ids"] = top8_ids
        hook_state["pending_top8_probs"] = top8_probs
        hook_state["draft_times_us"].append((time.perf_counter() - t0) * 1e6)

    speculator._sample_sequential = types.MethodType(_wrapped_sample_seq, speculator)

    # 4. Wrap runner.execute_model and runner.sample to pair routing with exact verification labels
    orig_exec = runner.execute_model
    orig_sample = runner.sample

    def _wrapped_exec(scheduler_output, *a, **kw):
        mode = hook_state["mode"]
        hook_state["visit_ids"] = []
        hook_state["visit_weights"] = []
        hook_state["visit_entropy"] = []
        hook_state["visit_margin"] = []
        hook_state["visit_layers"] = []
        hook_state["mid_hidden"] = {}
        hook_state["e8_captured_routes"] = []
        if mode == "b1_trace":
            sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            n_draft = sum(len(v) for v in sched_spec.values())
            hook_state["capture_step"] = (hook_state["step_idx"] > 0 and n_draft > 0)
        elif mode == "batch_sat":
            sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            n_reqs_sched = len(getattr(scheduler_output, "num_scheduled_tokens", {}) or {})
            hook_state["capture_step"] = (
                hook_state["step_idx"] > 0
                and n_reqs_sched == hook_state["batch_size_cur"]
                and len(sched_spec) == hook_state["batch_size_cur"]
            )
        elif mode == "e8_probe":
            # Build exact last-token indices in the actual scheduled request order
            new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
            num_sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            if new_reqs and len(new_reqs) == len(hook_state["e8_expected_cids"]):
                idxs = []
                ordered_cids = []
                cursor = 0
                for req in new_reqs:
                    n_t = int(num_sched.get(req.req_id, len(req.prompt_token_ids)))
                    idxs.append(cursor + n_t - 1)
                    ordered_cids.append(int(req.prompt_token_ids[-1]))
                    cursor += n_t
                hook_state["e8_last_indices"] = idxs
                hook_state["e8_actual_cids"] = ordered_cids
                hook_state["capture_step"] = True
            else:
                hook_state["capture_step"] = False
        else:
            hook_state["capture_step"] = False
        return orig_exec(scheduler_output, *a, **kw)

    def _wrapped_sample(hidden_states, input_batch, grammar_output):
        mode = hook_state["mode"]
        draft_ids_before = None
        if mode in ("b1_trace", "batch_sat") and hook_state["capture_step"] and getattr(input_batch, "num_draft_tokens", 0) > 0:
            draft_ids_before = runner.req_states.draft_tokens[input_batch.idx_mapping].detach().cpu().clone()

        res = orig_sample(hidden_states, input_batch, grammar_output)
        sampler_output, num_sampled, num_rejected = res

        if mode == "b1_trace":
            if hook_state["step_idx"] == 0:
                # Prefill sampled first generated token y_0
                if sampler_output is not None and num_sampled is not None and num_sampled.numel() > 0:
                    ns0 = int(num_sampled[0].item())
                    toks0 = sampler_output.sampled_token_ids[0].reshape(-1)[:ns0].detach().cpu().tolist()
                    hook_state["cur_committed_tokens"].extend(int(t) for t in toks0 if int(t) >= 0)
            elif hook_state["capture_step"] and len(hook_state["visit_ids"]) == n_visits:
                assert hook_state["visit_layers"] == expected_layer_seq, "Inkling visit order mismatch"
                routes_t = torch.stack(hook_state["visit_ids"], dim=1)       # [T, 48, 8]
                ent_t = torch.stack(hook_state["visit_entropy"], dim=1)      # [T, 48]
                mar_t = torch.stack(hook_state["visit_margin"], dim=1)       # [T, 48]
                t_tok = int(routes_t.shape[0])
                k_cur = t_tok - 1
                n_samp = int(num_sampled[0].item()) if num_sampled is not None else 1
                n_rej = int(num_rejected[0].item()) if num_rejected is not None else 0
                acc_len = max(0, min(k_cur, k_cur - n_rej))
                draft_list = (
                    [int(x) for x in draft_ids_before[0].tolist() if int(x) >= 0][:k_cur]
                    if draft_ids_before is not None
                    else []
                )
                # Compute intermediate readout signals after Prelude, Loop 1, Loop 2, Loop 3
                readout_by_loop: dict[int, dict[str, Any]] = {}
                for lp_idx, h_key in ((0, "loop_0"), (1, "loop_1"), (2, "loop_2")):
                    h_mid = hook_state["mid_hidden"].get(h_key)
                    if h_mid is not None and len(draft_list) == k_cur:
                        logits_mid = project_inkling_readout(outer, h_mid[:t_tok], vocab_size, softcap=softcap)
                        readout_by_loop[lp_idx] = summarize_readout_for_drafts(logits_mid, draft_list)
                        del logits_mid
                # Optional exact target logits for E7 losslessness check (first 6 requests, first 24 steps)
                req_meta = hook_state["cur_req_meta"]
                if (
                    req_meta is not None
                    and req_meta["req_idx"] < 6
                    and len(hook_state["req_lossless_logits"]) < 24
                ):
                    final_logits = project_inkling_readout(outer, hidden_states[: acc_len + 1], vocab_size, softcap=softcap)
                    for slot_i in range(acc_len + 1):
                        hook_state["req_lossless_logits"].append(final_logits[slot_i].detach().cpu().numpy().astype(np.float32))
                        hook_state["req_lossless_drafts"].append(draft_list[slot_i:] if slot_i < len(draft_list) else [])
                    del final_logits

                h_loop1_cpu = (
                    hook_state["mid_hidden"]["loop_0"][:t_tok].detach().cpu().to(torch.float16)
                    if "loop_0" in hook_state["mid_hidden"]
                    else None
                )
                step_rec = {
                    "request_id": req_meta["id"],
                    "domain": req_meta["domain"],
                    "calib_split": req_meta["calib_split"],
                    "step_idx": hook_state["step_idx"],
                    "draft_k": k_cur,
                    "accepted_len": acc_len,
                    "committed_len": n_samp,
                    "draft_tokens": draft_list,
                    "draft_probs": list(hook_state["pending_draft_probs"][:k_cur]),
                    "routes": routes_t.numpy(),            # [1+k, 48, 8] int16
                    "gate_entropy": ent_t.numpy(),         # [1+k, 48] fp16
                    "gate_margin": mar_t.numpy(),          # [1+k, 48] fp16
                    "readout_by_loop": readout_by_loop,
                    "h_loop1": h_loop1_cpu,                # saved to .pt, omitted from JSON
                }
                hook_state["req_verify_steps"].append(step_rec)

                # Append exact committed non-overlapping native incremental routes (slots 0..acc_len)
                hook_state["req_committed_routes"].append(routes_t[: acc_len + 1].numpy())
                hook_state["req_committed_flags"].append(False)  # slot 0 = anchor
                for _ in range(acc_len):
                    hook_state["req_committed_flags"].append(True)

                # Snapshot for E8 Part 2 (store prefix + top-8 candidates + exact anchor spine routes)
                if (
                    hook_state["pending_top8_ids"] is not None
                    and len(hook_state["req_candidate_snapshots"]) < int(p1_cfg.get("e8_steps_per_req", 4))
                    and hook_state["step_idx"] in (2, 6, 12, 20)
                ):
                    prefix_before_d1 = list(req_meta["prompt_token_ids"]) + list(hook_state["cur_committed_tokens"])
                    if len(prefix_before_d1) + 2 < max_model_len:
                        hook_state["req_candidate_snapshots"].append(
                            {
                                "request_id": req_meta["id"],
                                "domain": req_meta["domain"],
                                "step_idx": hook_state["step_idx"],
                                "prefix_ids": prefix_before_d1,
                                "candidate_ids": list(hook_state["pending_top8_ids"]),
                                "candidate_probs": list(hook_state["pending_top8_probs"]),
                                "spine_routes": routes_t[0].numpy().copy(),  # [48, 8]
                            }
                        )

                # Update committed token history with newly sampled tokens
                if sampler_output is not None and num_sampled is not None and num_sampled.numel() > 0:
                    ns = int(num_sampled[0].item())
                    new_toks = sampler_output.sampled_token_ids[0].reshape(-1)[:ns].detach().cpu().tolist()
                    hook_state["cur_committed_tokens"].extend(int(t) for t in new_toks if int(t) >= 0)

            hook_state["step_idx"] += 1

        elif mode == "batch_sat":
            if hook_state["capture_step"] and len(hook_state["visit_ids"]) == n_visits:
                b_cur = hook_state["batch_size_cur"]
                routes_b = torch.stack(hook_state["visit_ids"], dim=1).numpy()  # [T_tot, 48, 8]
                # Identify anchor positions via query_start_loc
                qsl = input_batch.query_start_loc[: b_cur + 1].detach().cpu().tolist()
                anchor_idxs = [int(qsl[r]) for r in range(b_cur) if int(qsl[r]) < routes_b.shape[0]]
                draft_idxs = [
                    idx for r in range(b_cur)
                    for idx in range(int(qsl[r]) + 1, min(int(qsl[r + 1]), routes_b.shape[0]))
                ]
                if anchor_idxs and draft_idxs:
                    sp_u_list, tot_u_list, delta_u_list, hit_list, per_draft_list = [], [], [], [], []
                    for v in range(n_visits):
                        s_spine = {int(e) for e in routes_b[anchor_idxs, v].reshape(-1) if int(e) >= 0}
                        s_total = {int(e) for e in routes_b[:, v].reshape(-1) if int(e) >= 0}
                        sp_u_list.append(len(s_spine))
                        tot_u_list.append(len(s_total))
                        delta_u_list.append(len(s_total) - len(s_spine))
                        per_draft_list.append((len(s_total) - len(s_spine)) / max(1, len(draft_idxs)))
                        # Draft free-ride hit rate on S_spine
                        hits = 0
                        denom_d = 0
                        for di in draft_idxs:
                            for e in routes_b[di, v]:
                                ei = int(e)
                                if ei >= 0:
                                    denom_d += 1
                                    if ei in s_spine:
                                        hits += 1
                        hit_list.append(hits / max(1, denom_d))
                    hook_state["batch_sat_rows"].append(
                        {
                            "batch_size": b_cur,
                            "step_idx": hook_state["step_idx"],
                            "num_anchors": len(anchor_idxs),
                            "num_drafts": len(draft_idxs),
                            "mean_spine_union": float(np.mean(sp_u_list)),
                            "mean_total_union": float(np.mean(tot_u_list)),
                            "mean_delta_union": float(np.mean(delta_u_list)),
                            "draft_free_ride_hit_rate": float(np.mean(hit_list)),
                            "marginal_experts_per_draft_token": float(np.mean(per_draft_list)),
                        }
                    )
            hook_state["step_idx"] += 1

        return res

    runner.execute_model = _wrapped_exec
    runner.sample = _wrapped_sample

    # ------------------------------------------------------------------
    # Stage 1: Collect 96 Native Incremental Trajectories (B=1, DSpark k=7)
    # ------------------------------------------------------------------
    _report("collect_traces", step=0, total=len(encoded_prompts))
    committed_traces: list[dict[str, Any]] = []
    all_verify_steps: list[dict[str, Any]] = []
    all_e8_snapshots: list[dict[str, Any]] = []
    lossless_checks: list[dict[str, Any]] = []

    sp_gen = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=False)

    try:
        hook_state["mode"] = "b1_trace"
        for idx, row in enumerate(encoded_prompts):
            hook_state["step_idx"] = 0
            hook_state["req_verify_steps"] = []
            hook_state["req_committed_routes"] = []
            hook_state["req_committed_flags"] = []
            hook_state["req_candidate_snapshots"] = []
            hook_state["req_lossless_logits"] = []
            hook_state["req_lossless_drafts"] = []
            hook_state["cur_committed_tokens"] = []
            hook_state["pending_draft_probs"] = []
            hook_state["pending_top8_ids"] = None
            hook_state["pending_top8_probs"] = None
            hook_state["cur_req_meta"] = {**row, "req_idx": idx}

            outs = llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}], sp_gen, use_tqdm=False)
            gen_ids = list(outs[0].outputs[0].token_ids)

            if hook_state["req_committed_routes"]:
                c_routes = np.concatenate(hook_state["req_committed_routes"], axis=0)  # [T_comm, 48, 8]
                c_flags = list(hook_state["req_committed_flags"])[: int(c_routes.shape[0])]
                committed_traces.append(
                    {
                        "request_id": row["id"],
                        "domain": row["domain"],
                        "calib_split": row["calib_split"],
                        "routes": c_routes,
                        "accept_flags": c_flags,
                    }
                )
                # Save unified reusable .pt trajectory for Phase 2 (E3/E4/E5)
                pt_payload = {
                    "request_id": row["id"],
                    "domain": row["domain"],
                    "calib_split": row["calib_split"],
                    "model": "inkling",
                    "prompt_token_ids": torch.tensor(row["prompt_token_ids"], dtype=torch.int32),
                    "generated_token_ids": torch.tensor(gen_ids, dtype=torch.int32),
                    "committed_routes": torch.from_numpy(c_routes),
                    "committed_accept_flags": torch.tensor(c_flags, dtype=torch.bool),
                    "verify_steps": [
                        {
                            "step_idx": st["step_idx"],
                            "draft_k": st["draft_k"],
                            "accepted_len": st["accepted_len"],
                            "draft_tokens": st["draft_tokens"],
                            "draft_probs": st["draft_probs"],
                            "routes": torch.from_numpy(st["routes"]),
                            "gate_entropy": torch.from_numpy(st["gate_entropy"]),
                            "gate_margin": torch.from_numpy(st["gate_margin"]),
                            "readout_by_loop": st["readout_by_loop"],
                            "h_loop1": st["h_loop1"],
                        }
                        for st in hook_state["req_verify_steps"]
                    ],
                }
                torch.save(pt_payload, trace_dir / f"{row['id']}.pt")

                # Keep lightweight in-memory verify steps (drop h_loop1 to save RAM)
                for st in hook_state["req_verify_steps"]:
                    st_mem = {k: v for k, v in st.items() if k != "h_loop1"}
                    all_verify_steps.append(st_mem)

            if len(all_e8_snapshots) < int(p1_cfg.get("e8_max_steps", 192)):
                all_e8_snapshots.extend(hook_state["req_candidate_snapshots"])

            if hook_state["req_lossless_logits"]:
                chk = verify_mid_loop_shedding_losslessness(
                    hook_state["req_lossless_logits"],
                    hook_state["req_lossless_drafts"],
                    temperatures=(0.0, 0.7),
                    seed=seed + idx,
                )
                lossless_checks.append({"request_id": row["id"], **chk})

            if (idx + 1) % 4 == 0 or (idx + 1) == len(encoded_prompts):
                mean_acc_so_far = (
                    float(np.mean([s["accepted_len"] for s in all_verify_steps]))
                    if all_verify_steps
                    else 0.0
                )
                _report(
                    "collect_traces",
                    step=idx + 1,
                    total=len(encoded_prompts),
                    collected_requests=idx + 1,
                    verify_steps_collected=len(all_verify_steps),
                    mean_accepted_len=mean_acc_so_far,
                )

        # ------------------------------------------------------------------
        # Stage 2: Batch 1..16 Routing Saturation & Draft Free-Ride Hit Rate
        # ------------------------------------------------------------------
        sat_batches = [int(b) for b in p1_cfg.get("saturation_batches", [1, 2, 4, 8, 16])]
        _report("batch_saturation", step=0, total=len(sat_batches))
        hook_state["mode"] = "batch_sat"
        sp_sat = SamplingParams(temperature=0.0, max_tokens=28, ignore_eos=True)
        for bi, b in enumerate(sat_batches, start=1):
            hook_state["batch_size_cur"] = b
            hook_state["step_idx"] = 0
            inps = [{"prompt_token_ids": encoded_prompts[i % len(encoded_prompts)]["prompt_token_ids"]} for i in range(b)]
            llm.generate(inps, sp_sat, use_tqdm=False)
            _report("batch_saturation", step=bi, total=len(sat_batches))

        # ------------------------------------------------------------------
        # Stage 3: E8 Part 2 Intra-Step Top-8 Candidate Delta-|S| Probe
        # ------------------------------------------------------------------
        e8_max = int(p1_cfg.get("e8_max_steps", 192))
        e8_targets = all_e8_snapshots[:e8_max]
        _report("e8_candidates", step=0, total=max(1, len(e8_targets)))
        hook_state["mode"] = "e8_probe"
        sp_one = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        e8_probes: list[dict[str, Any]] = []

        for si, snap in enumerate(e8_targets, start=1):
            c_ids = snap["candidate_ids"]
            prefix = snap["prefix_ids"]
            m_cand = len(c_ids)
            seq_len = len(prefix) + 1
            inps = [{"prompt_token_ids": prefix + [cid]} for cid in c_ids]
            hook_state["e8_expected_cids"] = list(c_ids)
            hook_state["e8_actual_cids"] = []
            hook_state["e8_last_indices"] = [(m + 1) * seq_len - 1 for m in range(m_cand)]
            hook_state["e8_captured_routes"] = []
            hook_state["visit_layers"] = []
            llm.generate(inps, sp_one, use_tqdm=False)
            if len(hook_state["e8_captured_routes"]) == n_visits:
                # Stack: list of 48 tensors [M, 8] -> [M, 48, 8], reorder to match c_ids order
                raw_routes = torch.stack(hook_state["e8_captured_routes"], dim=1).numpy()
                act_cids = hook_state["e8_actual_cids"]
                if len(act_cids) == m_cand and set(act_cids) == set(c_ids):
                    cid_to_row = {cid: r_idx for r_idx, cid in enumerate(act_cids)}
                    c_routes = np.stack([raw_routes[cid_to_row[cid]] for cid in c_ids], axis=0)
                else:
                    c_routes = raw_routes
                e8_probes.append(
                    {
                        "request_id": snap["request_id"],
                        "domain": snap["domain"],
                        "step_idx": snap["step_idx"],
                        "candidate_ids": c_ids,
                        "candidate_probs": snap["candidate_probs"],
                        "candidate_routes": c_routes,
                        "spine_routes": snap["spine_routes"],
                    }
                )
            if si % 16 == 0 or si == len(e8_targets):
                _report("e8_candidates", step=si, total=max(1, len(e8_targets)))
        torch.save(e8_probes, out_dir / "e8_probes.pt")
        (out_dir / "batch_sat_rows_raw.json").write_text(json.dumps(hook_state["batch_sat_rows"], indent=2) + "\n")

        # ------------------------------------------------------------------
        # Stage 4: Compact Inkling SM120 Hardware Cost Model (for E6)
        # ------------------------------------------------------------------
        hook_state["mode"] = None
        hook_state["capture_step"] = False
    finally:
        for h in moe_handles:
            h.remove()
        model._run_layer = orig_run_layer
        speculator._sample_sequential = orig_sample_seq
        runner.execute_model = orig_exec
        runner.sample = orig_sample

    _report("hw_microbench", step=0, total=1)
    med_draft_us = float(np.median(hook_state["draft_times_us"])) if hook_state["draft_times_us"] else 0.0
    hw_data = benchmark_inkling_hw_cost_model(
        outer,
        layers=p1_cfg.get("hw_layers", [0, 6, 11, 17, 23]),
        token_buckets=p1_cfg.get("hw_token_buckets", [1, 2, 3, 5, 8, 12, 16]),
        union_grid=p1_cfg.get("hw_union_grid", [8, 12, 16, 20, 24, 32, 48, 64, 96]),
        warmup=int(p1_cfg.get("hw_warmup", 6)),
        repeats=int(p1_cfg.get("hw_repeats", 20)),
        seed=seed,
        dspark_draft_us=med_draft_us,
    )
    (out_dir / "inkling_hw_cost_model.json").write_text(json.dumps(hw_data, indent=2) + "\n")
    _report("hw_microbench", step=1, total=1)

    # ------------------------------------------------------------------
    # Stage 5: Pure-CPU Scientific Analysis (E2 + E6 + E7 + E8 Part 2 + E1 Batch Sat)
    # ------------------------------------------------------------------
    _report("analyze", step=0, total=1)
    cost_model = HardwareCostModel(
        moe_points=hw_data["moe_points"],
        non_moe_us_by_stage={
            st: {int(t): float(v) for t, v in tmap.items()}
            for st, tmap in hw_data["non_moe_us_by_stage"].items()
        },
        bytes_per_expert_by_layer={int(k): int(v) for k, v in hw_data["bytes_per_expert_by_layer"].items()},
        draft_overhead_us_per_step=float(hw_data["draft_overhead_us_per_step"]),
    )
    layer_slopes = {int(k): float(v) for k, v in hw_data.get("layer_slope_us_at_t8", {}).items()}

    e2_res = analyze_e2_routing_structure(
        committed_traces,
        topo,
        num_experts=profile["experts"],
        k_experts=profile["k"],
        draft_step_records=all_verify_steps,
        layer_slope_us=layer_slopes,
        seed=seed,
    )
    e6_res = analyze_e6_paradigm_duel(
        committed_traces,
        topo,
        draft_budgets=p1_cfg.get("e6_draft_budgets", [1, 2, 4, 7, 8, 16]),
        cost_model=cost_model,
        seed=seed,
    )
    e7_res = analyze_e7_waste_autopsy_and_shedding(
        all_verify_steps,
        topo,
        cut_loops=(0, 1),  # after Loop 1 and after Loop 2
        seed=seed,
    )
    e7_res["losslessness_verification"] = {
        "num_requests_checked": len(lossless_checks),
        "all_requests_100pct_exact": all(c["all_exact_match"] for c in lossless_checks),
        "details": lossless_checks,
    }
    e8_res = analyze_e8_candidate_variance(
        e8_probes,
        topo,
        seed=seed,
    )
    batch_sat_res = analyze_e1_batch_phase_transition(
        hook_state["batch_sat_rows"],
        num_experts=profile["experts"],
    )

    (out_dir / "e2_inkling.json").write_text(json.dumps(e2_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "e6_inkling.json").write_text(json.dumps(e6_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "e7_inkling.json").write_text(json.dumps(e7_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "e8_part2_inkling.json").write_text(json.dumps(e8_res, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "e1_batch_routing_saturation.json").write_text(
        json.dumps(batch_sat_res, ensure_ascii=False, indent=2) + "\n"
    )

    # Extract concise headline summary
    wf3 = e2_res["wavefront_vs_same_loop"].get("3", {})
    wf_diff = (wf3.get("overall_mixed_minus_same") or {}).get("diff", {}).get("mean")
    l17_row = next((r for r in wf3.get("per_core_layer", []) if r["layer"] == 17), {})
    l17_share = l17_row.get("share_of_net_extra_experts")

    e6_k7 = next((b for b in e6_res["by_draft_budget"] if b["draft_budget_k"] == 7), {})
    e6_wf_ratio_loads = (e6_k7.get("wavefront_vs_lockstep_loads") or {}).get("ratio_of_means")
    e6_wf_ratio_ms = (e6_k7.get("wavefront_vs_lockstep_ms") or {}).get("ratio_of_means")

    e7_waste_extra = (e7_res["autopsy_by_stage"].get("all", {}).get("wasted_share_of_extra") or {}).get("mean")
    e7_l1_auroc = (e7_res["mid_loop_shedding"].get("after_loop_1", {}).get("rejection_signal_auroc") or {}).get(
        "combined_heldout_logistic"
    )
    e8_core = e8_res["by_region"].get("core", {})
    e8_within_range = (e8_core.get("within_step_range") or {}).get("mean")
    e8_within_share = (e8_core.get("variance_decomposition") or {}).get("within_share_of_total_var")

    summary = {
        "experiment": "phase1_inkling_e2_e6_e7_e8",
        "model": "thinkingmachines/Inkling-2-Mini",
        "num_requests": len(committed_traces),
        "num_verify_steps": len(all_verify_steps),
        "num_e8_probed_steps": len(e8_probes),
        "trace_dir": str(trace_dir),
        "headline": {
            "e2_mixed_minus_same_experts": wf_diff,
            "e2_layer17_extra_share": l17_share,
            "e6_k7_wavefront_over_lockstep_loads": e6_wf_ratio_loads,
            "e6_k7_wavefront_over_lockstep_ms": e6_wf_ratio_ms,
            "e7_wasted_share_of_extra_experts": e7_waste_extra,
            "e7_loop1_shedding_auroc": e7_l1_auroc,
            "e7_losslessness_100pct": e7_res["losslessness_verification"]["all_requests_100pct_exact"],
            "e8_core_within_step_range": e8_within_range,
            "e8_core_within_var_share": e8_within_share,
        },
        "files": {
            "e2": str(out_dir / "e2_inkling.json"),
            "e6": str(out_dir / "e6_inkling.json"),
            "e7": str(out_dir / "e7_inkling.json"),
            "e8_part2": str(out_dir / "e8_part2_inkling.json"),
            "e1_batch_saturation": str(out_dir / "e1_batch_routing_saturation.json"),
            "hw_cost_model": str(out_dir / "inkling_hw_cost_model.json"),
        },
    }
    (out_dir / "phase1_inkling_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    card_metrics = {k: float(v) for k, v in summary["headline"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    card_metrics["e7_lossless_valid"] = 1.0 if summary["headline"]["e7_losslessness_100pct"] else 0.0
    _report("analyze", step=1, total=1, **card_metrics)
    return summary
