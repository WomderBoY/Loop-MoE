"""Phase 1 — Experiment E8 Part 2 on Inkling-2-Mini:
Foolproof 1-by-1 Intra-Step Top-8 DSpark Candidate Delta-|S| Variance Probe.

Captures real DSpark Top-8 candidate proposals & probabilities on 48 cross-domain
natural prompts (16 math, 16 code, 16 text), then probes each candidate token
one sequence at a time (`batch=1`, `max_tokens=1`, taking exact last-token routing
`x[-1:]` across all 48 visits) so there are zero batching or scheduler assumptions.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Any

import numpy as np

from ..config import topology
from .prompts import format_prompt_for_inkling, load_phase1_prompts
from .stats import DEFAULT_BOOTSTRAP_SEED, analyze_e8_candidate_variance


def _report(phase: str, step: int = 0, total: int = 1, **metrics: Any) -> None:
    print(
        "::orx:: " + json.dumps({"phase": phase, "step": step, "of": total, "m": metrics}),
        flush=True,
    )


def run_phase1_inkling_e8(cfg: dict[str, Any], model_path: Path, out_dir: Path) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams
    from .inkling_common import extract_model_runner

    out_dir.mkdir(parents=True, exist_ok=True)
    e8_cfg = cfg["phase1_e8"]
    per_domain = int(e8_cfg.get("per_domain", 16))
    max_new_tokens = int(e8_cfg.get("max_new_tokens", 96))
    steps_per_req = int(e8_cfg.get("steps_per_req", 4))
    max_steps = int(e8_cfg.get("max_steps", 192))
    sample_step_indices = set(int(s) for s in e8_cfg.get("sample_step_indices", [2, 6, 12, 20]))
    seed = int(cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))
    topo = topology("inkling")
    n_visits = len(topo)
    max_model_len = int(cfg.get("max_model_len", 2048))

    _report("load_model", step=0, total=1)
    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=1,
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.72)),
        limit_mm_per_prompt={"image": 0},
        speculative_config={"method": "dspark", "num_speculative_tokens": 7},
        seed=seed,
    )
    runner = extract_model_runner(llm)
    model = runner.model.model
    speculator = runner.speculator
    tokenizer = llm.get_tokenizer()
    vocab_size = int(model.config.vocab_size)
    _report("load_model", step=1, total=1)

    prompts = load_phase1_prompts(
        cfg.get("prompts_path"),
        domains=("math", "code", "text"),
        per_domain=per_domain,
        split_seed=seed,
    )
    encoded_prompts = [
        {**row, "prompt_token_ids": format_prompt_for_inkling(tokenizer, row, vocab_size=vocab_size)}
        for row in prompts
    ]

    state: dict[str, Any] = {
        "mode": None,  # "collect" | "probe_single"
        "step_idx": 0,
        "cur_committed": [],
        "visit_ids": [],
        "probe_visit_ids": [],
        "probe_anchor_ids": [],
        "probe_seen_shapes": [],
        "pending_top8_ids": None,
        "pending_top8_probs": None,
        "req_meta": None,
        "req_snaps": [],
        "expected_len": 0,
    }

    moe_handles = []
    for layer in model.layers:
        def _hook(module, inputs, output):
            mode = state["mode"]
            if mode is None:
                return
            x = inputs[0]
            if mode == "collect":
                if state["step_idx"] > 0 and x.shape[0] >= 1:
                    ids = module.routed_expert_ids(x[:1].contiguous()).detach().cpu().to(torch.int16)
                    state["visit_ids"].append(ids[0])  # [8] anchor spine
            elif mode == "probe_single":
                exp_len = state["expected_len"]
                if len(state["probe_seen_shapes"]) < 4:
                    state["probe_seen_shapes"].append(int(x.shape[0]))
                if exp_len > 0 and x.shape[0] >= exp_len and len(state["probe_visit_ids"]) < n_visits:
                    ids = module.routed_expert_ids(x[exp_len - 1 : exp_len].contiguous()).detach().cpu().to(torch.int16)
                    state["probe_visit_ids"].append(ids[0])  # [8] candidate token at exact last real position
                    if exp_len >= 2 and len(state["probe_anchor_ids"]) < n_visits:
                        a_ids = module.routed_expert_ids(x[exp_len - 2 : exp_len - 1].contiguous()).detach().cpu().to(torch.int16)
                        state["probe_anchor_ids"].append(a_ids[0])
        moe_handles.append(layer.mlp.register_forward_hook(_hook))

    orig_sample_seq = speculator._sample_sequential

    def _wrapped_sample_seq(self_s, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if state["mode"] != "collect" or num_reqs != 1:
            return orig_sample_seq(num_reqs, head_hidden)
        n_spec = self_s.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self_s.sample_indices[:num_sample]]
        base_logits = self_s.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        context = self_s.model.model.markov_head.context(hidden, self_s.f_rnn[:num_reqs])
        idx_map = self_s.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self_s.sample_pos[:num_sample].view(num_reqs, n_spec)
        s_hid = hidden.new_zeros(num_reqs, self_s.model.config.markov_rank)
        prev = self_s.input_buffers.input_ids[self_s._anchor_idx[:num_reqs]]
        for i in range(n_spec):
            s_hid, bias = self_s.model.markov_step(s_hid, prev, context[i])
            logits = self_s.model.markov_logits(base_logits[:, i], bias)
            if self_s.draft_logits is None:
                prev = logits.argmax(dim=-1)
            else:
                prev = self_s._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self_s.draft_tokens[:num_reqs, i] = prev
            if i == 0:
                p_vec = torch.softmax(logits[0].float(), dim=-1)
                tk_v, tk_i = torch.topk(p_vec, k=8, dim=-1)
                state["pending_top8_ids"] = [int(x) for x in tk_i.detach().cpu().tolist()]
                state["pending_top8_probs"] = [float(x) for x in tk_v.detach().cpu().tolist()]

    speculator._sample_sequential = types.MethodType(_wrapped_sample_seq, speculator)

    orig_exec = runner.execute_model
    orig_sample = runner.sample

    def _wrapped_exec(scheduler_output, *a, **kw):
        # Only reset collect-mode visit buffer per execute_model step;
        # in probe_single mode, vLLM V1 invokes a trailing empty cleanup execute_model
        # after max_tokens=1 finishes, which must NOT wipe probe_visit_ids.
        if state["mode"] == "collect":
            state["visit_ids"] = []
        return orig_exec(scheduler_output, *a, **kw)

    def _wrapped_sample(hidden_states, input_batch, grammar_output):
        res = orig_sample(hidden_states, input_batch, grammar_output)
        sampler_output, num_sampled, _num_rejected = res
        if state["mode"] == "collect":
            if (
                state["step_idx"] in sample_step_indices
                and len(state["visit_ids"]) == n_visits
                and state["pending_top8_ids"] is not None
                and len(state["req_snaps"]) < steps_per_req
            ):
                prefix = list(state["req_meta"]["prompt_token_ids"]) + list(state["cur_committed"])
                if len(prefix) + 2 < max_model_len:
                    state["req_snaps"].append(
                        {
                            "request_id": state["req_meta"]["id"],
                            "domain": state["req_meta"]["domain"],
                            "step_idx": state["step_idx"],
                            "prefix_ids": prefix,
                            "candidate_ids": list(state["pending_top8_ids"]),
                            "candidate_probs": list(state["pending_top8_probs"]),
                            "spine_routes": torch.stack(state["visit_ids"], dim=0).numpy(),  # [48, 8]
                        }
                    )
            if sampler_output is not None and num_sampled is not None and num_sampled.numel() > 0:
                ns = int(num_sampled[0].item())
                toks = sampler_output.sampled_token_ids[0].reshape(-1)[:ns].detach().cpu().tolist()
                state["cur_committed"].extend(int(t) for t in toks if int(t) >= 0)
            state["step_idx"] += 1
        return res

    runner.execute_model = _wrapped_exec
    runner.sample = _wrapped_sample

    snapshots: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    sp_gen = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=False)
    sp_one = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    try:
        # Stage 1: Collect Top-8 DSpark candidate snapshots
        _report("collect_snapshots", step=0, total=len(encoded_prompts))
        state["mode"] = "collect"
        for idx, row in enumerate(encoded_prompts, start=1):
            state["step_idx"] = 0
            state["cur_committed"] = []
            state["pending_top8_ids"] = None
            state["pending_top8_probs"] = None
            state["req_meta"] = row
            state["req_snaps"] = []
            llm.generate([{"prompt_token_ids": row["prompt_token_ids"]}], sp_gen, use_tqdm=False)
            snapshots.extend(state["req_snaps"])
            if idx % 4 == 0 or idx == len(encoded_prompts):
                _report("collect_snapshots", step=idx, total=len(encoded_prompts), snapshots_collected=len(snapshots))
            if len(snapshots) >= max_steps:
                break

        # Stage 2: Foolproof 1-by-1 candidate routing probe (exact last token x[expected_len-1])
        targets = snapshots[:max_steps]
        _report("probe_candidates", step=0, total=max(1, len(targets)))
        state["mode"] = "probe_single"
        anchor_parity_overlaps: list[float] = []
        for si, snap in enumerate(targets, start=1):
            prefix = snap["prefix_ids"]
            c_ids = snap["candidate_ids"]
            c_routes_list = []
            state["expected_len"] = len(prefix) + 1
            for ci, cid in enumerate(c_ids):
                state["probe_visit_ids"] = []
                state["probe_anchor_ids"] = []
                state["probe_seen_shapes"] = []
                llm.generate([{"prompt_token_ids": prefix + [cid]}], sp_one, use_tqdm=False)
                if len(state["probe_visit_ids"]) == n_visits:
                    c_routes_list.append(torch.stack(state["probe_visit_ids"], dim=0).numpy())  # [48, 8]
                    if ci == 0 and len(state["probe_anchor_ids"]) == n_visits:
                        a_arr = torch.stack(state["probe_anchor_ids"], dim=0).numpy()
                        s_arr = snap["spine_routes"]
                        ov = [len(set(a_arr[v].tolist()) & set(s_arr[v].tolist())) / 8.0 for v in range(n_visits)]
                        anchor_parity_overlaps.append(float(np.mean(ov)))
                elif si == 1 and ci == 0:
                    raise RuntimeError(
                        f"E8 probe_single failed on first candidate: expected_len={state['expected_len']}, "
                        f"got_visits={len(state['probe_visit_ids'])}/{n_visits}, seen_shapes={state['probe_seen_shapes']}"
                    )
            if len(c_routes_list) == len(c_ids):
                probes.append(
                    {
                        "request_id": snap["request_id"],
                        "domain": snap["domain"],
                        "step_idx": snap["step_idx"],
                        "candidate_ids": c_ids,
                        "candidate_probs": snap["candidate_probs"],
                        "candidate_routes": np.stack(c_routes_list, axis=0),  # [8, 48, 8]
                        "spine_routes": snap["spine_routes"],                  # [48, 8]
                    }
                )
            if si % 8 == 0 or si == len(targets):
                _report(
                    "probe_candidates",
                    step=si,
                    total=max(1, len(targets)),
                    probed_steps=len(probes),
                    anchor_parity_overlap=(float(np.mean(anchor_parity_overlaps)) if anchor_parity_overlaps else 0.0),
                )
    finally:
        state["mode"] = None
        for h in moe_handles:
            h.remove()
        speculator._sample_sequential = orig_sample_seq
        runner.execute_model = orig_exec
        runner.sample = orig_sample

    torch.save(probes, out_dir / "e8_probes_inkling.pt")

    _report("analyze", step=0, total=1)
    e8_res = analyze_e8_candidate_variance(probes, topo, seed=seed)
    e8_res["anchor_parity_overlap_mean"] = (
        float(np.mean(anchor_parity_overlaps)) if anchor_parity_overlaps else None
    )
    (out_dir / "e8_part2_inkling.json").write_text(json.dumps(e8_res, ensure_ascii=False, indent=2) + "\n")

    core = e8_res["by_region"].get("core", {})
    coda = e8_res["by_region"].get("coda", {})
    headline = {
        "num_probed_steps": len(probes),
        "e8_core_within_step_range": (core.get("within_step_range") or {}).get("mean"),
        "e8_core_within_step_std": (core.get("within_step_std") or {}).get("mean"),
        "e8_core_within_var_share": (core.get("variance_decomposition") or {}).get("within_share_of_total_var"),
        "e8_core_top1_minus_cheapest": (core.get("top1_minus_cheapest_candidate") or {}).get("mean"),
        "e8_coda_within_step_range": (coda.get("within_step_range") or {}).get("mean"),
        "e8_coda_within_var_share": (coda.get("variance_decomposition") or {}).get("within_share_of_total_var"),
    }
    _report("analyze", step=1, total=1, **{k: float(v) for k, v in headline.items() if v is not None})
    return {"headline": headline, "e8_part2": e8_res}
