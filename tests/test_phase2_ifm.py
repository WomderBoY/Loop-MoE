"""Pure-CPU unit tests for Phase 2 P2 IFM Ouro (R=4) and IFM Huginn (R=8) engine & audit invariants.

Verifies every mandatory Phase 2 requirement and §17 audit rule on CPU:
  - §17.1: 100% exact losslessness (Greedy T=0.0 & Position-Fixed Gumbel-Max T=0.7) for AR,
    Lockstep+Shedding, and WaveFront+Shedding on both Ouro (R=4) and Huginn (R=8).
  - §17.2: Step-aligned joint analysis strictly forbidding k > draft_k_native, exact paired
    Huginn k=7 (sw=1) vs k=8 (sw=2), real rejected-draft routes, and block-amortized billing.
  - §17.6: Decontaminated probe training excluding j > acc_len + 1, paired (h[j-1], h[j])
    alignment, causal prefix survival P_j = prod p_hat_s, and Loop 1 + Loop 2 evaluation.
  - §17.7: Sync-free chunked MoE numerical parity (< 1e-4) for n_tok in {1, 8, 64, 65, 96}
    with zero bincount/host sync, plus strict temp KV isolation in shallow & parasitic drafting.
  - E8 Part 1: Parasitic NoRen / Renorm / elastic slack / shuffled-pool control fidelity.
"""

from __future__ import annotations

import json
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from loop_research.ifm_fast_engine import pytorch_indexed_moe_ref
from loop_spec.cli import parser as cli_parser
from loop_spec.config import load as load_cfg, topology
from loop_spec.phase1.stats import HardwareCostModel
from loop_spec.phase2.ifm_phase2 import (
    FastIFMPhase2Engine,
    LoopCodaBypassProbe,
    analyze_step_aligned_joint_wavefront_shedding,
    benchmark_live_end_to_end,
    make_live_probe_callbacks,
    position_fixed_gumbel_sample,
    route_parasitic,
    run_e8_part1_parasitic_fidelity,
    train_and_eval_phase2_probes,
    verify_live_losslessness,
)


# ---------------------------------------------------------------------------
# Compact Synthetic IFM Ouro (R=4) & IFM Huginn (R=8) Models for CPU Testing
# ---------------------------------------------------------------------------


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _FakeRoPE:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def get_freqs_cis(self, start: int, end: int, device: torch.device) -> torch.Tensor:
        # Position-dependent cosine/sine phase tensor [seq_len, dim]
        pos = torch.arange(start, end, dtype=torch.float32, device=device).unsqueeze(-1)
        freq = torch.linspace(0.01, 0.25, self.dim, dtype=torch.float32, device=device).unsqueeze(0)
        return torch.cos(pos * freq)


class _FakeCausalAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = _FakeRMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        freqs_cis: torch.Tensor | None,
        _mask: Any,
        _multi_seg: bool,
        _use_cache: bool,
        cache: tuple[torch.Tensor | None, torch.Tensor | None, int],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        x = self.norm(hidden)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        if freqs_cis is not None:
            # Apply deterministic position-dependent modulation
            mod = freqs_cis.to(q.dtype).unsqueeze(0)
            q = q + 0.05 * mod
            k = k + 0.05 * mod
        ck, cv, clen = cache
        if ck is not None and cv is not None and clen > 0:
            k_full = torch.cat([ck, k], dim=1)
            v_full = torch.cat([cv, v], dim=1)
        else:
            k_full = k
            v_full = v
        new_len = int(k_full.shape[1])
        l_q = int(q.shape[1])
        scores = torch.matmul(q, k_full.transpose(-2, -1)) / math.sqrt(self.dim)
        if l_q > 1:
            causal = torch.ones((l_q, new_len), dtype=torch.bool, device=q.device).tril(diagonal=new_len - l_q)
            scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = self.wo(torch.matmul(attn, v_full))
        return hidden + 0.1 * out, (k_full, v_full, new_len)


class _FakeRouter(nn.Module):
    def __init__(self, dim: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, dim) * 0.2)
        self.score_func = "softmax"
        self.router_bias = None
        self.scaling_factor = 1.0
        self.topk = topk


class _FakeExperts(nn.Module):
    def __init__(self, num_experts: int, model_dim: int, inter_dim: int) -> None:
        super().__init__()
        self.n_local_experts = num_experts
        self.model_dim = model_dim
        self.inter_dim = inter_dim
        self.weight1 = nn.Parameter(torch.randn(num_experts * inter_dim, model_dim) * 0.08)
        self.weight2 = nn.Parameter(torch.randn(num_experts * model_dim, inter_dim) * 0.08)
        self.weight3 = nn.Parameter(torch.randn(num_experts * inter_dim, model_dim) * 0.08)


class _FakeResidual(nn.Module):
    def forward(self, out_moe: torch.Tensor, residual: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        return residual + 0.1 * out_moe


class _FakeMoE(nn.Module):
    def __init__(self, dim: int, inter_dim: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.norm = _FakeRMSNorm(dim)
        self.fc1 = None
        self.fc2 = None
        self.fc3 = None
        self.router = _FakeRouter(dim, num_experts, topk=topk)
        self.experts = _FakeExperts(num_experts, dim, inter_dim)
        self.residual = _FakeResidual()


class _FakeLayer(nn.Module):
    def __init__(self, dim: int, inter_dim: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.attention = _FakeCausalAttention(dim)
        self.moe = _FakeMoE(dim, inter_dim, num_experts, topk=topk)


class _FakeIFMModel(nn.Module):
    """Compact CPU-fast synthetic IFM model matching exact Ouro (R=4) or Huginn (R=8) xLLM interfaces."""

    def __init__(
        self,
        model_kind: str,
        *,
        dim: int = 16,
        inter_dim: int = 24,
        vocab_size: int = 32,
        num_experts: int = 25,
        seed: int = 123,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.model_kind = model_kind
        self.num_layers = 28
        self.embed_tbl = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_FakeLayer(dim, inter_dim, num_experts, topk=2) for _ in range(self.num_layers)])
        self.rope = _FakeRoPE(dim)
        self.out_norm = _FakeRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        if model_kind == "ifm_ouro":
            self.loop_start_layer = 0
            self.loop_end_layers = 28
            self.loop_times = 4
            self.execution_schedule = [i for _ in range(4) for i in range(28)]
            self.loop_input_injection_module = lambda h, emb: h + 0.05 * emb
            self.dense_prelude_input_injection_module = None
            self.dense_prelude_input_layers = []
            self.dense_prelude_source_layer = -1
        else:
            self.loop_start_layer = 8
            self.loop_end_layers = 20
            self.loop_times = 8
            self.input_injection = lambda st, emb: st + 0.05 * emb

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed_tbl(tokens)

    def _recurrence_input(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    def initialize_recurrent_state(self, input_embeds: torch.Tensor, cache_len: int = 0) -> torch.Tensor:
        return input_embeds * 0.5

    def _finish_forward(self, hidden: torch.Tensor, _a: Any, _b: Any) -> torch.Tensor:
        return self.lm_head(self.out_norm(hidden))


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class Phase2IFMTests(unittest.TestCase):
    def test_configs_cli_plan_view_and_zero_resume_hardcodes(self):
        for path_str in (
            "configs/loop_spec/phase2_ifm_ouro.json",
            "configs/loop_spec/phase2_ifm_huginn.json",
        ):
            cfg = load_cfg(path_str)
            self.assertEqual(cfg["stage"], "phase2_ifm")
            self.assertFalse(cfg["verification_early_exit"])
            p2 = cfg["phase2_ifm"]
            # §17.2: every joint draft budget must be <= native draft_k
            for k in p2["joint_draft_budgets"]:
                self.assertLessEqual(int(k), int(p2["draft_k"]))
            self.assertEqual(int(p2["hw_flush_mib"]), 256)

        # Active experiment.json must always load cleanly and forbid verification_early_exit
        exp_cfg = load_cfg("configs/experiment.json")
        self.assertFalse(exp_cfg["verification_early_exit"])

        # Huginn natively uses draft_k=8 and evaluates both Loop 1 & Loop 2
        hcfg = load_cfg("configs/loop_spec/phase2_ifm_huginn.json")
        self.assertEqual(int(hcfg["phase2_ifm"]["draft_k"]), 8)
        self.assertEqual(hcfg["phase2_ifm"]["cut_loops"], [0, 1])
        self.assertEqual(hcfg["phase2_ifm"]["live_draft_k_list"], [7, 8])

        # CLI accepts --stage phase2_ifm
        args = cli_parser().parse_args(["--stage", "phase2_ifm", "--config", "configs/loop_spec/phase2_ifm_ouro.json"])
        self.assertEqual(args.stage, "phase2_ifm")

        # Plan & View files parse cleanly
        plan = json.loads(Path("configs/loop_spec/phase2_ifm_plan.json").read_text())
        phases = [p["phase"] for p in plan["plan"]]
        self.assertEqual(
            phases,
            ["setup", "load_model", "collect_traces", "train_probes", "hw_microbench", "live_bench", "e8_parasitic", "summarize"],
        )
        view_xml = Path("configs/loop_spec/phase2_ifm_view.xml").read_text()
        ET.fromstring(f"<root>{view_xml}</root>")

        # §17.8: ZERO resume_*_from_dir hardcodes anywhere in configs/
        for json_file in Path("configs").rglob("*.json"):
            text = json_file.read_text()
            self.assertNotIn("resume_traces_from_dir", text, f"Found resume hardcode in {json_file}")
            self.assertNotIn("resume_from_dir", text, f"Found resume hardcode in {json_file}")

    def test_sync_free_chunked_moe_parity_arbitrary_ntok(self):
        """§17.7: Chunked sync-free MoE numerical parity (< 1e-4) for n_tok in {1, 8, 64, 65, 96} with zero bincount."""
        model = _FakeIFMModel("ifm_ouro", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=7)
        engine = FastIFMPhase2Engine(model, "ifm_ouro", moe_chunk_size=64)
        w1, w2, w3 = engine.w_views[0]

        def _forbid_bincount(*_args, **_kwargs):
            raise AssertionError("§17.7 violation: sync-free MoE must NEVER call torch.bincount!")

        with patch("torch.bincount", side_effect=_forbid_bincount):
            for n_tok in (1, 8, 64, 65, 96):
                torch.manual_seed(100 + n_tok)
                x = torch.randn(n_tok, 16, dtype=torch.float32)
                idx = torch.randint(0, 25, (n_tok, 2), dtype=torch.long)
                weights = torch.softmax(torch.randn(n_tok, 2, dtype=torch.float32), dim=-1)
                got = engine._run_moe_sync_free(0, x, idx, weights)
                ref = pytorch_indexed_moe_ref(x, idx, weights, w1, w2, w3)
                max_diff = float((got - ref).abs().max().item())
                self.assertLess(max_diff, 1e-4, f"Parity diff {max_diff} >= 1e-4 for n_tok={n_tok}")

    def test_parasitic_routing_noren_renorm_slack_and_zero_overlap(self):
        """Verify NoRen, Renorm, zero-overlap residual fallback, and elastic slack delta_b."""
        torch.manual_seed(11)
        rparams = {
            "weight": torch.randn(25, 16),
            "score_func": "softmax",
            "bias": None,
            "scaling": 1.0,
            "topk": 2,
        }
        x = torch.randn(1, 16)
        idx_nat, w_nat, _, _, _ = route_parasitic(x, rparams, mode="unconstrained")
        e0, e1 = int(idx_nat[0, 0].item()), int(idx_nat[0, 1].item())
        w0, w1 = float(w_nat[0, 0].item()), float(w_nat[0, 1].item())

        # Case 1: Only e0 in pool -> NoRen keeps exact w0 & 0.0; Renorm renormalizes to 1.0 & 0.0
        pool_one = torch.zeros(25, dtype=torch.bool)
        pool_one[e0] = True
        idx_nr, w_nr, act_nr, _, _ = route_parasitic(x, rparams, pool_mask=pool_one, slack_remaining=0, mode="noren")
        self.assertTrue(bool(act_nr[0, 0].item()))
        self.assertFalse(bool(act_nr[0, 1].item()))
        self.assertAlmostEqual(float(w_nr[0, 0].item()), w0, places=5)
        self.assertAlmostEqual(float(w_nr[0, 1].item()), 0.0, places=6)
        # Dropped index redirected into pool!
        self.assertTrue(bool(pool_one[int(idx_nr[0, 1].item())].item()))

        idx_rn, w_rn, act_rn, _, _ = route_parasitic(x, rparams, pool_mask=pool_one, slack_remaining=0, mode="renorm")
        self.assertAlmostEqual(float(w_rn[0, 0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(w_rn[0, 1].item()), 0.0, places=6)
        self.assertTrue(bool(pool_one[int(idx_rn[0, 1].item())].item()))

        # Case 2: Zero overlap -> both NoRen and Renorm produce 0.0 weights (residual fallback)
        other_e = next(e for e in range(25) if e not in (e0, e1))
        pool_disjoint = torch.zeros(25, dtype=torch.bool)
        pool_disjoint[other_e] = True
        idx_z, w_z, act_z, _, _ = route_parasitic(x, rparams, pool_mask=pool_disjoint, slack_remaining=0, mode="noren")
        self.assertFalse(bool(act_z.any().item()))
        self.assertAlmostEqual(float(w_z.abs().max().item()), 0.0, places=6)
        self.assertEqual(int(idx_z[0, 0].item()), other_e)

        # Case 3: Elastic slack delta_b=1 admits top native expert e0 and leaves e1 dropped!
        _, w_sl, act_sl, new_pool, rem = route_parasitic(
            x, rparams, pool_mask=pool_disjoint, slack_remaining=1, mode="noren"
        )
        self.assertEqual(rem, 0)
        self.assertEqual(int(act_sl.sum().item()), 1)
        self.assertTrue(bool(new_pool[e0].item()))
        self.assertFalse(bool(new_pool[e1].item()))
        self.assertAlmostEqual(float(w_sl[0, 0].item()), w0, places=5)

    def test_temp_kv_isolation_in_shallow_and_parasitic_drafting(self):
        """§17.7: Shallow & parasitic drafting MUST NEVER mutate `self.visit_caches` or `self.cache_len`."""
        for model_kind in ("ifm_ouro", "ifm_huginn"):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=21)
            engine = FastIFMPhase2Engine(model, model_kind)
            with torch.inference_mode():
                pre = engine.forward_full([1, 2, 3, 4], capture_routing=True)
                anchor = int(pre["logits"][-1].argmax().item())
                spine_pool = engine.build_spine_pool_by_layer(pre["routes"][-1])

                snap_len = engine.cache_len
                snap_caches = [(ck.clone(), cv.clone(), clen) for ck, cv, clen in engine.visit_caches]

                for mode, slack in (("unconstrained", 0), ("noren", 0), ("renorm", 2)):
                    engine.draft_shallow_rollout_parasitic(
                        anchor,
                        draft_k=5,
                        draft_loops=3,
                        spine_pool_by_layer=spine_pool,
                        slack_delta_b=slack,
                        mode=mode,
                        track_stats=True,
                    )
                    self.assertEqual(engine.cache_len, snap_len)
                    for (ck0, cv0, l0), (ck1, cv1, l1) in zip(snap_caches, engine.visit_caches):
                        self.assertEqual(l0, l1)
                        self.assertTrue(torch.equal(ck0, ck1), f"KV key mutated in {model_kind} mode={mode}")
                        self.assertTrue(torch.equal(cv0, cv1), f"KV val mutated in {model_kind} mode={mode}")

    def test_mid_loop_shedding_and_live_wavefront_100pct_lossless_ouro_and_huginn(self):
        """§17.1 & §17.7: 100% exact token parity across AR, Lockstep+Shed, and WaveFront+Shed (T=0 & Gumbel T=0.7)."""
        for model_kind, draft_k_list in (("ifm_ouro", [7]), ("ifm_huginn", [7, 8])):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=31)
            engine = FastIFMPhase2Engine(model, model_kind)

            # Aggressive synthetic probe that triggers shedding at slot 2 (keep_k=1) to stress-test physical slicing!
            probe = LoopCodaBypassProbe(hidden_dim=16, scalar_dim=6, bottleneck_dim=8, mlp_dim=16)
            with torch.no_grad():
                for p in probe.parameters():
                    p.zero_()
                probe.fc2.bias.fill_(0.0)  # sigmoid(0) = 0.5 -> P_1 = 0.5, P_2 = 0.25 -> cuts at tau=0.6 (keep_k=1)!
            ls_cb, wf_cb = make_live_probe_callbacks(engine, probe, tau_star=0.6, cut_loop=0)

            prompts = [
                {"id": "m0", "domain": "math", "prompt_token_ids": [1, 5, 9, 13]},
                {"id": "c0", "domain": "code", "prompt_token_ids": [2, 6, 10, 14]},
            ]
            # 1. Strict §17.1 losslessness check under Greedy (T=0.0) & Position-Fixed Gumbel-Max (T=0.7)
            for dk in draft_k_list:
                chk = verify_live_losslessness(
                    engine,
                    prompts,
                    draft_k=dk,
                    draft_loops=2,
                    cut_loop=0,
                    lockstep_probe_fn=ls_cb,
                    wf_slot_prob_fn=wf_cb,
                    shed_tau=0.6,
                    max_new_tokens=10,
                    temperatures=(0.0, 0.7),
                    seed=999,
                )
                self.assertTrue(chk["all_100pct_exact"], f"Losslessness failed on {model_kind} k={dk}: {chk}")
                self.assertTrue(chk["greedy_all_exact"])
                self.assertTrue(chk["gumbel_all_exact"])
                # Verify shedding actually fired!
                self.assertGreater(chk["checks"][0]["lockstep_shed_frac"], 0.0)
                self.assertGreater(chk["checks"][0]["wavefront_shed_frac"], 0.0)

            # 2. Verify physical WaveFront shedding reduces core tokens processed vs un-shed WaveFront!
            with torch.inference_mode():
                engine.reset()
                pre = engine.forward_full([1, 5, 9, 13], capture_routing=False)
                anc = int(pre["logits"][-1].argmax().item())
                drafts, dprobs, _ = engine.draft_shallow_rollout_parasitic(anc, draft_k_list[0], draft_loops=2)
                base_len = engine.snapshot_len()
                wf_full = engine.verify_wavefront_block([anc] + drafts, dprobs, enable_shedding=False)
                engine.reset()
                engine.forward_full([1, 5, 9, 13], capture_routing=False)
                wf_shed = engine.verify_wavefront_block(
                    [anc] + drafts,
                    dprobs,
                    enable_shedding=True,
                    slot_accept_prob_fn=wf_cb,
                    shed_tau=0.6,
                )
                self.assertLess(wf_shed["tokens_processed_core"], wf_full["tokens_processed_core"])
                # Every single visit cache must be synchronized to exact `base_len + 1 + acc_len`
                expected_len = base_len + 1 + wf_shed["accepted_len"]
                self.assertEqual(engine.cache_len, expected_len)
                for _ck, _cv, clen in engine.visit_caches:
                    self.assertEqual(clen, expected_len)

            # 3. Smoke-test benchmark_live_end_to_end on CPU
            bench = benchmark_live_end_to_end(
                engine,
                prompts[:1],
                draft_k_list=draft_k_list,
                draft_loops=2,
                cut_loop=0,
                lockstep_probe_fn=ls_cb,
                wf_slot_prob_fn=wf_cb,
                shed_tau=0.6,
                max_new_tokens=8,
                seed=42,
                resamples=50,
            )
            self.assertTrue(bench["prefill_excluded"])
            for m_name, m_stats in bench["modes"].items():
                self.assertAlmostEqual(m_stats["exact_match_rate_vs_ar"], 1.0, msg=f"Mismatch in {m_name}")

    def test_decontaminated_probe_training_and_parent_child_alignment(self):
        """§17.6: Exclude contaminated j > acc_len+1 from training; verify paired (h[j-1], h[j]) signal & Loop 1+2."""
        topo = topology("ifm_huginn")
        n_vis = len(topo)
        rng = np.random.default_rng(42)
        D = 16
        verify_steps = []
        for req_i in range(20):
            split = "calib" if req_i < 10 else "eval"
            for st_i in range(4):
                k_cur = 6
                acc_len = int(rng.integers(0, 4))  # ensures j > acc_len + 1 contaminated slots exist!
                routes = rng.integers(0, 25, size=(1 + k_cur, n_vis, 2), dtype=np.int16)
                ent = rng.uniform(0.5, 1.5, size=(1 + k_cur, n_vis)).astype(np.float16)
                mar = rng.uniform(0.05, 0.3, size=(1 + k_cur, n_vis)).astype(np.float16)
                # Construct h_loop1 & h_loop2 where parent-child dot product encodes acceptance cleanly
                # on valid-prefix slots 1..acc_len+1, while contaminated slots j > acc_len+1 have
                # ADVERSARIAL positive signal (would wreck a contaminated trainer!).
                h_by_loop = {}
                for cut_lp in (0, 1):
                    h = rng.normal(0.0, 0.2, size=(1 + k_cur, D)).astype(np.float32)
                    h[0, :4] = 1.0
                    for j in range(1, k_cur + 1):
                        if j <= acc_len:
                            h[j, :4] = 1.0   # accepted: matches parent positive sign
                        elif j == acc_len + 1:
                            h[j, :4] = -1.0  # first rejected: flips sign vs parent!
                        else:
                            # Contaminated descendant j > acc_len + 1: adversarial copy of parent!
                            h[j, :4] = h[j - 1, :4]
                    h_by_loop[cut_lp] = h.astype(np.float16)

                # Deliberately make draft_probs uninformative (0.5) so probe MUST rely on h_loop!
                draft_probs = [0.5] * k_cur
                ro_by_loop = {
                    c: {
                        "draft_prob": [0.5] * k_cur,
                        "top1_match": [False] * k_cur,
                        "readout_entropy": [1.0] * k_cur,
                    }
                    for c in (0, 1)
                }
                verify_steps.append(
                    {
                        "request_id": f"req-{req_i}",
                        "domain": "math" if req_i % 2 == 0 else "text",
                        "calib_split": split,
                        "step_idx": st_i,
                        "draft_k": k_cur,
                        "accepted_len": acc_len,
                        "draft_tokens": list(range(k_cur)),
                        "draft_probs": draft_probs,
                        "routes": routes,
                        "gate_entropy": ent,
                        "gate_margin": mar,
                        "readout_by_loop": ro_by_loop,
                        "h_by_loop": h_by_loop,
                    }
                )

        rep, arts = train_and_eval_phase2_probes(
            verify_steps,
            topo,
            cut_loops=(0, 1),
            device=torch.device("cpu"),
            seed=42,
            resamples=100,
            probe_epochs=30,
        )
        self.assertIn("after_loop_1", rep)
        self.assertIn("after_loop_2", rep)
        l1 = rep["after_loop_1"]
        l2 = rep["after_loop_2"]
        # Verify Huginn depth left fractions: after Loop 1 = 92/112 = 82.1%, after Loop 2 = 80/112 = 71.4%
        self.assertAlmostEqual(l1["depth_remaining_frac"], 92.0 / 112.0, places=4)
        self.assertAlmostEqual(l2["depth_remaining_frac"], 80.0 / 112.0, places=4)
        # §17.6: contaminated slots MUST be excluded!
        self.assertGreater(l1["calib_contaminated_slots_excluded"], 0)
        # h_loop1 Coda-bypass probe learns paired (h[j-1], h[j]) cleanly on held-out eval!
        auroc_l1 = l1["models"]["h_loop1_coda_bypass_probe"]["valid_prefix_auroc"]["point"]
        self.assertGreater(auroc_l1, 0.90)
        self.assertGreater(l1["probe_latency_us"]["median_us"], 0.0)
        self.assertIn(0, arts)
        self.assertIn(1, arts)

    def test_step_aligned_joint_analysis_forbids_extrapolation_and_paired_k7_k8(self):
        """§17.2: Forbid k > draft_k_native; verify paired Huginn k=7 (sw=1) vs k=8 (sw=2) & shedding savings."""
        topo = topology("ifm_huginn")
        n_vis = len(topo)
        pts = []
        for lid in range(28):
            for tok in (1, 2, 4, 8, 9):
                for u in (2, 4, 8, 16, 25):
                    if u <= tok * 2 or u == 2:
                        pts.append({"layer": lid, "tokens": tok, "union": u, "median_us": 15.0 + 4.0 * u})
        cm = HardwareCostModel(
            moe_points=pts,
            non_moe_us_by_stage={
                "prelude": {1: 20.0, 2: 22.0, 8: 25.0, 9: 26.0},
                "core": {1: 20.0, 2: 22.0, 8: 25.0, 9: 26.0},
                "coda": {1: 20.0, 2: 22.0, 8: 25.0, 9: 26.0},
            },
            bytes_per_expert_by_layer={i: 1_000_000 for i in range(28)},
            draft_overhead_us_per_step=800.0,
        )

        # Native k=8 traces: slot 0..1 accepted, slots 2..8 rejected with disjoint expensive experts
        steps = []
        keep_map = {}
        for idx in range(8):
            routes = np.zeros((9, n_vis, 2), dtype=np.int16)
            for s in range(9):
                routes[s, :, 0] = (2 * s) % 25
                routes[s, :, 1] = (2 * s + 1) % 25
            steps.append(
                {
                    "request_id": f"r{idx}",
                    "domain": "math",
                    "calib_split": "eval",
                    "draft_k": 8,
                    "accepted_len": 1,
                    "routes": routes,
                }
            )
            keep_map[idx] = 1  # probe accurately sheds slots 2..8 after Loop 1!

        # Guard: k=16 > draft_k_native=8 MUST raise ValueError!
        with self.assertRaises(ValueError):
            analyze_step_aligned_joint_wavefront_shedding(
                steps, topo, draft_budgets=[7, 16], draft_k_native=8, cost_model=cm
            )

        res = analyze_step_aligned_joint_wavefront_shedding(
            steps,
            topo,
            draft_budgets=[1, 4, 7, 8],
            draft_k_native=8,
            cut_loop=0,
            keep_k_by_step=keep_map,
            cost_model=cm,
            draft_overhead_us_per_block=800.0,
            seed=42,
            resamples=50,
        )
        # Verify block-amortized draft rate = 800 / 8 = 100 us/admitted_draft
        self.assertAlmostEqual(res["draft_overhead_us_per_admitted_draft"], 100.0, places=5)
        # Paired k=7 (stage_width=1) vs k=8 (stage_width=2) present!
        p78 = res["paired_k7_vs_k8"]
        self.assertIsNotNone(p78)
        self.assertEqual(p78["stage_width_k7"], 1)
        self.assertEqual(p78["stage_width_k8"], 2)
        # Joint WaveFront + Shedding must have strictly fewer loads than Lockstep!
        b7 = next(b for b in res["by_draft_budget"] if b["draft_budget_k"] == 7)
        self.assertLess(b7["ratios_vs_lockstep"]["wavefront_shed_loads"]["ratio_of_means"], 0.6)
        self.assertLess(b7["ratios_vs_wavefront"]["wavefront_shed_loads"]["ratio_of_means"], 0.8)

    def test_e8_part1_parasitic_fidelity_end_to_end_cpu(self):
        """E8 Part 1: Verify all parasitic variants & shuffled control run cleanly with exact target output."""
        model = _FakeIFMModel("ifm_ouro", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=55)
        engine = FastIFMPhase2Engine(model, "ifm_ouro")
        prompts = [
            {"id": "p0", "domain": "math", "prompt_token_ids": [1, 3, 5, 7]},
            {"id": "p1", "domain": "code", "prompt_token_ids": [2, 4, 6, 8]},
        ]
        res = run_e8_part1_parasitic_fidelity(
            engine,
            prompts,
            draft_k=4,
            draft_loops=2,
            max_new_tokens=8,
            slack_grid=(0, 2),
            seed=42,
            resamples=30,
        )
        self.assertTrue(res["all_variants_exact_target_output"])
        for key in (
            "unconstrained",
            "parasitic_noren_b0",
            "parasitic_noren_b2",
            "parasitic_renorm_b0",
            "parasitic_renorm_b2",
            "shuffled_pool_control_b0",
        ):
            self.assertIn(key, res["variants"])
            self.assertIsNotNone(res["variants"][key]["unique_draft_experts_per_visit"]["mean"])


if __name__ == "__main__":
    unittest.main()
