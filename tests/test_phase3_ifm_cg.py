"""Pure-CPU unit tests for Phase 3 Step 2.2 IFM Static-KV Bucketed CUDA Graph Engine & WaveFront.

Verifies on CPU (both IFM Ouro R=4 and IFM Huginn R=8 synthetic models):
  1. Config, CLI, Plan JSON, View XML validity, and py_compile.
  2. StaticKVIFMEngine exact parity vs dynamic-KV FastIFMPhase2Engine (`q=1` & `q=8`),
     Huginn recurrent-state determinism check, and O(1) KV rollback zero contamination.
  3. Two-Stage `Stage A + Stage B (q_B)` exact numerical parity vs monolithic `Lockstep (q_A)`
     across ALL `q_B` buckets (`(1, 2, 3, 4, 6, 8)` for Ouro/Huginn k=7; `(1, 2, 3, 4, 6, 8, 9)`
     for Huginn k=8, across both `cut_loop=1` and `cut_loop=2`).
  4. IFMInGraphLoopProbe Bayes-TPOT bucket decisions, decontaminated training on `calib`,
     and `select_cost_scale_on_calib`.
  5. GPU-side stateless Position-Fixed Gumbel-Max exact bit-for-bit coupling between full vocab
     and shortlist, Gumbel(0, 1) statistical moments, and `q_B` invariance.
  6. StaticKVWaveFrontEngine (unpruned & +Shedding, Ouro sw=2, Huginn k=7 sw=1 & k=8 sw=2) and
     end-to-end Dual Losslessness (100.0% exact token parity across AR, Lockstep, Lockstep+Shed,
     WaveFront, WaveFront+Shed, N-gram Lockstep, N-gram+Shed at T=0.0 & Gumbel T=0.6!).
"""

from __future__ import annotations

import json
import py_compile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from loop_spec.cli import parser as cli_parser
from loop_spec.config import load as load_cfg
from loop_spec.phase3.ifm_cuda_graph_engine import (
    IFMInGraphLoopProbe,
    StaticKVIFMEngine,
    StaticKVWaveFrontEngine,
    compute_token_parity_ledger,
    draft_k_gpu_gumbel,
    gpu_position_fixed_gumbel_sample,
    run_mode_on_prompts,
    select_cost_scale_on_calib,
    stateless_gumbel_for_token_ids,
    train_in_graph_loop_probe,
)
from loop_spec.phase3.ifm_draft_head import (
    IFMLightweightDraftHead,
    NgramSuffixDrafter,
    StaticKVDraftRunner,
    build_draft_vocab_shortlist,
    default_draft_head_config,
    extract_frozen_lm_head,
    freeze_target_model,
    inspect_ifm_model_spec,
)
from loop_spec.phase3.triton_static_kv_kernels import (
    pytorch_rms_norm_lastdim,
    triton_rms_norm_lastdim,
    triton_static_kv_causal_gqa,
    verify_triton_static_kv_gqa_parity,
)
from tests.test_phase2_ifm import _FakeIFMModel


class Phase3IFMCudaGraphTests(unittest.TestCase):
    def test_configs_cli_plan_view_and_py_compile(self):
        for path_str, expected_model, expected_k_list, expected_cuts in (
            ("configs/loop_spec/phase3_ifm_cg_ouro.json", "ifm_ouro", [7], [1]),
            ("configs/loop_spec/phase3_ifm_cg_huginn.json", "ifm_huginn", [7, 8], [1, 2]),
        ):
            cfg = load_cfg(path_str)
            self.assertEqual(cfg["stage"], "phase3_ifm_cudagraph")
            self.assertEqual(cfg["model"], expected_model)
            self.assertFalse(cfg["verification_early_exit"])
            p3 = cfg["phase3_ifm_cg"]
            self.assertEqual(p3["eval_draft_k_list"], expected_k_list)
            self.assertEqual(p3["cut_loops"], expected_cuts)
            self.assertEqual(int(p3["primary_draft_k"]), 7)
            self.assertAlmostEqual(float(p3["gumbel_temperature"]), 0.6)

        exp_cfg = load_cfg("configs/experiment.json")
        self.assertEqual(exp_cfg["stage"], "phase3_ifm_cudagraph")
        self.assertIn(exp_cfg["model"], ("ifm_ouro", "ifm_huginn"))
        self.assertFalse(exp_cfg["verification_early_exit"])

        args = cli_parser().parse_args(
            ["--stage", "phase3_ifm_cudagraph", "--config", "configs/loop_spec/phase3_ifm_cg_ouro.json"]
        )
        self.assertEqual(args.stage, "phase3_ifm_cudagraph")

        plan = json.loads(Path("configs/loop_spec/phase3_ifm_cg_plan.json").read_text())
        phases = [p["phase"] for p in plan["plan"]]
        self.assertEqual(
            phases,
            [
                "setup",
                "load_model",
                "calibrate_probes",
                "capture_graphs",
                "eval_greedy",
                "eval_gumbel",
                "summarize",
            ],
        )

        view_xml = Path("configs/loop_spec/phase3_ifm_cg_view.xml").read_text()
        ET.fromstring(f"<root>{view_xml}</root>")

        for py_file in (
            "loop_spec/phase3/triton_static_kv_kernels.py",
            "loop_spec/phase3/ifm_cuda_graph_engine.py",
            "loop_spec/phase3/ifm_draft_head.py",
            "loop_spec/cli.py",
            "tests/test_phase3_ifm_cg.py",
        ):
            py_compile.compile(py_file, doraise=True)

    def test_static_kv_engine_parity_and_o1_rollback_ouro_and_huginn(self):
        for model_kind in ("ifm_ouro", "ifm_huginn"):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=19)
            freeze_target_model(model)
            engine = StaticKVIFMEngine(model, model_kind, static_kv_max_len=64, max_q_capture=9)

            parity = engine.verify_static_kv_parity()
            self.assertTrue(parity["passed"], f"Static-KV parity failed on {model_kind}: {parity}")
            self.assertLess(parity["q1_max_abs_diff"], 1e-4)
            self.assertLess(parity["q8_max_abs_diff"], 1e-4)
            if model_kind == "ifm_huginn":
                hc = parity["huginn_recurrent_init_check"]
                self.assertEqual(hc["repeat_max_diff"], 0.0)
                self.assertEqual(hc["q1_vs_q8_slot0_max_diff"], 0.0)

            # Explicit O(1) rollback zero-contamination test
            engine.reset_static_kv(clear_buffers=True)
            engine.prefill_with_hidden([1, 2, 3, 4])
            # Pollute slots 4..9 with rejected draft tokens
            _ = engine.forward_static_eager([20, 21, 22, 23, 24, 25])
            self.assertEqual(engine.cache_len, 10)
            # O(1) rollback to 4, then feed true tokens [5, 6, 7]
            engine.rollback_kv(4)
            got_logits, got_h = engine.run_monolithic([5, 6, 7])

            clean = StaticKVIFMEngine(model, model_kind, static_kv_max_len=64, max_q_capture=9)
            clean.prefill_with_hidden([1, 2, 3, 4])
            ref_logits, ref_h = clean.run_monolithic([5, 6, 7])

            self.assertLess(float((got_logits - ref_logits).abs().max().item()), 1e-5)
            self.assertLess(float((got_h - ref_h).abs().max().item()), 1e-5)

    def test_two_stage_parity_all_q_b_buckets_ouro_and_huginn(self):
        cases = [
            ("ifm_ouro", 8, 1, (1, 2, 3, 4, 6, 8)),
            ("ifm_huginn", 8, 1, (1, 2, 3, 4, 6, 8)),
            ("ifm_huginn", 8, 2, (1, 2, 3, 4, 6, 8)),
            ("ifm_huginn", 9, 2, (1, 2, 3, 4, 6, 8, 9)),
        ]
        for model_kind, q_a, cut_loop, buckets in cases:
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=23)
            freeze_target_model(model)
            engine = StaticKVIFMEngine(model, model_kind, static_kv_max_len=64, max_q_capture=9)
            res = engine.verify_two_stage_parity(q_a=q_a, cut_loop=cut_loop, q_b_buckets=buckets)
            self.assertTrue(res["passed"], f"Two-stage parity failed for {model_kind} q_a={q_a} loop={cut_loop}")
            for q_b in buckets:
                b_res = res["by_q_b"][str(q_b)]
                self.assertTrue(b_res["top1_eq"])
                self.assertLess(b_res["logits_max_abs_diff"], 1e-4)

    def test_in_graph_loop_probe_bayes_tpot_and_decontaminated_calib_training(self):
        # 1. Verify Bayes-TPOT bucket decisions under extreme & moderate survival profiles
        probe = IFMInGraphLoopProbe(
            hidden_dim=16, q_b_buckets=(1, 2, 3, 4, 6, 8), draft_k=7, bottleneck_dim=8
        )
        probe.set_bucket_costs(
            draft_cost_ms=1.5,
            stage_a_cost_ms=7.0,
            stage_b_ms_by_q_b={1: 12.0, 2: 14.0, 3: 16.0, 4: 18.0, 6: 21.0, 8: 24.0},
            cost_scale=1.0,
        )
        h_dummy = torch.randn(1, 8, 16)
        dp_dummy = torch.full((7,), 0.5)
        out_qb = torch.zeros((1,), dtype=torch.int32)

        with torch.no_grad():
            for p in probe.parameters():
                p.zero_()
            # Very low survival (logit = -5 -> p ~ 0.0067) -> MUST pick q_B = 1!
            probe.head.bias.fill_(-5.0)
            probe.decide_q_b_in_graph(h_dummy, dp_dummy, out_qb)
            self.assertEqual(int(out_qb[0].item()), 1)

            # Very high survival (logit = +5 -> p ~ 0.993) -> MUST pick q_B = 8!
            probe.head.bias.fill_(5.0)
            probe.decide_q_b_in_graph(h_dummy, dp_dummy, out_qb)
            self.assertEqual(int(out_qb[0].item()), 8)

            # Moderate survival (logit = +0.5 -> p ~ 0.62) -> picks intermediate bucket in {2, 3, 4, 6}!
            probe.head.bias.fill_(0.5)
            probe.decide_q_b_in_graph(h_dummy, dp_dummy, out_qb)
            self.assertIn(int(out_qb[0].item()), (2, 3, 4, 6))

        # 2. Decontaminated training strictly on valid prefix slots 1..min(k, acc+1)
        rng = np.random.default_rng(77)
        calib_steps = []
        for req_i in range(20):
            for st_i in range(4):
                k_cur = 7
                acc_len = int(rng.integers(0, 5))
                h = rng.normal(0.0, 0.15, size=(1 + k_cur, 16)).astype(np.float32)
                h[0, :4] = 1.0
                for j in range(1, k_cur + 1):
                    if j <= acc_len:
                        h[j, :4] = 1.0
                    elif j == acc_len + 1:
                        h[j, :4] = -1.0  # first rejected flips sign
                    else:
                        h[j, :4] = h[j - 1, :4]  # adversarial contaminated descendant!
                calib_steps.append(
                    {
                        "request_id": f"cal-{req_i}",
                        "domain": "math",
                        "step_idx": st_i,
                        "draft_k": k_cur,
                        "accepted_len": acc_len,
                        "draft_probs": [0.5] * k_cur,
                        "h_by_cut_loop": {1: h.astype(np.float16)},
                    }
                )

        trained_probe, rep = train_in_graph_loop_probe(
            calib_steps,
            hidden_dim=16,
            draft_k=7,
            q_b_buckets=(1, 2, 3, 4, 6, 8),
            cut_loop=1,
            device=torch.device("cpu"),
            epochs=25,
            seed=42,
        )
        self.assertFalse(rep["degenerate_fallback"])
        self.assertGreater(rep["excluded_contaminated_slots"], 0)
        self.assertGreater(rep["calib_val_auroc"], 0.90)

        trained_probe.set_bucket_costs(
            draft_cost_ms=1.5,
            stage_a_cost_ms=7.0,
            stage_b_ms_by_q_b={1: 12.0, 2: 14.0, 3: 16.0, 4: 18.0, 6: 21.0, 8: 24.0},
        )
        best_cs, grid_rows = select_cost_scale_on_calib(
            trained_probe, calib_steps, cut_loop=1, cost_scale_grid=(0.85, 1.0, 1.25)
        )
        self.assertIn(best_cs, (0.85, 1.0, 1.25))
        self.assertEqual(len(grid_rows), 3)

    def test_gpu_position_fixed_gumbel_invariance_and_shortlist_coupling(self):
        v_full = 50_000
        full_ids = torch.arange(v_full, dtype=torch.long)
        g_full = stateless_gumbel_for_token_ids(full_ids, out_pos=17, seed=20261205)

        # Statistical Gumbel(0, 1) moment check: E[G] = gamma ~ 0.5772, std(G) = pi/sqrt(6) ~ 1.2825
        self.assertAlmostEqual(float(g_full.mean().item()), 0.5772, delta=0.03)
        self.assertAlmostEqual(float(g_full.std().item()), 1.2825, delta=0.03)

        # Bit-for-bit coupling between full vocab and arbitrary shortlist subset!
        short_ids = torch.tensor([0, 7, 42, 1234, 9999, 49999], dtype=torch.long)
        g_short = stateless_gumbel_for_token_ids(short_ids, out_pos=17, seed=20261205)
        self.assertEqual(float((g_short - g_full[short_ids]).abs().max().item()), 0.0)

        # Sample equivalence: full vocab logits with -inf outside shortlist == shortlist sampling!
        torch.manual_seed(7)
        logits_short = torch.randn(len(short_ids))
        logits_full = torch.full((v_full,), -1e9)
        logits_full[short_ids] = logits_short
        tok_full = gpu_position_fixed_gumbel_sample(logits_full, out_pos=17, temperature=0.6, seed=20261205)
        tok_short = gpu_position_fixed_gumbel_sample(
            logits_short, out_pos=17, temperature=0.6, seed=20261205, vocab_ids=short_ids
        )
        self.assertEqual(tok_full, tok_short)

        # Verify `draft_k_gpu_gumbel` works cleanly with shortlist readout
        model = _FakeIFMModel("ifm_ouro", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=31)
        freeze_target_model(model)
        spec = inspect_ifm_model_spec(model, "ifm_ouro")
        s_ids, _ = build_draft_vocab_shortlist(
            [{"token_ids": torch.arange(16, dtype=torch.int32)}], vocab_size=32, shortlist_size=16
        )
        ro = extract_frozen_lm_head(model, spec, s_ids)
        head = IFMLightweightDraftHead(default_draft_head_config(16, num_layers=1, max_seq_len=64)).eval()
        runner = StaticKVDraftRunner(head, model, readout=ro, max_seq_len=64)
        d_ids, d_probs = draft_k_gpu_gumbel(
            runner, torch.randn(16), 3, k=5, temperature=0.6, start_out_pos=1, seed=42
        )
        self.assertEqual(len(d_ids), 5)
        self.assertTrue(all(t in set(s_ids.tolist()) for t in d_ids))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in d_probs))

    def test_wavefront_and_end_to_end_dual_losslessness_ouro_and_huginn(self):
        for model_kind, k_list in (("ifm_ouro", [7]), ("ifm_huginn", [7, 8])):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=53)
            freeze_target_model(model)
            engine = StaticKVIFMEngine(model, model_kind, static_kv_max_len=64, max_q_capture=9)
            wf_engine = StaticKVWaveFrontEngine(engine)

            head = IFMLightweightDraftHead(default_draft_head_config(16, num_layers=1, max_seq_len=64)).eval()
            draft_runner = StaticKVDraftRunner(head, model, max_seq_len=64)
            ngram_drafter = NgramSuffixDrafter(max_n=4, min_n=2, k=7)

            prompts = [
                {"id": "p0", "domain": "math", "prompt_token_ids": [1, 5, 9, 13, 1, 5, 9]},
                {"id": "p1", "domain": "code", "prompt_token_ids": [2, 6, 10, 14, 2, 6, 10]},
            ]

            ar_g = run_mode_on_prompts(engine, prompts, mode="ar_cg", max_new_tokens=12, temperature=0.0, seed=99)
            ar_gum = run_mode_on_prompts(engine, prompts, mode="ar_cg", max_new_tokens=12, temperature=0.6, seed=99)

            for k_val in k_list:
                q_b_buckets = (1, 2, 3, 4, 6, 8) if k_val == 7 else (1, 2, 3, 4, 6, 8, 9)
                # Aggressive probe that genuinely sheds (chooses q_B = 2 or 3!) so physical truncation is exercised
                probe = IFMInGraphLoopProbe(16, q_b_buckets=q_b_buckets, draft_k=k_val, bottleneck_dim=8)
                with torch.no_grad():
                    for p in probe.parameters():
                        p.zero_()
                    probe.head.bias.fill_(-0.2)  # p ~ 0.45 -> triggers real shedding (q_B < q_A)!
                probe.set_bucket_costs(
                    draft_cost_ms=1.0,
                    stage_a_cost_ms=5.0,
                    stage_b_ms_by_q_b={q: 10.0 + 3.0 * q for q in q_b_buckets},
                )

                ls_g = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_lockstep", draft_k=k_val, max_new_tokens=12,
                    temperature=0.0, seed=99, draft_runner=draft_runner,
                )
                sh_g = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_lockstep_shed", draft_k=k_val, max_new_tokens=12,
                    temperature=0.0, seed=99, draft_runner=draft_runner, cut_loop=1, probe=probe,
                )
                wf_g = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_wavefront", draft_k=k_val, max_new_tokens=12,
                    temperature=0.0, seed=99, draft_runner=draft_runner, wf_engine=wf_engine,
                )
                wfs_g = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_wavefront_shed", draft_k=k_val, max_new_tokens=12,
                    temperature=0.0, seed=99, draft_runner=draft_runner, wf_engine=wf_engine,
                    cut_loop=1, probe=probe, shed_tau=0.5,
                )

                # Confirm shedding actually chose smaller buckets!
                self.assertTrue(
                    any(int(q_str) < k_val + 1 for q_str in sh_g["bucket_hist"].keys()),
                    f"Shedding did not trigger smaller q_B on {model_kind} k={k_val}: {sh_g['bucket_hist']}",
                )
                # 100.0% exact token parity across ALL greedy modes!
                for name, res in (("ls", ls_g), ("sh", sh_g), ("wf", wf_g), ("wfs", wfs_g)):
                    led = compute_token_parity_ledger(res["tokens_by_request"], ar_g["tokens_by_request"])
                    self.assertAlmostEqual(
                        led["exact_request_rate"], 1.0,
                        msg=f"Greedy parity mismatch in {model_kind} k={k_val} mode={name}: {led}",
                    )
                    led_ls = compute_token_parity_ledger(res["tokens_by_request"], ls_g["tokens_by_request"])
                    self.assertAlmostEqual(led_ls["exact_request_rate"], 1.0)

                # T=0.6 GPU Position-Fixed Gumbel-Max 100.0% exact parity!
                ls_gum = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_lockstep", draft_k=k_val, max_new_tokens=12,
                    temperature=0.6, seed=99, draft_runner=draft_runner,
                )
                sh_gum = run_mode_on_prompts(
                    engine, prompts, mode="draft_head_lockstep_shed", draft_k=k_val, max_new_tokens=12,
                    temperature=0.6, seed=99, draft_runner=draft_runner, cut_loop=1, probe=probe,
                )
                self.assertAlmostEqual(
                    compute_token_parity_ledger(ls_gum["tokens_by_request"], ar_gum["tokens_by_request"])["exact_request_rate"],
                    1.0,
                )
                self.assertAlmostEqual(
                    compute_token_parity_ledger(sh_gum["tokens_by_request"], ls_gum["tokens_by_request"])["exact_request_rate"],
                    1.0,
                )

            # N-gram Lockstep & N-gram Lockstep+Shed 100.0% exact parity!
            ng_probe = IFMInGraphLoopProbe(16, q_b_buckets=(1, 2, 3, 4, 6, 8), draft_k=7, bottleneck_dim=8)
            ng_ls = run_mode_on_prompts(
                engine, prompts, mode="ngram_lockstep", draft_k=7, max_new_tokens=12,
                temperature=0.0, seed=99, ngram_drafter=ngram_drafter,
            )
            ng_sh = run_mode_on_prompts(
                engine, prompts, mode="ngram_lockstep_shed", draft_k=7, max_new_tokens=12,
                temperature=0.0, seed=99, ngram_drafter=ngram_drafter, cut_loop=1, probe=ng_probe,
            )
            self.assertAlmostEqual(
                compute_token_parity_ledger(ng_ls["tokens_by_request"], ar_g["tokens_by_request"])["exact_request_rate"],
                1.0,
            )
            self.assertAlmostEqual(
                compute_token_parity_ledger(ng_sh["tokens_by_request"], ng_ls["tokens_by_request"])["exact_request_rate"],
                1.0,
            )

    def test_fused_prepare_fast_inference_parity_and_checkpoint_compat(self):
        """Verify zero-retraining `prepare_fast_inference()` matches unfused DraftDecoderLayer to <1e-3 (BF16) / <1e-5 (FP32)."""
        torch.manual_seed(31)

        for num_layers in (1, 2):
            cfg = default_draft_head_config(
                32, num_layers=num_layers, n_heads=8, n_kv_heads=2, head_dim=4, mlp_dim=64, max_seq_len=64
            )
            for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
                model_d = _FakeIFMModel("ifm_ouro", dim=32, inter_dim=48, vocab_size=64, num_experts=25, seed=31).to(
                    dtype=dtype
                )
                freeze_target_model(model_d)
                head_ref = IFMLightweightDraftHead(cfg).to(dtype=dtype).eval()
                orig_keys = set(head_ref.state_dict().keys())
                orig_params = head_ref.parameter_count_breakdown()["total_params"]

                head_fused = IFMLightweightDraftHead(cfg).to(dtype=dtype)
                head_fused.load_state_dict(head_ref.state_dict())
                head_fused.prepare_fast_inference()
                self.assertTrue(head_fused.is_fast_inference_enabled)
                # Non-persistent buffers must NOT pollute state_dict or parameter counts!
                self.assertEqual(set(head_fused.state_dict().keys()), orig_keys)
                self.assertEqual(head_fused.parameter_count_breakdown()["total_params"], orig_params)

                h_pref = torch.randn((1, 6, 32), dtype=dtype)
                tok_pref = torch.randint(0, 64, (1, 6), dtype=torch.long)
                h_cur = torch.randn((1, 1, 32), dtype=dtype)

                with torch.inference_mode():
                    y_ref = head_ref.forward_causal(h_pref, model_d.embed(tok_pref).to(dtype))
                    y_fused = head_fused.forward_causal(h_pref, model_d.embed(tok_pref).to(dtype))
                diff_causal = float((y_ref.float() - y_fused.float()).abs().max().item())
                self.assertLess(diff_causal, 1e-3 if dtype == torch.bfloat16 else tol, f"Causal fused mismatch (L={num_layers}, {dtype}): {diff_causal}")

                r_ref = StaticKVDraftRunner(
                    head_ref, model_d, max_seq_len=64, dtype=dtype, device=torch.device("cpu"), enable_fast_inference=False
                )
                r_fused = StaticKVDraftRunner(
                    head_fused, model_d, max_seq_len=64, dtype=dtype, device=torch.device("cpu"), enable_fast_inference=True
                )
                r_ref.sync_target_prefix(h_pref, tok_pref, start_pos=0)
                r_fused.sync_target_prefix(h_pref, tok_pref, start_pos=0)
                ids_ref, probs_ref, hs_ref = r_ref.draft_k_eager(h_cur, 7, k=5, return_hiddens=True)
                ids_fused, probs_fused, hs_fused = r_fused.draft_k_eager(h_cur, 7, k=5, return_hiddens=True)
                h_max_diff = max(
                    float((a.float() - b.float()).abs().max().item()) for a, b in zip(hs_ref, hs_fused)
                )
                self.assertLess(h_max_diff, tol, f"Static-KV fused rollout mismatch (L={num_layers}, {dtype}): {h_max_diff}")
                if dtype == torch.float32:
                    self.assertEqual(ids_ref, ids_fused)
                    for pa, pb in zip(probs_ref, probs_fused):
                        self.assertAlmostEqual(pa, pb, places=4)

    def test_static_kv_causal_gqa_and_rms_norm_cpu_fallback_parity(self):
        """Verify CPU fallback parity of `triton_static_kv_causal_gqa` (standard & strided BQH) and `triton_rms_norm_lastdim`."""
        res_fp32 = verify_triton_static_kv_gqa_parity("cpu", torch.float32)
        self.assertTrue(res_fp32["passed"])
        self.assertLess(res_fp32["max_abs_diff"], 1e-5)

        res_bf16 = verify_triton_static_kv_gqa_parity("cpu", torch.bfloat16)
        self.assertTrue(res_bf16["passed"])
        self.assertLess(res_bf16["max_abs_diff"], 2e-2)

        # Direct manual matmul causal GQA check (n_heads=24, n_kv_heads=6, head_dim=64, seq_len=137)
        torch.manual_seed(77)
        n_heads, n_kv, max_s, d = 24, 6, 256, 64
        q_bqh = torch.randn((1, 8, n_heads, d), dtype=torch.float32)
        k_cache = torch.randn((1, n_kv, max_s, d), dtype=torch.float32)
        v_cache = torch.randn((1, n_kv, max_s, d), dtype=torch.float32)
        pos_ids = torch.arange(130, 138, dtype=torch.long)

        # Independent manual reference with explicit GQA repeat_interleave & causal mask
        gqa = n_heads // n_kv
        k_rep = k_cache.repeat_interleave(gqa, dim=1)  # [1, 24, 256, 64]
        v_rep = v_cache.repeat_interleave(gqa, dim=1)
        qt = q_bqh.transpose(1, 2)
        scores = torch.matmul(qt, k_rep.transpose(-2, -1)) / (d ** 0.5)
        k_idx = torch.arange(max_s, dtype=torch.long).view(1, 1, 1, max_s)
        mask = k_idx <= pos_ids.view(1, 1, 8, 1)
        scores = scores.masked_fill(~mask, float("-inf"))
        manual_ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep)

        out_std = triton_static_kv_causal_gqa(qt, k_cache, v_cache, pos_ids)
        self.assertLess(float((out_std - manual_ref).abs().max().item()), 1e-5)

        out_bqh = torch.empty((1, 8, n_heads, d), dtype=torch.float32)
        triton_static_kv_causal_gqa(qt, k_cache, v_cache, pos_ids, out=out_bqh.transpose(1, 2))
        self.assertTrue(out_bqh.is_contiguous())
        self.assertLess(float((out_bqh.transpose(1, 2) - manual_ref).abs().max().item()), 1e-5)

        # Direct RMSNorm parity check
        x = torch.randn((3, 1536), dtype=torch.float32)
        w = torch.randn((1536,), dtype=torch.float32)
        rn = triton_rms_norm_lastdim(x, w, eps=1e-6)
        rn_ref = pytorch_rms_norm_lastdim(x, w, eps=1e-6)
        self.assertLess(float((rn - rn_ref).abs().max().item()), 1e-6)

    def test_huginn_position_dependent_recurrent_state_table_exact_parity(self):
        """Verify Huginn `huginn_state_init='normal'` position-hashed init is bit-exact via static table."""
        model = _FakeIFMModel("ifm_huginn", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=29).eval()
        model.huginn_state_init = "normal"

        def _pos_hashed_init(input_embeds: torch.Tensor, cache_len: int = 0) -> torch.Tensor:
            b, s, d = input_embeds.shape
            dims = torch.arange(d, device=input_embeds.device, dtype=torch.float32).view(1, 1, d)
            pos = torch.arange(cache_len, cache_len + s, device=input_embeds.device, dtype=torch.float32).view(1, s, 1)
            st = torch.sin(0.013579 * dims + 0.021713 * pos + 0.123457) * (0.25)
            return st.expand(b, s, d).to(dtype=input_embeds.dtype).contiguous()

        model.initialize_recurrent_state = _pos_hashed_init  # type: ignore[method-assign]
        eng = StaticKVIFMEngine(model, "ifm_huginn", static_kv_max_len=128)
        self.assertIsNotNone(eng.huginn_init_state_table)
        res = eng.verify_static_kv_parity()
        self.assertTrue(res["passed"])
        self.assertTrue(res["huginn_recurrent_init_check"]["pos_table_enabled"])
        self.assertGreater(res["huginn_recurrent_init_check"]["cachelen_max_diff"], 0.01)
        self.assertEqual(res["huginn_recurrent_init_check"]["table_vs_native_cachelen16_max_diff"], 0.0)
        self.assertLess(res["q1_max_abs_diff"], 1e-4)
        self.assertLess(res["q8_max_abs_diff"], 1e-4)


if __name__ == "__main__":
    unittest.main()
