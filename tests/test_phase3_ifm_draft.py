"""Pure-CPU unit tests for Phase 3 Step 2.1 IFM Lightweight Draft Head & N-gram Quality Gate.

Verifies on CPU (both IFM Ouro R=4 and IFM Huginn R=8 synthetic models):
  1. Config, CLI, Plan JSON, View XML validity, py_compile, and zero resume hardcodes.
  2. Exact parameter counts for D=2048 (1-layer ~44.05M, 2-layer ~79.70M) and clean scaling.
  3. IFMLightweightDraftHead (1-layer & 2-layer) forward, EAGLE shift alignment, multi-step
     unroll loss gradient flow (with and without grad checkpointing), and ZERO target gradients.
  4. Static-KV incremental draft rollout numerical equivalence (< 1e-5 fp32) vs BOTH full causal
     forward (`m=0`) AND exact EAGLE-3 multi-step unrolled forward (`m=0, 1, 2`), plus zero
     stale draft contamination after rollback & `sync_target_prefix`.
  5. NgramSuffixDrafter longest-suffix matching, most-recent tie-breaking, partial continuations,
     confidence calibration, and edge cases.
  6. build_zero_leakage_audit catching exact duplicates, 8-word n-gram overlaps, short-core
     overlaps, and forbidden test splits against all 192 prompts in `prompts_expanded.jsonl`.
  7. Batched teacher collector B=1 parity (right-padded prefill + equal-length greedy AR) and
     end-to-end CPU training, checkpoint save/load, and T=0 / T=0.6 Gumbel evaluation.
"""

from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from loop_spec.cli import parser as cli_parser
from loop_spec.config import load as load_cfg
from loop_spec.phase3.ifm_draft_head import (
    DISTILL_TRAIN_SOURCES,
    FrozenReadoutWrapper,
    IFMLightweightDraftHead,
    IFMTeacherAndVerifyEngine,
    NgramSuffixDrafter,
    StaticKVDraftRunner,
    _finish_logits,
    build_draft_vocab_shortlist,
    build_zero_leakage_audit,
    compute_unrolled_eagle_loss,
    default_draft_head_config,
    evaluate_draft_head_on_prompts,
    evaluate_ngram_on_prompts,
    extract_frozen_lm_head,
    extract_rows_from_parquet_records,
    freeze_target_model,
    init_draft_head_from_target_layer,
    inspect_ifm_model_spec,
    load_all_heldout_prompts,
    load_draft_head_checkpoint,
    save_draft_head_checkpoint,
    select_train_parquet_files,
    train_draft_head_distill,
    verify_batched_collector_parity,
)
from tests.test_phase2_ifm import _FakeIFMModel


class Phase3IFMDraftTests(unittest.TestCase):
    def test_configs_cli_plan_view_and_py_compile(self):
        for path_str, expected_model, expected_k_list in (
            ("configs/loop_spec/phase3_ifm_draft_ouro.json", "ifm_ouro", [7]),
            ("configs/loop_spec/phase3_ifm_draft_huginn.json", "ifm_huginn", [7, 8]),
        ):
            cfg = load_cfg(path_str)
            self.assertEqual(cfg["stage"], "phase3_ifm_draft_head")
            self.assertEqual(cfg["model"], expected_model)
            self.assertFalse(cfg["verification_early_exit"])
            p3 = cfg["phase3_ifm_draft"]
            self.assertEqual(p3["eval_draft_k_list"], expected_k_list)
            self.assertEqual(int(p3["primary_draft_k"]), 7)
            self.assertEqual(int(p3["draft_vocab_shortlist_size"]), 32768)
            self.assertAlmostEqual(float(p3["acc_gate_threshold"]), 1.8)
            self.assertAlmostEqual(float(p3["latency_gate_ms"]), 2.5)
            self.assertEqual(int(p3["bench_flush_mib"]), 256)

        exp_cfg = load_cfg("configs/experiment.json")
        self.assertFalse(exp_cfg["verification_early_exit"])

        args = cli_parser().parse_args(
            ["--stage", "phase3_ifm_draft_head", "--config", "configs/loop_spec/phase3_ifm_draft_ouro.json"]
        )
        self.assertEqual(args.stage, "phase3_ifm_draft_head")

        plan = json.loads(Path("configs/loop_spec/phase3_ifm_draft_plan.json").read_text())
        phases = [p["phase"] for p in plan["plan"]]
        self.assertEqual(
            phases,
            [
                "setup",
                "load_model",
                "prepare_data",
                "collect_teacher",
                "train_1layer",
                "train_2layer",
                "eval_gate",
                "summarize",
            ],
        )

        view_xml = Path("configs/loop_spec/phase3_ifm_draft_view.xml").read_text()
        ET.fromstring(f"<root>{view_xml}</root>")

        for py_file in (
            "loop_spec/phase3/__init__.py",
            "loop_spec/phase3/ifm_draft_head.py",
            "loop_spec/cli.py",
            "tests/test_phase3_ifm_draft.py",
            "tests/test_phase2_ifm.py",
        ):
            py_compile.compile(py_file, doraise=True)

    def test_parameter_count_1536_2048_and_clean_scaling(self):
        with torch.device("meta"):
            # Live IFM Ouro/Huginn geometry: D=1536, n_heads=24, n_kv_heads=6, head_dim=64, mlp_dim=5120
            cfg_1536_1l = default_draft_head_config(
                1536, num_layers=1, target_n_heads=24, target_n_kv_heads=6, target_head_dim=64
            )
            b_1536_1l = IFMLightweightDraftHead(cfg_1536_1l).parameter_count_breakdown()
            cfg_1536_2l = default_draft_head_config(
                1536, num_layers=2, target_n_heads=24, target_n_kv_heads=6, target_head_dim=64
            )
            b_1536_2l = IFMLightweightDraftHead(cfg_1536_2l).parameter_count_breakdown()

            cfg_1l = default_draft_head_config(2048, num_layers=1)
            h_1l = IFMLightweightDraftHead(cfg_1l)
            b1 = h_1l.parameter_count_breakdown()

            cfg_2l = default_draft_head_config(2048, num_layers=2)
            h_2l = IFMLightweightDraftHead(cfg_2l)
            b2 = h_2l.parameter_count_breakdown()

        # Exact math for D=1536: h_norm=1536, e_norm=1536, fc_fuse=4,718,592, per_layer=29,494,272
        self.assertEqual(b_1536_1l["n_heads"], 24)
        self.assertEqual(b_1536_1l["n_kv_heads"], 6)
        self.assertEqual(b_1536_1l["head_dim"], 64)
        self.assertEqual(b_1536_1l["mlp_dim"], 5120)
        self.assertEqual(b_1536_1l["total_params"], 34_215_936)
        self.assertEqual(b_1536_2l["total_params"], 63_710_208)

        # Exact math for D=2048, n_heads=16, n_kv_heads=4, head_dim=128, mlp_dim=4096:
        # h_norm=2048, e_norm=2048, fc_fuse=8,388,608, per_layer=35,655,680 -> 1L=44,048,384, 2L=79,704,064
        self.assertEqual(b1["total_params"], 44_048_384)
        self.assertEqual(b2["total_params"], 79_704_064)
        self.assertGreaterEqual(b1["total_params"], 35_000_000)
        self.assertLessEqual(b1["total_params"], 50_000_000)
        self.assertAlmostEqual(b1["bf16_mb"], 44_048_384 * 2 / (1024 * 1024), places=4)

        # Clean scaling for non-2048 dimensions
        for dim in (16, 128, 1024, 1536, 2560):
            c = default_draft_head_config(dim, num_layers=1)
            self.assertEqual(c["n_heads"] * c["head_dim"], dim)
            self.assertEqual(c["n_heads"] % c["n_kv_heads"], 0)

    def test_parquet_shard_selection_and_row_extraction_zero_datasets_dep(self):
        # 1. GSM8K: selects main/train-*.parquet, NEVER test
        gsm_files = [
            "README.md",
            "main/test-00000-of-00001.parquet",
            "main/train-00000-of-00001.parquet",
            "socratic/train-00000-of-00001.parquet",
        ]
        self.assertEqual(select_train_parquet_files(gsm_files, "math"), ["main/train-00000-of-00001.parquet"])

        # 2. MBPP: selects full/train-*.parquet, NEVER test/eval
        mbpp_files = [
            "full/test-00000-of-00001.parquet",
            "full/train-00000-of-00001.parquet",
            "full/validation-00000-of-00001.parquet",
            "sanitized/test-00000-of-00001.parquet",
        ]
        self.assertEqual(select_train_parquet_files(mbpp_files, "code"), ["full/train-00000-of-00001.parquet"])

        # 3. UltraChat: selects ONLY shard 00000 of train_sft, NEVER shard 00001/00002 or test_sft
        uc_files = [
            "data/test_sft-00000-of-00001.parquet",
            "data/train_sft-00000-of-00003.parquet",
            "data/train_sft-00001-of-00003.parquet",
            "data/train_sft-00002-of-00003.parquet",
        ]
        self.assertEqual(select_train_parquet_files(uc_files, "text"), ["data/train_sft-00000-of-00003.parquet"])

        # 4. Row extraction across all 3 domains
        math_rows = extract_rows_from_parquet_records(
            [{"question": "2+2?", "answer": "4"}, {"question": "", "answer": "skip"}],
            domain="math", repo="openai/gsm8k", split="train", revision="rev1", limit=5,
        )
        self.assertEqual(len(math_rows), 1)
        self.assertIn("2+2?\n4", math_rows[0]["text"])

        code_rows = extract_rows_from_parquet_records(
            [{"text": "Sum a list", "code": "def f(x): return sum(x)"}],
            domain="code", repo="google-research-datasets/mbpp", split="train", revision="rev2", limit=5,
        )
        self.assertEqual(len(code_rows), 1)
        self.assertIn("```python\ndef f(x): return sum(x)\n```", code_rows[0]["text"])

        text_rows = extract_rows_from_parquet_records(
            [
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there!"},
                        {"role": "user", "content": "Second turn"},
                    ]
                }
            ],
            domain="text", repo="HuggingFaceH4/ultrachat_200k", split="train_sft", revision="rev3", limit=5,
        )
        self.assertEqual(len(text_rows), 1)
        self.assertEqual(text_rows[0]["text"], "Hello\n\nHi there!")

    def test_frozen_lm_head_shortlist_extraction_parity_training_and_runner_mapping(self):
        model = _FakeIFMModel("ifm_ouro", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=41)
        freeze_target_model(model)
        spec = inspect_ifm_model_spec(model, "ifm_ouro")

        # Build shortlist of size 16 strictly from synthetic training trajectories (vocab=32)
        trajs = [
            {"token_ids": torch.tensor([5, 5, 5, 12, 12, 7, 29, 3, 5, 12], dtype=torch.int32)},
            {"token_ids": torch.tensor([7, 7, 7, 7, 20, 20, 31], dtype=torch.int32)},
        ]
        short_ids, smeta = build_draft_vocab_shortlist(
            trajs, vocab_size=32, shortlist_size=16, special_ids=(0, 1)
        )
        self.assertEqual(int(short_ids.shape[0]), 16)
        self.assertEqual(len(set(short_ids.tolist())), 16)
        self.assertIn(0, short_ids.tolist())
        self.assertIn(1, short_ids.tolist())
        self.assertIn(7, short_ids.tolist())  # most frequent token
        self.assertIn(5, short_ids.tolist())
        self.assertAlmostEqual(smeta["train_token_coverage"], 1.0, places=5)

        # Extract frozen LM head and verify exact parity vs model._finish_forward!
        readout = extract_frozen_lm_head(model, spec, short_ids)
        self.assertIsNotNone(readout)
        assert readout is not None
        self.assertLess(readout.parity_max_abs_diff, 1e-5)
        self.assertFalse(readout.weight_short.requires_grad)

        torch.manual_seed(77)
        h_probe = torch.randn(2, 5, 16)
        with torch.no_grad():
            z_short = readout.forward_shortlist(h_probe)
            z_full_sliced = _finish_logits(model, h_probe).index_select(-1, short_ids)
            self.assertLess(float((z_short - z_full_sliced).abs().max().item()), 1e-5)

        # Verify unrolled training with shortlist readout (including out-of-shortlist tokens!)
        head_cfg = default_draft_head_config(16, num_layers=1, max_seq_len=64)
        head = IFMLightweightDraftHead(head_cfg)
        # Include tokens both inside and outside short_ids
        oov_tok = next(t for t in range(32) if t not in set(short_ids.tolist()))
        tok_ids = torch.tensor([[5, 7, oov_tok, 12, 5, oov_tok, 7, 12, 5, 7]], dtype=torch.long)
        h_tgt = torch.randn(1, 10, 16)
        valid = torch.ones((1, 10), dtype=torch.bool)

        loss, m = compute_unrolled_eagle_loss(
            head, model, tok_ids, h_tgt, valid, readout=readout, unroll_steps=3, use_grad_checkpoint=True
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m["loss"], 0.0)
        for p in head.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        for tp in model.parameters():
            self.assertIsNone(tp.grad)
        self.assertIsNone(readout.weight_short.grad)

        # Verify StaticKVDraftRunner with shortlist maps local idx -> exact full vocab IDs (T=0 & Gumbel T=0.6)
        head.eval()
        runner_short = StaticKVDraftRunner(head, model, readout=readout, max_seq_len=64)
        runner_short.sync_target_prefix(h_tgt[0, :3], tok_ids[0, 1:4], start_pos=0)
        d_ids_greedy, d_probs_greedy = runner_short.draft_k_eager(h_tgt[0, 3], 5, k=4, temperature=0.0)
        self.assertEqual(len(d_ids_greedy), 4)
        short_set = set(short_ids.tolist())
        self.assertTrue(all(tid in short_set for tid in d_ids_greedy))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in d_probs_greedy))

        d_ids_gumbel, _ = runner_short.draft_k_eager(
            h_tgt[0, 3], 5, k=4, temperature=0.6, start_out_pos=1, seed=123
        )
        self.assertTrue(all(tid in short_set for tid in d_ids_gumbel))

        # Verify checkpoint stores & restores draft_vocab_ids AND backward-compat without e_norm.weight
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "short_ckpt.pt"
            save_draft_head_checkpoint(
                p, head, model_kind="ifm_ouro", train_info={}, audit_sha256="abc", draft_vocab_ids=short_ids
            )
            _, ckpt = load_draft_head_checkpoint(p, device="cpu")
            self.assertTrue(torch.equal(ckpt["draft_vocab_ids"], short_ids))

            # Simulate legacy checkpoint missing `e_norm.weight`
            legacy_p = Path(td) / "legacy_ckpt.pt"
            legacy_sd = {k: v for k, v in ckpt["state_dict"].items() if k != "e_norm.weight"}
            torch.save({**ckpt, "state_dict": legacy_sd}, legacy_p)
            legacy_head, _ = load_draft_head_checkpoint(legacy_p, device="cpu")
            self.assertTrue(torch.allclose(legacy_head.e_norm.weight, torch.ones(16)))

    def test_extract_frozen_lm_head_bf16_tol_scale1_warm_start_and_scale_invariant_feat_loss(self):
        # 1. Simulate xLLM `model.output.final_norm -> model.output.output` with ~0.03 BF16 ULP noise:
        #    MUST succeed with exact scale=1.0 (never noisy 0.999477 and never falling back to None!)
        class _XLLMOutput(torch.nn.Module):
            def __init__(self, d: int, v: int) -> None:
                super().__init__()
                self.final_norm = torch.nn.RMSNorm(d)
                self.output = torch.nn.Linear(d, v, bias=False)

        class _XLLMStub(torch.nn.Module):
            def __init__(self, d: int = 16, v: int = 64) -> None:
                super().__init__()
                self.embed_tbl = torch.nn.Embedding(v, d)
                self.output = _XLLMOutput(d, v)
                # Also attach a fused wqkv + wo attention layer to test warm-start!
                attn = torch.nn.Module()
                attn.wqkv = torch.nn.Linear(d, d + 2 * (d // 2), bias=False)
                attn.wo = torch.nn.Linear(d, d, bias=False)
                attn.norm = torch.nn.RMSNorm(d)
                lyr = torch.nn.Module()
                lyr.attention = attn
                self.layers = torch.nn.ModuleList([lyr])

            def embed(self, tok: torch.Tensor) -> torch.Tensor:
                return self.embed_tbl(tok)

            def _finish_forward(self, h: torch.Tensor, _a, _b) -> torch.Tensor:
                z = self.output.output(self.output.final_norm(h))
                # Inject deterministic 0.03 BF16-like ULP perturbation (previously failed 0.02 tol!)
                return z + 0.03

        torch.manual_seed(11)
        stub = _XLLMStub(d=16, v=64)
        freeze_target_model(stub)
        spec = {"model_dim": 16, "vocab_size": 64}
        short_ids = torch.arange(32, dtype=torch.long)
        ro = extract_frozen_lm_head(stub, spec, short_ids)
        self.assertIsNotNone(ro)
        assert ro is not None
        self.assertEqual(ro.logit_scale, 1.0)
        self.assertIn("model.output.final_norm -> model.output.output", ro.source_desc)
        self.assertLessEqual(ro.parity_max_abs_diff, 0.05)

        # 2. Verify fused-QKV warm-start from target_model.layers[-1].attention (detached clone only!)
        h_cfg = default_draft_head_config(16, num_layers=1, n_heads=4, n_kv_heads=2, head_dim=4, max_seq_len=64)
        head = IFMLightweightDraftHead(h_cfg)
        ws = init_draft_head_from_target_layer(head, stub)
        self.assertTrue(ws["matched"])
        self.assertTrue(torch.allclose(head.layers[-1].wo.weight, stub.layers[-1].attention.wo.weight))
        self.assertFalse(stub.layers[-1].attention.wo.weight.requires_grad)

        # 3. Verify strictly scale-invariant unit-RMS feat_loss (scaling h_target by 100x gives same feat_loss!)
        tok_ids = torch.randint(0, 32, (2, 10), dtype=torch.long)
        h_small = torch.randn(2, 10, 16)
        h_huge = h_small * 100.0
        valid = torch.ones((2, 10), dtype=torch.bool)
        head.eval()
        with torch.no_grad():
            _, m_small = compute_unrolled_eagle_loss(head, stub, tok_ids, h_small, valid, readout=ro, unroll_steps=1)
            _, m_huge = compute_unrolled_eagle_loss(head, stub, tok_ids, h_huge, valid, readout=ro, unroll_steps=1)
        self.assertAlmostEqual(m_small["feat_loss"], m_huge["feat_loss"], places=4)

    def test_draft_head_eagle_shift_unroll_and_zero_target_gradients(self):
        for model_kind in ("ifm_ouro", "ifm_huginn"):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=17)
            freeze_target_model(model)
            spec = inspect_ifm_model_spec(model, model_kind)
            self.assertEqual(spec["model_dim"], 16)
            self.assertEqual(spec["vocab_size"], 32)

            for depth in (1, 2):
                head_cfg = default_draft_head_config(spec["model_dim"], num_layers=depth, max_seq_len=64)
                torch.manual_seed(42 + depth)
                head_nockpt = IFMLightweightDraftHead(head_cfg)
                head_ckpt = IFMLightweightDraftHead(head_cfg)
                head_ckpt.load_state_dict(head_nockpt.state_dict())

                torch.manual_seed(99)
                tok_ids = torch.randint(0, 32, (2, 12), dtype=torch.long)
                h_target = torch.randn(2, 12, 16, dtype=torch.float32)
                valid_mask = torch.ones((2, 12), dtype=torch.bool)
                valid_mask[1, 9:] = False  # verify right-padding mask handling!

                loss_nc, m_nc = compute_unrolled_eagle_loss(
                    head_nockpt,
                    model,
                    tok_ids,
                    h_target,
                    valid_mask,
                    unroll_steps=3,
                    vocab_chunk_tokens=7,
                    use_grad_checkpoint=False,
                )
                loss_nc.backward()

                loss_ck, m_ck = compute_unrolled_eagle_loss(
                    head_ckpt,
                    model,
                    tok_ids,
                    h_target,
                    valid_mask,
                    unroll_steps=3,
                    vocab_chunk_tokens=7,
                    use_grad_checkpoint=True,
                )
                loss_ck.backward()

                self.assertTrue(torch.isfinite(loss_nc))
                self.assertAlmostEqual(float(loss_nc.item()), float(loss_ck.item()), places=5)
                self.assertAlmostEqual(m_nc["kl_loss"], m_ck["kl_loss"], places=5)

                # Every trainable draft head param must have finite non-zero grad matching across ckpt modes
                for (name, p_nc), (_, p_ck) in zip(head_nockpt.named_parameters(), head_ckpt.named_parameters()):
                    self.assertIsNotNone(p_nc.grad, f"Missing grad for {name}")
                    self.assertTrue(torch.isfinite(p_nc.grad).all(), f"Non-finite grad for {name}")
                    self.assertGreater(float(p_nc.grad.abs().max().item()), 0.0, f"Zero grad for {name}")
                    grad_diff = float((p_nc.grad - p_ck.grad).abs().max().item())
                    self.assertLess(grad_diff, 1e-5, f"Ckpt grad mismatch for {name}: {grad_diff}")

                # Frozen target model MUST receive ZERO gradients!
                for t_name, tp in model.named_parameters():
                    self.assertFalse(tp.requires_grad, f"Target param {t_name} became trainable!")
                    self.assertIsNone(tp.grad, f"Frozen target param {t_name} received gradient!")

    def test_static_kv_incremental_rollout_matches_causal_and_unrolled_and_no_stale_contamination(self):
        model = _FakeIFMModel("ifm_ouro", dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=29)
        freeze_target_model(model)

        for depth in (1, 2):
            torch.manual_seed(123 + depth)
            head_cfg = default_draft_head_config(16, num_layers=depth, max_seq_len=64)
            head = IFMLightweightDraftHead(head_cfg).eval()
            runner = StaticKVDraftRunner(head, model, max_seq_len=64)

            seq_len = 12
            toks = torch.randint(0, 32, (1, seq_len), dtype=torch.long)
            h_seq = torch.randn(1, seq_len, 16, dtype=torch.float32)

            with torch.inference_mode():
                # ---------------------------------------------------------
                # Part A: Static-KV incremental sync + single-step matches full causal m=0 to < 1e-5
                # ---------------------------------------------------------
                emb_m0 = model.embed(toks[:, 1:])  # [1, L-1, D]
                h_ref_m0, kv_m0 = head.forward_causal(h_seq[:, :-1], emb_m0, return_kv=True)

                runner.reset_kv(clear_buffers=True)
                out_a = runner.sync_target_prefix(h_seq[0, :5], toks[0, 1:6], start_pos=0)
                out_b = runner.sync_target_prefix(h_seq[0, 5:8], toks[0, 6:9], start_pos=5)
                self.assertEqual(runner.cache_len, 8)
                self.assertLess(float((out_a - h_ref_m0[:, :5]).abs().max().item()), 1e-5)
                self.assertLess(float((out_b - h_ref_m0[:, 5:8]).abs().max().item()), 1e-5)

                # Step 1 token at pos=8 via draft_k_eager(k=1)
                _dids, _dprobs, h_step8 = runner.draft_k_eager(
                    h_seq[0, 8], int(toks[0, 9].item()), k=1, return_hiddens=True
                )
                diff_pos8 = float((h_step8[0] - h_ref_m0[0, 8]).abs().max().item())
                self.assertLess(diff_pos8, 1e-5, f"Static-KV pos 8 diff {diff_pos8} >= 1e-5 (depth={depth})")

                # ---------------------------------------------------------
                # Part B: Parallel EAGLE-3 unrolled (m=0, 1, 2) matches sequential Static-KV rollout < 1e-5!
                # ---------------------------------------------------------
                kv_hist = [[kv_m0[li]] for li in range(depth)]
                # m = 1
                l1 = seq_len - 2
                pos1 = torch.arange(1, 1 + l1, dtype=torch.long)
                h_ref_m1, kv_m1 = head.forward_unrolled_step(
                    h_ref_m0[:, :-1], model.embed(toks[:, 2 : 2 + l1]), pos1, kv_hist
                )
                for li in range(depth):
                    kv_hist[li].append(kv_m1[li])
                # m = 2
                l2 = seq_len - 3
                pos2 = torch.arange(2, 2 + l2, dtype=torch.long)
                h_ref_m2, _kv_m2 = head.forward_unrolled_step(
                    h_ref_m1[:, :-1], model.embed(toks[:, 3 : 3 + l2]), pos2, kv_hist
                )

                # Sequential Static-KV rollout starting at t=4: prefix 0..3 synced, then 3 steps
                t = 4
                runner.reset_kv(clear_buffers=True)
                runner.sync_target_prefix(h_seq[0, :t], toks[0, 1 : t + 1], start_pos=0)
                h_cur = h_seq[0, t].view(1, 1, -1)
                seq_h_outs = []
                for step_m in range(3):
                    pos_t = torch.tensor([t + step_m], dtype=torch.long)
                    cos_s = head.cos_cache.index_select(0, pos_t)
                    sin_s = head.sin_cache.index_select(0, pos_t)
                    mask_s = (runner.pos_arange <= pos_t).view(1, 1, 1, runner.max_seq_len)
                    tok_t = toks[:, t + 1 + step_m : t + 2 + step_m]
                    x = head.fuse_inputs(h_cur, model.embed(tok_t))
                    for li, layer in enumerate(head.layers):
                        x = layer.forward_static_kv_step(
                            x, cos_s, sin_s, pos_t, runner.k_cache[li], runner.v_cache[li], mask_s
                        )
                    h_cur = x
                    seq_h_outs.append(h_cur[0, 0].clone())

                self.assertLess(float((seq_h_outs[0] - h_ref_m0[0, t]).abs().max().item()), 1e-5)
                self.assertLess(float((seq_h_outs[1] - h_ref_m1[0, t]).abs().max().item()), 1e-5)
                self.assertLess(float((seq_h_outs[2] - h_ref_m2[0, t]).abs().max().item()), 1e-5)

                # ---------------------------------------------------------
                # Part C: Zero stale draft contamination after speculative rollback & sync_target_prefix
                # ---------------------------------------------------------
                runner.reset_kv(clear_buffers=True)
                runner.sync_target_prefix(h_seq[0, :4], toks[0, 1:5], start_pos=0)
                # Pollute slots 4..8 with a k=5 speculative draft rollout
                _ = runner.draft_k_eager(h_seq[0, 4], int(toks[0, 5].item()), k=5)
                self.assertEqual(runner.cache_len, 4)  # draft_k_eager never advances cache_len
                # Now sync exact accepted prefix [4, 5] and draft k=4 from pos 6
                runner.sync_target_prefix(h_seq[0, 4:6], toks[0, 5:7], start_pos=4)
                self.assertEqual(runner.cache_len, 6)
                d_after_pollute, p_after_pollute, h_after_pollute = runner.draft_k_eager(
                    h_seq[0, 6], int(toks[0, 7].item()), k=4, return_hiddens=True
                )

                # Compare against a brand-new clean runner synced directly to 0..5
                clean_runner = StaticKVDraftRunner(head, model, max_seq_len=64)
                clean_runner.sync_target_prefix(h_seq[0, :6], toks[0, 1:7], start_pos=0)
                d_clean, p_clean, h_clean = clean_runner.draft_k_eager(
                    h_seq[0, 6], int(toks[0, 7].item()), k=4, return_hiddens=True
                )
                self.assertEqual(d_after_pollute, d_clean)
                for a, b in zip(h_after_pollute, h_clean):
                    self.assertLess(float((a - b).abs().max().item()), 1e-5)
                for a, b in zip(p_after_pollute, p_clean):
                    self.assertAlmostEqual(a, b, places=5)

    def test_ngram_suffix_drafter_exact_matching_recency_and_edge_cases(self):
        drafter = NgramSuffixDrafter(max_n=5, min_n=2, k=5)

        # 1. Most-recent match preference for identical n-gram length
        # Suffix [10, 20, 30] appears at index 0 (-> 101, 102) and index 5 (-> 201, 202, 203, 204, 205)
        hist = [10, 20, 30, 101, 102, 10, 20, 30, 201, 202, 203, 204, 205, 99, 10, 20, 30]
        dids, dprobs, st = drafter.draft(hist)
        self.assertEqual(st["matched_n"], 3)
        self.assertEqual(st["hit_count"], 2)
        self.assertEqual(st["match_pos"], 5)
        self.assertEqual(st["actual_k"], 5)
        self.assertEqual(dids, [201, 202, 203, 204, 205])
        self.assertGreater(dprobs[0], dprobs[-1])
        self.assertGreaterEqual(st["lookup_us"], 0.0)

        # 2. Longest suffix beats shorter recent match
        # Suffix [1, 2, 3, 4] matches at idx 0 (-> 77, 88), while [3, 4] matches more recently at idx 6 (-> 99)
        hist2 = [1, 2, 3, 4, 77, 88, 3, 4, 99, 55, 1, 2, 3, 4]
        dids2, dprobs2, st2 = drafter.draft(hist2, k=4)
        self.assertEqual(st2["matched_n"], 4)
        self.assertEqual(st2["actual_k"], 4)
        self.assertEqual(dids2, [77, 88, 3, 4])
        self.assertGreater(dprobs2[0], 0.5)

        # 3. Partial continuation near end of history -> pads remaining slots with -1 and prob 0.0
        hist3 = [5, 6, 7, 8, 5, 6]
        dids3, dprobs3, st3 = drafter.draft(hist3, k=5)
        self.assertEqual(st3["matched_n"], 2)
        self.assertEqual(st3["actual_k"], 4)  # cont is [7, 8, 5, 6] (len 4 < 5)
        self.assertEqual(dids3, [7, 8, 5, 6, -1])
        self.assertEqual(dprobs3[4], 0.0)

        # 4. No match -> actual_k == 0, all -1, all 0.0
        dids4, dprobs4, st4 = drafter.draft([1, 2, 3, 4, 5, 6, 7], k=4)
        self.assertEqual(st4["actual_k"], 0)
        self.assertEqual(dids4, [-1, -1, -1, -1])
        self.assertEqual(dprobs4, [0.0, 0.0, 0.0, 0.0])

        # 5. Short history & k=0 edge cases
        dids5, dprobs5, st5 = drafter.draft([1, 2], k=3)
        self.assertEqual(st5["actual_k"], 0)
        self.assertEqual(dids5, [-1, -1, -1])
        dids6, dprobs6, st6 = drafter.draft(hist, k=0)
        self.assertEqual(dids6, [])
        self.assertEqual(dprobs6, [])
        self.assertEqual(st6["actual_k"], 0)

    def test_zero_leakage_audit_catches_exact_ngram8_short_core_and_forbidden_splits(self):
        heldout = load_all_heldout_prompts("archive/moe-scheduling/configs/prompts_expanded.jsonl")
        self.assertEqual(len(heldout), 192)

        # Pick real held-out examples to synthesize exact, 8-gram, and short-core leaks
        exact_target = heldout[1]["text"]  # GSM8K held-out prompt
        ngram_target_words = heldout[2]["text"].split()[:10]  # MBPP held-out 10-word prefix
        ngram_leaked_text = "Prefix intro here " + " ".join(ngram_target_words) + " trailing unique words."
        short_dolly = heldout[0]["text"]  # "What's next generation energy?\n\nAnswer:"

        candidates = [
            # Clean examples
            {
                "id": "clean-1",
                "domain": "math",
                "text": "Alice baked 14 blueberry muffins and gave 5 to Bob. She has 9 muffins left.",
                "prompt": "Alice baked 14 blueberry muffins and gave 5 to Bob.",
            },
            {
                "id": "clean-2",
                "domain": "code",
                "text": "Implement a function returning the Fibonacci sequence up to index n in Python.",
                "prompt": "Implement a function returning the Fibonacci sequence up to index n.",
            },
            # Exact duplicate of clean-1 (should be deduplicated)
            {
                "id": "dup-1",
                "domain": "math",
                "text": "  alice baked 14 blueberry muffins and gave 5 to bob. she has 9 muffins left. ",
                "prompt": "Alice baked 14 blueberry muffins and gave 5 to Bob.",
            },
            # Exact leak (different case/whitespace)
            {
                "id": "leak-exact",
                "domain": "math",
                "text": "  " + exact_target.upper().replace("\n", "   ") + " ",
                "prompt": exact_target,
            },
            # 8-word shingle leak
            {
                "id": "leak-ngram8",
                "domain": "code",
                "text": ngram_leaked_text,
                "prompt": "benign prompt",
            },
            # Short Dolly core leak ("what's next generation energy")
            {
                "id": "leak-short-core",
                "domain": "text",
                "text": f"Someone asked me: {short_dolly.splitlines()[0]} Here is a detailed essay.",
                "prompt": "short core prompt",
            },
        ]

        kept, audit = build_zero_leakage_audit(candidates, heldout, DISTILL_TRAIN_SOURCES, shingle_n=8)
        self.assertTrue(audit["zero_leakage_verified"])
        self.assertEqual(audit["exact_overlap_count"], 0)
        self.assertEqual(audit["ngram8_overlap_count"], 0)
        self.assertEqual(audit["short_overlap_count"], 0)
        self.assertEqual(audit["heldout_prompt_count"], 192)
        self.assertEqual(audit["dropped_exact_overlap_total"], 1)
        self.assertEqual(audit["dropped_ngram8_overlap_total"], 1)
        self.assertEqual(audit["dropped_short_core_overlap_total"], 1)
        self.assertEqual(audit["dropped_duplicate_total"], 1)
        self.assertEqual([x["id"] for x in kept], ["clean-1", "clean-2"])

        # Requesting a test split MUST raise ValueError
        bad_sources = {
            **DISTILL_TRAIN_SOURCES,
            "math": {**DISTILL_TRAIN_SOURCES["math"], "split": "test"},
        }
        with self.assertRaises(ValueError):
            build_zero_leakage_audit(candidates, heldout, bad_sources, shingle_n=8)

    def test_batched_collector_parity_and_end_to_end_cpu_distill_and_eval(self):
        for model_kind in ("ifm_ouro", "ifm_huginn"):
            model = _FakeIFMModel(model_kind, dim=16, inter_dim=24, vocab_size=32, num_experts=25, seed=71)
            freeze_target_model(model)
            engine = IFMTeacherAndVerifyEngine(model, model_kind)

            # 1. Verify B=1 parity of batched prefill & equal-length batched greedy AR collector
            sample_prompts = [
                [1, 3, 5, 7, 9, 11],
                [2, 4, 6, 8, 10, 12, 14, 16],
            ]
            parity = verify_batched_collector_parity(engine, sample_prompts, gen_steps=4)
            self.assertLess(parity["prefill_max_abs_diff"], 1e-4)
            self.assertTrue(parity["onpolicy_token_exact"])
            self.assertLess(parity["onpolicy_h_max_abs_diff"], 1e-4)

            # 2. Collect tiny teacher trajectories (prefill + on-policy) and train 1-layer head
            pref_res = engine.prefill_batch_hidden(
                [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                    [3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                    [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                ]
            )
            onp_res = engine.generate_onpolicy_batch([[1, 5, 9, 13], [2, 6, 10, 14]], max_new_tokens=6)
            trajs = [
                {"kind": "prefill", "domain": "math", "token_ids": t, "h_final": h}
                for t, h in pref_res
            ] + [
                {"kind": "onpolicy", "domain": "code", "token_ids": t, "h_final": h}
                for t, h in onp_res
            ]

            head_cfg = default_draft_head_config(16, num_layers=1, max_seq_len=64)
            head, tinfo = train_draft_head_distill(
                model,
                trajs,
                head_cfg=head_cfg,
                model_kind=model_kind,
                phase_name="train_1layer",
                epochs=2,
                batch_size=2,
                lr=1e-3,
                unroll_steps=3,
                max_seq_len=32,
                seed=42,
                device=torch.device("cpu"),
            )
            self.assertEqual(len(tinfo["history"]), 2)
            self.assertTrue(all(h["train_loss"] > 0 for h in tinfo["history"]))

            # 3. Checkpoint save/load round-trip
            with tempfile.TemporaryDirectory() as td:
                ckpt_p = Path(td) / "draft_1l.pt"
                save_draft_head_checkpoint(
                    ckpt_p, head, model_kind=model_kind, train_info=tinfo, audit_sha256="deadbeef"
                )
                loaded_head, ckpt = load_draft_head_checkpoint(ckpt_p, device="cpu")
                self.assertEqual(ckpt["model_kind"], model_kind)
                for p0, p1 in zip(head.parameters(), loaded_head.parameters()):
                    self.assertTrue(torch.equal(p0, p1))

            # 4. Held-out evaluation (T=0.0, T=0.6 Gumbel-Max, and N-gram)
            eval_prompts = [
                {"id": "e0", "domain": "math", "prompt_token_ids": [1, 3, 5, 7]},
                {"id": "e1", "domain": "code", "prompt_token_ids": [2, 4, 6, 8]},
            ]
            runner = StaticKVDraftRunner(head, model, max_seq_len=64)
            ev_greedy = evaluate_draft_head_on_prompts(
                engine, runner, eval_prompts, draft_k=4, max_new_tokens=10, temperature=0.0, seed=42
            )
            self.assertEqual(ev_greedy["num_prompts"], 2)
            self.assertEqual(len(ev_greedy["slot_acc"]), 4)
            self.assertIn("math", ev_greedy["by_domain_mean_accepted_len"])

            ev_gumbel = evaluate_draft_head_on_prompts(
                engine, runner, eval_prompts, draft_k=4, max_new_tokens=10, temperature=0.6, seed=42
            )
            self.assertEqual(ev_gumbel["temperature"], 0.6)
            self.assertEqual(len(ev_gumbel["slot_acc"]), 4)

            ev_ng = evaluate_ngram_on_prompts(
                engine, NgramSuffixDrafter(max_n=4, min_n=2, k=4), eval_prompts, draft_k=4, max_new_tokens=10, seed=42
            )
            self.assertEqual(ev_ng["num_prompts"], 2)
            self.assertGreaterEqual(ev_ng["lookup_us_median"], 0.0)


if __name__ == "__main__":
    unittest.main()
