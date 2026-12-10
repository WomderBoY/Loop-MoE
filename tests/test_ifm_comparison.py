"""CPU synthetic correctness tests; no checkpoint loading or local inference."""
import unittest
import torch

from loop_spec.comparison.ifm_baselines import (
    first_divergence, fixed_prefix_diagnostic, generate_current, rowwise_linear,
)
from loop_spec.phase3.ifm_cuda_graph_engine import StaticKVIFMEngine
from tests.test_phase2_ifm import _FakeIFMModel


class _Draft:
    def __init__(self):
        self.cache_len = 0
    def reset_kv(self):
        self.cache_len = 0
    def draft_k_cudagraph(self, hidden, anchor, k):
        return [(anchor + i + 3) % 32 for i in range(k)], [0.2] * k
    def sync_target_prefix(self, hidden, tokens, start_pos):
        assert hidden.shape[0] == len(tokens)
        assert start_pos == self.cache_len
        self.cache_len += len(tokens)


class IFMComparisonTests(unittest.TestCase):
    def engine(self, kind):
        model = _FakeIFMModel(kind,dim=8,inter_dim=12,vocab_size=32,num_experts=25,seed=11)
        return StaticKVIFMEngine(model,kind,static_kv_max_len=64,max_q_capture=8)

    def test_length_divergence_and_zero_budget(self):
        self.assertEqual(first_divergence([1,2],[1])["index"],1)
        self.assertFalse(first_divergence([1],[1,2])["exact"])
        engine=self.engine("ifm_ouro")
        self.assertEqual(generate_current(engine,[1,2],max_new_tokens=0)["tokens"],[])

    def test_fixed_teacher_and_rollback_all_buckets(self):
        for kind in ("ifm_ouro","ifm_huginn"):
            result=fixed_prefix_diagnostic(self.engine(kind),list(range(1,17)),q_values=[1,2,3,4,6,8],cut_loops=[1,2])
            self.assertTrue(result["full_prefix_vs_block"]["top1_exact"])
            for row in result["by_q"].values():
                self.assertTrue(row["q_vs_serial"]["top1_exact"])
                self.assertEqual(row["rollback_vs_clean"]["max_abs"],0)
                for split in row["splits"].values():
                    self.assertTrue(split["top1_exact"])

    def test_generation_crop_eos_and_dynamic_tail(self):
        for kind in ("ifm_ouro","ifm_huginn"):
            engine=self.engine(kind)
            ar=generate_current(engine,[1,2,3,4],max_new_tokens=13)
            for qb in (None,1,2,3,4,6,8):
                got=generate_current(engine,[1,2,3,4],method="lockstep" if qb is None else "current",
                    draft_k=7,max_new_tokens=13,draft_runner=_Draft(),force_q_b=qb)
                self.assertEqual(ar["tokens"],got["tokens"])
                self.assertEqual(got["decode_tokens"],12)
            eos=ar["tokens"][0]
            stopped=generate_current(engine,[1,2,3,4],max_new_tokens=13,eos_ids=[eos])
            self.assertEqual(stopped["tokens"],[eos])
            self.assertEqual(stopped["decode_tokens"],0)

    def test_linear_intervention_restores_function(self):
        original=torch.nn.functional.linear
        with rowwise_linear(True):
            self.assertIsNot(original,torch.nn.functional.linear)
            x=torch.randn(2,3,4); w=torch.randn(5,4)
            self.assertTrue(torch.allclose(original(x,w),torch.nn.functional.linear(x,w),atol=1e-6))
        self.assertIs(original,torch.nn.functional.linear)


if __name__ == "__main__":
    unittest.main()
