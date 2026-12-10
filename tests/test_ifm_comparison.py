"""CPU synthetic correctness tests; no checkpoint loading or local inference."""
import unittest
import os
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace
import torch

from loop_spec.comparison.ifm_baselines import (
    first_divergence, fixed_prefix_diagnostic, generate_current, rowwise_linear,
    ComparisonIFMBackend, generate_matched, generate_author, _import_author,
    localize_q_dependence, balanced_requests,
)
from loop_spec.phase3.ifm_cuda_graph_engine import StaticKVIFMEngine
from loop_spec.phase3.ifm_draft_head import StaticKVDraftRunner
from tests.test_phase2_ifm import _FakeIFMModel


class _Draft:
    def __init__(self):
        self.cache_len = 0
    def reset_kv(self):
        self.cache_len = 0
    def draft_k_cudagraph(self, hidden, anchor, k):
        return [(anchor + i + 3) % 32 for i in range(k)], [0.2] * k
    draft_k_eager = draft_k_cudagraph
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

    def test_incremental_shallow_reuse_fork_and_commit(self):
        for kind in ("ifm_ouro","ifm_huginn"):
            engine=self.engine(kind)
            backend=ComparisonIFMBackend(engine)
            backend.prefill([1,2,3,4])
            self.assertEqual(backend.prompt_r1_hidden.shape,(4,8))
            root=backend.prelude(5,4)
            backend.advance([root],1)
            before=root.hidden.clone()
            backend.readout([root])
            self.assertTrue(torch.equal(before,root.hidden),"shallow coda mutated recurrence")
            backend.advance([root],backend.recurrences-1)
            root_logits=backend.readout([root])[0].clone()
            left=backend.prelude(6,5,root)
            right=backend.prelude(23,5,root)
            backend.advance([left,right],backend.recurrences)
            left_logits,right_logits=backend.readout([left,right])
            # Reenter left after right contaminated global scratch rows.
            left_again=backend.readout([left])[0]
            self.assertTrue(torch.allclose(left_logits,left_again,atol=1e-6))
            engine.prefill_with_hidden([1,2,3,4])
            direct=engine.forward_static_eager([5,6])["logits"]
            self.assertTrue(torch.allclose(root_logits,direct[0],atol=1e-5))
            self.assertTrue(torch.allclose(left_logits,direct[1],atol=1e-5))
            # Restore backend prefill then commit before creating next token.
            backend.prefill([1,2,3,4])
            root=backend.prelude(5,4)
            backend.advance([root],backend.recurrences)
            backend.readout([root]);backend.commit_through(root)
            self.assertEqual(backend.stable_len,5)
            self.assertFalse(root.kv)
            nxt=backend.prelude(6,5,root)
            backend.advance([nxt],backend.recurrences)
            got=backend.readout([nxt])[0]
            self.assertTrue(torch.allclose(got,direct[1],atol=1e-5))

    def test_same_sparse_backend_ar_lockstep_and_shed(self):
        for kind in ("ifm_ouro","ifm_huginn"):
            backend=ComparisonIFMBackend(self.engine(kind))
            ar=generate_matched(backend,[1,2,3,4],max_new_tokens=13)
            for qb in (None,1,2,3,4,8):
                got=generate_matched(backend,[1,2,3,4],method="lockstep" if qb is None else "current",
                    draft_k=7,max_new_tokens=13,draft_runner=_Draft(),force_q_b=qb)
                self.assertEqual(ar["tokens"],got["tokens"])

    def test_localization_isolates_equal_input_and_restores_hooks(self):
        engine=self.engine("ifm_ouro")
        linear=torch.nn.functional.linear
        report=localize_q_dependence(engine,list(range(1,17)),q_max=8)
        self.assertIs(linear,torch.nn.functional.linear)
        for comparison in report["comparisons"].values():
            self.assertEqual(len(comparison["visits"]),engine.num_visits)
        self.assertTrue(report["equal_input_linear_interventions"]["monolithic_qmax"]["calls"])
        rows=[{"id":str(i),"domain":domain} for domain in ("math","code","text") for i in range(3)]
        self.assertEqual([r["domain"] for r in balanced_requests(rows,6)],["math","code","text"]*2)

    def test_lazy_capture_preserves_live_prefix_even_on_exception_without_cuda(self):
        self.assertFalse(torch.cuda.is_initialized())
        # Exercise the actual capture method, replacing only the CUDA lifecycle
        # with stdlib mocks. Allocations and KV writes use real CPU tensors.
        for fail in (False,True):
            runner=object.__new__(StaticKVDraftRunner)
            runner.device=SimpleNamespace(type="cuda")
            runner.dtype=torch.float32
            runner.head=SimpleNamespace(model_dim=2)
            runner.max_seq_len=64
            runner.cache_len=40
            runner._graphs={}
            runner.k_cache=torch.arange(128,dtype=torch.float32).reshape(1,1,1,64,2)
            runner.v_cache=runner.k_cache.clone()+1000
            before_k=runner.k_cache.clone(); before_v=runner.v_cache.clone()
            calls=[]
            def body(h,t,p,k,*outputs):
                start=int(p[0])
                runner.k_cache[:,:,:,start:start+k].fill_(-9)
                runner.v_cache[:,:,:,start:start+k].fill_(-7)
                calls.append(start)
                if fail: raise RuntimeError("synthetic warmup failure")
            runner._run_k_steps_static_graph_body=body
            originals={name:getattr(torch,name) for name in ("zeros","ones","tensor")}
            def allocation(name):
                def allocate(*args,**kwargs):
                    kwargs.pop("device",None)
                    return originals[name](*args,**kwargs)
                return allocate
            stream=Mock()
            with ExitStack() as stack:
                for name in originals:
                    stack.enter_context(patch.object(torch,name,allocation(name)))
                stack.enter_context(patch.object(torch.cuda,"Stream",return_value=stream))
                stack.enter_context(patch.object(torch.cuda,"current_stream",return_value=stream))
                stack.enter_context(patch.object(torch.cuda,"stream",return_value=nullcontext()))
                stack.enter_context(patch.object(torch.cuda,"synchronize"))
                stack.enter_context(patch.object(torch.cuda,"CUDAGraph",return_value=object()))
                stack.enter_context(patch.object(torch.cuda,"graph",return_value=nullcontext()))
                if fail:
                    with self.assertRaisesRegex(RuntimeError,"synthetic warmup"):
                        runner.capture_draft_graph(3,warmup=1)
                    self.assertNotIn(3,runner._graphs)
                else:
                    runner.capture_draft_graph(3,warmup=1)
                    self.assertIn(3,runner._graphs)
            self.assertTrue(calls)
            self.assertTrue(torch.equal(runner.k_cache,before_k))
            self.assertTrue(torch.equal(runner.v_cache,before_v))
            self.assertEqual(runner.cache_len,40)
            self.assertFalse(torch.cuda.is_initialized())

    @unittest.skipUnless(os.environ.get("IFM_AUTHOR_TEST_ROOT"),"set IFM_AUTHOR_TEST_ROOT to copied pinned control sources")
    def test_unmodified_author_schedulers(self):
        root=Path(os.environ.get("IFM_AUTHOR_TEST_ROOT",""))
        # Only Git metadata lookup is bypassed for these read-only copied files;
        # production always verifies the pinned repository HEAD.
        with patch("loop_spec.comparison.ifm_baselines.load_author",_import_author):
            for kind in ("ifm_ouro","ifm_huginn"):
                backend=ComparisonIFMBackend(self.engine(kind))
                ar=generate_matched(backend,[1,2,3,4],max_new_tokens=17)
                for method in ("wavefront","loopspec"):
                    for depth in (1,2):
                        second=2 if method=="loopspec" and depth==1 else None
                        got=generate_author(backend,[1,2,3,4],method=method,author_root=root/method,
                            max_new_tokens=17,draft_depth=depth,second_step=second)
                        self.assertEqual(ar["tokens"],got["tokens"],(kind,method,depth))
                        eos=generate_author(backend,[1,2,3,4],method=method,author_root=root/method,
                            max_new_tokens=17,draft_depth=depth,second_step=second,eos_ids=[ar["tokens"][0]])
                        self.assertEqual(eos["tokens"],[ar["tokens"][0]])


if __name__ == "__main__":
    unittest.main()
