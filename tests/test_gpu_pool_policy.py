"""No real CUDA imports or queries in these tests."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from loop_spec.comparison import gpu_binding as binding


POLICY=json.loads(Path('configs/comparison/a800_gpu_policy.json').read_text())
GPU=POLICY['pools']['decode'][0]


class PolicyTests(unittest.TestCase):
    def test_task_cannot_train_on_decode_pool(self):
        with self.assertRaises(RuntimeError):binding.validate_task_role({'gpu_role':'decode','comparison_module':'loop_spec.comparison.workloads','comparison':{'task':'loopahead_pilot'}})
        with self.assertRaises(RuntimeError):binding.validate_task_role({'gpu_role':'train','comparison':{'task':'unknown'}})
        with self.assertRaises(RuntimeError):binding.validate_task_role({'comparison_module':'loop_spec.comparison.ifm_baselines','gpu_role':'decode','comparison':{'task':'ifm_author'}})
    def test_disjoint_two_plus_two(self):
        pools=binding.validate_policy(POLICY)
        self.assertEqual(len(set(pools['train']+pools['decode'])),4)

    def test_overlap_and_third_card_fail(self):
        p=copy.deepcopy(POLICY);p['pools']['train'][0]=GPU
        with self.assertRaises(RuntimeError):binding.validate_policy(p)
        p=copy.deepcopy(POLICY);p['pools']['decode'].append('GPU-0a6ad48a-6f99-a1bf-7440-caa802bc066e')
        with self.assertRaises(RuntimeError):binding.validate_policy(p)

    def test_policy_cannot_rotate_across_runs(self):
        with tempfile.TemporaryDirectory() as d:
            h=binding.pin_session_policy(d,POLICY)
            self.assertEqual(h,binding.pin_session_policy(d,POLICY))
            p=copy.deepcopy(POLICY);p['pools']['decode'][0]='GPU-0a6ad48a-6f99-a1bf-7440-caa802bc066e'
            with self.assertRaises(RuntimeError):binding.pin_session_policy(d,p)

    def test_absent_expected_or_mismatched_visibility_fails(self):
        for env in ({},{'CUDA_VISIBLE_DEVICES':GPU},{'CUDA_VISIBLE_DEVICES':'0','LOOP_RESERVED_GPU_UUID':GPU}):
            with patch.dict(os.environ,env,clear=True),self.assertRaises(RuntimeError):
                binding.validate_worker_environment(GPU)

    def test_real_stdlib_grandchild_preserves_both_identifiers(self):
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,LOOP_RESERVED_GPU_UUID=GPU)
        grandchild="import json,os; print(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'],os.environ['LOOP_RESERVED_GPU_UUID']]))"
        child="import subprocess,sys; print(subprocess.check_output([sys.executable,'-c',sys.argv[1]],text=True),end='')"
        result=subprocess.check_output([sys.executable,'-c',child,grandchild],env=env,text=True)
        self.assertEqual(json.loads(result),[GPU,GPU])

    def test_wrong_actual_cuda_uuid_is_rejected(self):
        cuda=SimpleNamespace(device_count=lambda:1,get_device_properties=lambda _:SimpleNamespace(uuid=POLICY['pools']['train'][0]))
        fake=SimpleNamespace(cuda=cuda)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':GPU,'LOOP_RESERVED_GPU_UUID':GPU}),\
             patch.dict(sys.modules,{'torch':fake}),\
             patch('loop_research.gpu_utils.query_gpus',return_value=[SimpleNamespace(uuid=GPU,is_idle=True)]),\
             self.assertRaises(RuntimeError):
            binding.verify_cuda_identity(GPU)


if __name__=='__main__':unittest.main()
