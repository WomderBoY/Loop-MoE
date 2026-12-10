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


THREE_POLICY=json.loads(Path('configs/comparison/a800_gpu_policy.json').read_text())
SINGLE_POLICY={'max_total_gpus':1,'pools':{'decode':['GPU-73cc6c34-532d-c8ce-60c6-412657ca5487'],'train':[]}}
POLICY={'max_total_gpus':4,'pools':{'decode':['GPU-42cf5cdc-d5cd-d8ed-acf4-1b1c991a07db','GPU-a0aee7b2-87c3-d548-a04b-32f8cf9fdf54'],'train':['GPU-4d43a6de-6dfe-a35f-a240-0c1a823347ad','GPU-73cc6c34-532d-c8ce-60c6-412657ca5487']}}
GPU=POLICY['pools']['decode'][0]


class PolicyTests(unittest.TestCase):
    def test_three_idle_cards_are_the_only_allowed_decoding_pool(self):
        self.assertEqual(binding.validate_policy(THREE_POLICY),THREE_POLICY['pools'])
        for change in ('occupied_card','train','fourth_card'):
            p=copy.deepcopy(THREE_POLICY)
            if change=='occupied_card':p['pools']['decode'][0]=GPU
            if change=='train':p['pools']['train']=[GPU]
            if change=='fourth_card':p['pools']['decode'].append(GPU)
            with self.subTest(change=change),self.assertRaises(RuntimeError):binding.validate_policy(p)

    def test_gpu4_only_policy_disables_training_and_other_cards(self):
        self.assertEqual(binding.validate_policy(SINGLE_POLICY),SINGLE_POLICY['pools'])
        for change in ('other_card','train','two_cards'):
            p=copy.deepcopy(SINGLE_POLICY)
            if change=='other_card':p['pools']['decode']=[GPU]
            if change=='train':p['pools']['train']=[GPU]
            if change=='two_cards':p['pools']['decode'].append(GPU)
            with self.subTest(change=change),self.assertRaises(RuntimeError):binding.validate_policy(p)

    def test_policy_transition_requires_drained_gpu_leases(self):
        import fcntl
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);leases=root/'leases';leases.mkdir()
            old=binding.pin_session_policy(root,POLICY)
            with (leases/'gpu_4.lock').open('a+') as fp:
                fcntl.flock(fp.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    binding.repin_drained_session_policy(root,SINGLE_POLICY,old,leases)
                self.assertEqual((root/'locks/comparison_gpu_policy.lock').read_text().strip(),old)
            with self.assertRaises(RuntimeError):
                binding.repin_drained_session_policy(root,SINGLE_POLICY,'stale',leases)
            audit=binding.repin_drained_session_policy(root,SINGLE_POLICY,old,leases)
            self.assertEqual(audit['policy_sha256'],binding.pin_session_policy(root,SINGLE_POLICY))
            with self.assertRaises(RuntimeError):binding.pin_session_policy(root,POLICY)

    def test_reduced_scope_rejects_training_ifm_and_dspark_before_reservation(self):
        cfg={'model':'inkling','gpu_role':'decode','comparison_module':'loop_spec.comparison.inkling_gate',
             'comparison':{'task':'inkling_gate','modes':['ar','ours_fine7']}}
        for variant in ('train','ifm','dspark'):
            job=copy.deepcopy(cfg)
            if variant=='train':job.update(gpu_role='train',comparison_module='loop_spec.comparison.workloads',comparison={'task':'loopahead_pilot'})
            if variant=='ifm':job['model']='ifm_ouro'
            if variant=='dspark':job['comparison']['modes'].append('dspark_k7')
            with patch('pathlib.Path.read_text',return_value=json.dumps(SINGLE_POLICY)),\
                 patch('loop_spec.preflight.reserve_gpu') as reserve, self.assertRaises(RuntimeError):
                with binding.reserve_pool_gpu(job):pass
            reserve.assert_not_called()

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
