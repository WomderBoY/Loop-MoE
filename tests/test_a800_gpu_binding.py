"""Regression for lost CUDA binding. Stdlib only; never imports CUDA libraries."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_spec.comparison import launch


GPU_UUID='GPU-73cc6c34-532d-c8ce-60c6-412657ca5487'
GPU={'index':4,'uuid':GPU_UUID,'name':'test-only','vram_mib':81920}


class BindingTests(unittest.TestCase):
    def test_reserved_uuid_replaces_inherited_all_or_wrong_devices(self):
        for inherited in ('','0','0,1,2', 'GPU-1c1808a1-63e5-34a4-6831-9c3a1c0008af'):
            with self.subTest(inherited=inherited),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':inherited}):
                env=launch.reserved_child_environment(GPU,Path('/env/bin/python'),'ifm')
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],GPU_UUID)
                self.assertEqual(env['CUDA_DEVICE_ORDER'],'PCI_BUS_ID')

    def test_actual_stdlib_child_sees_only_reserved_uuid(self):
        env=launch.reserved_child_environment(GPU,Path(sys.executable),'ifm')
        code="import json,os,sys; print(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], 'torch' in sys.modules]))"
        value=json.loads(subprocess.check_output([sys.executable,'-c',code],env=env,text=True))
        self.assertEqual(value,[GPU_UUID,False])

    def test_ambiguous_or_missing_uuid_is_rejected(self):
        for bad in ('0','0,1','GPU-bad',GPU_UUID+',0'):
            with self.subTest(uuid=bad),self.assertRaises(RuntimeError):
                launch.reserved_child_environment({'uuid':bad},Path('/env/bin/python'),'ifm')

    def test_changed_binding_or_new_occupant_is_rejected(self):
        with self.assertRaises(RuntimeError):
            launch.require_idle_binding(GPU,{'CUDA_VISIBLE_DEVICES':'0'})
        with patch('loop_research.gpu_utils.query_gpus',return_value=[SimpleNamespace(uuid=GPU_UUID,is_idle=False)]):
            with self.assertRaises(RuntimeError):
                launch.require_idle_binding(GPU,{'CUDA_VISIBLE_DEVICES':GPU_UUID})

    def run_launcher(self, *, busy=False):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); python=root/'envs/ifm/bin/python'
            python.parent.mkdir(parents=True);python.touch()
            cfg=root/'config.json';cfg.write_text(json.dumps({'model':'ifm_ouro','gpu_role':'decode',
                'comparison_module':'loop_spec.comparison.workloads','comparison':{'task':'ifm_gate'}}))
            out=root/'out'
            @contextmanager
            def reserve(_):
                # Reproduce the old regression: selection happens only here,
                # after the caller's initial unrestricted environment existed.
                os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
                yield GPU
            with patch.dict(os.environ,{'LOOP_COMPARE_ROOT':str(root),'CUDA_VISIBLE_DEVICES':'0,1,2'}),\
                 patch.object(sys,'argv',['launch','--config',str(cfg),'--out-dir',str(out)]),\
                 patch.object(launch,'reserve_gpu',reserve),\
                 patch.object(launch,'provenance',return_value={}),\
                 patch('loop_research.gpu_utils.query_gpus',return_value=[SimpleNamespace(uuid=GPU_UUID,is_idle=not busy)]),\
                 patch.object(launch.subprocess,'run') as run,\
                 patch('sys.stdout',new_callable=io.StringIO):
                if busy:
                    with self.assertRaises(RuntimeError):launch.main()
                    run.assert_not_called()
                else:
                    launch.main()
                    self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],GPU_UUID)
                    meta=json.loads((out/'launch_provenance.json').read_text())
                    self.assertEqual(meta['worker_cuda_visible_devices'],meta['gpu']['uuid'])

    def test_launch_uses_post_reservation_environment(self):
        self.run_launcher()

    def test_launch_never_spawns_when_reserved_card_becomes_busy(self):
        self.run_launcher(busy=True)

    def test_suspended_run_does_not_reserve_or_spawn(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=Path(d)/'config.json';cfg.write_text(json.dumps({'launch_suspended':True}))
            with patch.object(sys,'argv',['launch','--config',str(cfg),'--out-dir',d]),\
                 patch.object(launch,'reserve_gpu') as reserve,\
                 patch.object(launch.subprocess,'run') as run:
                with self.assertRaises(RuntimeError):launch.main()
                reserve.assert_not_called();run.assert_not_called()


if __name__=='__main__':unittest.main()
