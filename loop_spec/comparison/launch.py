"""GPU reservation and environment selection, without importing model libraries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from loop_spec.preflight import provenance
from .gpu_binding import reserve_pool_gpu,validate_task_role

reserve_gpu=reserve_pool_gpu


def reserved_child_environment(gpu, executable, env_kind):
    """Build this only AFTER reservation, and pin the child's sole physical GPU."""
    gpu_uuid = gpu['uuid']
    if not isinstance(gpu_uuid,str) or not gpu_uuid.startswith('GPU-'):
        raise RuntimeError('Reservation must identify one physical NVIDIA GPU UUID')
    try:
        uuid.UUID(gpu_uuid[4:])
    except ValueError as exc:
        raise RuntimeError('Invalid reserved GPU UUID') from exc
    env = os.environ.copy()
    # Never rely on an environment snapshot taken before reserve_gpu yielded.
    # Models use logical cuda:0; only this physical UUID may be visible to them.
    env['CUDA_VISIBLE_DEVICES'] = gpu_uuid
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['LOOP_RESERVED_GPU_UUID'] = gpu_uuid
    env.setdefault('MAX_JOBS','2')
    env.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
    env['PATH'] = str(executable.parent) + os.pathsep + env.get('PATH','')
    if env_kind == 'inkling':
        env.setdefault('CUDA_HOME','/usr/local/cuda')
    return env


def require_idle_binding(gpu, child_env):
    """Last read-only check before spawning; a failed check launches no worker."""
    from loop_research.gpu_utils import query_gpus
    if child_env.get('CUDA_VISIBLE_DEVICES') != gpu['uuid']:
        raise RuntimeError('Child CUDA visibility differs from the reserved physical GPU')
    status = next((g for g in query_gpus() if g.uuid == gpu['uuid']),None)
    if status is None or not status.is_idle:
        raise RuntimeError('Reserved GPU is no longer fully idle; refusing to start a worker')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out-dir', required=True)
    args = p.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    if cfg.get('launch_suspended'):
        raise RuntimeError('This comparison run is suspended after the GPU binding incident; no worker will start')
    validate_task_role(cfg)
    root = Path(os.environ['LOOP_COMPARE_ROOT'])
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print('::orx:: '+json.dumps({'phase': 'setup', 'step': 0, 'of': 1}), flush=True)
    print('[comparison] effective_config='+json.dumps(cfg, sort_keys=True), flush=True)
    env_kind = 'inkling' if cfg['model'] == 'inkling' else 'ifm'
    executable = root / 'envs' / env_kind / 'bin/python'
    module = cfg.get('comparison_module', 'loop_spec.comparison.inkling_gate')
    if not module.startswith('loop_spec.comparison.'):
        raise ValueError('Comparison entry must be in the committed comparison package')
    if not executable.is_file():
        raise FileNotFoundError(executable)
    with reserve_gpu(cfg) as gpu:
        # reserve_gpu rechecks memory, utilization and PIDs after acquiring flock.
        child_env = reserved_child_environment(gpu,executable,env_kind)
        child_env['LOOP_BINDING_RECORD_DIR']=str(out/'bindings')
        meta = {**provenance(cfg), 'gpu': gpu, 'python': str(executable), 'root': str(root),
                'worker_cuda_visible_devices':child_env['CUDA_VISIBLE_DEVICES']}
        (out/'launch_provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
        print('[comparison] provenance='+json.dumps(meta, sort_keys=True), flush=True)
        print('::orx:: '+json.dumps({'phase': 'setup', 'step': 1, 'of': 1}), flush=True)
        command = [str(executable), '-m', 'loop_spec.comparison.bound_worker',
                   '--expected-gpu-uuid',gpu['uuid'],'--module',module,'--',
                   '--config', str(cfg_path), '--out-dir', str(out)]
        require_idle_binding(gpu,child_env)
        subprocess.run(command, check=True, env=child_env)


if __name__ == '__main__':
    main()
