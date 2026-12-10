"""GPU reservation and environment selection, without importing model libraries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from loop_spec.preflight import provenance, reserve_gpu


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out-dir', required=True)
    args = p.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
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
    child_env = os.environ.copy()
    child_env['PATH'] = str(executable.parent) + os.pathsep + child_env.get('PATH','')
    if env_kind == 'inkling':
        child_env.setdefault('CUDA_HOME','/usr/local/cuda')
    with reserve_gpu(cfg) as gpu:
        # reserve_gpu rechecks memory, utilization and PIDs after acquiring flock.
        meta = {**provenance(cfg), 'gpu': gpu, 'python': str(executable), 'root': str(root)}
        (out/'launch_provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
        print('[comparison] provenance='+json.dumps(meta, sort_keys=True), flush=True)
        print('::orx:: '+json.dumps({'phase': 'setup', 'step': 1, 'of': 1}), flush=True)
        command = [str(executable), '-m', module, '--config', str(cfg_path), '--out-dir', str(out)]
        subprocess.run(command, check=True, env=child_env)


if __name__ == '__main__':
    main()
