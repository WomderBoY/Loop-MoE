"""Fail-closed policy; importing this module never imports CUDA."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import uuid


def pin_session_policy(root,policy):
    """All concurrent runs share one immutable policy, including across branches."""
    import fcntl
    digest=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
    directory=Path(root)/'locks';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'comparison_gpu_policy.lock').open('a+') as fp:
        fcntl.flock(fp.fileno(),fcntl.LOCK_EX)
        fp.seek(0);previous=fp.read().strip()
        if previous and previous!=digest:
            raise RuntimeError('Another GPU policy is pinned for this comparison session; no pool rotation allowed')
        if not previous:
            fp.write(digest+'\n');fp.flush();os.fsync(fp.fileno())
    return digest


def canonical_uuid(value):
    value=str(value)
    if value.startswith('GPU-'):value=value[4:]
    return 'GPU-'+str(uuid.UUID(value))


def validate_policy(policy):
    if set(policy.get('pools',{}))!={'train','decode'}:
        raise RuntimeError('Declare both GPU role pools')
    limit=policy.get('max_total_gpus')
    single=limit==1
    three=limit==3
    if single:
        if policy['pools']!={'train':[], 'decode':['GPU-73cc6c34-532d-c8ce-60c6-412657ca5487']}:
            raise RuntimeError('The Inkling-only policy permits physical GPU 4 exclusively, with training disabled')
    elif three:
        expected=['GPU-4d43a6de-6dfe-a35f-a240-0c1a823347ad',
                  'GPU-73cc6c34-532d-c8ce-60c6-412657ca5487',
                  'GPU-e6c905b1-74a3-d176-2e7e-4370b4a17b90']
        if policy['pools']!={'train':[], 'decode':expected}:
            raise RuntimeError('Inkling decoding is restricted to the three authorized GPUs 3, 4 and 6')
    elif limit!=4:
        raise RuntimeError('Unsupported GPU policy limit')
    pools={}
    for role,values in policy['pools'].items():
        if (single or three) and role=='train':
            pools[role]=[]
            continue
        if not isinstance(values,list) or not 1<=len(values)<=(3 if three else 2):
            raise RuntimeError('Each role must allow one or two physical GPU UUIDs')
        if any(not isinstance(v,str) or not v.startswith('GPU-') for v in values):
            raise RuntimeError('GPU policy requires physical UUIDs, never indices')
        pools[role]=[canonical_uuid(v) for v in values]
        if len(set(pools[role]))!=len(values):raise RuntimeError('Duplicate GPU in role')
    if set(pools['train'])&set(pools['decode']):raise RuntimeError('GPU role pools overlap')
    return pools


def repin_drained_session_policy(root, policy, expected_previous, lock_dir='/tmp/loop_research_gpu_locks',
                                reason='Explicit user GPU policy change; all prior tracked runs terminal'):
    """Administrative transition only AFTER all tracked runs are terminal.

    Hold every existing experiment GPU lease and the policy lock while changing
    the pin. Normal launches still reject policy rotation. No CUDA is imported.
    """
    import fcntl
    from contextlib import ExitStack
    validate_policy(policy)
    digest=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
    directory=Path(root)/'locks';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'comparison_gpu_policy.lock').open('a+') as fp, ExitStack() as stack:
        fcntl.flock(fp.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in sorted(Path(lock_dir).glob('gpu_*.lock')):
            lease=stack.enter_context(path.open('a+'))
            fcntl.flock(lease.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        fp.seek(0);previous=fp.read().strip()
        if previous!=expected_previous:
            raise RuntimeError('Policy changed since the terminal-run audit; refusing to replace it')
        audit={'previous_sha256':previous,'policy_sha256':digest,'policy':policy,
               'reason':reason}
        (directory/f'comparison_policy_transition_{digest}.json').write_text(json.dumps(audit,indent=2)+'\n')
        fp.seek(0);fp.truncate();fp.write(digest+'\n');fp.flush();os.fsync(fp.fileno())
    return audit


def validate_task_role(cfg):
    module=cfg.get('comparison_module','loop_spec.comparison.inkling_gate')
    if module not in ('loop_spec.comparison.workloads','loop_spec.comparison.inkling_gate'):
        raise RuntimeError('Only audited stdlib orchestrators may be launched')
    task=cfg.get('comparison',{}).get('task')
    roles={'loopahead_pilot':'train','loopahead_resume':'train','ifm_gate':'decode','ifm_author':'decode',
           'inkling_incremental':'decode','inkling_author_eval':'decode','inkling_qpath':'decode','inkling_author_smoke':'decode','inkling_gate':'decode'}
    if task not in roles or cfg.get('gpu_role')!=roles[task]:
        raise RuntimeError('Task is missing/unknown or does not match its GPU role')
    if module.endswith('inkling_gate') and task!='inkling_gate':
        raise RuntimeError('Orchestrator/task mismatch')
    return roles[task]


@contextmanager
def reserve_pool_gpu(cfg):
    from loop_spec.preflight import reserve_gpu
    from loop_research.gpu_utils import query_gpus
    validate_task_role(cfg)
    path=Path('configs/comparison/a800_gpu_policy.json')
    policy=json.loads(path.read_text());pools=validate_policy(policy)
    if policy['max_total_gpus'] in (1,3):
        job=cfg.get('comparison',{})
        if cfg.get('model')!='inkling' or cfg.get('gpu_role')!='decode':
            raise RuntimeError('Only Inkling decoding is enabled in this experiment round')
        if job.get('task') not in ('inkling_incremental','inkling_author_eval','inkling_qpath','inkling_gate'):
            raise RuntimeError('Task is outside the reduced Inkling experiment scope')
        if job.get('task')=='inkling_gate' and set(job.get('modes',[]))-{'ar','ours_fine7'}:
            raise RuntimeError('Only the current method and AR control are enabled; DSpark is excluded')
    policy_hash=pin_session_policy(os.environ['LOOP_COMPARE_ROOT'],policy)
    role=cfg.get('gpu_role')
    if role not in pools:raise RuntimeError('Declare gpu_role=train or decode')
    allowed=pools[role]
    inherited=os.environ.get('CUDA_VISIBLE_DEVICES')
    if inherited is not None:
        visible=set(inherited.split(','));gpus=query_gpus()
        allowed=[v for v in allowed if v in visible or any(g.uuid==v and str(g.index) in visible for g in gpus)]
    if not allowed:raise RuntimeError('Policy and inherited visibility have no common card')
    os.environ['CUDA_VISIBLE_DEVICES']=','.join(allowed)
    try:
        with reserve_gpu(cfg) as gpu:
            if gpu['uuid'] not in allowed:raise RuntimeError('Reservation escaped role pool')
            yield {**gpu,'role':role,'policy_sha256':policy_hash}
    finally:
        if inherited is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:os.environ['CUDA_VISIBLE_DEVICES']=inherited


def validate_worker_environment(expected):
    expected=canonical_uuid(expected)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=expected:
        raise RuntimeError('Worker lost its single reserved CUDA_VISIBLE_DEVICES UUID')
    if os.environ.get('LOOP_RESERVED_GPU_UUID')!=expected:
        raise RuntimeError('Worker lost the independent expected GPU UUID')
    return expected


def verify_cuda_identity(expected):
    """Checks in the actual model process before importing model code."""
    expected=validate_worker_environment(expected)
    from loop_research.gpu_utils import query_gpus
    status=next((g for g in query_gpus() if g.uuid==expected),None)
    if status is None or not status.is_idle:
        raise RuntimeError('Assigned GPU no longer fully idle before CUDA initialization')
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('Worker must see exactly one CUDA device')
    actual=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if actual is None or canonical_uuid(actual)!=expected:
        raise RuntimeError(f'Actual CUDA UUID {actual!s} differs from reservation {expected}')
    record={'pid':os.getpid(),'expected_uuid':expected,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
            'actual_cuda_uuid':canonical_uuid(actual),'logical_cuda_devices':1,'torch_version':torch.__version__}
    directory=Path(os.environ['LOOP_BINDING_RECORD_DIR']);directory.mkdir(parents=True,exist_ok=True)
    (directory/f'worker_{os.getpid()}.json').write_text(json.dumps(record,indent=2)+'\n')
    print('[verified-gpu-binding] '+json.dumps(record,sort_keys=True),flush=True)
    print('::orx:: '+json.dumps({'m':{'gpu_binding_verified':1}}),flush=True)
    return record
