"""A800 B=1 correctness gate with migrated weights/probe and wall-clock timing.

This stage uses historical development inputs, explicitly not an unseen test set.
The official methods are added separately, after their target backends pass the
same gate. No result here is the final five-repeat interleaved main table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .statistics import paired_summary


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def report(phase, step, total, **metrics):
    print('::orx:: '+json.dumps({'phase':phase, 'step':step, 'of':total, 'm':metrics}), flush=True)


def warm_costs(ctrl, torch):
    """A800 warm-cache graph costs; no PRO 5000 constants or L2 flushing."""
    import statistics
    runner = ctrl.runner
    runner.input_buffers.is_padding.fill_(True)
    def measure(graph):
        values = []
        for i in range(25):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); graph.replay(); end.record(); end.synchronize()
            if i >= 5:
                values.append(float(start.elapsed_time(end)))
        return {'median_ms': statistics.median(values), 'samples_ms':values}
    runner.input_buffers.query_start_loc[:2].copy_(ctrl._const_qsl[(1,ctrl.q_a)])
    runner.input_buffers.seq_lens[:1].fill_(ctrl.q_a)
    a = measure(ctrl.stage_a_graphs[(1,ctrl.q_a)])
    b = {}
    for q in ctrl.q_b_buckets:
        runner.input_buffers.query_start_loc[:2].copy_(ctrl._const_qsl[(1,q)])
        runner.input_buffers.seq_lens[:1].fill_(q)
        b[q-1] = measure(ctrl.stage_b_graphs[(1,q)])
    ctrl.probe.set_bucket_costs(a['median_ms'], {k:v['median_ms'] for k,v in b.items()})
    return {'stage_a':a, 'stage_b_by_keep_k':b, 'cache_regime':'warm_no_explicit_flush'}


def worker(cfg, mode, prompts, out):
    import torch
    from vllm import LLM, SamplingParams
    from loop_spec.phase1.inkling_common import extract_model_runner
    from loop_spec.phase1.prompts import format_prompt_for_inkling
    from loop_spec.phase2.inkling_two_stage_engine import (
        InklingTwoStageCUDAGraphController, STAGE_B_KEEP_BUCKETS_FINE,
    )
    from loop_spec.phase3.inkling_step1 import build_llm_kwargs, _load_probe

    root = Path(os.environ['LOOP_COMPARE_ROOT'])
    model = root/'models'/cfg['local_dir']
    shedding = mode == 'ours_fine7'
    if mode == 'ar':
        canonical = 'ar'
        k = 0
    elif shedding:
        canonical, k = 'mid_loop_shedding_fine7', 7
    else:
        canonical, k = 'dspark_k7', int(mode.removeprefix('dspark_k'))
        if k not in (1,2,3,4,7):
            raise ValueError('Invalid fixed official DSpark width')
    kwargs = build_llm_kwargs(canonical, cfg, model)
    if not shedding and k:
        kwargs['speculative_config']['num_speculative_tokens_per_batch_size'] = [[1,16,k]]
    print('[comparison-worker] mode='+mode+' llm_kwargs='+json.dumps(kwargs, sort_keys=True), flush=True)
    llm = LLM(**kwargs)
    runner = extract_model_runner(llm)
    graph_mode = str(llm.llm_engine.vllm_config.compilation_config.cudagraph_mode)
    if graph_mode.split('.')[-1] == 'NONE':
        raise RuntimeError('Refuse CUDA-graph comparison with graph disabled')
    tokenizer = llm.get_tokenizer()
    vocab = int(runner.model.model.config.vocab_size)
    encoded = [{**r, 'prompt_token_ids':format_prompt_for_inkling(tokenizer,r,vocab_size=vocab)} for r in prompts]
    probe = _load_probe(root/cfg['probe_relative_path'], STAGE_B_KEEP_BUCKETS_FINE, runner.device) if shedding else None
    if probe is not None:
        probe.policy_mode = 'bayes_tpot'
    ctrl = InklingTwoStageCUDAGraphController(
        runner, mode='mid_loop_shedding_only' if shedding else canonical,
        probe=probe, brake=None, capture_batch_sizes=(1,) if shedding else (),
        q_a=8 if shedding or not k else k+1,
        q_b_buckets=tuple(i+1 for i in STAGE_B_KEEP_BUCKETS_FINE),
        verify_parity_on_capture=True,
    )
    if shedding and (ctrl.parity_max_diff != 0.0 or len(ctrl.parity_by_bucket) != 7):
        raise RuntimeError('Every split graph bucket must pass exact startup parity')
    costs = warm_costs(ctrl, torch) if shedding else None

    # A synchronized host boundary after prefill sampling defines wall TTFT.
    # The GPU event remains a separate device-time decomposition. This explicit
    # one-time sync per request is applied equally to every method.
    boundary = {}
    original_sample = runner.sample_tokens
    def sample(*args, **kw):
        result = original_sample(*args, **kw)
        if boundary.get('armed') and ctrl.ev_ttft is not None:
            ctrl.ev_ttft.synchronize()
            boundary.update(armed=False, wall=time.perf_counter())
        return result
    runner.sample_tokens = sample

    def one(row, limit):
        before = dict(ctrl.bucket_counts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ctrl.ev_ttft, ctrl.pending_ttft_arm = None, True
        boundary.clear(); boundary['armed'] = True
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        start.record()
        result = llm.generate([{'prompt_token_ids':row['prompt_token_ids']}],
                              SamplingParams(temperature=0,max_tokens=limit,ignore_eos=False,
                                             seed=cfg['seed'],logprobs=None),use_tqdm=False)[0]
        end.record(); end.synchronize()
        done = time.perf_counter()
        if 'wall' not in boundary or ctrl.ev_ttft is None:
            raise RuntimeError('Missing synchronized prefill sampling boundary')
        ids = list(map(int,result.outputs[0].token_ids))
        return {'request_id':row['id'],'domain':row['domain'],'token_ids':ids,
                'prompt_len':len(row['prompt_token_ids']),'decode_tokens':max(0,len(ids)-1),
                'total_wall_ms':1000*(done-begin),'ttft_wall_ms':1000*(boundary['wall']-begin),
                'decode_wall_ms':1000*(done-boundary['wall']),
                'total_device_ms':float(start.elapsed_time(end)),
                'prefill_device_ms':float(start.elapsed_time(ctrl.ev_ttft)),
                'decode_device_ms':float(ctrl.ev_ttft.elapsed_time(end)),
                'finish_reason':result.outputs[0].finish_reason,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                'bucket_counts':{str(q):ctrl.bucket_counts[q]-before.get(q,0) for q in ctrl.bucket_counts}}

    calib = [r for r in encoded if r['calib_split']=='calib']
    evaluation = [r for r in encoded if r['calib_split']=='eval']
    for r in calib:
        one(r,32)
    calibration_rows = [one(r,64) for r in calib]
    if costs:
        steps = sum(sum(r['bucket_counts'].values()) for r in calibration_rows)
        graph_ms = sum(n*(costs['stage_a']['median_ms']+costs['stage_b_by_keep_k'][int(q)-1]['median_ms'])
                       for r in calibration_rows for q,n in r['bucket_counts'].items())
        if not steps:
            raise RuntimeError('No actual split decoding steps in A800 calibration')
        overhead = max(0.0,(sum(r['decode_wall_ms'] for r in calibration_rows)-graph_ms)/steps)
        costs.update(measured_non_graph_overhead_ms_per_step=overhead, calibration_rows=calibration_rows,
                     fixed_step_ms=costs['stage_a']['median_ms']+overhead)
        probe.set_bucket_costs(costs['fixed_step_ms'],{k:v['median_ms'] for k,v in costs['stage_b_by_keep_k'].items()})
    rows = []
    for i,r in enumerate(evaluation):
        row = one(r,int(cfg['comparison']['max_new_tokens']))
        rows.append(row)
        print('[comparison-request] '+json.dumps({'mode':mode,**row},sort_keys=True),flush=True)
    payload = {'mode':mode,'rows':rows,'llm_kwargs':kwargs,'cuda_graph_mode':graph_mode,
               'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'a800_calibration':costs,
               'startup_parity_max_diff':ctrl.parity_max_diff,'startup_parity_by_bucket':ctrl.parity_by_bucket,
               'timing_boundary':'synchronized prefill sample; device and host wall separately',
               'test_scope':'historical development correctness gate; not unseen formal evaluation'}
    write(out,payload)
    if shedding and not ctrl.shed_steps_total:
        raise RuntimeError('No actual shedding steps; refusing native fallback')
    return payload


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--worker')
    p.add_argument('--prompts')
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker(cfg,args.worker,json.loads(Path(args.prompts).read_text()),out/(args.worker+'.json'))
        return
    root=Path(os.environ['LOOP_COMPARE_ROOT'])
    all_prompts=json.loads((root/cfg['prompts_relative_path']).read_text())
    prompts=[]
    for split,n in [('calib',1),('eval',int(cfg['comparison']['eval_per_domain']))]:
        for domain in ('math','code','text'):
            selected=[r for r in all_prompts if r['calib_split']==split and r['domain']==domain][:n]
            if len(selected)!=n:
                raise ValueError('Missing balanced development prompt split')
            prompts.extend(selected)
    for r in prompts:
        r['input_sha256']=hashlib.sha256(r['prompt'].encode()).hexdigest()
    prompt_path=out/'frozen_development_prompts.json'
    write(prompt_path,prompts)
    modes=cfg['comparison']['modes']
    report('audit_modes',0,len(modes))
    payloads={}
    for i,mode in enumerate(modes):
        command=[sys.executable,'-m','loop_spec.comparison.bound_worker',
                 '--expected-gpu-uuid',os.environ['LOOP_RESERVED_GPU_UUID'],'--verify-cuda',
                 '--module','loop_spec.comparison.inkling_gate','--',
                 '--config',args.config,'--out-dir',str(out),
                 '--worker',mode,'--prompts',str(prompt_path)]
        subprocess.run(command,check=True)
        payload=json.loads((out/(mode+'.json')).read_text())
        payloads[mode]=payload
        rows=payload['rows']; nt=sum(r['decode_tokens'] for r in rows)
        report('audit_modes',i+1,len(modes),worker_decode_wall_ms_per_tok=sum(r['decode_wall_ms'] for r in rows)/nt)
    report('summarize',0,1)
    comparisons={m:paired_summary(payloads['ar']['rows'],v['rows']) for m,v in payloads.items() if m!='ar'}
    if 'ours_fine7' in payloads and 'dspark_k7' in payloads:
        comparisons['ours_vs_dspark_k7']=paired_summary(payloads['dspark_k7']['rows'],payloads['ours_fine7']['rows'])
    summary={'scope':'B1 greedy natural-EOS A800 development correctness gate',
             'formal_speed_table':False,'methods':{},'comparisons':comparisons}
    for mode,payload in payloads.items():
        rows=payload['rows']; nd=sum(r['decode_tokens'] for r in rows); no=sum(len(r['token_ids']) for r in rows)
        summary['methods'][mode]={
            'decode_wall_ms_per_tok':sum(r['decode_wall_ms'] for r in rows)/nd,
            'decode_device_ms_per_tok':sum(r['decode_device_ms'] for r in rows)/nd,
            'e2e_wall_ms_per_output_tok':sum(r['total_wall_ms'] for r in rows)/no,
            'requests':len(rows),'output_tokens':no,'decode_tokens':nd,'gpu_uuid':payload['gpu_uuid']}
    write(out/'a800_inkling_gate_summary.json',summary)
    metrics={'min_exact_rate':min(v['exact_rate'] for v in comparisons.values()),
             'divergent_comparisons':sum(len(v['divergences']) for v in comparisons.values())}
    for mode,v in summary['methods'].items():
        metrics[mode+'_wall_ms']=v['decode_wall_ms_per_tok']
    report('summarize',1,1,**metrics)
    print('[comparison-summary] '+json.dumps(summary,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
