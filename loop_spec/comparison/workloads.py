"""Small tracked integration gates; every model computation remains remote."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def report(phase, step, total, **m):
    print('::orx:: '+json.dumps(dict(phase=phase,step=step,of=total,m=m)),flush=True)


def call(module, *args):
    expected=os.environ['LOOP_RESERVED_GPU_UUID']
    verify=not (module.endswith('loopahead_prepare') and args and args[0]=='prepare')
    command=[sys.executable,'-m','loop_spec.comparison.bound_worker',
             '--expected-gpu-uuid',expected,'--module',module]
    if verify:command.append('--verify-cuda')
    subprocess.run([*command,'--',*map(str,args)],check=True)


def ifm_gate(cfg,root,out):
    job=cfg['comparison']; kind=cfg['model']
    if job.get('localize_first'):
        report('localize',0,1)
        call('loop_spec.comparison.ifm_baselines','--task','localize','--model',kind,
             '--model-path',root/'models'/cfg['local_dir'],
             '--xllm-loop-dir',root/'xllm-loop','--out-dir',out/'localization',
             '--backend','eager','--requests',job['requests'],'--q-values',*job['q_values'],
             '--cut-loops',*job['cut_loops'],'--native-reference')
        report('localize',1,1)
    report('diagnose',0,1)
    call('loop_spec.comparison.ifm_baselines','--model',kind,
         '--model-path',root/'models'/cfg['local_dir'],
         '--xllm-loop-dir',root/'xllm-loop',
         '--draft-head',root/'artifacts/phase3_draft_heads'/kind/'best_draft_head.pt',
         '--out-dir',out,'--backend',job['backend'],'--requests',job['requests'],
         '--max-new-tokens',job['max_new_tokens'], '--linear-mode',job['linear_mode'],
         '--q-values',*job['q_values'],'--cut-loops',*job['cut_loops'])
    result=json.loads((out/'ifm_diagnostic.json').read_text())
    exact=total=0
    for row in result['requests']:
        for outputs in row['generation'].values():
            for mode,value in outputs.items():
                if mode!='ar':
                    exact+=value['vs_ar']['exact'];total+=1
    report('diagnose',1,1,min_exact_rate=exact/total if total else 0,
           divergent_comparisons=total-exact)


def ifm_author(cfg,root,out):
    report('author_pilot',0,1)
    kind=cfg['model']
    effective=json.loads(Path('configs/comparison/ifm_ouro_author_pilot.json').read_text())
    effective.update(model=kind,model_path=str(root/'models'/cfg['local_dir']),
                     xllm_loop_dir=str(root/'xllm-loop'),
                     draft_head=str(root/'artifacts/phase3_draft_heads'/kind/'best_draft_head.pt'),
                     requests=cfg['comparison']['requests'],max_new_tokens=cfg['comparison']['max_new_tokens'])
    path=out/'author_effective_config.json';path.write_text(json.dumps(effective,indent=2)+'\n')
    call('loop_spec.comparison.ifm_baselines','--config',path,'--out-dir',out)
    data=json.loads((out/'ifm_author_pilot.json').read_text())
    outputs=[v for r in data['requests'] for k,v in r['outputs'].items() if k!='ar']
    exact=sum(v['vs_ar']['exact'] for v in outputs)
    fidelity=sum(r['outputs']['ar']['vs_static_q1_ar']['exact'] for r in data['requests'])/len(data['requests'])
    report('author_pilot',1,1,min_exact_rate=exact/len(outputs),divergent_comparisons=len(outputs)-exact,
           backend_ar_fidelity_rate=fidelity)


def inkling_incremental(cfg,root,out):
    report('incremental_pilot',0,5)
    source=root/'runs'/cfg['comparison']['reference_run']/'inkling_author_smoke.json'
    prompt=json.loads(source.read_text())['prompt_token_ids']
    ids=out/'prompt_ids.json';ids.write_text(json.dumps(prompt)+'\n')
    call('loop_spec.comparison.inkling_incremental','--model',root/'models'/cfg['local_dir'],
         '--prompt-ids',ids,'--upstream-root',root/'upstream',
         '--max-new-tokens',cfg['comparison']['max_new_tokens'],'--capacity',256,
         '--output',out/'inkling_incremental_pilot.json')
    result=json.loads((out/'inkling_incremental_pilot.json').read_text())
    report('incremental_pilot',5,5,min_exact_rate=min(float(v['native_ar_parity']) for k,v in result.items() if k!='native_ar'),
           divergent_comparisons=sum(not v['native_ar_parity'] for k,v in result.items() if k!='native_ar'))


def inkling_authors(cfg,root,out):
    from .gpu_binding import verify_cuda_identity
    verify_cuda_identity(os.environ['LOOP_RESERVED_GPU_UUID'])
    from .inkling_baselines import VLLMFullPrefixOracle, generate_reference, verify_sources
    from loop_spec.phase1.prompts import format_prompt_for_inkling
    report('diagnose',0,1)
    verify_sources(root/'upstream')
    oracle=VLLMFullPrefixOracle(str(root/'models'/cfg['local_dir']),max_model_len=1024)
    rows=json.loads((root/'artifacts/inkling/d08461e5-2408-4aef-8425-f43db0180fd0/step1a_prompts.json').read_text())
    row=next(r for r in rows if r['calib_split']=='eval' and r['domain']=='math')
    tokens=format_prompt_for_inkling(oracle.llm.get_tokenizer(),row)
    outputs={}
    for method in ('ar','wavefront','loopspec'):
        outputs[method]=generate_reference(method,oracle,tokens,upstream_root=root/'upstream',
            max_new_tokens=cfg['comparison']['max_new_tokens'],draft_depth=1,
            second_step=2 if method=='loopspec' else None)
        (out/'inkling_author_smoke.json').write_text(json.dumps(dict(
            purpose='scheduler diagnostic; full-prefix backend; not speed eligible',
            prompt=row, prompt_token_ids=tokens, outputs=outputs),indent=2))
        print('[author-scheduler] '+json.dumps(outputs[method]),flush=True)
    exact=sum(outputs[m]['token_ids']==outputs['ar']['token_ids'] for m in ('wavefront','loopspec'))
    report('diagnose',1,1,min_exact_rate=exact/2,divergent_comparisons=2-exact)


def loopahead_pilot(cfg,root,out):
    job=cfg['comparison']; kind=cfg['model']
    report('prepare',0,1)
    excluded=[root/'datasets/gsm8k/main/test-00000-of-00001.parquet',
              root/'datasets/humaneval/test-00000-of-00001.parquet',
              root/'datasets/math500/test.jsonl',root/'datasets/mbpp/sanitized-mbpp.json',
              root/'datasets/prompts_expanded.jsonl']
    command=['prepare','--raw',root/'datasets/ifm_train_only.jsonl',
             '--output',out/'prepared','--limit-per-domain',job['limit_per_domain']]
    for path in excluded:
        command.extend(['--exclude',path])
    call('loop_spec.comparison.loopahead_prepare',*command)
    report('prepare',1,1)
    report('collect',0,1)
    call('loop_spec.comparison.loopahead_prepare','collect','--prepared',out/'prepared',
         '--output',out/'teacher','--model',root/'models'/cfg['local_dir'],
         '--model-kind',kind,'--xllm',root/'xllm-loop','--max-new',job['max_new_tokens'])
    report('collect',1,1)
    report('train',0,1)
    call('loop_spec.comparison.loopahead_train','--teacher',out/'teacher','--output',out/'head')
    summary=json.loads((out/'head/summary.json').read_text())
    report('train',1,1,lad_dev_acceptance=summary['dev']['macro_acceptance'],
           lad_confirmation_acceptance=summary['confirmation']['macro_acceptance'])


def loopahead_resume(cfg,root,out):
    job=cfg['comparison'];kind=cfg['model']
    previous=root/'runs'/job['resume_run'];teacher=previous/'teacher'
    report('collect',0,1)
    args=['collect','--prepared',previous/'prepared','--output',teacher,
          '--model',root/'models'/cfg['local_dir'],'--model-kind',kind,
          '--xllm',root/'xllm-loop','--max-new',64,'--max-prompt',256,'--resume']
    if 'contract' not in json.loads((teacher/'manifest.json').read_text()):
        args+=['--adopt-legacy-provenance',previous/'launch_provenance.json']
    call('loop_spec.comparison.loopahead_prepare',*args)
    report('collect',1,1)
    report('train',0,1)
    call('loop_spec.comparison.loopahead_train','--teacher',teacher,'--output',out/'head')
    summary=json.loads((out/'head/summary.json').read_text())
    report('train',1,1,lad_dev_acceptance=summary['dev']['macro_acceptance'],
           lad_confirmation_acceptance=summary['confirmation']['macro_acceptance'])


def inkling_qpath(cfg,root,out):
    job=cfg['comparison'];report('qpath',0,len(job['request_ids']))
    for i,rid in enumerate(job['request_ids']):
        call('loop_spec.comparison.inkling_qpath_diagnostic','--model',root/'models'/cfg['local_dir'],
             '--saved-run',root/'runs'/job['saved_run'],'--request-id',rid,'--capacity',256,
             '--candidate-method',job.get('candidate_method','ours_fine7'),
             '--output',out/(rid+'.json'))
        result=json.loads((out/(rid+'.json')).read_text())['paths']
        report('qpath',i+1,len(job['request_ids']),
               q8_auto_argmax_mismatches=result['q8_auto']['q1_argmax_mismatch_count'],
               q8_auto_max_temperature1_tv=result['q8_auto']['max_temperature1_tv_vs_q1'],
               q1_primitive_argmax_mismatches=result['q1_primitives']['q1_argmax_mismatch_count'])


def inkling_author_eval(cfg,root,out):
    job=cfg['comparison']
    saved=json.loads((root/'runs'/job['source_run']/'ar.json').read_text())['rows']
    report('author_evaluation',0,len(saved)*len(job['methods'])*job.get('repeats',1))
    call('loop_spec.comparison.inkling_author_evaluation',
         '--model',root/'models'/cfg['local_dir'],
         '--source-run',root/'runs'/job['source_run'],
         '--upstream-root',root/'upstream','--methods',*job['methods'],
         '--max-new-tokens',job['max_new_tokens'],'--repeats',job.get('repeats',1),
         '--capacity',256,'--output',out/'inkling_author_evaluation.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out-dir',required=True)
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True);root=Path(os.environ['LOOP_COMPARE_ROOT'])
    task=cfg['comparison']['task']
    {'ifm_gate':ifm_gate,'ifm_author':ifm_author,'inkling_incremental':inkling_incremental,
     'inkling_qpath':inkling_qpath,'inkling_author_eval':inkling_author_eval,'inkling_author_smoke':inkling_authors,
     'loopahead_pilot':loopahead_pilot,'loopahead_resume':loopahead_resume}[task](cfg,root,out)


if __name__=='__main__':main()
