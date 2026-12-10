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
    subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True)


def ifm_gate(cfg,root,out):
    job=cfg['comparison']; kind=cfg['model']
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


def inkling_authors(cfg,root,out):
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


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out-dir',required=True)
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True);root=Path(os.environ['LOOP_COMPARE_ROOT'])
    task=cfg['comparison']['task']
    {'ifm_gate':ifm_gate,'inkling_author_smoke':inkling_authors,'loopahead_pilot':loopahead_pilot}[task](cfg,root,out)


if __name__=='__main__':main()
