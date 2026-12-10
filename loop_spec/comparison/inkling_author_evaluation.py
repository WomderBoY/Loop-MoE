"""Matched-input Inkling incremental author evaluation; remote model work only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time


def matched_development_inputs(source):
    source=Path(source)
    prompts=json.loads((source/'frozen_development_prompts.json').read_text())
    controls={}
    for method in ('ar','ours_fine7'):
        rows=json.loads((source/(method+'.json')).read_text())['rows']
        controls[method]={r['request_id']:r for r in rows}
        if len(controls[method])!=len(rows):raise ValueError('Duplicate saved request ID')
    if controls['ar'].keys()!=controls['ours_fine7'].keys():raise ValueError('Saved control request sets differ')
    prompt_map={r['id']:r for r in prompts}
    if len(prompt_map)!=len(prompts):raise ValueError('Duplicate frozen prompt ID')
    selected=[]
    for rid,reference in controls['ar'].items():
        row=prompt_map[rid]
        if row['calib_split']!='eval':raise ValueError('Calibration prompt entered evaluation')
        digest=hashlib.sha256(row['prompt'].encode()).hexdigest()
        if row.get('input_sha256')!=digest:raise ValueError('Frozen prompt hash mismatch')
        if reference['prompt_len']!=controls['ours_fine7'][rid]['prompt_len']:raise ValueError('Saved prompt lengths differ')
        selected.append(row)
    if set(r['domain'] for r in selected)!={'math','code','text'}:raise ValueError('Require all three domains')
    return selected,controls


def parity(reference, candidate):
    same=reference==candidate
    pos=None if same else next((i for i,(a,b) in enumerate(zip(reference,candidate)) if a!=b),min(len(reference),len(candidate)))
    return {'exact':same,'first_mismatch':pos,
            'reference_token':reference[pos] if pos is not None and pos<len(reference) else None,
            'candidate_token':candidate[pos] if pos is not None and pos<len(candidate) else None,
            'reference_length':len(reference),'candidate_length':len(candidate)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--source-run',required=True,type=Path)
    p.add_argument('--upstream-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--max-new-tokens',type=int,default=64)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--methods',nargs='+',choices=['native_ar','incremental_ar','wavefront_d1','wavefront_d2','loopspec_q1','loopspec_q2'],required=True)
    p.add_argument('--capacity',type=int,default=256)
    p.add_argument('--max-model-len',type=int,default=1536)
    args=p.parse_args()
    prompts,controls=matched_development_inputs(args.source_run)
    if args.repeats<1 or args.max_new_tokens<2:raise ValueError('Invalid evaluation budget')
    methods=args.methods
    if len(methods)!=len(set(methods)) or not {'native_ar','incremental_ar'}<=set(methods) or len(methods)<3:
        raise ValueError('Require unique methods with both native and primitive AR controls and an author method')
    import torch
    from vllm import SamplingParams
    from .inkling_baselines import VLLMFullPrefixOracle,verify_sources
    from .inkling_incremental import generate_incremental_ar,generate_incremental_wavefront,generate_incremental_loopspec
    from ..phase1.prompts import format_prompt_for_inkling
    verify_sources(args.upstream_root)
    oracle=VLLMFullPrefixOracle(args.model,max_model_len=args.max_model_len)
    tokenizer=oracle.llm.get_tokenizer()
    config=json.loads((Path(args.model)/'config.json').read_text())
    eos=config['eos_token_id']
    if not isinstance(eos,int):raise ValueError('This scheduler port currently requires one native EOS ID')
    result={'purpose':'matched-input historical development comparison; not formal speed table',
            'formal_speed_eligible':False,'source_control_run':str(args.source_run),
            'timing_scope':'entire synchronized generation API call, including cache metadata and prompt prefill; eager native operators',
            'max_new_tokens':args.max_new_tokens,'eos_token_id':eos,'repeats':args.repeats,'methods':methods,'requests':[]}
    total=len(prompts)*len(methods)*args.repeats;completed=0
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        path=args.output.with_suffix('.tmp');path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');path.replace(args.output)
    print('::orx:: '+json.dumps({'phase':'author_evaluation','step':0,'of':total,'unit':'generations'}),flush=True)
    for rep in range(args.repeats):
        for prompt in prompts:
            ids=format_prompt_for_inkling(tokenizer,prompt,vocab_size=int(oracle.config.vocab_size))
            saved=controls['ar'][prompt['id']]
            if len(ids)!=saved['prompt_len']:raise ValueError('Reconstructed prompt length differs from saved current-method control')
            if len(ids)+args.max_new_tokens+1>args.capacity:raise ValueError('Cache capacity insufficient')
            row={'request_id':prompt['id'],'domain':prompt['domain'],'repetition':rep,
                 'prompt_token_ids':ids,'prompt_token_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                 'raw_prompt_sha256':prompt['input_sha256'],
                 'input_identity_limit':'source control saved prompt text hashes and lengths, not token-ID hashes',
                 'outputs':{}}
            result['requests'].append(row)
            order=methods[rep%len(methods):]+methods[:rep%len(methods)]
            for method in order:
                torch.cuda.synchronize(oracle.device);start=time.perf_counter()
                if method=='native_ar':
                    output=oracle.llm.generate([{'prompt_token_ids':ids}],SamplingParams(temperature=0,max_tokens=args.max_new_tokens,ignore_eos=False,seed=20261210),use_tqdm=False)[0]
                    value={'token_ids':list(map(int,output.outputs[0].token_ids)), 'backend':'native_eager_incremental_request', 'finish_reason':output.outputs[0].finish_reason}
                else:
                    common=dict(max_new_tokens=args.max_new_tokens,eos_token_id=eos,capacity=args.capacity)
                    if method=='incremental_ar':value=generate_incremental_ar(oracle.runner,ids,**common)
                    elif method.startswith('wavefront_d'):value=generate_incremental_wavefront(oracle.runner,ids,upstream_root=args.upstream_root,draft_depth=int(method[-1]),**common)
                    else:value=generate_incremental_loopspec(oracle.runner,ids,upstream_root=args.upstream_root,second_step=2 if method=='loopspec_q2' else None,**common)
                torch.cuda.synchronize(oracle.device);value['generation_wall_s']=time.perf_counter()-start
                value.pop('cache_layouts',None)
                value['vs_saved_ar']=parity(saved['token_ids'][:args.max_new_tokens],value['token_ids'])
                value['vs_saved_current']=parity(controls['ours_fine7'][prompt['id']]['token_ids'][:args.max_new_tokens],value['token_ids'])
                row['outputs'][method]=value
                if 'native_ar' in row['outputs']:
                    for output in row['outputs'].values():output['vs_same_backend_native_ar']=parity(row['outputs']['native_ar']['token_ids'],output['token_ids'])
                save();completed+=1
                print('[author-request] '+json.dumps({'request_id':row['request_id'],'repetition':rep,'method':method,'generation_wall_s':value['generation_wall_s'],'tokens':len(value['token_ids']),'vs_saved_ar':value['vs_saved_ar']},sort_keys=True),flush=True)
                evaluated=[v for r in result['requests'] for k,v in r['outputs'].items() if k not in ('native_ar','incremental_ar') and 'vs_same_backend_native_ar' in v]
                metrics={} if not evaluated else {'min_exact_rate':sum(v['vs_same_backend_native_ar']['exact'] for v in evaluated)/len(evaluated),'divergent_comparisons':sum(not v['vs_same_backend_native_ar']['exact'] for v in evaluated)}
                print('::orx:: '+json.dumps({'phase':'author_evaluation','step':completed,'of':total,'unit':'generations','m':metrics}),flush=True)
    summary={}
    for method in methods:
        rows=[r['outputs'][method] for r in result['requests']]
        summary[method]={'requests':len(rows),'tokens':sum(len(r['token_ids']) for r in rows),
                         'generation_wall_s':sum(r['generation_wall_s'] for r in rows),
                         'e2e_wall_ms_per_output_token':1000*sum(r['generation_wall_s'] for r in rows)/sum(len(r['token_ids']) for r in rows),
                         'exact_vs_native_ar':sum(r['vs_same_backend_native_ar']['exact'] for r in rows),
                         'exact_vs_saved_ar':sum(r['vs_saved_ar']['exact'] for r in rows)}
    result['summary']=summary;save()
    print('[author-summary] '+json.dumps(summary,sort_keys=True),flush=True)


if __name__=='__main__':main()
