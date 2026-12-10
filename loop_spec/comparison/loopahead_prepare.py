"""Prepare audited train-only prompts, then collect IFM committed R1 features."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

UPSTREAM='562719e77e944e9e3df2365a98dcd54c3b8cf51c'

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows(path):
    path=Path(path)
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix=='.jsonl':
        # JSON permits Unicode line separators inside strings. splitlines()
        # also splits those characters and corrupts otherwise valid records.
        with path.open(encoding='utf-8') as source:
            return [json.loads(line) for line in source if line.strip()]
    value=json.loads(path.read_text())
    return value if isinstance(value,list) else [value]

def strings(value):
    if isinstance(value,str): yield value
    elif isinstance(value,dict):
        for v in value.values(): yield from strings(v)
    elif isinstance(value,list):
        for v in value: yield from strings(v)

def prepare(raw, excludes, output, limit):
    # Use the project's exact/8-word/short-core audit, including original answers
    # as a conservative exclusion control. No eval answers become teacher labels.
    from ..phase3.ifm_draft_head import build_zero_leakage_audit
    source=rows(raw)
    assert source and all(r.get('source_split') in ('train','train_sft') for r in source)
    heldout=[]
    for path in excludes:
        heldout += [dict(text=t) for r in rows(path) for t in strings(r) if len(t.split())>=4]
    assert heldout,'Must freeze full eval corpora, demonstrations, calibration and historical prompts'
    metadata={str(r['source_repo']):dict(split=r['source_split']) for r in source}
    clean,audit=build_zero_leakage_audit(source,heldout,metadata)
    # Also protect prompts when reference answers appended to text differ.
    prompt_rows=[dict(r,text=r['prompt']) for r in clean]
    prompts,prompt_audit=build_zero_leakage_audit(prompt_rows,heldout,metadata)
    assert prompts
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    selected=[]
    for domain in sorted({r['domain'] for r in prompts}):
        group=[r for r in prompts if r['domain']==domain]
        random.Random(42).shuffle(group)
        if limit: group=group[:limit]
        assert len(group)>=10,(domain,len(group))
        n=max(1,len(group)//10)
        for j,row in enumerate(group):
            split='dev' if j<n else 'confirmation' if j<2*n else 'train'
            selected.append(dict(row,split=split))
    (output/'prompts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    manifest=dict(upstream=UPSTREAM,raw_sha256=digest(raw),exclusions=[dict(path=str(p),sha256=digest(p)) for p in excludes],audit=audit,prompt_audit=prompt_audit,zero_overlap=True,protocol='train-only three-domain adaptation; deterministic per-domain 80/10/10; original LoopAhead five-domain counts not reproduced',prompt_sha256=digest(output/'prompts.jsonl'))
    (output/'audit.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(prepared=len(selected),output=str(output)),ensure_ascii=False),flush=True)


def collect(prepared, output, model_path, model_kind, xllm, max_new, max_prompt, *, resume=False, adopt_legacy_provenance=None):
    from .loopahead_resume import collection_lock
    output=Path(output)
    if output.exists() and not resume:raise FileExistsError('Output exists; use explicit --resume after verification')
    with collection_lock(output):
        return _collect_locked(prepared,output,model_path,model_kind,xllm,max_new,max_prompt,resume,adopt_legacy_provenance)


def _collect_locked(prepared, output, model_path, model_kind, xllm, max_new, max_prompt, resume, adopt_legacy_provenance):
    import time
    from .loopahead_resume import make_contract,validate_tensors,adopt_legacy,atomic_json,sha,require_gpu_binding
    prepared,output=Path(prepared),Path(output)
    prompts=rows(prepared/'prompts.jsonl')
    audit=json.loads((prepared/'audit.json').read_text())
    contract=make_contract(prepared,model_path,model_kind,max_new,max_prompt,xllm)
    if resume:
        if adopt_legacy_provenance:
            manifest=adopt_legacy(output,prepared,contract,adopt_legacy_provenance)
        else:manifest=json.loads((output/'manifest.json').read_text())
        if manifest.get('contract')!=contract:raise ValueError('Resume contract mismatch (audit/target/tokenizer/checkpoint/feature/generation)')
        if manifest['audit']!=audit:raise ValueError('Resume audit mismatch')
        completed=validate_tensors(output,manifest,prompts)
        print(json.dumps(dict(phase='loopahead_resume_verified',completed=len(completed),usable=len(manifest['records']),remaining=len(prompts)-len(completed))),flush=True)
        print('::orx:: '+json.dumps(dict(phase='collect',step=len(completed),of=len(prompts),unit='prompts')),flush=True)
        if manifest['state']=='complete':
            if completed!=set(range(len(prompts))):raise ValueError('Complete manifest omits source prompts')
            return manifest
    else:
        completed=set()
        manifest=dict(state='collecting',upstream=UPSTREAM,
            target=dict(model_path=model_path,model_kind=model_kind,config_sha256=contract['target']['config_sha256']),
            audit=audit,records=[],skipped=[],feature_depth=1,contract=contract,
            feature_semantics='normalized post-core R1, without coda; matched greedy full-depth committed path')
    require_gpu_binding()
    # All CPU-side contracts and existing tensors are checked before any CUDA/model load.
    import torch
    from torch.nn import functional as F
    from loop_research.ifm_runtime import bootstrap_xllm,load_ifm_model_for_autograd
    from ..phase1.prompts import format_prompt_for_ifm
    from ..phase3.ifm_draft_head import IFMTeacherAndVerifyEngine,extract_frozen_lm_head,inspect_ifm_model_spec
    bootstrap_xllm(xllm,attention_backend='sdpa')
    torch.manual_seed(42)
    model,tokenizer,_=load_ifm_model_for_autograd(model_path,device='cuda:0',attention_backend='sdpa')
    model.eval().requires_grad_(False)
    spec=inspect_ifm_model_spec(model,model_kind)
    readout=extract_frozen_lm_head(model,spec,torch.arange(spec['vocab_size'],device='cuda'))
    assert readout is not None and readout.bias_short is None and readout.logit_scale==1.0,'Unsupported target readout'
    class Tap(IFMTeacherAndVerifyEngine):
        def _run_layer_visit_teacher(self,v_idx,layer_id,hidden,freqs_cis,caches,**kw):
            h=super()._run_layer_visit_teacher(v_idx,layer_id,hidden,freqs_cis,caches,**kw)
            if v_idx==self.tap_visit:self.shallow=(readout.norm_fn(h) if readout.norm_fn else h).detach().clone()
            return h
    engine=Tap(model,model_kind)
    engine.tap_visit=max(i for i,v in enumerate(engine.topo) if v['stage']=='core' and v['loop']==0)
    with torch.inference_mode():
        probe=torch.tensor([[1,42,100,200]],device='cuda',dtype=torch.long)
        torch.manual_seed(42);reference=model(probe,multi_segments=False,cache=None)[0][0]
        torch.manual_seed(42);engine.reset();actual=engine.forward_full_with_hidden(probe[0].tolist())['logits']
        parity=dict(top1_equal=bool(torch.equal(reference.argmax(-1),actual.argmax(-1))),max_abs=float((reference.float()-actual.float()).abs().max()))
        if not parity['top1_equal']:raise ValueError(f'Native/collector prefill parity failed: {parity}')
        manifest.setdefault('parity_checks',[]).append(parity)
        def save():atomic_json(output/'manifest.json',manifest)
        if not resume:
            embedding=torch.cat([model.embed(torch.arange(i,min(i+1024,spec['vocab_size']),device='cuda')[None])[0].cpu() for i in range(0,spec['vocab_size'],1024)])
            temporary=output/'projections.pt.tmp'
            torch.save(dict(embedding=embedding,head=readout.weight_short.cpu()),temporary)
            temporary.replace(output/'projections.pt')
            manifest['projections_sha256']=sha(output/'projections.pt')
            del embedding
        if resume:
            frozen=torch.load(output/'projections.pt',map_location='cpu',weights_only=True)
            if not torch.equal(frozen['head'],readout.weight_short.cpu()):raise ValueError('Saved frozen head differs from current target')
            for begin in range(0,spec['vocab_size'],1024):
                end=min(begin+1024,spec['vocab_size'])
                current=model.embed(torch.arange(begin,end,device='cuda')[None])[0].cpu()
                if not torch.equal(current,frozen['embedding'][begin:end]):raise ValueError('Saved embedding differs from current target/tokenizer')
            del frozen
            manifest['projection_target_equal']=True
        manifest['state']='collecting';save()
        for index,row in enumerate(prompts):
            if index in completed:continue
            started=time.monotonic()
            # Record-local seeding makes restarted Huginn state initialization reproducible.
            torch.manual_seed(42+index)
            ids=format_prompt_for_ifm(tokenizer,dict(raw_prompt=row['prompt']),vocab_size=spec['vocab_size'])[-max_prompt:]
            reason=None
            if not ids:reason='empty_tokenized_prompt'
            else:
                engine.reset();out=engine.forward_full_with_hidden(ids)
                shallow=[engine.shallow[0].cpu()];tokens=[int(out['logits'][-1].argmax())]
                predictions=[int(F.linear(engine.shallow[0,-1],readout.weight_short).argmax())]
                eos=getattr(tokenizer,'eos_id',getattr(tokenizer,'eos_token_id',None))
                for _ in range(max_new-1):
                    if tokens[-1]==eos:break
                    out=engine.forward_full_with_hidden([tokens[-1]])
                    shallow.append(engine.shallow[0].cpu())
                    predictions.append(int(F.linear(engine.shallow[0,-1],readout.weight_short).argmax()))
                    tokens.append(int(out['logits'][-1].argmax()))
                offset=max(0,64-len(ids))
                if len(tokens)-offset<2:reason='insufficient_output_after_causal_window'
            if reason:
                manifest['skipped'].append(dict(index=index,id=row['id'],reason=reason))
            else:
                features=torch.cat(shallow)[max(0,len(ids)-64):]
                toks=torch.tensor(tokens[offset:],dtype=torch.long)
                anchor=torch.tensor(predictions[offset:-1],dtype=torch.long)
                if offset==0:anchor[0]=tokens[0]
                assert len(features)==64+len(toks)-1 and len(anchor)==len(toks)-1
                item=dict(features=features,token_ids=toks,anchor_top1=anchor,window=64,domain=row['domain'],output_offset=offset)
                name=f'feature_{index:06d}.pt';temporary=output/(name+'.tmp')
                torch.save(item,temporary);temporary.replace(output/name)
                manifest['records'].append(dict(index=index,file=name,split=row['split'],id=row['id'],domain=row['domain'],sha256=sha(output/name)))
                manifest['records'].sort(key=lambda r:r['index'])
            completed.add(index);save()
            print(json.dumps(dict(phase='loopahead_collect',original_index=index,processed=len(completed),records=len(manifest['records']),skipped=len(manifest['skipped']),record_seconds=time.monotonic()-started)),flush=True)
            print('::orx:: '+json.dumps(dict(phase='collect',step=len(completed),of=len(prompts),unit='prompts')),flush=True)
    assert completed==set(range(len(prompts)))
    manifest.update(state='complete',max_new_tokens=max_new,max_prompt_tokens=max_prompt)
    save();return manifest


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--raw',required=True);a.add_argument('--exclude',action='append',required=True);a.add_argument('--output',required=True);a.add_argument('--limit-per-domain',type=int,default=0)
    a=sub.add_parser('collect');a.add_argument('--prepared',required=True);a.add_argument('--output',required=True);a.add_argument('--model',required=True);a.add_argument('--model-kind',choices=['ifm_ouro','ifm_huginn'],required=True);a.add_argument('--xllm',required=True);a.add_argument('--max-new',type=int,default=128);a.add_argument('--max-prompt',type=int,default=256);a.add_argument('--resume',action='store_true');a.add_argument('--adopt-legacy-provenance')
    args=p.parse_args()
    if args.command=='prepare':prepare(args.raw,args.exclude,args.output,args.limit_per_domain)
    else:collect(args.prepared,args.output,args.model,args.model_kind,args.xllm,args.max_new,args.max_prompt,resume=args.resume,adopt_legacy_provenance=args.adopt_legacy_provenance)
if __name__=='__main__':main()
