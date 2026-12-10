"""CPU-side immutable collection contracts, validation and atomic checkpoints.

No model or CUDA imports. Tensor validation loads saved tensors on CPU only.
Legacy adoption is explicit and supports only the single approved Ouro pilot.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
import subprocess
from pathlib import Path

FEATURE_VERSION='ifm-normalized-core-r1-window64-v2'
LEGACY_COMMIT='dcc8843f6fb071570a0d0365183cb876303b61bf'
LEGACY_SOURCE_SHA='60d7bb00fa9587738a77d35583ac2d211a93100c46ab78166c24e900a3e1cea3'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def atomic_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

@contextmanager
def collection_lock(output):
    import fcntl
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'.collection.lock').open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another collector owns this output directory')
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def fingerprint_target(model_path):
    root=Path(model_path)
    index=root/'model.safetensors.index.json'
    names=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {p.name for p in root.glob('*.safetensors')}
    if not names:raise ValueError('No target checkpoint shards')
    checkpoints={}
    for name in sorted(names):
        if Path(name).name!=name:raise ValueError('Unsafe checkpoint shard path')
        checkpoints[name]=dict(size=(root/name).stat().st_size,sha256=sha(root/name))
    tokenizer={}
    for path in sorted(root.rglob('*')):
        if path.is_file() and ('tokenizer' in str(path.relative_to(root)) or path.name in ('special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','sentencepiece.bpe.model')):
            tokenizer[str(path.relative_to(root))]=sha(path)
    if not tokenizer:raise ValueError('No tokenizer assets fingerprinted')
    return dict(config_sha256=sha(root/'config.json'),checkpoint_index_sha256=sha(index) if index.exists() else None,checkpoints=checkpoints,tokenizer=tokenizer)

def require_gpu_binding():
    import re
    value=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',value):
        raise RuntimeError('Collector/trainer requires exactly one explicit GPU UUID inherited from the coordinator; visibility will never be broadened')
    return value


def make_contract(prepared,model_path,model_kind,max_new,max_prompt,xllm):
    prepared=Path(prepared)
    audit=json.loads((prepared/'audit.json').read_text())
    if sha(prepared/'prompts.jsonl')!=audit['prompt_sha256']:raise ValueError('Prepared prompt hash changed')
    for item in audit['exclusions']:
        if sha(item['path'])!=item['sha256']:raise ValueError('Evaluation exclusion changed')
    return dict(feature_version=FEATURE_VERSION,model_kind=model_kind,target=fingerprint_target(model_path),
        prepared_path=str(prepared.resolve()),audit_sha256=canonical(audit),prompt_sha256=audit['prompt_sha256'],max_new_tokens=max_new,max_prompt_tokens=max_prompt,
        xllm_revision=subprocess.check_output(['git','-C',str(xllm),'rev-parse','HEAD'],text=True).strip(),
        per_record_seed='42+original_index',window=64,feature_depth=1)

def validate_manifest_layout(manifest,prompts):
    by_id={r['id']:i for i,r in enumerate(prompts)}
    if len(by_id)!=len(prompts):raise ValueError('Duplicate prepared prompt IDs')
    seen=set();files=set();indices=[]
    for row in manifest['records']:
        if row['id'] not in by_id:raise ValueError('Feature ID not in original prompts')
        index=by_id[row['id']]
        if row.get('index',index)!=index:raise ValueError('Original feature index mismatch')
        if row['file']!=f'feature_{index:06d}.pt':raise ValueError('Feature filename/index mismatch')
        prompt=prompts[index]
        if any(row[k]!=prompt[k] for k in ('domain','split')):raise ValueError('Feature domain/split mismatch')
        if index in seen or row['file'] in files:raise ValueError('Duplicate feature record')
        seen.add(index);files.add(row['file']);indices.append(index)
    if indices!=sorted(indices):raise ValueError('Feature records not in original index order')
    for row in manifest.get('skipped',[]):
        index=row['index']
        if index in seen or not 0<=index<len(prompts) or row['id']!=prompts[index]['id']:raise ValueError('Invalid/duplicate skipped record')
        seen.add(index)
    return seen

def validate_tensors(root,manifest,prompts,*,allow_legacy=False):
    import torch
    root=Path(root)
    completed=validate_manifest_layout(manifest,prompts)
    projections=root/'projections.pt'
    if not allow_legacy and sha(projections)!=manifest['projections_sha256']:raise ValueError('Frozen projection hash mismatch')
    weights=torch.load(projections,map_location='cpu',weights_only=True)
    embedding,head=weights['embedding'],weights['head']
    if embedding.ndim!=2 or embedding.shape!=head.shape or not torch.isfinite(embedding).all() or not torch.isfinite(head).all():raise ValueError('Invalid frozen projection tensors')
    vocab,dim=head.shape
    expected={r['file'] for r in manifest['records']}
    actual={p.name for p in root.glob('feature_*.pt')}
    if actual!=expected:raise ValueError(f'Untracked or missing feature files: {sorted(actual^expected)}')
    for row in manifest['records']:
        path=root/row['file'];actual_sha=sha(path)
        if not allow_legacy and actual_sha!=row['sha256']:raise ValueError('Feature checksum changed')
        item=torch.load(path,map_location='cpu',weights_only=True)
        feature,tokens,anchor=item['features'],item['token_ids'],item['anchor_top1']
        if item['window']!=64 or feature.ndim!=2 or feature.shape[1]!=dim or tokens.ndim!=1 or anchor.ndim!=1:raise ValueError('Feature geometry invalid')
        if tokens.dtype!=torch.long or anchor.dtype!=torch.long or len(tokens)<2 or len(feature)!=64+len(tokens)-1 or len(anchor)!=len(tokens)-1:raise ValueError('Feature label alignment invalid')
        if item['domain']!=row['domain'] or not torch.isfinite(feature).all():raise ValueError('Feature contents invalid')
        if int(tokens.min())<0 or int(tokens.max())>=vocab or int(anchor.min())<0 or int(anchor.max())>=vocab:raise ValueError('Out-of-vocabulary feature labels')
        if not 0<=int(item['output_offset'])<64:raise ValueError('Invalid teacher output offset')
        row.update(index=int(row['file'][8:-3]),sha256=actual_sha)
    return completed

def adopt_legacy(root,prepared,contract,provenance):
    root,prepared=Path(root),Path(prepared)
    manifest=json.loads((root/'manifest.json').read_text())
    source=json.loads(Path(provenance).read_text())
    if source['commit']!=LEGACY_COMMIT or source['config']['model']!='ifm_ouro' or source['config']['comparison']['task']!='loopahead_pilot':raise ValueError('Unapproved legacy provenance')
    if source['config']['comparison']['max_new_tokens']!=64 or contract['max_new_tokens']!=64 or contract['max_prompt_tokens']!=256:raise ValueError('Legacy generation configuration differs')
    audit=json.loads((prepared/'audit.json').read_text())
    if manifest['audit']!=audit or manifest['upstream']!=audit['upstream'] or not audit['zero_overlap']:raise ValueError('Legacy audit mismatch')
    target=manifest['target']
    if target['model_kind']!='ifm_ouro' or target['config_sha256']!=contract['target']['config_sha256']:raise ValueError('Legacy target/config mismatch')
    if Path(target['model_path']).resolve()!=Path(source['root'],'models',source['config']['local_dir']).resolve():raise ValueError('Legacy model path mismatch')
    prompts=[]
    with (prepared/'prompts.jsonl').open() as stream:prompts=[json.loads(line) for line in stream if line.strip()]
    if manifest.get('contract') is not None:raise ValueError('Legacy adoption already performed; use resume')
    expected=json.loads((Path(__file__).resolve().parents[2]/'configs/comparison/loopahead_legacy_ouro_assets.json').read_text())
    for asset in expected['files']:
        relative=asset['path'].split('models/IFM__LoopedLM-P1-moe-ouro-500b/',1)[1]
        if relative in contract['target']['checkpoints']:
            actual=contract['target']['checkpoints'][relative]['sha256']
        elif relative=='config.json':actual=contract['target']['config_sha256']
        elif relative=='model.safetensors.index.json':actual=contract['target']['checkpoint_index_sha256']
        else:actual=contract['target']['tokenizer'].get(relative)
        if actual!=asset['sha256']:raise ValueError('Legacy target/tokenizer differs from approved migrated asset hashes')
    if not manifest.get('startup_parity',{}).get('top1_equal'):raise ValueError('Legacy startup parity absent')
    validate_tensors(root,manifest,prompts,allow_legacy=True)
    original=(root/'manifest.json').read_bytes()
    with (root/'manifest.legacy.json').open('xb') as stream:stream.write(original)
    manifest.update(contract=contract,projections_sha256=sha(root/'projections.pt'),skipped=[],
        legacy_adoption=dict(commit=LEGACY_COMMIT,collector_source_sha256=LEGACY_SOURCE_SHA,provenance_sha256=sha(provenance),
            historical_hashes_recorded=False,note='Approved immutable-source reconstruction; target/tokenizer fingerprints first recorded at adoption, not retroactively claimed as historical evidence.'))
    atomic_json(root/'manifest.json',manifest)
    return manifest


def verify_teacher(root,prepared):
    root,prepared=Path(root),Path(prepared)
    manifest=json.loads((root/'manifest.json').read_text())
    audit=json.loads((prepared/'audit.json').read_text())
    if manifest['audit']!=audit:raise ValueError('Teacher/prepared audit differs')
    if manifest.get('contract',{}).get('feature_version')!=FEATURE_VERSION:raise ValueError('Unversioned teacher; explicitly adopt legacy before training')
    if sha(prepared/'prompts.jsonl')!=manifest['contract']['prompt_sha256']:raise ValueError('Prepared prompts changed')
    with (prepared/'prompts.jsonl').open() as stream:prompts=[json.loads(line) for line in stream if line.strip()]
    completed=validate_tensors(root,manifest,prompts)
    if manifest['state']=='complete' and completed!=set(range(len(prompts))):raise ValueError('Complete teacher has missing inputs')
    return dict(state=manifest['state'],usable=len(manifest['records']),skipped=len(manifest.get('skipped',[])),remaining=len(prompts)-len(completed))


def main():
    import argparse
    p=argparse.ArgumentParser(description='CPU-only saved tensor validation; no model or CUDA calls')
    p.add_argument('--teacher',required=True);p.add_argument('--prepared',required=True)
    a=p.parse_args();print(json.dumps(verify_teacher(a.teacher,a.prepared)),flush=True)
if __name__=='__main__':main()
