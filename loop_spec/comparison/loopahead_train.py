"""LAD training on committed target-greedy feature records. CUDA only."""
from __future__ import annotations
import argparse
import json
import math
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from .loopahead_head import make_drafter


def pairs(data, count, seed):
    rng = random.Random(seed)
    out = [(q, rng.randrange(len(d['token_ids'])-1)) for q,d in enumerate(data) for _ in range(count)]
    rng.shuffle(out)
    return out


def batch(data, indices, horizons, device):
    features, anchors, labels, predictions = [], [], [], []
    for q,i in indices:
        d = data[q]
        features.append(d['features'][i:i+d['window']])
        anchors.append(d['token_ids'][i])
        label = torch.full((horizons,), -100, dtype=torch.long)
        following = d['token_ids'][i+1:i+1+horizons]
        label[:len(following)] = following
        labels.append(label)
        predictions.append(d['anchor_top1'][i])
    return (torch.stack(features).to(device)[:,:,None].expand(-1,-1,3,-1),
            torch.stack(anchors).long().to(device), torch.stack(labels).to(device),
            torch.stack(predictions).long().to(device))


@torch.no_grad()
def evaluate(model, data, cfg):
    model.eval()
    result = {}
    for domain in sorted({d['domain'] for d in data}):
        subset = [d for d in data if d['domain']==domain]
        indices = pairs(subset, cfg['dev_anchors_per_question'], cfg['seed']+10000)
        loss = valid = accepted = n = 0
        for j in range(0,len(indices),cfg['microbatch']):
            x,a,y,p = batch(subset,indices[j:j+cfg['microbatch']],3,'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = model(x,a,3)
            loss += float(F.cross_entropy(z.float().flatten(0,1),y.flatten(),reduction='sum'))
            valid += int((y!=-100).sum())
            prefix = ((z.argmax(-1)==y)&(y!=-100)).long().cumprod(1).sum(1)
            accepted += int(((prefix+1)*(p==a)).sum())
            n += len(y)
        result[domain] = dict(cross_entropy=loss/valid,mean_accepted_including_anchor=accepted/n)
    return dict(by_domain=result,macro_acceptance=sum(d['mean_accepted_including_anchor'] for d in result.values())/len(result),macro_cross_entropy=sum(d['cross_entropy'] for d in result.values())/len(result))


def train(root, output, cfg):
    root,output = Path(root),Path(output)
    manifest = json.loads((root/'manifest.json').read_text())
    assert manifest['state']=='complete' and manifest['audit']['zero_overlap']
    if 'contract' in manifest:
        from .loopahead_resume import verify_teacher,fingerprint_target
        verify_teacher(root,manifest['contract']['prepared_path'])
        if fingerprint_target(manifest['target']['model_path'])!=manifest['contract']['target']:raise ValueError('Target checkpoint/tokenizer changed before training')
    elif manifest['target']['model_kind']!='inkling':raise ValueError('Unversioned IFM teacher must be explicitly adopted')
    from .loopahead_resume import require_gpu_binding
    require_gpu_binding()
    assert torch.cuda.is_available(), 'Train only on allocated server GPU'
    torch.manual_seed(cfg['seed'])
    weights = torch.load(root/'projections.pt',weights_only=True,map_location='cuda')
    cfg=dict(cfg)
    if manifest['target'].get('readout_softcap'):cfg['readout_softcap']=manifest['target']['readout_softcap']
    model = make_drafter(cfg,'r1',weights['embedding'],weights['head']).cuda()
    sets = {s:[torch.load(root/r['file'],weights_only=True) for r in manifest['records'] if r['split']==s] for s in ('train','dev','confirmation')}
    assert all(sets.values())
    output.mkdir(parents=True,exist_ok=False)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
    effective = cfg['microbatch']*cfg['gradient_accumulation']
    total = cfg['epochs']*math.ceil(len(sets['train'])*cfg['anchors_per_question']/effective)
    print('::orx:: '+json.dumps(dict(phase='train',step=0,of=total,unit='updates')),flush=True)
    warmup=max(1,int(total*cfg['warmup_fraction']))
    best=(-math.inf,-math.inf)
    step=0
    with (output/'training.jsonl').open('w',buffering=1) as log:
        for epoch in range(cfg['epochs']):
            ps=pairs(sets['train'],cfg['anchors_per_question'],cfg['seed']+epoch)
            for start in range(0,len(ps),effective):
                update=ps[start:start+effective]
                lr=(cfg['learning_rate']*(step+1)/warmup if step<warmup else cfg['min_learning_rate']+.5*(cfg['learning_rate']-cfg['min_learning_rate'])*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup))))
                for group in opt.param_groups: group['lr']=lr
                opt.zero_grad(set_to_none=True)
                model.train()
                loss_value=0
                micros=math.ceil(len(update)/cfg['microbatch'])
                for offset in range(0,len(update),cfg['microbatch']):
                    x,a,y,_=batch(sets['train'],update[offset:offset+cfg['microbatch']],cfg['max_drafts'],'cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x,a)
                    loss=F.cross_entropy(z.float().flatten(0,1),y.flatten())
                    assert torch.isfinite(loss)
                    (loss/micros).backward()
                    loss_value+=float(loss.detach())/micros
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
                opt.step(); step+=1
                row=dict(step=step,total_steps=total,loss=loss_value,lr=lr,gradient_norm=float(norm))
                if step%cfg['evaluate_every']==0 or step==total:
                    metrics=evaluate(model,sets['dev'],cfg)
                    row['dev']=metrics
                    score=(metrics['macro_acceptance'],-metrics['macro_cross_entropy'])
                    if score>best:
                        best=score
                        torch.save(dict(model=model.state_dict(),config=cfg,variant='r1',step=step,dev=metrics,target=manifest['target'],upstream=manifest['upstream'],audit=manifest['audit']),output/'best.pt')
                log.write(json.dumps(row)+'\n')
                if step%10==0 or step==total:
                    print(json.dumps(row),flush=True)
                    print('::orx:: '+json.dumps(dict(phase='train',step=step,of=total,unit='updates',m={'lad_train_loss':loss_value})),flush=True)
    saved=torch.load(output/'best.pt',weights_only=True)
    model.load_state_dict(saved['model'])
    confirmation=evaluate(model,sets['confirmation'],cfg)
    (output/'summary.json').write_text(json.dumps(dict(best_step=saved['step'],dev=saved['dev'],confirmation=confirmation,training=cfg),indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--teacher',required=True);p.add_argument('--output',required=True)
    p.add_argument('--config',default='configs/comparison/loopahead_lad.json')
    a=p.parse_args();train(a.teacher,a.output,json.loads(Path(a.config).read_text()))

if __name__=='__main__': main()
