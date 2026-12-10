"""Fixed-prefix native q1/q8/primitive logit diagnostics; no speed claims."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import hashlib
from pathlib import Path

from .inkling_incremental import NativeB1CacheContext, _inference_mode
from .inkling_recurrent_primitives import InklingRecurrentPrimitives


@contextmanager
def decode_threshold(cache, threshold):
    saved = []
    seen = set()
    for *_, builder, table in cache.entries:
        if id(builder) not in seen and hasattr(builder, 'reorder_batch_threshold'):
            seen.add(id(builder))
            saved.append((builder, builder.reorder_batch_threshold))
            if threshold is not None:
                builder.reorder_batch_threshold = threshold
    try:
        yield
    finally:
        for builder, original in saved:
            builder.reorder_batch_threshold = original


def distribution_metrics(reference, candidate):
    """Temperature-one logit analysis, separate from greedy decoding at T=0."""
    log_p=reference.double().log_softmax(dim=-1)
    log_q=candidate.double().log_softmax(dim=-1)
    p,q=log_p.exp(),log_q.exp()
    return {'temperature1_tv_vs_q1':float((p-q).abs().sum()*0.5),
            'temperature1_kl_q1_to_path':max(0.0,float((p*(log_p-log_q)).sum())),
            'temperature1_kl_path_to_q1':max(0.0,float((q*(log_q-log_p)).sum()))}


def check_distribution_metrics():
    import math
    import torch
    p=torch.tensor([math.log(.5),math.log(.5)],dtype=torch.float64)
    q=torch.tensor([math.log(.75),math.log(.25)],dtype=torch.float64)
    metrics=distribution_metrics(p,q)
    if abs(metrics['temperature1_tv_vs_q1']-.25)>1e-12 or abs(metrics['temperature1_kl_q1_to_path']-.5*math.log(4/3))>1e-12:
        raise RuntimeError('Temperature-one distribution summary failed its CPU numeric contract')
    shifted=distribution_metrics(q,q+7)
    if shifted['temperature1_tv_vs_q1']>1e-12:raise RuntimeError('Probability distance incorrectly depends on constant logit shift')


def compare_teacher_logits(paths, teacher_ids, *, candidate_ids=None):
    """All paths predict identical fixed teacher prefixes, never own continuations."""
    reference = paths['q1_monolithic']
    output = {}
    for name, logits in paths.items():
        rows = []
        for position, row in enumerate(logits):
            top = row.float().topk(2)
            wanted = int(teacher_ids[position])
            other = int(candidate_ids[position]) if candidate_ids is not None and position < len(candidate_ids) else None
            entry = {'position': position, 'argmax': int(top.indices[0]),
                     'runner_up': int(top.indices[1]),
                     'top2_margin': float(top.values[0] - top.values[1]),
                     'teacher_token': wanted, 'teacher_logit': float(row[wanted]),
                     'teacher_is_argmax': int(top.indices[0]) == wanted,
                     'max_abs_logit_vs_q1': float((row.float() - reference[position].float()).abs().max())}
            entry.update(distribution_metrics(reference[position],row))
            if other is not None:
                entry.update(candidate_token=other, candidate_logit=float(row[other]),
                             teacher_minus_candidate=float(row[wanted] - row[other]))
            rows.append(entry)
        mismatches = [row['position'] for row in rows if not row['teacher_is_argmax']]
        q1_mismatches = [i for i in range(len(logits))
                         if int(logits[i].argmax()) != int(reference[i].argmax())]
        output[name] = {'positions': rows, 'teacher_mismatch_positions': mismatches,
                        'first_teacher_mismatch': mismatches[0] if mismatches else None,
                        'first_q1_mismatch': q1_mismatches[0] if q1_mismatches else None,
                        'q1_argmax_mismatch_count':len(q1_mismatches),
                        'max_temperature1_tv_vs_q1':max(r['temperature1_tv_vs_q1'] for r in rows),
                        'max_temperature1_kl_q1_to_path':max(r['temperature1_kl_q1_to_path'] for r in rows)}
    return output


def saved_qpath_inputs(saved_run, request_id, tokenizer, *, candidate_method='ours_fine7'):
    """Rebuild the frozen prompt with the same formatter; validate provenance."""
    from ..phase1.prompts import format_prompt_for_inkling
    source = Path(saved_run)
    prompts = json.loads((source / 'frozen_development_prompts.json').read_text())
    ar_rows = json.loads((source / 'ar.json').read_text())['rows']
    if candidate_method not in ('ours_fine7','dspark_k7'):
        raise ValueError('Unknown saved candidate method')
    candidate_rows = json.loads((source / (candidate_method+'.json')).read_text())['rows']
    prompt = next(row for row in prompts if row['id'] == request_id)
    ar = next(row for row in ar_rows if row['request_id'] == request_id)
    candidate = next(row for row in candidate_rows if row['request_id'] == request_id)
    digest = hashlib.sha256(prompt['prompt'].encode()).hexdigest()
    if prompt.get('input_sha256') != digest:
        raise ValueError('Frozen saved prompt content hash differs')
    ids = format_prompt_for_inkling(tokenizer, prompt)
    if len(ids) != ar['prompt_len']:
        raise ValueError(f"Reconstructed prompt length {len(ids)} != saved {ar['prompt_len']}")
    teacher, alternative = ar['token_ids'], candidate['token_ids']
    if not teacher or len(teacher) != len(alternative):
        raise ValueError('Saved teacher/candidate trajectories must have matching nonzero lengths')
    return ids, teacher, alternative, {
        'saved_run': str(source), 'request_id': request_id, 'prompt_sha256': digest,
        'candidate_method':candidate_method,
        'prompt_token_sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
        'saved_prompt_length_verified': True,
        'prompt_token_identity_limit': 'saved gate retained raw prompts and lengths, not original token ID hashes',
    }


@_inference_mode
def teacher_forced_qpath(runner, prompt_ids, teacher_ids, *, capacity=512, candidate_ids=None):
    """ONE original monolithic prompt prefill; restore its actual cache per path.

    q8_auto keeps native AR metadata's threshold; q8_decode temporarily sets the
    threshold to 8 and records actual decode/prefill routing. This separates the
    q-length effect from backend routing. No tolerance is used for greedy parity.
    """
    import torch
    if not prompt_ids or not teacher_ids or len(prompt_ids) + len(teacher_ids) + 1 > capacity:
        raise ValueError('Invalid prompt, teacher trajectory, or capacity')
    model, device = runner.model.model, runner.device
    cache = NativeB1CacheContext(runner, capacity)
    primitives = InklingRecurrentPrimitives(model)
    positions = torch.arange(len(prompt_ids), device=device, dtype=torch.long)
    ids = torch.tensor(prompt_ids, device=device, dtype=torch.long)
    prefill_audit = {}
    with cache.forward(positions, audit=prefill_audit):
        hidden = model(positions, model.embed_input_ids(ids))
        if isinstance(hidden, tuple): hidden = hidden[0]
        first_logits = runner.model.compute_logits(hidden[-1:])[0].float().cpu()
    snapshot = cache.snapshot_prefix(len(prompt_ids))
    paths, audits = {}, {}
    # Input teacher token i predicts teacher token i+1; first logits came from
    # the original prompt. Never include an already divergent generated token.
    for name, chunk, threshold, use_primitives in (
        ('q1_monolithic', 1, None, False), ('q8_auto', 8, None, False),
        ('q8_decode', 8, 8, False), ('q1_primitives', 1, None, True),
    ):
        cache.reset()
        cache.restore_prefix(snapshot)
        rows, metadata = [first_logits], []
        with decode_threshold(cache, threshold):
            for offset in range(0, len(teacher_ids) - 1, chunk):
                tokens = teacher_ids[offset:min(offset + chunk, len(teacher_ids) - 1)]
                pos = torch.arange(len(prompt_ids) + offset, len(prompt_ids) + offset + len(tokens),
                                   device=device, dtype=torch.long)
                token_tensor = torch.tensor(tokens, device=device, dtype=torch.long)
                audit = {}
                with cache.forward(pos, audit=audit):
                    embeds = model.embed_input_ids(token_tensor)
                    if use_primitives:
                        carry = primitives.prelude(pos, embeds)
                        for _ in range(primitives.total_depth): primitives.advance(carry)
                        hidden = primitives.coda(carry)
                    else:
                        hidden = model(pos, embeds)
                        if isinstance(hidden, tuple): hidden = hidden[0]
                    logits = runner.model.compute_logits(hidden).float().cpu()
                rows.extend(logits.unbind(0))
                metadata.append(audit)
        paths[name] = torch.stack(rows)
        audits[name] = metadata
    return {'diagnostic': 'fixed_teacher_prefix_native_qpaths', 'formal_speed_eligible': False,
            'prompt_tokens': len(prompt_ids), 'teacher_tokens': len(teacher_ids),
            'prefill_count': 1, 'prefill_metadata': prefill_audit,
            'paths': compare_teacher_logits(paths, teacher_ids, candidate_ids=candidate_ids),
            'metadata': audits,
            'distribution_analysis':{'temperature':1.0,'decoding_temperature':0.0,
                'scope':'fixed-prefix eager logits, not the empirical output distribution of the current CUDA-graph implementation'}}


def main():
    from .inkling_baselines import VLLMFullPrefixOracle
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt-ids', type=Path)
    parser.add_argument('--teacher-ids', type=Path)
    parser.add_argument('--saved-run', type=Path)
    parser.add_argument('--request-id')
    parser.add_argument('--candidate-method',choices=('ours_fine7','dspark_k7'),default='ours_fine7')
    parser.add_argument('--candidate-ids', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--max-model-len', type=int, default=1024)
    args = parser.parse_args()
    if args.saved_run:
        if not args.request_id or args.prompt_ids or args.teacher_ids or args.candidate_ids:
            parser.error('--saved-run requires --request-id and excludes explicit token-array inputs')
    elif not args.prompt_ids or not args.teacher_ids:
        parser.error('provide --saved-run/--request-id or --prompt-ids/--teacher-ids')
    check_distribution_metrics()
    oracle = VLLMFullPrefixOracle(args.model, max_model_len=args.max_model_len)
    provenance = None
    if args.saved_run:
        prompt, teacher, candidate, provenance = saved_qpath_inputs(
            args.saved_run, args.request_id, oracle.llm.get_tokenizer(),candidate_method=args.candidate_method)
    else:
        prompt, teacher = json.loads(args.prompt_ids.read_text()), json.loads(args.teacher_ids.read_text())
        candidate = json.loads(args.candidate_ids.read_text()) if args.candidate_ids else None
    result = teacher_forced_qpath(oracle.runner, prompt, teacher,
                                 capacity=args.capacity, candidate_ids=candidate)
    if provenance is not None:
        result['input_provenance'] = provenance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({name: {key: value for key, value in row.items() if key != 'positions'}
                      for name, row in result['paths'].items()}), flush=True)


if __name__ == '__main__': main()
