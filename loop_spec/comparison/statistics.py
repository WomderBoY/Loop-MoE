"""Request-paired statistics; no GPU or third-party dependencies."""
from __future__ import annotations

import random


def paired_summary(reference, candidate, *, samples=2000, seed=20261210):
    """Ratio of pooled throughput, resampling requests rather than individual tokens.

    This is defined only when both methods produced the identical token sequence
    for every request. A failed greedy correctness gate cannot yield a speedup.
    """
    a = {r['request_id']: r for r in reference}
    b = {r['request_id']: r for r in candidate}
    if len(a) != len(reference) or len(b) != len(candidate) or a.keys() != b.keys() or not a:
        raise ValueError('Require matching nonempty unique request sets')
    mismatches = []
    for rid in a:
        x, y = a[rid]['token_ids'], b[rid]['token_ids']
        if x != y:
            pos = next((i for i, (u,v) in enumerate(zip(x,y)) if u != v), min(len(x),len(y)))
            mismatches.append({'request_id': rid, 'first_mismatch': pos,
                               'reference_token': x[pos] if pos < len(x) else None,
                               'candidate_token': y[pos] if pos < len(y) else None,
                               'reference_length': len(x), 'candidate_length': len(y)})
    result = {'requests': len(a), 'exact_requests': len(a)-len(mismatches),
              'exact_rate': (len(a)-len(mismatches))/len(a), 'divergences': mismatches,
              'eligible_for_speed_comparison': not mismatches}
    if mismatches:
        return result
    for key in ('total_wall_ms', 'decode_wall_ms', 'decode_device_ms'):
        ids = [rid for rid in a if a[rid]['decode_tokens'] > 0 and b[rid]['decode_tokens'] > 0]
        if not ids:
            continue
        def ratio(draw):
            ta, tb = sum(a[i][key] for i in draw), sum(b[i][key] for i in draw)
            na, nb = sum(a[i]['decode_tokens'] for i in draw), sum(b[i]['decode_tokens'] for i in draw)
            return (ta/na)/(tb/nb)
        rng = random.Random(seed)
        boot = sorted(ratio(rng.choices(ids, k=len(ids))) for _ in range(samples))
        result[key+'_speedup'] = {'estimate': ratio(ids), 'ci95': [boot[int(.025*samples)], boot[min(samples-1,int(.975*samples))]],
                                 'bootstrap_unit': 'request', 'bootstrap_samples': samples}
    return result
