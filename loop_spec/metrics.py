"""Small dependency-free analysis helpers; undefined metrics remain null."""

from __future__ import annotations
import math
import random
import statistics


def binary_metrics(prob, labels, bins=10):
    if len(prob) != len(labels) or not prob:
        raise ValueError("Nonempty aligned probabilities and labels required")
    if any(not 0 <= p <= 1 for p in prob) or any(y not in (0, 1) for y in labels):
        raise ValueError("Invalid probabilities or binary labels")
    pairs = sorted(zip(prob, labels))
    positives = sum(labels)
    negatives = len(labels) - positives
    wins, seen_neg, at = 0.0, 0, 0
    while at < len(pairs):
        end = at + 1
        while end < len(pairs) and pairs[end][0] == pairs[at][0]:
            end += 1
        pos = sum(y for _, y in pairs[at:end])
        neg = end - at - pos
        wins += pos * (seen_neg + 0.5 * neg)
        seen_neg += neg
        at = end
    ece = 0.0
    for b in range(bins):
        bucket = [(p, y) for p, y in pairs if min(int(p * bins), bins - 1) == b]
        if bucket:
            ece += (
                abs(
                    statistics.mean(p for p, _ in bucket)
                    - statistics.mean(y for _, y in bucket)
                )
                * len(bucket)
                / len(pairs)
            )
    return {
        "n": len(labels),
        "agreement": positives / len(labels),
        "auroc": wins / (positives * negatives) if positives and negatives else None,
        "ece": ece,
        "brier": statistics.mean((p - y) ** 2 for p, y in pairs),
    }


def summarize(values):
    if not values:
        return {"n": 0, "median": None, "iqr": None}
    if len(values) == 1:
        q1 = q3 = values[0]
    else:
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {
        "n": len(values),
        "median": statistics.median(values),
        "iqr": q3 - q1,
        "min": min(values),
        "max": max(values),
    }


def paired_ci(a, b, *, seed=20261202, samples=2000):
    if not a or len(a) != len(b):
        raise ValueError("Paired nonempty observations required")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    boot = sorted(
        statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(samples)
    )
    return {
        "mean_delta": statistics.mean(diffs),
        "low": boot[int(0.025 * samples)],
        "high": boot[min(samples - 1, int(0.975 * samples))],
        "paired_n": len(diffs),
    }


def split_for_request(request_id: str, seed=20261202):
    import hashlib

    value = (
        int(hashlib.sha256(f"{seed}:{request_id}".encode()).hexdigest()[:8], 16) % 10
    )
    return "train" if value < 6 else "calibration" if value < 8 else "eval"


def rank_correlation(a, b):
    if len(a) < 2 or len(a) != len(b):
        return None

    def ranks(values):
        out = [0.0] * len(values)
        order = sorted(range(len(values)), key=values.__getitem__)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            for idx in order[start:end]:
                out[idx] = (start + end - 1) / 2
            start = end
        return out

    x, y = ranks(a), ranks(b)
    mx, my = statistics.mean(x), statistics.mean(y)
    den = math.sqrt(sum((v - mx) ** 2 for v in x) * sum((v - my) ** 2 for v in y))
    return sum((v - mx) * (w - my) for v, w in zip(x, y)) / den if den else None
