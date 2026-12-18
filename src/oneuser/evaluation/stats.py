"""Statistical primitives shared across L0-L4 evaluation metrics."""

from __future__ import annotations

from collections import Counter
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def mean(values: Sequence[float]) -> float:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else 0.0


def stdev(values: Sequence[float]) -> float:
    clean = [v for v in values if v is not None]
    if len(clean) < 2:
        return 0.0
    avg = sum(clean) / len(clean)
    return math.sqrt(sum((v - avg) ** 2 for v in clean) / len(clean))


def quantile(values: Sequence[float], fraction: float) -> Optional[float]:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return float(clean[0])
    pos = fraction * (len(clean) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(clean[lo])
    w = pos - lo
    return float(clean[lo] * (1 - w) + clean[hi] * w)


def distribution(
    values: Iterable[str], support: Optional[Sequence[str]] = None
) -> Dict[str, float]:
    counts = Counter(values)
    labels = list(support) if support is not None else sorted(counts)
    total = sum(counts[label] for label in labels)
    if total == 0:
        return {label: 0.0 for label in labels}
    return {label: counts[label] / total for label in labels}


def js_divergence(
    left: Dict[str, float],
    right: Dict[str, float],
    support: Optional[Sequence[str]] = None,
) -> float:
    labels = list(support) if support is not None else sorted(set(left) | set(right))
    if not labels:
        return 0.0
    left_total = sum(max(0.0, left.get(label, 0.0)) for label in labels)
    right_total = sum(max(0.0, right.get(label, 0.0)) for label in labels)
    if left_total <= 0.0 and right_total <= 0.0:
        return 0.0
    if left_total <= 0.0 or right_total <= 0.0:
        return 1.0

    def term(prob: float, mix: float) -> float:
        return prob * math.log2(prob / mix) if prob > 0.0 and mix > 0.0 else 0.0

    total = 0.0
    for label in labels:
        p = max(0.0, left.get(label, 0.0)) / left_total
        q = max(0.0, right.get(label, 0.0)) / right_total
        m = 0.5 * (p + q)
        total += 0.5 * term(p, m) + 0.5 * term(q, m)
    return min(1.0, max(0.0, total))


def survival_curve(
    lengths: Sequence[int],
    horizon: int,
    observed_events: Optional[Sequence[bool]] = None,
) -> List[float]:
    if not lengths or horizon <= 0:
        return [0.0] * max(0, horizon)
    events = list(observed_events) if observed_events is not None else [True] * len(lengths)
    if len(events) != len(lengths):
        raise ValueError("observed_events must align with lengths")
    if any(length < 0 for length in lengths):
        raise ValueError("survival lengths must be non-negative")
    survival = 1.0 - sum(
        1 for length, ev in zip(lengths, events) if length == 0 and ev
    ) / len(lengths)
    curve: List[float] = []
    for step in range(1, horizon + 1):
        curve.append(survival)
        at_risk = sum(1 for length in lengths if length >= step)
        observed = sum(
            1 for length, ev in zip(lengths, events) if ev and length == step
        )
        if at_risk:
            survival *= 1.0 - observed / at_risk
    return curve


def survival_distance(left: Sequence[float], right: Sequence[float]) -> float:
    horizon = max(len(left), len(right))
    if horizon == 0:
        return 0.0
    return (
        sum(
            abs(
                (left[i] if i < len(left) else 0.0)
                - (right[i] if i < len(right) else 0.0)
            )
            for i in range(horizon)
        )
        / horizon
    )


def quantile_bins(values: Sequence[float], bins: int) -> List[float]:
    clean = sorted(v for v in values if v is not None)
    if not clean or bins < 2:
        return []
    edges: List[float] = []
    for idx in range(1, bins):
        edge = quantile(clean, idx / bins)
        if edge is not None and (not edges or edge > edges[-1]):
            edges.append(edge)
    return edges


def bin_labels(values: Sequence[Optional[float]], edges: Sequence[float]) -> List[str]:
    labels: List[str] = []
    for val in values:
        if val is None:
            labels.append("unknown")
            continue
        pos = 0
        for edge in edges:
            if val > edge:
                pos += 1
            else:
                break
        labels.append(f"b{pos}")
    return labels


def bin_support(edges: Sequence[float]) -> List[str]:
    return [f"b{idx}" for idx in range(len(edges) + 1)] + ["unknown"]


def macro_f1(
    pairs: Sequence[Tuple[str, str]], labels: Optional[Sequence[str]] = None
) -> Tuple[Dict[str, dict], float]:
    universe = (
        sorted({t for t, _ in pairs} | {p for _, p in pairs if p})
        if labels is None
        else list(labels)
    )
    per_class: Dict[str, dict] = {}
    total = 0.0
    for label in universe:
        tp = sum(1 for t, p in pairs if t == label and p == label)
        fp = sum(1 for t, p in pairs if t != label and p == label)
        fn = sum(1 for t, p in pairs if t == label and p != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t, _ in pairs if t == label),
        }
        total += f1
    return (per_class, total / len(universe) if universe else 0.0)


def reciprocal_rank(ranking: Sequence[str], target: str) -> float:
    for pos, cand in enumerate(ranking, 1):
        if str(cand) == str(target):
            return 1.0 / pos
    return 0.0


def pearson(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    pairs = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    if len(pairs) < 2:
        return None
    lm = sum(a for a, _ in pairs) / len(pairs)
    rm = sum(b for _, b in pairs) / len(pairs)
    cov = sum((a - lm) * (b - rm) for a, b in pairs)
    lv = sum((a - lm) ** 2 for a, _ in pairs)
    rv = sum((b - rm) ** 2 for _, b in pairs)
    if lv <= 0 or rv <= 0:
        return None
    return cov / math.sqrt(lv * rv)


def scaled_abs_diff(real: float, sim: float, scale: float) -> float:
    if scale <= 0:
        return 0.0 if abs(sim - real) < 1e-9 else 1.0
    return min(1.0, abs(sim - real) / scale)
