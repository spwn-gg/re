"""Ranking metrics for an imbalanced risk label (base rate is about 2% on Django)."""

from __future__ import annotations

import math


def _sorted(scores: list[float], labels: list[bool]) -> list[tuple[float, bool]]:
    return sorted(zip(scores, labels), key=lambda p: -p[0])


def average_precision(scores: list[float], labels: list[bool]) -> float:
    """Area under the precision-recall curve, step-wise; ties are grouped."""
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    pairs = _sorted(scores, labels)
    ap, tp, seen, i = 0.0, 0, 0, 0
    while i < len(pairs):
        j = i
        group_tp = 0
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            group_tp += pairs[j][1]
            j += 1
        tp += group_tp
        seen = j
        ap += (group_tp / positives) * (tp / seen)
        i = j
    return ap


def roc_auc(scores: list[float], labels: list[bool]) -> float:
    """Probability a random risky commit outranks a random safe one (ties count half)."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda k: scores[k])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg = (i + j + 1) / 2  # 1-based average rank
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    rank_sum = sum(r for r, l in zip(ranks, labels) if l)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def recall_at_top(scores: list[float], labels: list[bool], fraction: float = 0.10) -> float:
    """Share of risky commits found if reviewers only look at the top ``fraction`` by score."""
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    k = max(1, math.ceil(len(scores) * fraction))
    top = _sorted(scores, labels)[:k]
    return sum(l for _, l in top) / positives


def brier(probs: list[float], labels: list[bool]) -> float:
    return sum((p - l) ** 2 for p, l in zip(probs, labels)) / len(labels)


def calibration_error(probs: list[float], labels: list[bool], bins: int = 10) -> float:
    """Expected calibration error over equal-count bins (how far 0.3 is from 30%)."""
    pairs = sorted(zip(probs, labels))
    n = len(pairs)
    err = 0.0
    for b in range(bins):
        chunk = pairs[b * n // bins:(b + 1) * n // bins]
        if chunk:
            err += len(chunk) / n * abs(sum(p for p, _ in chunk) / len(chunk) - sum(l for _, l in chunk) / len(chunk))
    return err


def summarize(scores: list[float], labels: list[bool]) -> dict[str, float]:
    n = len(labels)
    pos = sum(labels)
    return {
        "n": n,
        "risky": pos,
        "base_rate": pos / n if n else float("nan"),
        "pr_auc": average_precision(scores, labels),
        "roc_auc": roc_auc(scores, labels),
        "recall_at_10pct": recall_at_top(scores, labels, 0.10),
    }
