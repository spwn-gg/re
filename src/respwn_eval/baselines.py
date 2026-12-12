"""Baseline scorers. Each maps a feature dict (from the core) to a score."""

from __future__ import annotations

import hashlib
from typing import Callable

Scorer = Callable[[str, dict[str, float]], float]


def random_score(sha: str, features: dict[str, float]) -> float:
    """Deterministic pseudo-random score, so runs are reproducible."""
    return int(hashlib.sha256(sha.encode()).hexdigest()[:12], 16) / 16**12


def diff_size_score(sha: str, features: dict[str, float]) -> float:
    return features["lines_changed"]


BASELINES: dict[str, Scorer] = {
    "random": random_score,
    "diff_size": diff_size_score,
}
