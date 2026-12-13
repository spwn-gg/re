"""Default risk score (Mark's decision, 2026-12-12): history model + Groundhog verdict.

A small logistic model stacks the calibrated history probability with the decision
model's low/medium/high verdict (expected level) and its needs-fix probability. The
output is calibrated to confirmed regressions. If the LLM call fails or is refused,
the history probability is returned and the result says so.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

from respwn.model import RiskModel

DEFAULT_LLM = "baseten/groundhog-1"
# Bucket cuts on the calibrated probability (Mark's decision, 2026-12-12): 15%+ high, 5%+ medium.
BUCKET_CUTS = {"high": 0.15, "medium": 0.05}


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def stack_features(history_p: float, verdict: float, needs_fix_p: float) -> list[float]:
    return [_logit(history_p), verdict, _logit(needs_fix_p)]


def bucket(p: float, cuts: dict[str, float] = BUCKET_CUTS) -> str:
    return "high" if p >= cuts["high"] else "medium" if p >= cuts["medium"] else "low"


@dataclass
class Score:
    probability: float
    bucket: str
    history_probability: float
    llm_used: bool
    llm_verdict: str | None = None
    llm_error: str | None = None


class HybridModel:
    def __init__(self, history: RiskModel, llm_model: str = DEFAULT_LLM):
        self.history = history
        self.llm_model = llm_model
        self._stack = None

    def fit_stack(self, history_ps: list[float], verdicts: list[float], needs_fix_ps: list[float], labels: list[bool]):
        """Fit on out-of-time history probabilities and cached LLM answers."""
        from sklearn.linear_model import LogisticRegression

        X = [stack_features(h, v, n) for h, v, n in zip(history_ps, verdicts, needs_fix_ps)]
        self._stack = LogisticRegression(max_iter=3000).fit(X, [int(y) for y in labels])
        return self

    def combine(self, history_p: float, verdict: float, needs_fix_p: float) -> float:
        return float(self._stack.predict_proba([stack_features(history_p, verdict, needs_fix_p)])[0, 1])

    def score(self, features: dict[str, float], llm_answer=None, llm_error: str | None = None) -> Score:
        h = self.history.predict([features])[0]
        if llm_answer is None:
            return Score(h, bucket(h), h, False, llm_error=llm_error)
        p = self.combine(h, llm_answer.signals["risk_score"], llm_answer.p_regression)
        return Score(p, bucket(p), h, True, llm_verdict=llm_answer.risk)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> "HybridModel":
        return pickle.loads(Path(path).read_bytes())
