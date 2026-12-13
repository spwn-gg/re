"""Calibrated risk models over history features.

Two kinds, compared in milestone 2 (Mark's decision): logistic regression and
gradient boosted trees. Both output a calibrated probability that a change
will need a fix within a year.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

KINDS = ("logistic", "boosted")


def transform(features: dict[str, float], names: list[str]) -> list[float]:
    """Counts and durations are heavy-tailed: log1p everything non-negative."""
    return [math.log1p(max(features.get(n, 0.0), 0.0)) for n in names]


class RiskModel:
    def __init__(self, kind: str, feature_names: list[str], seed: int = 0):
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}; expected one of {KINDS}")
        self.kind = kind
        self.feature_names = list(feature_names)
        self.seed = seed
        self._model = None

    def _build(self):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "logistic":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        from lightgbm import LGBMClassifier

        gbm = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=self.seed, verbose=-1,
        )
        return CalibratedClassifierCV(gbm, method="sigmoid", cv=3)

    def fit(
        self, rows: list[dict[str, float]], labels: list[bool], calibrate_to: list[bool] | None = None
    ) -> "RiskModel":
        """Fit on ``labels``. If ``calibrate_to`` is given (e.g. gold labels when training on
        gold+silver), map scores to probabilities of *those* labels using out-of-fold scores,
        so the output keeps its meaning: chance of a confirmed regression within a year."""
        X = np.array([transform(r, self.feature_names) for r in rows])
        y = np.array(labels, dtype=int)
        self._recal = None
        if calibrate_to is not None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import cross_val_predict

            oof = cross_val_predict(self._build(), X, y, cv=3, method="predict_proba")[:, 1]
            self._recal = LogisticRegression().fit(_logit(oof)[:, None], np.array(calibrate_to, dtype=int))
        self._model = self._build().fit(X, y)
        return self

    def predict(self, rows: list[dict[str, float]]) -> list[float]:
        X = np.array([transform(r, self.feature_names) for r in rows])
        p = self._model.predict_proba(X)[:, 1]
        if getattr(self, "_recal", None) is not None:
            p = self._recal.predict_proba(_logit(p)[:, None])[:, 1]
        return p.tolist()

    def weights(self) -> dict[str, float] | None:
        """Standardized logistic weights (per one standard deviation of log1p feature)."""
        if self.kind != "logistic":
            return None
        lr = self._model[-1]
        return dict(zip(self.feature_names, lr.coef_[0].tolist()))

    def save(self, path: str | Path) -> None:
        """``.json`` writes safe JSON weights (respwn.modelfile); any other suffix writes a pickle."""
        from respwn.modelfile import save_model

        save_model(self, path)

    @staticmethod
    def load(path: str | Path) -> "RiskModel":
        from respwn.modelfile import load_model

        return load_model(path)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Rescaled:
    """A history model whose ranking is kept but whose average is moved onto another scale.

    Repos without explicit culprit references are labelled by SZZ, which marks far more commits
    risky than confirmed regressions do (pandas: 11% vs about 4%). The per-repo model ranks well
    but its raw probabilities would put a quarter of commits in "high". Shifting its log-odds so
    its mean matches the general model's mean on the same repo keeps the buckets' meaning.
    """

    def __init__(self, inner, offset: float):
        self.inner, self.offset = inner, offset
        self.feature_names = getattr(inner, "feature_names", None)

    def predict(self, rows):
        z = _logit(np.array(self.inner.predict(rows))) + self.offset
        return (1 / (1 + np.exp(-z))).tolist()

    def weights(self):
        return self.inner.weights()


def match_mean(inner, rows, target_mean: float, iters: int = 60) -> Rescaled:
    """Find the log-odds offset that makes inner's mean prediction on rows equal target_mean."""
    z = _logit(np.array(inner.predict(rows)))
    lo, hi = -10.0, 10.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() < target_mean:
            lo = mid
        else:
            hi = mid
    return Rescaled(inner, (lo + hi) / 2)
