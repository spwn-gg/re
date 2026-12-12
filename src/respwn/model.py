"""Calibrated risk models over history features.

Two kinds, compared in milestone 2 (Mark's decision): logistic regression and
gradient boosted trees. Both output a calibrated probability that a change
will need a fix within a year.
"""

from __future__ import annotations

import math
import pickle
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
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> "RiskModel":
        return pickle.loads(Path(path).read_bytes())


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
