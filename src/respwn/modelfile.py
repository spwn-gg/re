"""Model files as plain JSON (Mark's decision, 2026-12-13: ship the general model as JSON weights).

A pickle runs code when it is loaded, so a downloaded model must never be one. JSON model files
hold only numbers and names: the logistic history model (scaler, weights, optional recalibration),
an optional log-odds offset (per-repo SZZ models), the LLM stacking weights, fast-track cut-offs
and the repo profile. Loading one rebuilds small numpy predictors; scikit-learn is not needed.

Only logistic history models can be written; boosted trees stay in local pickles.
``load_model`` reads ``.json`` as JSON and anything else as a pickle the user trained themselves.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from respwn.model import Rescaled, RiskModel, transform

FORMAT = "respwn-model"
VERSION = 1


class LinearHistoryModel:
    """Frozen logistic history model: log1p features, standardize, logistic, optional recalibration."""

    def __init__(self, feature_names, mean, scale, coef, intercept, recal=None):
        self.feature_names = list(feature_names)
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.coef, self.intercept = np.asarray(coef, float), float(intercept)
        self.recal = None if recal is None else (float(recal[0]), float(recal[1]))

    def predict(self, rows):
        X = (np.array([transform(r, self.feature_names) for r in rows]) - self.mean) / self.scale
        p = _sigmoid(X @ self.coef + self.intercept)
        if self.recal is not None:
            p = _sigmoid(self.recal[0] * _logit(p) + self.recal[1])
        return p.tolist()

    def weights(self):
        return dict(zip(self.feature_names, self.coef.tolist()))


class LinearStack:
    """Frozen stacking logistic regression, with the predict_proba shape HybridModel expects."""

    def __init__(self, coef, intercept):
        self.coef, self.intercept = np.asarray(coef, float), float(intercept)

    def predict_proba(self, X):
        p = _sigmoid(np.asarray(X, float) @ self.coef + self.intercept)
        return np.column_stack([1 - p, p])


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _history_to_dict(m) -> dict:
    if isinstance(m, Rescaled):
        return {"type": "rescaled", "offset": float(m.offset), "inner": _history_to_dict(m.inner)}
    if isinstance(m, LinearHistoryModel):
        return {"type": "logistic", "features": m.feature_names, "mean": m.mean.tolist(),
                "scale": m.scale.tolist(), "coef": m.coef.tolist(), "intercept": m.intercept,
                "recal": None if m.recal is None else list(m.recal)}
    if isinstance(m, RiskModel):
        if m.kind != "logistic":
            raise ValueError("only logistic history models can be saved as JSON")
        scaler, lr = m._model[0], m._model[-1]
        recal = getattr(m, "_recal", None)
        return {"type": "logistic", "features": m.feature_names, "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                "recal": None if recal is None else [float(recal.coef_[0][0]), float(recal.intercept_[0])]}
    raise ValueError(f"cannot save history model of type {type(m).__name__} as JSON")


def _history_from_dict(d: dict):
    if d["type"] == "rescaled":
        return Rescaled(_history_from_dict(d["inner"]), d["offset"])
    if d["type"] == "logistic":
        return LinearHistoryModel(d["features"], d["mean"], d["scale"], d["coef"], d["intercept"], d.get("recal"))
    raise ValueError(f"unknown history model type {d['type']!r}")


def _stack_to_dict(stack) -> dict | None:
    if stack is None:
        return None
    if isinstance(stack, LinearStack):
        return {"coef": stack.coef.tolist(), "intercept": stack.intercept}
    return {"coef": stack.coef_[0].tolist(), "intercept": float(stack.intercept_[0])}


def _profile_dict(profile) -> dict | None:
    if profile is None or isinstance(profile, dict):
        return profile
    return dict(profile.__dict__)


def to_dict(model) -> dict:
    from respwn.hybrid import HybridModel

    out: dict = {"format": FORMAT, "version": VERSION}
    if not isinstance(model, HybridModel):
        out["history"] = _history_to_dict(model)
        return out
    out |= {
        "history": _history_to_dict(model.history),
        "llm_model": model.llm_model,
        "stack": _stack_to_dict(model._stack),
        "cut_history": getattr(model, "cut_history", None),
        "cut_combined": getattr(model, "cut_combined", None),
        "mode": getattr(model, "mode", None),
        "profile": _profile_dict(getattr(model, "profile", None)),
    }
    return out


def from_dict(d: dict):
    if d.get("format") != FORMAT:
        raise ValueError("not a respwn model file")
    if d.get("version", 0) > VERSION:
        raise ValueError(f"model file version {d['version']} is newer than this respwn understands ({VERSION})")
    history = _history_from_dict(d["history"])
    if "llm_model" not in d:
        return history
    from respwn.hybrid import HybridModel

    model = HybridModel(history, d["llm_model"])
    if d.get("stack"):
        model._stack = LinearStack(d["stack"]["coef"], d["stack"]["intercept"])
    model.cut_history, model.cut_combined = d.get("cut_history"), d.get("cut_combined")
    if d.get("mode"):
        model.mode = d["mode"]
    if d.get("profile"):
        model.profile = dict(d["profile"])
    return model


def save_json(model, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_dict(model), indent=1) + "\n")


def load_model(path: str | Path):
    """``.json``: safe JSON weights. Anything else: a pickle, so only load files you made yourself."""
    path = Path(path)
    if path.suffix == ".json":
        return from_dict(json.loads(path.read_text()))
    return pickle.loads(path.read_bytes())


def save_model(model, path: str | Path) -> None:
    path = Path(path)
    if path.suffix == ".json":
        save_json(model, path)
    else:
        path.write_bytes(pickle.dumps(model))


# The general model shipped with respwn (built by `respwn-eval train-general`, then exported).
BUNDLED_GENERAL = Path(__file__).parent / "models" / "general.json"


def default_general() -> Path:
    if not BUNDLED_GENERAL.exists():
        raise FileNotFoundError(
            f"no bundled general model at {BUNDLED_GENERAL}; build one with `respwn-eval train-general` "
            "and pass it with --general")
    return BUNDLED_GENERAL

