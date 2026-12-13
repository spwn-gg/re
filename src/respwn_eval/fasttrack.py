"""Out-of-time scores for setting fast-track cut-offs (respwn.hybrid.fast_track_cut)."""

from __future__ import annotations

import numpy as np

from respwn.history import model_features
from respwn.hybrid import stack_features
from respwn.model import RiskModel
from respwn_eval import replay


def rolling_history_scores(store, years, train_from: int, label=None) -> dict[str, float]:
    """History-model scores where year Y is scored by a model trained on windows closed before Y."""
    out = {}
    for Y in years:
        y0, y1 = replay.ts(f"{Y}-01-01"), replay.ts(f"{Y + 1}-01-01")
        tr, te = replay._rows(store, train_from, y0 - replay.HORIZON_DAYS * replay.DAY), replay._rows(store, y0, y1)
        if not te or not tr or not any(l.risky for l, _ in tr):
            continue
        ty = [label(l) if label else l.risky for l, _ in tr]
        gold = [l.risky for l, _ in tr]
        m = RiskModel("logistic", model_features(tr[0][1])).fit(
            [f for _, f in tr], ty, calibrate_to=gold if ty != gold else None)
        out.update(zip([l.sha for l, _ in te], m.predict([f for _, f in te])))
    return out


def rolling_combined_scores(rows, years=(2023, 2024, 2025), gap: int = 2):
    """rows: (label, out-of-time history p, llm answer dict, weight). Year Y's stack is trained on years <= Y-gap."""
    from sklearn.linear_model import LogisticRegression

    y = np.array([l.risky for l, *_ in rows])
    w = np.array([wt for *_, wt in rows])
    yr = np.array([replay.year_of(l.commit_time) for l, *_ in rows])
    X = np.array([stack_features(h, d["signals"]["risk_score"], d["p"]) for _, h, d, _ in rows])
    out = {}
    for Y in years:
        tr, te = yr <= Y - gap, yr == Y
        if not te.any() or len(set(y[tr])) < 2:
            continue
        m = LogisticRegression(max_iter=3000).fit(X[tr], y[tr], sample_weight=w[tr])
        out.update(zip([rows[i][0].sha for i in np.where(te)[0]], m.predict_proba(X[te])[:, 1]))
    return out
