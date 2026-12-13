"""General model for repos with no labels yet: pooled over every benchmark repo.

History model: logistic on project-neutral features, trained on all labelled commits of all
repos. Stack: history probability (out-of-time, per repo) + Groundhog verdict, weighted so each
repo's safe commits count at their true share (the LLM results cover a sample of safe ones).
"""

from __future__ import annotations

import numpy as np

from respwn.history import model_features
from respwn.hybrid import DEFAULT_LLM, HybridModel, stack_features
from respwn.model import RiskModel
from respwn_eval import llm_pilot, replay
from respwn_eval.store import Store


def train_general(dbs: list[str], train_from: list[str], out: str, llm_model: str = DEFAULT_LLM) -> str:
    from sklearn.linear_model import LogisticRegression

    hist_rows, X, y, w = [], [], [], []
    cut_hist, cut_rows = [], []  # out-of-time scores for the fast-track cut-offs
    for db, start in zip(dbs, train_from):
        st = Store(db)
        llm_pilot.init(st)
        hist_rows += replay._rows(st, replay.ts(start), 2**40)
        oot = dict(st.db.execute("SELECT sha, score FROM history_scores"))
        test = st.labels(replay.ts("2021-01-01"), replay.ts("2026-01-01"))
        got = [(l, llm_pilot.cached(st, l.sha, llm_model)) for l in test]
        got = [(l, d) for l, d in got if d and l.sha in oot]
        n_safe = sum(not l.risky for l in test)
        safe_w = n_safe / max(1, sum(not l.risky for l, _ in got))
        cut_hist += [(oot[l.sha], l.risky) for l in st.labels(replay.ts("2021-01-01"), replay.ts("2026-01-01")) if l.sha in oot]
        cut_rows += [(l, oot[l.sha], d, 1.0 if l.risky else safe_w) for l, d in got]
        for l, d in got:
            X.append(stack_features(oot[l.sha], d["signals"]["risk_score"], d["p"]))
            y.append(int(l.risky))
            w.append(1.0 if l.risky else safe_w)
    names = model_features(hist_rows[0][1])
    hist = RiskModel("logistic", names).fit([f for _, f in hist_rows], [l.risky for l, _ in hist_rows])
    model = HybridModel(hist, llm_model)
    model._stack = LogisticRegression(max_iter=3000).fit(np.array(X), np.array(y), sample_weight=np.array(w))
    model.mode = "general"
    from respwn.hybrid import fast_track_cut
    from respwn_eval.fasttrack import rolling_combined_scores

    model.cut_history = fast_track_cut([h for h, _ in cut_hist], [r for _, r in cut_hist])
    comb = rolling_combined_scores(cut_rows)
    model.cut_combined = fast_track_cut([comb[l.sha] for l, *_ in cut_rows if l.sha in comb],
                                        [l.risky for l, *_ in cut_rows if l.sha in comb])
    model.save(out)
    return f"general model: history on {len(hist_rows)} commits from {len(dbs)} repos, stack on {len(y)} LLM-scored commits -> {out}"
