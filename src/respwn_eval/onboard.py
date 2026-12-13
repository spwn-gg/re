"""Set up risk scoring for any repository (Mark's decision, 2026-12-12: general model first,
then a per-repo model once the repo has enough labels of its own).

    respwn-eval onboard --repo path/to/repo --general data/general.pkl --out data/<name>.pkl

1. Detect the history mode and label source (respwn_eval.profile).
2. Build labels (explicit blame, or SZZ when the repo does not name culprits) and history features.
3. If the repo has at least MIN_RISKY risky commits whose label window has closed, train a
   repo-specific history model and pair it with the general Groundhog stack; otherwise copy
   the general model.
"""

from __future__ import annotations

import copy

import numpy as np
from pathlib import Path

from respwn.history import model_features
from respwn.hybrid import HybridModel
from respwn.model import RiskModel, match_mean
from respwn_eval import replay
from respwn_eval.labels import Label, build_labels, mainline
from respwn_eval.profile import detect
from respwn_eval.store import Store

MIN_RISKY = 50  # QEMU: a repo-only model beats the general one from about 50 risky labels


def szz_labels(repo, merges: str, horizon_days: int = 365, fix_shas: set[str] | None = None) -> list[Label]:
    from respwn_eval.silver import szz_links

    commits = mainline(repo, merges=merges)
    now = max(t for _, t in commits)
    links = szz_links(repo, since="2000-01-01", merges=merges, fix_shas=fix_shas)
    by_bug: dict[str, list] = {}
    for l in links:
        by_bug.setdefault(l.bug_sha, []).append(l)
    out = []
    for sha, ct in commits:
        if ct > now - horizon_days * replay.DAY:
            continue
        fixes = tuple(sorted(l.fix_sha for l in by_bug.get(sha, []) if 0 <= l.fix_time - ct <= horizon_days * replay.DAY))
        out.append(Label(sha, ct, bool(fixes), fixes))
    return out


def onboard(repo: str | Path, general_path: str | Path | None, out_path: str | Path, db_path: str | Path,
            fixes: str = "keyword") -> dict:
    """``fixes``: how SZZ repos find bug fixes. "keyword" (default, Mark's decision 2026-12-13) keeps
    everything local; "jev" sends commit messages to OpenRouter."""
    repo = Path(repo)
    prof = detect(repo)
    store = Store(db_path)
    if prof.label_source == "explicit":
        labels = build_labels(repo, merges=prof.merges)
    else:
        fix_shas = None
        if fixes == "jev":
            from respwn_eval import fixclass

            fix_shas = fixclass.jev_fixes(repo, store, [s for s, _ in mainline(repo, merges=prof.merges)])
        labels = szz_labels(repo, prof.merges, fix_shas=fix_shas)
    store.save_labels(labels, 365)
    replay.extract_history(repo, store, merges=prof.merges)
    risky = sum(l.risky for l in labels)
    if general_path is None:
        from respwn.modelfile import default_general

        general_path = default_general()
    general = HybridModel.load(general_path)
    model = copy.deepcopy(general)
    mode = "general"
    if risky >= MIN_RISKY:
        rows = replay._rows(store, 0, 2**40)
        feats = [f for _, f in rows]
        repo_model = RiskModel("logistic", model_features(rows[0][1])).fit(feats, [l.risky for l, _ in rows])
        if prof.label_source == "szz":
            # SZZ labels are denser than confirmed regressions: keep the repo's ranking, but
            # put it on the general model's scale so buckets mean the same on every repo.
            repo_model = match_mean(repo_model, feats, float(np.mean(general.history.predict(feats))))
        model.history = repo_model
        mode = "per-repo"
        # Fast-track cut-off for history-only scores, set on the shipped model's own scores over the
        # repo's labelled history (a logistic model on ~20 features barely overfits; rolling models are
        # different models and, after the SZZ rescaling, sit on a different scale). On pandas this gave
        # 35% fast-tracked and 4.6% of 2023+ risky commits slipping in.
        from respwn.hybrid import fast_track_cut

        model.cut_history = fast_track_cut(repo_model.predict(feats), [l.risky for l, _ in rows])
    model.profile = prof
    model.mode = mode
    model.save(out_path)
    return {"profile": prof.__dict__, "fixes": fixes if prof.label_source == "szz" else "n/a", "labelled": len(labels), "risky": risky, "mode": mode, "model": str(out_path)}
