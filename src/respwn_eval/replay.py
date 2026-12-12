"""Merge-time replay: score each labelled commit using only a snapshot at that commit."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from respwn.features.size import size_features
from respwn.snapshot import RepoSnapshot
from respwn_eval.baselines import BASELINES
from respwn_eval.metrics import summarize
from respwn_eval.store import Store

SIZE_VERSION = 1


def ts(date: str) -> int:
    return int(dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc).timestamp())


def year_of(t: int) -> int:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).year


def extract(repo: Path, store: Store, start: int, end: int, progress=None) -> int:
    labels = store.labels(start, end)
    done = 0
    for i, label in enumerate(labels):
        if store.get_features(label.sha, "size", SIZE_VERSION) is None:
            store.put_features(label.sha, "size", SIZE_VERSION, size_features(RepoSnapshot(repo, label.sha)))
            done += 1
            if done % 500 == 0:
                store.commit()
        if progress and i % 1000 == 0:
            progress(i, len(labels))
    store.commit()
    return done


def evaluate(store: Store, start: int, end: int, recent_from: int | None = None) -> dict:
    labels = store.labels(start, end)
    rows = []
    for l in labels:
        feats = store.get_features(l.sha, "size", SIZE_VERSION)
        if feats is None:
            raise RuntimeError(f"features missing for {l.sha}; run extract first")
        rows.append((l, feats))

    slices: dict[str, list] = {"all": rows}
    for l, f in rows:
        slices.setdefault(str(year_of(l.commit_time)), []).append((l, f))
    if recent_from is not None:
        slices["recent"] = [(l, f) for l, f in rows if l.commit_time >= recent_from]

    report: dict[str, dict] = {}
    for name, scorer in BASELINES.items():
        report[name] = {}
        for sname, srows in slices.items():
            scores = [scorer(l.sha, f) for l, f in srows]
            report[name][sname] = summarize(scores, [l.risky for l, _ in srows])
    return report


def render_markdown(report: dict) -> str:
    slices = list(next(iter(report.values())).keys())
    first = next(iter(report.values()))
    lines = [
        "| Slice | Commits | Risky | Base rate | "
        + " | ".join(f"{b} PR-AUC | {b} ROC-AUC | {b} recall@10%" for b in report)
        + " |",
        "| --- | ---: | ---: | ---: | " + " | ".join("---: | ---: | ---:" for _ in report) + " |",
    ]
    for s in slices:
        m = first[s]
        cells = [s, str(m["n"]), str(m["risky"]), f"{m['base_rate']:.2%}"]
        for b in report:
            r = report[b][s]
            cells += [f"{r['pr_auc']:.3f}", f"{r['roc_auc']:.3f}", f"{r['recall_at_10pct']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- Milestone 2: history features and rolling model evaluation -------------

from respwn import history as _history  # noqa: E402
from respwn.model import KINDS, RiskModel  # noqa: E402
from respwn_eval.metrics import brier, calibration_error  # noqa: E402

DAY = 86400
HORIZON_DAYS = 365


def extract_history(repo: Path, store: Store, ref: str = "HEAD", merges: str = "first-parent") -> int:
    """One pass over mainline; features at each labelled commit come from the state before it."""
    wanted = {l.sha for l in store.labels()}
    state = _history.HistoryState()
    n = 0
    for c in _history.stream_log(repo, ref, merges):
        if c.sha in wanted and store.get_features(c.sha, "history", _history.VERSION) is None:
            store.put_features(c.sha, "history", _history.VERSION, state.features(c))
            n += 1
        state.apply(c)
    store.commit()
    return n


def _rows(store: Store, start: int, end: int):
    out = []
    for l in store.labels(start, end):
        f = store.get_features(l.sha, "history", _history.VERSION)
        if f is None:
            raise RuntimeError(f"history features missing for {l.sha}; run extract first")
        out.append((l, f))
    return out


def rolling(
    store: Store, test_years: list[int], train_from: int, horizon_days: int = HORIZON_DAYS,
    feature_names: list[str] | None = None, kinds: tuple[str, ...] = KINDS, train_label=None,
) -> dict:
    """Per test year Y: train on commits whose label window closed before Y began."""
    results: dict = {"years": {}, "pooled": {}, "weights": {}}
    pooled: dict[str, tuple[list[float], list[bool]]] = {}
    for year in test_years:
        y0, y1 = ts(f"{year}-01-01"), ts(f"{year + 1}-01-01")
        train = _rows(store, train_from, y0 - horizon_days * DAY)
        test = _rows(store, y0, y1)
        if not test:
            continue
        labels = [l.risky for l, _ in test]
        names = feature_names or _history.model_features(train[0][1])
        train_y = [train_label(l) if train_label else l.risky for l, _ in train]
        scorers = {
            "random": [BASELINES["random"](l.sha, f) for l, f in test],
            "diff_size": [f["lines_changed"] for l, f in test],
        }
        for kind in kinds:
            gold = [l.risky for l, _ in train]
            m = RiskModel(kind, names).fit(
                [f for _, f in train], train_y, calibrate_to=gold if train_y != gold else None
            )
            scorers[kind] = m.predict([f for _, f in test])
            if kind == "logistic":
                results["weights"][year] = m.weights()
        year_res = {}
        for name, scores in scorers.items():
            s = summarize(scores, labels)
            if name in KINDS:
                s["brier"] = brier(scores, labels)
                s["calibration_error"] = calibration_error(scores, labels)
            year_res[name] = s
            ps, pl = pooled.setdefault(name, ([], []))
            ps.extend(scores) if name in KINDS else ps.extend(_rank01(scores))
            pl.extend(labels)
        year_res["_train"] = {"n": len(train), "risky": sum(train_y)}
        results["years"][year] = year_res
    for name, (ps, pl) in pooled.items():
        results["pooled"][name] = summarize(ps, pl)
    return results


def _rank01(scores: list[float]) -> list[float]:
    """Within-year percentile ranks, so unscaled baselines can be pooled across years."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    out = [0.0] * len(scores)
    for r, i in enumerate(order):
        out[i] = r / max(1, len(scores) - 1)
    return out


def render_rolling(res: dict) -> str:
    names = ["random", "diff_size", *KINDS]
    lines = [
        "| Test year | Train commits (risky) | Test commits (risky) | " + " | ".join(names) + " |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in names) + " |",
    ]
    for year, r in res["years"].items():
        t = r["_train"]
        first = r["random"]
        cells = [str(year), f"{t['n']} ({t['risky']})", f"{first['n']} ({first['risky']})"]
        cells += [f"{r[n]['pr_auc']:.3f}" for n in names]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("| pooled | | | " + " | ".join(f"{res['pooled'][n]['pr_auc']:.3f}" for n in names) + " |")
    return "\n".join(lines)


def ablation(store: Store, test_years: list[int], train_from: int, kinds: tuple[str, ...] = ("logistic",)) -> dict:
    """Pooled metrics for the milestone 2 feature set plus each richer group, and all together."""
    from respwn.history import RICH_FEATURES

    sample = _rows(store, train_from, train_from + 400 * DAY)[0][1]
    rich = {n for group in RICH_FEATURES.values() for n in group}
    base = sorted(n for n in sample if n not in rich)
    sets = {"milestone 2": base}
    for g, names in RICH_FEATURES.items():
        sets[f"+ {g}"] = sorted(base + list(names))
    sets["all"] = sorted(sample)
    out = {}
    for label, names in sets.items():
        res = rolling(store, test_years, train_from, feature_names=names, kinds=kinds)
        out[label] = {k: res["pooled"][k] for k in kinds} | {
            "per_year": {y: {k: r[k]["pr_auc"] for k in kinds} for y, r in res["years"].items()}
        }
    return out
