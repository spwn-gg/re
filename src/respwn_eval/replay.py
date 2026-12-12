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
