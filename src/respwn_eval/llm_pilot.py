"""Milestone 3 pilot: LLM verdicts and signals on a sample of test commits.

Sample: every risky test commit 2021-2025 plus a seeded random sample of safe ones.
All scorers are compared on this same sample. Because safe commits are subsampled,
absolute PR-AUC here is higher than on the full stream; compare scorers to each other.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from respwn import llm
from respwn.snapshot import RepoSnapshot
from respwn_eval import replay
from respwn_eval.metrics import summarize

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm (
  sha TEXT, model TEXT, prompt_version INTEGER, data TEXT, PRIMARY KEY (sha, model, prompt_version)
);
CREATE TABLE IF NOT EXISTS history_scores (sha TEXT PRIMARY KEY, year INTEGER, score REAL);
"""


def init(store) -> None:
    store.db.executescript(SCHEMA)


def sample(store, n_safe: int, years=(2021, 2025), seed: int = 7) -> list:
    labels = store.labels(replay.ts(f"{years[0]}-01-01"), replay.ts(f"{years[1] + 1}-01-01"))
    risky = [l for l in labels if l.risky]
    safe = [l for l in labels if not l.risky]
    return sorted(risky + random.Random(seed).sample(safe, n_safe), key=lambda l: l.commit_time)


def save_history_scores(store, train_label, train_from: str = "2015-01-01") -> None:
    """Out-of-time history-model scores for test years (default model, rolling)."""
    from respwn.model import RiskModel
    from respwn import history

    rows = []
    for year in range(2021, 2026):
        y0, y1 = replay.ts(f"{year}-01-01"), replay.ts(f"{year + 1}-01-01")
        train = replay._rows(store, replay.ts(train_from), y0 - 365 * replay.DAY)
        test = replay._rows(store, y0, y1)
        names = history.model_features(train[0][1])
        y = [train_label(l) for l, _ in train]
        m = RiskModel("logistic", names).fit([f for _, f in train], y, calibrate_to=[l.risky for l, _ in train])
        rows += [(l.sha, year, s) for (l, _), s in zip(test, m.predict([f for _, f in test]))]
    store.db.executemany("INSERT OR REPLACE INTO history_scores VALUES (?, ?, ?)", rows)
    store.db.commit()


def cached(store, sha: str, model: str):
    row = store.db.execute(
        "SELECT data FROM llm WHERE sha=? AND model=? AND prompt_version=?", (sha, model, llm.PROMPT_VERSION)
    ).fetchone()
    return json.loads(row[0]) if row else None


def run(store, repo, model: str, labels: list, budget_usd: float, workers: int = 6, project: str = "django/django"):
    todo = [l for l in labels if cached(store, l.sha, model) is None]
    spent, done, failed = 0.0, 0, 0
    errors: list[str] = []

    def one(l):
        fn = llm.assess_decision if llm.is_decision_model(model) else llm.assess
        return l, fn(RepoSnapshot(repo, l.sha), model, project)

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), workers * 4):
            if spent >= budget_usd:
                break
            for fut in [pool.submit(one, l) for l in todo[start:start + workers * 4]]:
                try:
                    l, r = fut.result()
                except Exception as e:  # noqa: BLE001 - record and continue; payment errors stop below
                    failed += 1
                    errors.append(str(e)[:300])
                    if "HTTP 402" in str(e):
                        return {"spent": spent, "done": done, "failed": failed, "stopped": "out of credit"}
                    continue
                spent += r.cost_usd
                done += 1
                store.db.execute(
                    "INSERT OR REPLACE INTO llm VALUES (?, ?, ?, ?)",
                    (l.sha, model, llm.PROMPT_VERSION, json.dumps({
                        "signals": r.signals, "risk": r.risk, "p": r.p_regression,
                        "rationale": r.rationale, "cost": r.cost_usd,
                    })),
                )
            store.db.commit()
    return {"spent": round(spent, 4), "done": done, "failed": failed, "errors": errors[:3]}


def evaluate(store, labels: list, model: str) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    import numpy as np

    hist = dict(store.db.execute("SELECT sha, score FROM history_scores"))
    rows = [(l, cached(store, l.sha, model)) for l in labels]
    rows = [(l, d) for l, d in rows if d is not None and l.sha in hist]
    y = [l.risky for l, _ in rows]
    bucket_num = {"low": 0, "medium": 1, "high": 2}
    judge_p = [d["p"] for _, d in rows]
    judge_bucket = [
        d["signals"]["risk_score"] if "risk_score" in d["signals"] else bucket_num[d["risk"]] + d["p"] / 10
        for _, d in rows
    ]  # decision models: expected risk level; chat models: bucket first, p breaks ties
    h = [hist[l.sha] for l, _ in rows]
    X = np.array([[np.log(max(s, 1e-6) / max(1 - s, 1e-6))] + [d["signals"][k] for k in llm.SIGNALS] for (l, _), s, d in zip(rows, h, [d for _, d in rows])])
    hybrid = cross_val_predict(LogisticRegression(max_iter=2000), X, np.array(y, dtype=int), cv=5, method="predict_proba")[:, 1]
    sig_only = cross_val_predict(LogisticRegression(max_iter=2000), X[:, 1:], np.array(y, dtype=int), cv=5, method="predict_proba")[:, 1]
    res = {
        "n": len(rows), "risky": sum(y),
        "scorers": {
            "history model": summarize(h, y),
            "LLM judge (needs-fix probability)": summarize(judge_p, y),
            "LLM judge (low/medium/high)": summarize(judge_bucket, y),
            "LLM signals only": summarize(sig_only.tolist(), y),
            "hybrid (history + signals)": summarize(hybrid.tolist(), y),
        },
        "buckets": {},
        "cost": sum(d.get("cost", 0) for _, d in rows),
    }
    for b in ("low", "medium", "high"):
        sel = [l.risky for l, d in rows if d["risk"] == b]
        res["buckets"][b] = {"n": len(sel), "risky": sum(sel), "risky_rate": sum(sel) / len(sel) if sel else None}
    return res


PROBE = """This is a commit from the {project} repository.
sha: {sha}
date: {date}
subject: {subject}

Without guessing, do you recall this specific commit and whether a later commit fixed a regression it caused?
Answer with JSON only: {{"recognized": true/false, "caused_regression": "yes"/"no"/"unknown", "fix_ticket": <ticket number of the later fix or null>}}"""


def probe(store, repo, model: str, labels: list, workers: int = 6, project: str = "django/django") -> dict:
    """Memorization check on risky commits: can the model name the fix ticket from the subject alone?"""
    import datetime as dt
    import re as _re

    from respwn.git import run_git

    def ticket_of(sha):
        s = run_git(repo, "show", "-s", "--format=%s", sha)
        m = _re.search(r"#(\d+)", s)
        return int(m.group(1)) if m else None

    def one(l):
        subj = run_git(repo, "show", "-s", "--format=%s", l.sha).strip()
        date = dt.datetime.fromtimestamp(l.commit_time, dt.timezone.utc).date().isoformat()
        msg = [{"role": "user", "content": PROBE.format(project=project, sha=l.sha[:12], date=date, subject=subj)}]
        text, cost = llm.call(msg, model, max_tokens=80)
        m = _re.search(r"\{.*\}", text, _re.S)
        obj = json.loads(m.group(0)) if m else {}
        fixes = {ticket_of(f) for f in l.fixes} - {None}
        return {
            "recognized": bool(obj.get("recognized")),
            "says_regression": obj.get("caused_regression") == "yes",
            "ticket_right": obj.get("fix_ticket") in fixes if obj.get("fix_ticket") else False,
            "cost": cost,
        }

    risky = [l for l in labels if l.risky]
    with ThreadPoolExecutor(workers) as pool:
        out = [r for r in pool.map(lambda l: _safe(one, l), risky) if r]
    n = len(out)
    return {
        "n": n,
        "recognized": sum(r["recognized"] for r in out),
        "says_regression": sum(r["says_regression"] for r in out),
        "names_correct_fix_ticket": sum(r["ticket_right"] for r in out),
        "cost": round(sum(r["cost"] for r in out), 4),
    }


def _safe(fn, x):
    try:
        return fn(x)
    except Exception:  # noqa: BLE001
        return None
