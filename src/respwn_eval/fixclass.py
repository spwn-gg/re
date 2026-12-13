"""LLM bug-fix classifier for SZZ labels (Mark asked, 2026-12-13: can Jev decide what is a fix?).

SZZ blames the lines each bug fix changed. Which commits count as fixes is normally a keyword
rule on the subject (respwn.history.is_fix_subject). Here a decision model answers instead.
Results are cached per (sha, model, variant) in the eval store; the key comes from
OPENROUTER_API_KEY only.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from respwn.git import run_git
from respwn.llm import decide
from respwn.snapshot import RepoSnapshot

VERSION = 1
MODEL = "typesafe/jev-1.14"
# Django test (fixes from Jev, SZZ-only training, tested on confirmed regressions): the top 11% scored
# PR-AUC 0.167 vs 0.155 at 6%, 0.159 at 18%, 0.138 for the keyword rule. A share, not a probability
# cut-off, because Jev's confidence differs by repo (flask: 1% of commits at p >= 0.95; pandas 11%).
FIX_SHARE = 0.11
QUESTIONS = {
    "is_fix": {
        "type": "noul",
        "instructions": (
            "Does this commit fix a bug: behavior that was wrong in existing code (a crash, wrong result, "
            "regression, error, broken build or test caused by code)? Answer no for new features, "
            "refactoring, performance work, documentation, typo fixes in comments or docs, "
            "dependency bumps, and changes that only add tests."
        ),
    }
}
SCHEMA = """CREATE TABLE IF NOT EXISTS fixclass (
    sha TEXT, model TEXT, variant TEXT, version INTEGER, p REAL, cost REAL,
    PRIMARY KEY (sha, model, variant, version))"""


def init(store) -> None:
    store.db.execute(SCHEMA)
    store.db.commit()


def _state(repo, sha: str, variant: str) -> str:
    msg = run_git(repo, "show", "-s", "--format=%B", sha).strip()[:4000]
    state = f"Commit message:\n{msg}"
    if variant == "message+diff":
        from respwn.llm import build_diff

        diff = build_diff(RepoSnapshot(Path(repo), sha))[:4000]
        state += f"\n\nDiff (truncated):\n{diff}"
    return state


def classify(repo, sha: str, model: str, variant: str = "message") -> tuple[float, float]:
    data = decide(_state(repo, sha, variant), model, questions=QUESTIONS)
    a = (data.get("answers") or {}).get("is_fix")
    if not a or a.get("type") != "noul":
        raise ValueError(f"is_fix not answered: {json.dumps(data)[:300]}")
    return float(a["noul"]), float((data.get("usage") or {}).get("cost") or 0.0)


def cached(store, model: str, variant: str = "message") -> dict[str, float]:
    init(store)
    q = "SELECT sha, p FROM fixclass WHERE model=? AND variant=? AND version=?"
    return dict(store.db.execute(q, (model, variant, VERSION)))


def run(repo, store, shas: list[str], model: str, variant: str = "message", workers: int = 8,
        budget: float = 1.0, max_errors: int = 50) -> dict:
    init(store)
    have = cached(store, model, variant)
    todo = [s for s in shas if s not in have]
    spent, done, errors = 0.0, 0, []

    def one(sha):
        try:
            return sha, *classify(repo, sha, model, variant), None
        except Exception as e:  # noqa: BLE001 - recorded and counted
            return sha, None, 0.0, f"{type(e).__name__}: {e}"[:200]

    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(todo), 200):
            if spent >= budget or len(errors) >= max_errors:
                break
            for sha, p, cost, err in pool.map(one, todo[i:i + 200]):
                spent += cost
                if err:
                    errors.append(err)
                    if "refused the call" in err:
                        raise RuntimeError(err)
                    continue
                store.db.execute("INSERT OR REPLACE INTO fixclass VALUES (?,?,?,?,?,?)",
                                 (sha, model, variant, VERSION, p, cost))
                done += 1
            store.db.commit()
            print(f"  {done}/{len(todo)} classified, ${spent:.3f}", flush=True)
    return {"done": done, "todo": len(todo), "spent": round(spent, 4), "errors": errors[:5], "n_errors": len(errors)}


def top_share(p: dict[str, float], share: float = FIX_SHARE) -> set[str]:
    """The ``share`` of commits Jev is most confident are bug fixes."""
    order = sorted(p, key=lambda s: -p[s])
    return set(order[: int(share * len(order))])


def jev_fixes(repo, store, shas: list[str], model: str = MODEL, budget: float = 2.0) -> set[str]:
    """Classify (cached) and return the most likely bug fixes among ``shas``."""
    out = run(repo, store, shas, model, budget=budget)
    if out["n_errors"] > 0.02 * max(1, len(shas)):
        raise RuntimeError(f"too many classifier errors: {out['errors']}")
    have = cached(store, model)
    return top_share({s: have[s] for s in shas if s in have})
