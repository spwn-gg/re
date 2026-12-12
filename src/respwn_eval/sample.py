"""Write a random sample of labels as CSV for a manual spot check."""

from __future__ import annotations

import csv
import random
import sys

from respwn.git import run_git
from respwn_eval.store import Store


def main(db: str, repo: str, out: str, n_risky: int = 30, n_safe: int = 20, seed: int = 1) -> None:
    labels = Store(db).labels()
    rng = random.Random(seed)
    risky = rng.sample([l for l in labels if l.risky], n_risky)
    safe = rng.sample([l for l in labels if not l.risky], n_safe)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "sha", "subject", "fix_sha", "fix_subject", "correct? (y/n)", "note"])
        for l in risky + safe:
            subj = run_git(repo, "show", "-s", "--format=%s", l.sha).strip()
            fix = l.fixes[0] if l.fixes else ""
            fsubj = run_git(repo, "show", "-s", "--format=%s", fix).strip() if fix else ""
            w.writerow(["risky" if l.risky else "safe", l.sha[:12], subj, fix[:12], fsubj, "", ""])


if __name__ == "__main__":
    main(*sys.argv[1:4])
