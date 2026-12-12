"""Gold labels: a commit is risky if a later commit names it as the cause of a regression.

Django fix commits say, for example, "Regression in 1e9db35836d4." We map
each such reference to the full sha of the commit it names. A commit is
labelled risky when a fix naming it lands within ``horizon_days`` of it
(decided: 365). Commits younger than the horizon are not labelled at all,
because their regressions may not have been found yet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from respwn.git import GitError, run_git

DAY = 86400

REFERENCE = re.compile(
    r"(?:regression\s+(?:in|introduced\s+(?:in|by)|caused\s+by|from)"
    r"|introduced\s+(?:in|by)|caused\s+by)"
    r"\s+(?:commit\s+)?([0-9a-f]{7,40})\b",
    re.IGNORECASE,
)
GREP = r"regression (in|introduced|caused)|introduced (in|by)|caused by"


@dataclass(frozen=True)
class FixLink:
    fix_sha: str
    fix_time: int
    bug_sha: str


@dataclass(frozen=True)
class Label:
    sha: str
    commit_time: int
    risky: bool
    fixes: tuple[str, ...]  # fix commits within the horizon


def find_fix_links(repo: str | Path) -> list[FixLink]:
    log = run_git(repo, "log", "--first-parent", "--format=%H%x1f%ct%x1f%B%x1e", "-i", "-E", f"--grep={GREP}")
    links = []
    for rec in log.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        fix_sha, ct, body = rec.split("\x1f", 2)
        for short in sorted(set(REFERENCE.findall(body))):
            try:
                bug = run_git(repo, "rev-parse", "--verify", "-q", f"{short}^{{commit}}").strip()
            except GitError:
                continue
            if bug and bug != fix_sha:
                links.append(FixLink(fix_sha, int(ct), bug))
    return links


def mainline(repo: str | Path, ref: str = "HEAD") -> list[tuple[str, int]]:
    """(sha, commit_time) for every first-parent commit on ``ref``, oldest first."""
    out = run_git(repo, "log", "--first-parent", "--reverse", "--format=%H %ct", ref)
    return [(s, int(t)) for s, t in (line.split() for line in out.splitlines())]


def build_labels(
    repo: str | Path, horizon_days: int = 365, now: int | None = None, ref: str = "HEAD"
) -> list[Label]:
    commits = mainline(repo, ref)
    if now is None:
        now = commits[-1][1]
    cutoff = now - horizon_days * DAY
    links = find_fix_links(repo)
    by_bug: dict[str, list[FixLink]] = {}
    for link in links:
        by_bug.setdefault(link.bug_sha, []).append(link)
    labels = []
    for sha, ct in commits:
        if ct > cutoff:
            continue  # too young to label
        fixes = tuple(
            sorted(l.fix_sha for l in by_bug.get(sha, []) if l.fix_time - ct <= horizon_days * DAY)
        )
        labels.append(Label(sha, ct, bool(fixes), fixes))
    return labels
