"""Gold labels: a commit is risky if a later commit names it as the cause of a regression.

Django fix commits say, for example, "Regression in 1e9db35836d4." We map
each such reference to the full sha of the commit it names. A commit is
labelled risky when a fix naming it lands within ``horizon_days`` of it
(decided: 365). Commits younger than the horizon are not labelled at all,
because their regressions may not have been found yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from respwn.git import GitError, run_git
from respwn.history import log_args
from respwn.regressions import DEFAULT_MODE, GREP, referenced_shas

DAY = 86400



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


def find_fix_links(repo: str | Path, mode: str = DEFAULT_MODE, merges: str = "first-parent") -> list[FixLink]:
    log = run_git(repo, "log", *log_args(merges), "--format=%H%x1f%ct%x1f%B%x1e", "-i", "-E", f"--grep={GREP}")
    links = []
    for rec in log.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        fix_sha, ct, body = rec.split("\x1f", 2)
        for short in referenced_shas(body, mode):
            try:
                bug = run_git(repo, "rev-parse", "--verify", "-q", f"{short}^{{commit}}").strip()
            except GitError:
                continue
            if bug and bug != fix_sha:
                links.append(FixLink(fix_sha, int(ct), bug))
    return links


def mainline(repo: str | Path, ref: str = "HEAD", merges: str = "first-parent") -> list[tuple[str, int]]:
    """(sha, commit_time) for every change on ``ref``, oldest first."""
    # Some flags (--diff-merges) make git print patches for merge commits, so only
    # lines carrying our marker are commit rows.
    out = run_git(repo, "log", *log_args(merges), "--reverse", "--no-patch",
                  "--format=@@C %H %ct", ref)
    rows = []
    for line in out.splitlines():
        if line.startswith("@@C "):
            _, sha, t = line.split()
            rows.append((sha, int(t)))
    return rows


def build_labels(
    repo: str | Path, horizon_days: int = 365, now: int | None = None, ref: str = "HEAD",
    mode: str = DEFAULT_MODE, merges: str = "first-parent",
) -> list[Label]:
    commits = mainline(repo, ref, merges)
    if now is None:
        now = max(t for _, t in commits)
    cutoff = now - horizon_days * DAY
    links = find_fix_links(repo, mode, merges)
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
