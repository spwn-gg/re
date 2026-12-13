"""Per-repo auto-detection, so the same pipeline runs on any git repository.

- History mode: squash/rebase repos (Django) score each mainline commit; merge-based repos
  (QEMU) score each non-merge patch.
- Label source: "explicit" when fix commits name the commit they repair often enough
  ("Regression in <sha>", "Fixes: <sha>"); otherwise "szz" (blame tracing from bug fixes).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from respwn.git import run_git
from respwn.history import log_args
from respwn.regressions import GREP, referenced_shas

MERGE_SHARE = 0.3
MIN_EXPLICIT_REFS = 100  # explicit blame references in the last 3 years


@dataclass(frozen=True)
class RepoProfile:
    merges: str
    label_source: str
    merge_share: float
    explicit_refs: int


def detect(repo: str | Path, ref: str = "HEAD") -> RepoProfile:
    fp = run_git(repo, "log", "--first-parent", "--since=2.years", "--format=%P", ref).splitlines()
    share = sum(len(p.split()) > 1 for p in fp) / max(1, len(fp))
    merges = "no-merges" if share > MERGE_SHARE else "first-parent"
    log = run_git(repo, "log", *log_args(merges), "--since=3.years", "--format=%x1e%B", "-i", "-E", f"--grep={GREP}", ref)
    refs = sum(len(referenced_shas(b)) for b in log.split("\x1e"))
    return RepoProfile(merges, "explicit" if refs >= MIN_EXPLICIT_REFS else "szz", round(share, 3), refs)
