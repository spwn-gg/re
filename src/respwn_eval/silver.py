"""Silver labels: extra evidence that a commit was risky, beyond explicit "Regression in <sha>".

- Reverts: a later commit says "This reverts commit <sha>" or "Reverted <sha>".
- SZZ: for each bug-fix commit, ``git blame`` the lines it deleted or changed in the
  parent; the commits that last touched those lines are suspected of introducing the bug.

Silver links feed training only when chosen; test metrics always use gold labels.
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from respwn.git import run_git
from respwn.history import is_docs, is_fix_subject, is_test, log_args

REVERT = re.compile(r"(?:this reverts commit|reverted)\s+(?:commit\s+)?([0-9a-f]{7,64})\b", re.IGNORECASE)
CODE_EXT = (
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".c", ".h", ".cc", ".cpp", ".hpp", ".cxx",
    ".go", ".rs", ".java", ".kt", ".scala", ".rb", ".php", ".cs", ".swift", ".m", ".mm", ".sh", ".pl",
)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.MULTILINE)
TRIVIAL = re.compile(r"^\s*(#.*)?$")


@dataclass(frozen=True)
class SilverLink:
    fix_sha: str
    fix_time: int
    bug_sha: str
    source: str  # "revert" | "szz"


# Which commits count as bug fixes for SZZ (Mark's decision 2026-12-13: a keyword rule, no LLM).
# Issue-closing references ("Fixed #123", "Fixes gh-45") mark every kind of ticket, features too
# (Django uses "Fixed #N --" on most commits), so they are ignored; so are docs/test/lint-only fixes.
# Django, SZZ-only training tested on confirmed regressions: 0.163 PR-AUC vs 0.138 for plain keywords.
TICKET_REF = re.compile(r"\b(fix(e[sd])?|close[sd]?|resolve[sd]?|refs?)\s*(#|gh-?|issue\s*#?)\d+[,:]?", re.I)
NOT_CODE = re.compile(
    r"\b(docs?|documentation|typos?|spelling|grammar|comments?|docstrings?|readme|changelog|lint|flake8|pep8|"
    r"isort|black|style|formatting|whitespace|warnings?|tests?|ci|build)\b", re.I)


def is_bug_fix(subject: str) -> bool:
    return is_fix_subject(TICKET_REF.sub("", subject)) and not NOT_CODE.search(subject)


def revert_links(repo: str | Path, merges: str = "first-parent") -> list[SilverLink]:
    log = run_git(repo, "log", *log_args(merges), "--format=%H%x1f%ct%x1f%B%x1e", "-i", "-E",
                  "--grep=reverts commit|reverted [0-9a-f]{7}")
    out = []
    for rec in log.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        sha, ct, body = rec.split("\x1f", 2)
        for short in dict.fromkeys(s.lower() for s in REVERT.findall(body)):
            full = run_git(repo, "rev-parse", "--verify", "-q", f"{short}^{{commit}}").strip()
            if full and full != sha:
                out.append(SilverLink(sha, int(ct), full, "revert"))
    return out


def _blame_fix(args: tuple[str, str, int, int]) -> list[tuple[str, str, int]]:
    repo, fix, fix_time, max_files = args
    stat = run_git(repo, "show", "--numstat", "--format=", "--no-renames", fix).split("\n")
    files = [l.split("\t", 2)[2] for l in stat if l.strip()]
    code = [f for f in files if f.endswith(CODE_EXT) and not is_test(f) and not is_docs(f)]
    if not code or len(files) > max_files:
        return []
    blamed: dict[str, None] = {}
    for path in code:
        diff = run_git(repo, "diff", "-U0", "--no-renames", f"{fix}^", fix, "--", path)
        ranges = []
        for m in HUNK.finditer(diff):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            if count:
                ranges += ["-L", f"{start},{start + count - 1}"]
        if not ranges:
            continue
        try:
            out = run_git(repo, "blame", "--porcelain", "-w", *ranges, f"{fix}^", "--", path)
        except Exception:
            continue
        sha = None
        for line in out.split("\n"):
            if line.startswith("\t"):
                if sha and not TRIVIAL.match(line[1:]):
                    blamed.setdefault(sha, None)
            elif line and not line.startswith(("author", "committer", "summary", "filename", "previous", "boundary")):
                parts = line.split()
                if len(parts) >= 3 and len(parts[0]) >= 40:
                    sha = parts[0]
    return [(fix, b, fix_time) for b in blamed]


def szz_links(
    repo: str | Path, since: str = "2014-01-01", max_files: int = 20, workers: int = 8, merges: str = "first-parent",
    fix_shas: set[str] | None = None,
) -> list[SilverLink]:
    """``fix_shas``: which commits are bug fixes (e.g. from an LLM classifier); default is the keyword rule."""
    log = run_git(repo, "log", *log_args(merges), f"--since={since}", "--format=%H%x1f%ct%x1f%s")
    fixes = []
    for line in log.splitlines():
        sha, ct, subj = line.split("\x1f", 2)
        if (sha in fix_shas) if fix_shas is not None else is_bug_fix(subj):
            fixes.append((str(repo), sha, int(ct), max_files))
    out = []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(_blame_fix, fixes, chunksize=8):
            out += [SilverLink(f, t, b, "szz") for f, b, t in res if b != f]
    return out
