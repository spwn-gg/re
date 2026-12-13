"""History features: what the repository's past says about the files a change touches.

``HistoryState`` is fed commits oldest first. ``features(commit)`` reads only the
state built from commits before it, then ``apply(commit)`` adds it. Product
scoring replays the history behind a ``RepoSnapshot``; the eval replays mainline
once and reads features at each commit. Both run this same code, and a test
checks they agree.
"""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from respwn.git import run_git
from respwn.regressions import referenced_shas
from respwn.snapshot import FileChange, RepoSnapshot

DAY = 86400
VERSION = 4  # 2: breakage label mode; 3: richer features; 4: project-neutral features


@dataclass(frozen=True)
class LoggedCommit:
    sha: str
    author_email: str
    commit_time: int
    message: str
    changes: tuple[FileChange, ...]

    @property
    def subject(self) -> str:
        return self.message.split("\n", 1)[0]


HISTORY_MODES = ("first-parent", "no-merges")


def log_args(merges: str, diffs: bool = False) -> list[str]:
    """Which commits count as changes. Django-style repos squash or rebase onto mainline
    (first-parent). Merge-based repos such as QEMU land patches through merge commits;
    there each non-merge patch is a change, in topological order (parents first)."""
    if merges == "first-parent":
        # --diff-merges makes git print a patch for each merge commit, so only callers
        # that read diffs (numstat) ask for it; plain listings would get patch lines.
        return ["--first-parent", "--diff-merges=first-parent"] if diffs else ["--first-parent"]
    if merges == "no-merges":
        return ["--no-merges", "--topo-order"]
    raise ValueError(f"unknown history mode {merges!r}")


def stream_log(repo: str | Path, tip: str, merges: str = "first-parent") -> Iterator[LoggedCommit]:
    """Changes reachable from ``tip``, oldest first, with numstat."""
    out = run_git(
        repo, "log", *log_args(merges, diffs=True), "--reverse", "--no-renames",
        "--numstat", "--format=%x1e%H%x1f%ae%x1f%ct%x1f%B%x1f", tip,
    )
    for rec in out.split("\x1e"):
        if not rec.strip():
            continue
        sha, email, ct, body, stat = rec.split("\x1f", 4)
        changes = []
        for line in stat.splitlines():
            if not line.strip():
                continue
            a, d, path = line.split("\t", 2)
            changes.append(FileChange(path, None if a == "-" else int(a), None if d == "-" else int(d)))
        yield LoggedCommit(sha, email.lower(), int(ct), body.strip(), tuple(changes))


def from_snapshot(snap: RepoSnapshot) -> LoggedCommit:
    msg = run_git(snap.repo, "show", "-s", "--format=%B", snap.sha).strip()
    return LoggedCommit(snap.sha, snap.commit.author_email.lower(), snap.commit.commit_time, msg, snap.changes)


def subsystem(path: str) -> str:
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


TEST_DIRS = {"test", "tests", "testing", "testsuite", "spec", "specs", "__tests__", "e2e", "qtest"}
TEST_FILE = re.compile(
    r"(^test_.*|.*_test\.[a-z]+|.*\.(test|spec)\.[a-z]+|.*Tests?\.(java|kt|cs|swift|scala)|.*_spec\.rb)$"
)
DOC_DIRS = {"doc", "docs", "documentation"}
DOC_EXT = (".txt", ".rst", ".md", ".adoc", ".texi", ".1", ".5", ".8")


def is_test(path: str) -> bool:
    parts = path.split("/")
    return any(p.lower() in TEST_DIRS for p in parts[:-1]) or bool(TEST_FILE.match(parts[-1]))


def is_docs(path: str) -> bool:
    parts = path.split("/")
    return any(p.lower() in DOC_DIRS for p in parts[:-1]) or path.lower().endswith(DOC_EXT)


FIX_WORDS = re.compile(r"\b(fix(es|ed)?|bug|crash(es)?|regression|correct(s|ed)?|prevent(s|ed)?|broken|leak|race)\b", re.I)


def is_fix_subject(subject: str) -> bool:
    """Language- and project-neutral: the subject describes repairing something."""
    return bool(FIX_WORDS.search(subject))


def _lines(c: FileChange) -> int:
    return (c.added or 0) + (c.deleted or 0)


MIN_COCHANGE = 3
MIN_CONFIDENCE = 0.5
MAX_COCHANGE_FILES = 30

RICH_FEATURES = {
    "familiarity": ("author_file_commits_sum", "author_recent_commits_90d"),
    "recent_churn": ("file_commits_30d_sum", "file_commits_90d_sum"),
    "cochange": ("missed_cochange_partners",),
    "tests": ("code_without_tests", "test_to_code_ratio"),
}


def model_features(names) -> list[str]:
    """Features the default model uses. Mark's decision (2026-12-12): the richer groups are
    computed and kept for experiments but left out of the model, as they showed no gain."""
    rich = {n for group in RICH_FEATURES.values() for n in group}
    return sorted(n for n in names if n not in rich)


def _count_since(times: list[int], since: int) -> int:
    """Number of sorted timestamps strictly after ``since``. Lists are kept sorted."""
    return len(times) - bisect.bisect_right(times, since)


class HistoryState:
    def __init__(self) -> None:
        self.file_commits: Counter[str] = Counter()
        self.file_first: dict[str, int] = {}
        self.file_last: dict[str, int] = {}
        self.file_churn: Counter[str] = Counter()
        self.file_authors: defaultdict[str, set[str]] = defaultdict(set)
        self.file_regressions: Counter[str] = Counter()
        self.author_commits: Counter[str] = Counter()
        self.author_first: dict[str, int] = {}
        self.author_files: set[tuple[str, str]] = set()
        self.author_subsystem: Counter[tuple[str, str]] = Counter()
        self.author_regressions: Counter[str] = Counter()
        self.file_times: defaultdict[str, list[int]] = defaultdict(list)
        self.author_times: defaultdict[str, list[int]] = defaultdict(list)
        self.author_file_commits: Counter[tuple[str, str]] = Counter()
        self.partners: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self._commits: dict[str, LoggedCommit] = {}
        self._by_prefix: defaultdict[str, list[str]] = defaultdict(list)
        self._blamed: set[str] = set()

    @classmethod
    def replay(cls, commits: Iterable[LoggedCommit]) -> "HistoryState":
        state = cls()
        for c in commits:
            state.apply(c)
        return state

    @classmethod
    def before(cls, snap: RepoSnapshot) -> "HistoryState":
        """State built from every first-parent commit strictly before the snapshot."""
        if not snap.commit.parents:
            return cls()
        return cls.replay(stream_log(snap.repo, snap.commit.parents[0]))

    def features(self, c: LoggedCommit) -> dict[str, float]:
        t = c.commit_time
        paths = [ch.path for ch in c.changes]
        code = [ch for ch in c.changes if not is_test(ch.path) and not is_docs(ch.path)]
        lines = [_lines(ch) for ch in c.changes]
        total = sum(lines)
        test_lines = sum(_lines(ch) for ch in c.changes if is_test(ch.path))
        entropy = 0.0
        if total:
            for n in lines:
                if n:
                    p = n / total
                    entropy -= p * math.log2(p)
        known = [p for p in paths if p in self.file_commits]
        new_files = len(paths) - len(known)
        ages = [(t - self.file_first[p]) / DAY for p in known]
        since = [(t - self.file_last[p]) / DAY for p in known]
        email = c.author_email
        subs = {subsystem(p) for p in paths}
        subj = c.subject
        code_paths = {ch.path for ch in code}
        known_code = [p for p in code_paths if p in self.file_commits]
        missed: set[str] = set()
        for p in known_code:
            n = self.file_commits[p]
            for q, k in self.partners[p].items():
                if k >= MIN_COCHANGE and k / n >= MIN_CONFIDENCE and q not in code_paths:
                    missed.add(q)
        test_lines_f = float(test_lines)
        code_lines = sum(_lines(ch) for ch in code)
        rich = {
            "author_file_commits_sum": float(sum(self.author_file_commits[(email, p)] for p in known)),
            "author_recent_commits_90d": float(_count_since(self.author_times.get(email, []), t - 90 * DAY)),
            "file_commits_30d_sum": float(sum(_count_since(self.file_times[p], t - 30 * DAY) for p in known)),
            "file_commits_90d_sum": float(sum(_count_since(self.file_times[p], t - 90 * DAY) for p in known)),
            "missed_cochange_partners": float(len(missed)),
            "code_without_tests": float(code_lines > 0 and test_lines == 0),
            "test_to_code_ratio": test_lines_f / (code_lines + 1),
        }
        return rich | {
            "lines_added": float(sum(ch.added or 0 for ch in c.changes)),
            "lines_deleted": float(sum(ch.deleted or 0 for ch in c.changes)),
            "lines_changed": float(total),
            "code_lines_changed": float(sum(_lines(ch) for ch in code)),
            "files_changed": float(len(paths)),
            "code_files_changed": float(len(code)),
            "new_files": float(new_files),
            "directories": float(len({p.rsplit("/", 1)[0] if "/" in p else "" for p in paths})),
            "subsystems": float(len(subs)),
            "entropy": entropy,
            "test_share": test_lines / total if total else 0.0,
            "touches_tests": float(test_lines > 0),
            "docs_only": float(bool(paths) and all(is_docs(p) for p in paths)),
            "is_fix": float(is_fix_subject(subj)),
            "is_regression_fix": float(bool(referenced_shas(c.message))),
            "prior_commits_sum": float(sum(self.file_commits[p] for p in known)),
            "prior_commits_max": float(max((self.file_commits[p] for p in known), default=0)),
            "prior_churn_sum": float(sum(self.file_churn[p] for p in known)),
            "file_age_mean_days": sum(ages) / len(ages) if ages else 0.0,
            "since_last_change_min_days": min(since) if since else 0.0,
            "file_authors_max": float(max((len(self.file_authors[p]) for p in known), default=0)),
            "file_regressions_sum": float(sum(self.file_regressions[p] for p in known)),
            "file_regressions_max": float(max((self.file_regressions[p] for p in known), default=0)),
            "author_commits": float(self.author_commits[email]),
            "author_days_active": (t - self.author_first[email]) / DAY if email in self.author_first else 0.0,
            "author_file_share": (
                sum((email, p) in self.author_files for p in known) / len(paths) if paths else 0.0
            ),
            "author_subsystem_commits": float(sum(self.author_subsystem[(email, s)] for s in subs)),
            "author_regressions": float(self.author_regressions[email]),
        }

    def apply(self, c: LoggedCommit) -> None:
        # Regressions this commit reveals are credited to the files and author of the blamed commit.
        for short in referenced_shas(c.message):
            for full in self._resolve(short):
                if full in self._blamed:
                    continue
                self._blamed.add(full)
                bug = self._commits[full]
                for ch in bug.changes:
                    self.file_regressions[ch.path] += 1
                self.author_regressions[bug.author_email] += 1
        t, email = c.commit_time, c.author_email
        self.author_commits[email] += 1
        self.author_first.setdefault(email, t)
        for ch in c.changes:
            p = ch.path
            self.file_commits[p] += 1
            self.file_first.setdefault(p, t)
            self.file_last[p] = t
            self.file_churn[p] += _lines(ch)
            self.file_authors[p].add(email)
            self.author_files.add((email, p))
            self.author_file_commits[(email, p)] += 1
            bisect.insort(self.file_times[p], t)
        bisect.insort(self.author_times[email], t)
        cochange = [ch.path for ch in c.changes if not is_docs(ch.path) and not is_test(ch.path)]
        if 1 < len(cochange) <= MAX_COCHANGE_FILES:
            for a in cochange:
                for b in cochange:
                    if a != b:
                        self.partners[a][b] += 1
        for s in {subsystem(ch.path) for ch in c.changes}:
            self.author_subsystem[(email, s)] += 1
        self._commits[c.sha] = LoggedCommit(c.sha, email, t, "", c.changes)
        self._by_prefix[c.sha[:7]].append(c.sha)

    def _resolve(self, short: str) -> list[str]:
        cands = [s for s in self._by_prefix.get(short[:7], []) if s.startswith(short)]
        return cands if len(cands) == 1 else []


def history_features(snap: RepoSnapshot) -> dict[str, float]:
    """Features for one commit, from the history strictly before it."""
    return HistoryState.before(snap).features(from_snapshot(snap))
