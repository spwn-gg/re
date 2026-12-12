"""RepoSnapshot: a view of a repository as of one commit.

Every feature reads the repository through a snapshot. A snapshot only
exposes history reachable from its commit, so a feature cannot see commits
made after the change it is scoring. This is the leakage boundary used by
both the product and the evaluation replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from respwn.git import run_git


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int | None  # None for binary files
    deleted: int | None


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    author_email: str
    author_time: int
    commit_time: int
    subject: str
    parents: tuple[str, ...]


class RepoSnapshot:
    def __init__(self, repo: str | Path, sha: str):
        self.repo = Path(repo)
        self.sha = run_git(self.repo, "rev-parse", "--verify", f"{sha}^{{commit}}").strip()

    @cached_property
    def commit(self) -> CommitInfo:
        out = run_git(
            self.repo, "show", "-s", "--format=%H%x1f%ae%x1f%at%x1f%ct%x1f%s%x1f%P", self.sha
        ).rstrip("\n")
        sha, email, at, ct, subject, parents = out.split("\x1f")
        return CommitInfo(sha, email, int(at), int(ct), subject, tuple(parents.split()))

    @cached_property
    def changes(self) -> tuple[FileChange, ...]:
        """Files changed by this commit relative to its first parent."""
        args = ["show", "--numstat", "--format=", "--no-renames"]
        if not self.commit.parents:
            args.append("--root")
        out = run_git(self.repo, *args, self.sha)
        result = []
        for line in out.splitlines():
            if not line.strip():
                continue
            added, deleted, path = line.split("\t", 2)
            result.append(
                FileChange(
                    path,
                    None if added == "-" else int(added),
                    None if deleted == "-" else int(deleted),
                )
            )
        return tuple(result)

    def history(self, *paths: str, max_count: int | None = None) -> list[str]:
        """Commits reachable from this snapshot (newest first), optionally limited to paths.

        The snapshot's own commit is excluded: history means strictly before the change.
        """
        args = ["rev-list", "--first-parent", f"{self.sha}^"] if self.commit.parents else None
        if args is None:
            return []
        if max_count is not None:
            args.append(f"--max-count={max_count}")
        if paths:
            args += ["--", *paths]
        return run_git(self.repo, *args).split()
