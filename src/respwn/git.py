"""Minimal read-only git runner. The core never writes to a repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

READ_ONLY_COMMANDS = {
    "blame", "cat-file", "diff", "diff-tree", "for-each-ref", "log", "ls-tree",
    "merge-base", "remote", "rev-list", "rev-parse", "show",
}


class GitError(RuntimeError):
    pass


def run_git(repo: str | Path, *args: str) -> str:
    """Run a read-only git command in ``repo`` and return stdout."""
    if not args or args[0] not in READ_ONLY_COMMANDS:
        raise GitError(f"refusing non read-only git command: {args[:1]}")
    if args[0] == "remote" and args[1:2] not in ([], ["-v"], ["get-url"]):
        raise GitError("only listing remotes is allowed")
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        errors="replace",
        env={"GIT_TERMINAL_PROMPT": "0", "PATH": _path(), "HOME": _home()},
    )
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _path() -> str:
    import os

    return os.environ.get("PATH", "/usr/bin:/bin")


def _home() -> str:
    import os

    return os.environ.get("HOME", "/tmp")
