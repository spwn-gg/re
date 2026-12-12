"""Isolation guards: the benchmark must never write to the upstream project.

Checks run before every eval command:
- no code host tokens in the environment, so nothing can authenticate upstream;
- every remote of the benchmark clone has its push URL disabled.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

TOKEN_VARS = ("GITHUB_TOKEN", "GH_TOKEN", "GH_ENTERPRISE_TOKEN", "GITLAB_TOKEN", "GIT_ASKPASS")
DISABLED_PUSH_URL = "no-push://disabled"


class IsolationError(RuntimeError):
    pass


def check_environment(env: dict[str, str] | None = None) -> None:
    env = os.environ if env is None else env
    present = [v for v in TOKEN_VARS if env.get(v)]
    if present:
        raise IsolationError(
            f"refusing to run with code host credentials set: {', '.join(present)}. "
            "Unset them; the benchmark only reads a local clone."
        )


def check_clone(repo: str | Path) -> None:
    out = subprocess.run(
        ["git", "-C", str(repo), "remote", "-v"], capture_output=True, text=True, check=True
    ).stdout
    for line in out.splitlines():
        name, url, kind = line.split()
        if kind == "(push)" and url != DISABLED_PUSH_URL:
            raise IsolationError(
                f"remote {name!r} can push to {url}. Run: "
                f"git -C {repo} remote set-url --push {name} {DISABLED_PUSH_URL}"
            )


def prepare_clone(url: str, dest: str | Path) -> Path:
    """Clone a benchmark project and disable pushing. Fetch only."""
    dest = Path(dest)
    if not dest.exists():
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "remote", "set-url", "--push", "origin", DISABLED_PUSH_URL], check=True
    )
    check_clone(dest)
    return dest
