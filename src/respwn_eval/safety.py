"""Isolation guards: the benchmark must never write to the upstream project.

Mark's rule: nothing is ever sent to the Django project (or the other benchmark projects).
On a benchmark clone, every eval command checks that:
- no code host tokens are in the environment, so nothing can authenticate upstream;
- every remote of the clone has its push URL disabled.

A team's own repository is not a benchmark, so these checks are skipped there (Mark's decision,
2026-12-13). respwn only runs read-only git commands on any repo either way.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

TOKEN_VARS = ("GITHUB_TOKEN", "GH_TOKEN", "GH_ENTERPRISE_TOKEN", "GITLAB_TOKEN", "GIT_ASKPASS")
DISABLED_PUSH_URL = "no-push://disabled"


# Upstream projects used as benchmarks. A clone whose remotes point at one of these, or whose
# push URL is already disabled, or that holds Django's source tree, gets the full checks.
BENCHMARK_REMOTES = re.compile(
    r"(github\.com|gitlab\.com)[/:](django/django|qemu/qemu|qemu-project/qemu|pallets/flask|pandas-dev/pandas)(\.git)?/?$"
    r"|git\.qemu\.org|qemu\.org/git", re.IGNORECASE)


class IsolationError(RuntimeError):
    pass


def is_benchmark(repo: str | Path) -> bool:
    repo = Path(repo)
    out = subprocess.run(["git", "-C", str(repo), "remote", "-v"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        _, url, _ = line.split()
        if url == DISABLED_PUSH_URL or BENCHMARK_REMOTES.search(url):
            return True
    return (repo / "django" / "__init__.py").exists() and (repo / "django" / "db").is_dir()


def guard(repo: str | Path, env: dict[str, str] | None = None) -> bool:
    """Run both checks if ``repo`` is a benchmark clone. Returns whether it is one."""
    if not is_benchmark(repo):
        return False
    check_environment(env)
    check_clone(repo)
    return True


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
