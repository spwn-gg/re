import os
import subprocess
from pathlib import Path

import pytest

DAY = 86400
T0 = 1_600_000_000


def _git(repo, *args, t=None):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    if t is not None:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"@{t} +0000"
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture
def make_repo(tmp_path):
    """Build a repo from (day, filename, content, message) tuples. Returns (path, shas)."""

    def build(commits):
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        shas = []
        for day, name, content, msg in commits:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(content)
            _git(repo, "add", name)
            msg = msg.replace("{prev}", shas[-1][:10] if shas else "")
            for i, s in enumerate(shas):
                msg = msg.replace("{%d}" % i, s[:10])
            _git(repo, "commit", "-q", "-m", msg, t=T0 + day * DAY)
            shas.append(_git(repo, "rev-parse", "HEAD").strip())
        _git(repo, "remote", "add", "origin", "https://example.invalid/x.git")
        return repo, shas

    return build
