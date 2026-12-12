import subprocess

import pytest

from respwn_eval.safety import DISABLED_PUSH_URL, IsolationError, check_clone, check_environment


def test_refuses_code_host_tokens():
    with pytest.raises(IsolationError):
        check_environment({"GITHUB_TOKEN": "x"})
    check_environment({"PATH": "/bin"})


def test_refuses_clone_that_can_push(make_repo):
    repo, _ = make_repo([(0, "a.py", "1\n", "one")])
    with pytest.raises(IsolationError):
        check_clone(repo)
    subprocess.run(["git", "-C", str(repo), "remote", "set-url", "--push", "origin", DISABLED_PUSH_URL], check=True)
    check_clone(repo)
