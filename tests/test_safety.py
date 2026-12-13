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


def test_guard_checks_benchmark_clones_only(make_repo):
    from respwn_eval.safety import guard

    repo, _ = make_repo([(0, "a.py", "1\n", "one")])
    tokens = {"GITHUB_TOKEN": "x"}
    assert guard(repo, tokens) is False  # a team's own repo: no checks
    for url in ("https://github.com/django/django.git", "git@github.com:django/django.git",
                "https://gitlab.com/qemu-project/qemu.git"):
        subprocess.run(["git", "-C", str(repo), "remote", "set-url", "origin", url], check=True)
        with pytest.raises(IsolationError):
            guard(repo, {})  # can push
        subprocess.run(["git", "-C", str(repo), "remote", "set-url", "--push", "origin", DISABLED_PUSH_URL], check=True)
        with pytest.raises(IsolationError):
            guard(repo, tokens)  # token set
        assert guard(repo, {}) is True
        subprocess.run(["git", "-C", str(repo), "config", "--unset", "remote.origin.pushurl"], check=True)


def test_django_source_tree_counts_as_benchmark(make_repo):
    from respwn_eval.safety import is_benchmark

    repo, _ = make_repo([(0, "django/__init__.py", "", "one"), (1, "django/db/__init__.py", "", "two")])
    assert is_benchmark(repo)
