import pytest

from respwn.features.size import size_features
from respwn.git import GitError, run_git
from respwn.snapshot import RepoSnapshot


def test_history_never_includes_the_change_or_later_commits(make_repo):
    repo, shas = make_repo([
        (0, "a.py", "1\n", "one"),
        (1, "a.py", "1\n2\n", "two"),
        (2, "a.py", "1\n2\n3\n", "three"),
    ])
    snap = RepoSnapshot(repo, shas[1])
    assert snap.history() == [shas[0]]
    assert snap.history("a.py") == [shas[0]]
    assert RepoSnapshot(repo, shas[0]).history() == []


def test_size_features(make_repo):
    repo, shas = make_repo([(0, "a.py", "1\n", "one"), (1, "a.py", "x\n2\n3\n", "two")])
    assert size_features(RepoSnapshot(repo, shas[1])) == {
        "lines_added": 3.0, "lines_deleted": 1.0, "lines_changed": 4.0, "files_changed": 1.0,
    }
    assert size_features(RepoSnapshot(repo, shas[0]))["lines_added"] == 1.0


def test_git_runner_refuses_writes(tmp_path):
    for cmd in (("push",), ("commit", "-m", "x"), ("remote", "set-url", "origin", "x"), ("fetch",)):
        with pytest.raises(GitError):
            run_git(tmp_path, *cmd)
