from respwn.history import HistoryState, history_features, stream_log
from respwn.snapshot import RepoSnapshot


def _repo(make_repo):
    return make_repo([
        (0, "django/db/a.py", "1\n", "Initial"),
        (10, "django/db/a.py", "1\n2\n", "Changed a"),
        (20, "tests/t.py", "x\n", "Refs #2 -- Added test"),
        (50, "django/db/b.py", "1\n", "Fixed #1 -- Fixed crash.\n\nRegression in {1}."),
        (60, "django/db/a.py", "1\n2\n3\n", "Fixed #3 -- More"),
    ])


def test_streamed_features_match_single_commit_snapshot(make_repo):
    repo, shas = _repo(make_repo)
    state = HistoryState()
    for c in stream_log(repo, "HEAD"):
        assert state.features(c) == history_features(RepoSnapshot(repo, c.sha)), c.subject
        state.apply(c)


def test_regression_is_only_known_after_its_fix_lands(make_repo):
    repo, shas = _repo(make_repo)
    feats = {c.sha: None for c in stream_log(repo, "HEAD")}
    state = HistoryState()
    for c in stream_log(repo, "HEAD"):
        feats[c.sha] = state.features(c)
        state.apply(c)
    # Before the fix (commit 3) a.py has no known regressions; after it, one.
    assert feats[shas[2]]["file_regressions_sum"] == 0
    assert feats[shas[4]]["file_regressions_sum"] == 1
    assert feats[shas[4]]["author_regressions"] == 1
    assert feats[shas[3]]["is_regression_fix"] == 1


def test_file_history_counts(make_repo):
    repo, shas = _repo(make_repo)
    f = history_features(RepoSnapshot(repo, shas[4]))
    assert f["prior_commits_sum"] == 2
    assert f["since_last_change_min_days"] == 50
    assert f["file_age_mean_days"] == 60
    assert f["new_files"] == 0
    first = history_features(RepoSnapshot(repo, shas[0]))
    assert first["new_files"] == 1 and first["author_commits"] == 0


def test_richer_features(make_repo):
    repo, shas = make_repo([
        (0, "django/a.py", "1\n", "a+b"),
        (1, "django/b.py", "1\n", "only b"),
    ])
    # Build co-change history by hand through the state API.
    from respwn.history import LoggedCommit
    from respwn.snapshot import FileChange

    def commit(sha, day, *paths, email="x@e.com"):
        return LoggedCommit(sha, email, day * 86400, "msg", tuple(FileChange(p, 1, 0) for p in paths))

    state = HistoryState()
    for i in range(3):
        state.apply(commit(f"c{i}", i, "django/a.py", "django/b.py"))
    f = state.features(commit("n", 10, "django/a.py"))
    assert f["missed_cochange_partners"] == 1  # b.py always changed with a.py, not this time
    assert f["code_without_tests"] == 1
    assert f["author_file_commits_sum"] == 3
    assert f["file_commits_30d_sum"] == 3
    g = state.features(commit("m", 10, "django/a.py", "django/b.py", "tests/t.py"))
    assert g["missed_cochange_partners"] == 0 and g["code_without_tests"] == 0


def test_project_neutral_paths_and_fix_words():
    from respwn.history import is_docs, is_fix_subject, is_test

    for p in ("tests/x.py", "pkg/tests/y.py", "test/qtest/foo.c", "src/foo_test.go", "web/a.spec.ts",
              "src/test/java/FooTest.java", "spec/models/user_spec.rb", "test_utils.py"):
        assert is_test(p), p
    for p in ("src/main.c", "django/db/models/query.py", "lib/contest.rb", "attestation.go"):
        assert not is_test(p), p
    for p in ("docs/index.rst", "Documentation/foo.txt", "README.md"):
        assert is_docs(p), p
    assert is_fix_subject("Fixed #123 -- Fixed crash in X")
    assert is_fix_subject("hw/arm: fix race in timer")
    assert not is_fix_subject("Added support for Y")
    assert not is_fix_subject("prefix handling in parser")
