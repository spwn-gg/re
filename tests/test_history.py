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
