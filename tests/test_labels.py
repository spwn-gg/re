from respwn_eval.labels import build_labels, find_fix_links


def test_regression_reference_labels_the_named_commit(make_repo):
    repo, shas = make_repo([
        (0, "a.py", "1\n", "Initial"),
        (10, "a.py", "2\n", "Changed a"),
        (50, "b.py", "1\n", "Fixed #1 -- Fixed crash.\n\nRegression in {1}."),
        (400, "c.py", "1\n", "Later"),
        (900, "d.py", "1\n", "Newest"),
    ])
    links = find_fix_links(repo)
    assert [(l.fix_sha, l.bug_sha) for l in links] == [(shas[2], shas[1])]
    labels = {l.sha: l for l in build_labels(repo, horizon_days=365)}
    assert labels[shas[1]].risky and labels[shas[1]].fixes == (shas[2],)
    assert not labels[shas[0]].risky
    # Commits younger than the horizon (relative to the newest commit) are not labelled.
    assert shas[4] not in labels


def test_fix_outside_horizon_is_not_counted(make_repo):
    repo, shas = make_repo([
        (0, "a.py", "1\n", "Bug"),
        (500, "b.py", "1\n", "This was a regression introduced by {0}."),
        (2000, "c.py", "1\n", "Newest"),
    ])
    labels = {l.sha: l for l in build_labels(repo, horizon_days=365)}
    assert not labels[shas[0]].risky
    labels = {l.sha: l for l in build_labels(repo, horizon_days=730)}
    assert labels[shas[0]].risky


def test_non_regression_mentions_are_ignored(make_repo):
    repo, shas = make_repo([
        (0, "a.py", "1\n", "Bug"),
        (5, "b.py", "1\n", "It's a regression in GEOS 3.8.0 fixed in GEOS 3.8.1."),
        (900, "c.py", "1\n", "Newest"),
    ])
    assert find_fix_links(repo) == []


def test_label_modes():
    from respwn.regressions import referenced_shas

    assert referenced_shas("Regression in abcdef1.", "strict") == ["abcdef1"]
    neutral = "Removed BaseCommand.stdin introduced in abcdef1."
    assert referenced_shas(neutral, "strict") == []
    assert referenced_shas(neutral, "breakage") == []
    assert referenced_shas(neutral, "any") == ["abcdef1"]
    breakage = "Fixed test failure under Python 2.x introduced in 1234567"
    assert referenced_shas(breakage, "breakage") == ["1234567"]
    assert referenced_shas("Fixed a documentation warning introduced by 3f1c7b7", "breakage") == []


def test_silver_labels_respect_horizon(tmp_path):
    from respwn_eval.labels import Label
    from respwn_eval.silver import SilverLink
    from respwn_eval.store import Store

    st = Store(tmp_path / "s.sqlite")
    st.save_labels([Label("a", 0, False, ()), Label("b", 0, False, ())], 365)
    st.save_silver([SilverLink("f1", 100 * 86400, "a", "szz"), SilverLink("f2", 500 * 86400, "b", "szz")], "szz")
    assert st.silver_risky(("szz",)) == {"a"}
    assert st.silver_risky(()) == set()


def test_fixes_trailer_counts_as_blame():
    from respwn.regressions import referenced_shas

    msg = "hw/foo: fix crash\n\nFixes: 1234567890ab (\"hw/foo: add bar\")\nSigned-off-by: X"
    assert referenced_shas(msg, "strict") == ["1234567890ab"]
    assert referenced_shas("This fixes: abcdef1 maybe", "strict") == []
