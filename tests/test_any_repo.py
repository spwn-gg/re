"""Any-repo support: history-mode detection, SZZ labels, and the general -> per-repo switch."""

from conftest import DAY, T0, _git

from respwn.hybrid import HybridModel
from respwn_eval import onboard as onboard_mod
from respwn_eval.labels import mainline
from respwn_eval.profile import detect


class FakeHistory:
    def predict(self, rows):
        return [0.02 for _ in rows]


def _general(path):
    m = HybridModel(FakeHistory())
    m.fit_stack([0.01, 0.2] * 20, [0.1, 1.8] * 20, [0.1, 0.7] * 20, [False, True] * 20)
    m.save(path)
    return path


def _repo_with_bug(make_repo):
    return make_repo([
        (0, "app/core.py", "def f():\n    return 1\n", "Add f"),
        (10, "app/core.py", "def f():\n    return 2  # oops\n", "Change f"),
        (20, "app/util.py", "x = 1\n", "Add util"),
        (60, "app/core.py", "def f():\n    return 3\n", "Fix bug in f"),
        (900, "README", "hi\n", "Docs"),
    ])


def test_mainline_ignores_merge_patches(make_repo):
    # pandas regression: --diff-merges printed merge patches into the sha/time listing.
    repo, shas = make_repo([(0, "a.py", "a\n", "one"), (1, "b.py", "b\n", "two")])
    _git(repo, "checkout", "-q", "-b", "side", shas[0])
    (repo / "c.py").write_text("c\n")
    _git(repo, "add", "c.py")
    _git(repo, "commit", "-q", "-m", "side", t=T0 + 2 * DAY)
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side", t=T0 + 3 * DAY)
    rows = mainline(repo, merges="first-parent")
    assert len(rows) == 3 and all(len(s) >= 40 for s, _ in rows)
    assert len(mainline(repo, merges="no-merges")) == 3


def test_detect_linear_repo_without_blame_refs_uses_szz(make_repo):
    repo, _ = _repo_with_bug(make_repo)
    prof = detect(repo)
    assert prof.merges == "first-parent" and prof.label_source == "szz"


def test_szz_labels_blame_the_changed_line(make_repo):
    repo, shas = _repo_with_bug(make_repo)
    labels = {l.sha: l for l in onboard_mod.szz_labels(repo, "first-parent")}
    assert labels[shas[1]].risky and labels[shas[1]].fixes == (shas[3],)
    assert not labels[shas[2]].risky
    assert shas[4] not in labels  # label window not closed yet


def test_onboard_keeps_general_model_below_label_threshold(make_repo, tmp_path):
    repo, _ = _repo_with_bug(make_repo)
    general = _general(tmp_path / "general.pkl")
    out = onboard_mod.onboard(repo, general, tmp_path / "a.pkl", tmp_path / "a.sqlite", fixes="keyword")
    assert out["mode"] == "general" and out["risky"] == 1
    assert HybridModel.load(tmp_path / "a.pkl").mode == "general"


def test_match_mean_keeps_ranking_and_moves_scale():
    from respwn.model import match_mean

    class Inner:
        def predict(self, rows):
            return [r["p"] for r in rows]

    rows = [{"p": p} for p in (0.05, 0.1, 0.2, 0.4)]
    r = match_mean(Inner(), rows, 0.03)
    out = r.predict(rows)
    assert abs(sum(out) / 4 - 0.03) < 1e-4 and out == sorted(out)


def test_fixclass_caches_answers_and_szz_uses_them(make_repo, tmp_path, monkeypatch):
    from respwn_eval import fixclass
    from respwn_eval.silver import szz_links
    from respwn_eval.store import Store

    repo, shas = _repo_with_bug(make_repo)
    calls = []
    monkeypatch.setattr(fixclass, "classify", lambda r, s, m, v="message": (calls.append(s), (0.9 if s == shas[3] else 0.1, 0.0))[1])
    st = Store(tmp_path / "f.sqlite")
    out = fixclass.run(repo, st, shas, "typesafe/jev-1.14", workers=2)
    assert out["done"] == 5 and fixclass.run(repo, st, shas, "typesafe/jev-1.14")["todo"] == 0
    fixes = {s for s, p in fixclass.cached(st, "typesafe/jev-1.14").items() if p >= 0.5}
    links = szz_links(repo, since="2000-01-01", fix_shas=fixes, workers=1)
    assert {(l.fix_sha, l.bug_sha) for l in links} == {(shas[3], shas[1])}


def test_top_share_takes_most_confident_fixes():
    from respwn_eval.fixclass import top_share

    p = {f"s{i}": i / 100 for i in range(100)}
    assert top_share(p, 0.11) == {f"s{i}" for i in range(89, 100)}


def test_bug_fix_rule_ignores_ticket_refs_and_docs():
    from respwn_eval.silver import is_bug_fix

    assert is_bug_fix("Fixed #1234 -- Fixed crash in QuerySet.update()")
    assert not is_bug_fix("Fixed #1234 -- Added support for JSONField lookups.")
    assert not is_bug_fix("DOC: fix slashes in read_csv docs (#13761)")
    assert is_bug_fix("BUG: DateOffset(n) not defaulting to days (#45909)")
