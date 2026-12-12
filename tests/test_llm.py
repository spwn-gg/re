import pytest

from respwn import llm
from respwn.snapshot import RepoSnapshot


def _answers(drop=None):
    ans = {
        "risk": {"type": "score", "score": 1, "probabilities": {"0": 0.2, "1": 0.5, "2": 0.3}},
        "needs_fix": {"type": "noul", "noul": 0.4},
    }
    for k in llm.SIGNALS:
        ans[k] = {"type": "score", "score": 1.5, "probabilities": {}}
    if drop:
        ans[drop] = {"type": "refusal"}
    return {"answers": ans, "usage": {"cost": 0.0001}}


def test_decision_answers_parse(make_repo, monkeypatch):
    repo, shas = make_repo([(0, "django/a.py", "1\n", "one"), (1, "django/a.py", "2\n", "two")])
    monkeypatch.setattr(llm, "decide", lambda state, model: _answers())
    r = llm.assess_decision(RepoSnapshot(repo, shas[1]), "baseten/groundhog-1", "x/y")
    assert r.risk == "medium" and r.p_regression == 0.4
    assert r.signals["risk_score"] == pytest.approx(1.1)
    assert r.cost_usd == 0.0001


def test_refusal_fails_closed(make_repo, monkeypatch):
    repo, shas = make_repo([(0, "django/a.py", "1\n", "one")])
    monkeypatch.setattr(llm, "decide", lambda state, model: _answers(drop="needs_fix"))
    with pytest.raises(ValueError):
        llm.assess_decision(RepoSnapshot(repo, shas[0]), "baseten/groundhog-1", "x/y")


def test_chat_response_parse():
    signals, risk, p, why = llm.parse('{"signals": {"behavior_change": 5}, "risk": "High", "p_regression": 1.4}')
    assert signals["behavior_change"] == 3 and risk == "high" and p == 1.0


def test_no_key_refuses(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        llm.decide("state", "baseten/groundhog-1")
