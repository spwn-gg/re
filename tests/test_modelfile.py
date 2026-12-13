"""JSON model files: same scores as the trained model, no pickle involved."""

import json
import random

import pytest

from respwn.hybrid import HybridModel
from respwn.model import RiskModel, match_mean
from respwn.modelfile import load_model, save_json


class Answer:
    def __init__(self, risk_score, p_regression):
        self.signals = {"risk_score": risk_score}
        self.p_regression = p_regression
        self.risk = "high" if risk_score > 1 else "low"


def _data(n=400, seed=1):
    rng = random.Random(seed)
    rows, ys = [], []
    for _ in range(n):
        r = {"lines": rng.expovariate(1 / 50), "files": rng.randint(1, 20), "age": rng.expovariate(1 / 300)}
        rows.append(r)
        ys.append(rng.random() < min(0.9, 0.02 + r["lines"] / 800))
    return rows, ys


def _hybrid(history):
    m = HybridModel(history)
    m.fit_stack([0.01, 0.2, 0.05] * 20, [0.1, 1.8, 1.0] * 20, [0.1, 0.7, 0.3] * 20, [False, True, False] * 20)
    m.cut_history, m.cut_combined = 0.012, 0.01
    m.mode = "general"
    return m


@pytest.mark.parametrize("recal", [False, True])
def test_json_round_trip_matches_trained_model(tmp_path, recal):
    rows, ys = _data()
    hist = RiskModel("logistic", ["lines", "files", "age"]).fit(rows, ys, calibrate_to=ys if recal else None)
    model = _hybrid(hist)
    model.save(tmp_path / "m.json")
    loaded = load_model(tmp_path / "m.json")
    assert loaded.history.predict(rows) == pytest.approx(hist.predict(rows), abs=1e-12)
    for r in rows[:20]:
        a, b = model.score(r, Answer(1.2, 0.3)), loaded.score(r, Answer(1.2, 0.3))
        assert a.probability == pytest.approx(b.probability, abs=1e-12)
        assert (a.bucket, a.fast_track) == (b.bucket, b.fast_track)
        assert model.score(r).fast_track == loaded.score(r).fast_track
    assert loaded.mode == "general" and loaded.llm_model == model.llm_model


def test_rescaled_per_repo_model_and_resave(tmp_path):
    rows, ys = _data()
    hist = match_mean(RiskModel("logistic", ["lines", "files", "age"]).fit(rows, ys), rows, 0.03)
    save_json(_hybrid(hist), tmp_path / "a.json")
    loaded = load_model(tmp_path / "a.json")
    assert loaded.history.predict(rows) == pytest.approx(hist.predict(rows), abs=1e-12)
    save_json(loaded, tmp_path / "b.json")  # a loaded JSON model can be saved again unchanged
    assert json.loads((tmp_path / "a.json").read_text()) == json.loads((tmp_path / "b.json").read_text())


def test_json_file_holds_only_data_and_refuses_boosted(tmp_path):
    rows, ys = _data()
    save_json(RiskModel("logistic", ["lines", "files", "age"]).fit(rows, ys), tmp_path / "h.json")
    d = json.loads((tmp_path / "h.json").read_text())
    assert d["format"] == "respwn-model" and d["history"]["type"] == "logistic"
    with pytest.raises(ValueError):
        save_json(RiskModel("boosted", ["lines", "files", "age"]).fit(rows, ys), tmp_path / "b.json")
    (tmp_path / "x.json").write_text('{"format": "something-else"}')
    with pytest.raises(ValueError):
        load_model(tmp_path / "x.json")


def test_onboard_reads_and_writes_json(make_repo, tmp_path):
    from test_any_repo import _repo_with_bug

    from respwn_eval import onboard as onboard_mod

    rows, ys = _data()

    names = ["lines", "files", "age"]
    save_json(_hybrid(RiskModel("logistic", names).fit(rows, ys)), tmp_path / "general.json")
    repo, _ = _repo_with_bug(make_repo)
    out = onboard_mod.onboard(repo, tmp_path / "general.json", tmp_path / "r.json", tmp_path / "r.sqlite")
    assert out["mode"] == "general"
    m = load_model(tmp_path / "r.json")
    assert m.mode == "general" and m.profile["label_source"] == "szz"
