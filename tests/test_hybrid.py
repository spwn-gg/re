from respwn.hybrid import HybridModel, bucket
from respwn.llm import LLMResult


class FakeHistory:
    def predict(self, rows):
        return [0.02 for _ in rows]


def test_buckets():
    assert bucket(0.2) == "high" and bucket(0.15) == "high"
    assert bucket(0.07) == "medium" and bucket(0.049) == "low"


def _model():
    m = HybridModel(FakeHistory())
    hs = [0.01, 0.02, 0.05, 0.2] * 25
    vs = [0.1, 0.5, 1.0, 1.8] * 25
    ns = [0.1, 0.2, 0.4, 0.7] * 25
    ys = [False, False, True, True] * 25
    return m.fit_stack(hs, vs, ns, ys)


def test_llm_raises_score_and_fallback_is_history():
    m = _model()
    answer = LLMResult("s", "baseten/groundhog-1", 1, {"risk_score": 1.8}, "medium", 0.7, "", 0.0, "")
    with_llm = m.score({}, answer)
    assert with_llm.llm_used and with_llm.probability > 0.5
    fallback = m.score({}, None, llm_error="HTTP 429")
    assert not fallback.llm_used and fallback.probability == 0.02 and fallback.bucket == "low"
    assert fallback.llm_error == "HTTP 429"


def test_fast_track_cut_and_flag():
    from respwn.hybrid import fast_track_cut

    scores = [i / 100 for i in range(100)]
    labels = [i % 10 == 0 for i in range(100)]  # risky at 0.00, 0.10, ..., 0.90
    cut = fast_track_cut(scores, labels, miss=0.1)
    assert cut == 0.10 and sum(s < cut and y for s, y in zip(scores, labels)) == 1
    m = _model()
    m.cut_history = 0.03
    assert m.score({}, None).fast_track  # history p is 0.02
    m.cut_history = 0.01
    assert not m.score({}, None).fast_track
