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
