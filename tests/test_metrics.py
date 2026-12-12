import math

from respwn_eval.metrics import average_precision, recall_at_top, roc_auc


def test_perfect_ranking():
    s, l = [0.9, 0.8, 0.1, 0.0], [True, True, False, False]
    assert average_precision(s, l) == 1.0
    assert roc_auc(s, l) == 1.0
    assert recall_at_top(s, l, 0.5) == 1.0


def test_worst_ranking():
    s, l = [0.9, 0.8, 0.1, 0.0], [False, False, True, True]
    assert roc_auc(s, l) == 0.0
    assert math.isclose(average_precision(s, l), (1 / 3 + 2 / 4) / 2)


def test_all_ties_equal_base_rate():
    s, l = [1.0] * 10, [True] * 2 + [False] * 8
    assert math.isclose(average_precision(s, l), 0.2)
    assert roc_auc(s, l) == 0.5
