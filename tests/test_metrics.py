import numpy as np

from scoring.metrics import gini_score


def test_gini_perfect_ordering():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert gini_score(y, s) == 1.0
