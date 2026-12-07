import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


def _synthetic(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3, n)
    return z, rng


def test_temperature_recovers_known_scale(calibration):
    # true probabilities are sigmoid(z / 2), but the "model" reports sigmoid(z)
    z, rng = _synthetic()
    y = rng.random(z.size) < 1 / (1 + np.exp(-z / 2))
    reported = 1 / (1 + np.exp(-z))
    t = calibration.fit_temperature(y, reported)
    assert t == pytest.approx(2.0, rel=0.1)


def test_platt_recovers_shift(calibration):
    # true probabilities are sigmoid(z + 1.5), the model reports sigmoid(z)
    z, rng = _synthetic(seed=1)
    y = rng.random(z.size) < 1 / (1 + np.exp(-(z + 1.5)))
    reported = 1 / (1 + np.exp(-z))
    a, b = calibration.fit_platt(y, reported)
    assert a == pytest.approx(1.0, abs=0.1)
    assert b == pytest.approx(1.5, abs=0.15)


def test_calibration_keeps_ranking(calibration):
    z, rng = _synthetic(n=2000, seed=2)
    y = rng.random(z.size) < 1 / (1 + np.exp(-z))
    p = 1 / (1 + np.exp(-z))
    auc = roc_auc_score(y, p)
    assert roc_auc_score(y, calibration.apply_temperature(p, 0.6)) == pytest.approx(auc)
    assert roc_auc_score(y, calibration.apply_platt(p, (0.8, -1.0))) == pytest.approx(
        auc
    )
