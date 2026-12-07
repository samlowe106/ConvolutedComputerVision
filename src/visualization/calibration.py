"""Post-hoc calibration for binary sigmoid outputs, fit on the validation set.

Temperature scaling divides the logits by a single scalar ``T`` (``T > 1`` means the model
was over-confident, ``T < 1`` under-confident). Platt scaling fits ``a * logit + b``, which
can also shift the scores. Both are monotone, so neither changes the ranking or the AUC;
they only make the probabilities mean what they say.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def to_logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype="float64"), eps, 1 - eps)
    return np.log(p / (1 - p))


def apply_temperature(proba, temperature):
    """Rescale probabilities by a fitted temperature."""
    return 1.0 / (1.0 + np.exp(-to_logit(proba) / temperature))


def fit_temperature(y_true, proba, bounds=(0.05, 10.0)):
    """Fit the temperature that minimizes validation binary cross-entropy."""
    y = np.asarray(y_true, dtype="float64").ravel()
    logits = to_logit(np.asarray(proba).ravel())

    def nll(t):
        p = np.clip(1.0 / (1.0 + np.exp(-logits / t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def fit_platt(y_true, proba):
    """Fit Platt scaling ``sigmoid(a * logit + b)`` on validation; returns ``(a, b)``.

    Unlike temperature scaling, the intercept ``b`` can move the 0.5 point, which is what
    is needed when class weighting has shifted every score in one direction.
    """
    from sklearn.linear_model import LogisticRegression

    logits = to_logit(np.asarray(proba).ravel())[:, None]
    lr = LogisticRegression(C=1e6).fit(logits, np.asarray(y_true).ravel())
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(proba, params):
    """Apply fitted Platt parameters ``(a, b)`` to probabilities."""
    a, b = params
    return 1.0 / (1.0 + np.exp(-(a * to_logit(proba) + b)))
