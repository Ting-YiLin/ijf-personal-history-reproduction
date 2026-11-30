"""Tune one shared Fopt mixture weight using TUNE-only probabilities."""
from __future__ import annotations

import numpy as np


def fit_fopt_alpha(m0_tune, h0_tune, *, iterations: int = 80) -> dict:
    """Minimize mean ``-log((1-alpha)*m0 + alpha*h0)`` on TUNE rows only.

    The caller supplies aligned observed-class probabilities. Evaluation rows
    are intentionally not an argument, which prevents this function from
    selecting a coefficient from EVAL outcomes.
    """
    m0 = np.asarray(m0_tune, dtype=np.float64)
    h0 = np.asarray(h0_tune, dtype=np.float64)
    if m0.ndim != 1 or h0.ndim != 1 or m0.shape != h0.shape or not m0.size:
        raise ValueError("TUNE probabilities must be nonempty aligned vectors")
    if not (np.isfinite(m0).all() and np.isfinite(h0).all()):
        raise ValueError("TUNE probabilities must be finite")
    if not ((m0 > 0).all() and (m0 <= 1).all()
            and (h0 > 0).all() and (h0 <= 1).all()):
        raise ValueError("TUNE probabilities must lie in (0, 1]")
    if iterations < 1:
        raise ValueError("iterations must be positive")

    delta = h0 - m0

    def derivative(alpha: float) -> float:
        return float(np.mean(-delta / (m0 + alpha * delta)))

    if np.max(np.abs(delta)) <= 1e-14:
        alpha, fit_status = 0.5, "FLAT_OBJECTIVE"
    elif derivative(0.0) >= 0.0:
        alpha, fit_status = 0.0, "LOWER_BOUND"
    elif derivative(1.0) <= 0.0:
        alpha, fit_status = 1.0, "UPPER_BOUND"
    else:
        lo, hi = 0.0, 1.0
        for _ in range(iterations):
            mid = (lo + hi) / 2.0
            if derivative(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        alpha, fit_status = (lo + hi) / 2.0, "INTERIOR"

    mixture = m0 + alpha * delta
    return {
        "alpha": float(alpha),
        "fit_status": fit_status,
        "tune_n": int(m0.size),
        "tune_nll": float(-np.log(mixture).mean()),
        "selection_split": "TUNE only",
        "evaluation_used_for_selection": False,
    }
