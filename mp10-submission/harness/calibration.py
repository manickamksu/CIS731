"""Post-hoc calibration for a binary classifier's probabilities, fit with CROSS-FITTING on the gold set
(each fold is calibrated by a map fit on the other folds) so no item is scored by a map that saw it."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _logits(P, eps=1e-12):
    return np.log(np.clip(np.asarray(P, float), eps, 1.0))


def apply_temperature(P, T: float) -> np.ndarray:
    z = _logits(P) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(y_idx, P) -> float:
    y_idx = np.asarray(y_idx)

    def nll(T):
        Q = apply_temperature(P, T)
        return -np.mean(np.log(np.clip(Q[np.arange(len(y_idx)), y_idx], 1e-12, None)))

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def fit_isotonic(y_idx, P, pos: int = 0):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(P, float)[:, pos], (np.asarray(y_idx) == pos).astype(float))
    return iso


def apply_isotonic(iso, P, pos: int = 0) -> np.ndarray:
    p = np.clip(iso.predict(np.asarray(P, float)[:, pos]), 1e-6, 1 - 1e-6)
    out = np.empty((len(p), 2))
    out[:, pos], out[:, 1 - pos] = p, 1 - p
    return out


def cross_fit(y_idx, P, method: str = "temperature", n_splits: int = 5, seed: int = 0, pos: int = 0):
    """Out-of-fold calibrated probabilities + the per-fold fitted parameters."""
    from sklearn.model_selection import StratifiedKFold
    y_idx, P = np.asarray(y_idx), np.asarray(P, float)
    n_splits = max(2, min(n_splits, np.bincount(y_idx).min()))
    out, params = np.empty_like(P), []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(P, y_idx):
        if method == "temperature":
            T = fit_temperature(y_idx[tr], P[tr]); params.append(T)
            out[te] = apply_temperature(P[te], T)
        elif method == "isotonic":
            iso = fit_isotonic(y_idx[tr], P[tr], pos); params.append(len(iso.X_thresholds_))
            out[te] = apply_isotonic(iso, P[te], pos)
        else:
            raise ValueError(method)
    return out, params
