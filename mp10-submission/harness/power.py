"""Small-n diagnostics: CI width versus n on silver-labelled subsamples, cohort-stratified metrics
and a permutation test for a cohort disparity."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def bootstrap_ci(y, yhat, metric: Callable, B: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    y, yhat = np.asarray(y), np.asarray(yhat)
    n = len(y)
    rng = np.random.default_rng(seed)
    s = np.array([metric(y[ix], yhat[ix]) for ix in (rng.integers(0, n, n) for _ in range(B))])
    s = s[~np.isnan(s)]
    lo, hi = np.percentile(s, [2.5, 97.5]) if len(s) else (np.nan, np.nan)
    return float(metric(y, yhat)), float(lo), float(hi)


def ci_width_curve(y, yhat, metric: Callable, ns=(25, 50, 100, 200, 400, 800), reps: int = 30,
                   B: int = 500, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """For each n: draw `reps` subsamples of size n (without replacement), bootstrap a 95% CI on each,
    and average the widths. Fits width = c / sqrt(n) to read off the n needed for a target width."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        if n > len(y):
            continue
        widths = []
        for r in range(reps):
            ix = rng.choice(len(y), n, replace=False)
            _, lo, hi = bootstrap_ci(y[ix], yhat[ix], metric, B=B, seed=int(rng.integers(1 << 31)))
            widths.append(hi - lo)
        rows.append({"n": n, "ci_width_mean": float(np.nanmean(widths)), "ci_width_sd": float(np.nanstd(widths)),
                     "reps": reps})
    t = pd.DataFrame(rows)
    c = float(np.sum(t.ci_width_mean / np.sqrt(t.n)) / np.sum(1 / t.n))       # least squares for w = c/sqrt(n)
    fit = {"c": c, "width_at": lambda n: c / np.sqrt(n), "n_for_width": lambda w: int(np.ceil((c / w) ** 2))}
    return t, fit


def cohort_table(y, yhat, groups, metrics: dict[str, Callable], B: int = 2000, seed: int = 0,
                 min_n: int = 1) -> pd.DataFrame:
    y, yhat, g = np.asarray(y), np.asarray(yhat), np.asarray(groups)
    rows = []
    for k in sorted(set(g), key=str):
        m = g == k
        if m.sum() < min_n:
            continue
        r = {"cohort": k, "n": int(m.sum()), "n_resistant": int(np.sum(y[m] == "resistant"))}
        for name, fn in metrics.items():
            est, lo, hi = bootstrap_ci(y[m], yhat[m], fn, B=B, seed=seed)
            r.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
        rows.append(r)
    return pd.DataFrame(rows)


def disparity_permutation_test(y, yhat, groups, metric: Callable, n_perm: int = 5000, seed: int = 0,
                               min_n: int = 3) -> dict:
    """H0: the metric does not depend on cohort. Statistic = max - min of the per-cohort metric
    (cohorts with >= min_n items where the metric is defined). Null: shuffle cohort labels."""
    y, yhat, g = np.asarray(y), np.asarray(yhat), np.asarray(groups)

    def stat(gg):
        vals = [metric(y[gg == k], yhat[gg == k]) for k in set(gg) if np.sum(gg == k) >= min_n]
        vals = [v for v in vals if not np.isnan(v)]
        return max(vals) - min(vals) if len(vals) >= 2 else np.nan

    obs = stat(g)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(g)) for _ in range(n_perm)])
    null = null[~np.isnan(null)]
    return {"statistic": "max-min gap", "observed": float(obs),
            "p": float((np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)), "n_perm": int(len(null))}
