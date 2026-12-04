"""Paired comparison of two systems on the same items, and Benjamini-Hochberg FDR control.

The comparison FAMILY must be written to disk (register_family) BEFORE any comparison is computed;
run_family refuses to run if the file is missing or was edited after registration."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest


def paired_bootstrap(y, pred_a, pred_b, metric: Callable, B: int = 10_000, seed: int = 0) -> dict:
    """Resample items with replacement; on each replicate score A and B on the SAME items.
    diff = metric(A) - metric(B). 95% percentile CI. Two-sided p from the null-centred bootstrap
    distribution: p = P(|d* - mean(d*)| >= |d_hat|)."""
    y, a, b = (np.asarray(v) for v in (y, pred_a, pred_b))
    n = len(y)
    rng = np.random.default_rng(seed)
    d_hat = metric(y, a) - metric(y, b)
    d = np.empty(B)
    for i in range(B):
        ix = rng.integers(0, n, n)
        d[i] = metric(y[ix], a[ix]) - metric(y[ix], b[ix])
    d = d[~np.isnan(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = float(np.mean(np.abs(d - d.mean()) >= abs(d_hat) - 1e-12))
    return {"test": "paired bootstrap", "diff": float(d_hat), "ci95": [float(lo), float(hi)], "p": p,
            "se": float(d.std(ddof=1)), "B": int(B), "n": int(n)}


def minimum_detectable_effect(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest true difference a two-sided test at `alpha` detects with probability `power`, given the
    standard error of the paired difference (normal approximation): (z_{1-alpha/2} + z_{power}) * se."""
    from scipy.stats import norm
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on per-item correctness. b = A right & B wrong, c = A wrong & B right.
    Under H0 (equal error rates) b ~ Binomial(b + c, 1/2). Exact is the right choice when b + c < 25,
    where the chi-square approximation is unreliable (and remains valid for larger b + c)."""
    y, a, b_ = (np.asarray(v) for v in (y, pred_a, pred_b))
    ca, cb = a == y, b_ == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"test": "McNemar exact", "b_A_only_correct": b, "c_B_only_correct": c, "discordant": b + c,
            "exact_required": b + c < 25,
            "diff_accuracy": float(ca.mean() - cb.mean()), "p": p, "n": int(len(y))}


def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05) -> dict:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"p_adj": adj.tolist(), "q": adj.tolist(), "reject": (adj <= alpha).tolist(), "alpha": alpha, "m": m}


def register_family(path: str, comparisons: list[dict], note: str = "") -> str:
    """comparisons: [{"id": "C1", "a": "...", "b": "...", "k": 5, "metric": "macro_f1", "test": "..."}].
    Writes the family with a UTC timestamp and returns its SHA-256 (record it in the report)."""
    assert len(comparisons) >= 6, "MP 10 requires a family of at least 6 comparisons"
    assert len({c["id"] for c in comparisons}) == len(comparisons)
    body = {"registered_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "note": note, "alpha": 0.05, "correction": "Benjamini-Hochberg", "comparisons": comparisons}
    txt = json.dumps(body, indent=2, sort_keys=True)
    open(path, "w").write(txt)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    open(path + ".sha256", "w").write(sha + "\n")
    return sha


def load_family(path: str) -> dict:
    txt = open(path).read()
    sha = open(path + ".sha256").read().strip()
    if hashlib.sha256(txt.encode()).hexdigest() != sha:
        raise RuntimeError("comparison family was edited after registration")
    return json.loads(txt)
