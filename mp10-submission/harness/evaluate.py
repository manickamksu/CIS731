"""evaluate(model, X, y): the single scoring entry point, with deal contracts.

Contracts (checked on every call):
  pre : len(X) == len(y) > 0, every y in the label space, every probability row sums to 1 within 1e-6,
        graded vs. advisory separation: source="gold" <=> grading_eligible=True; source="silver" (or any
        other source) must be grading_eligible=False
  post: every bounded metric is in [0, 1] (NaN allowed only where it is undefined, e.g. AUC with one
        class present); the confusion matrix has non-negative entries that sum to n; the result carries the
        same grading_eligible / source flags it was called with
"""
from __future__ import annotations

import math
from typing import Sequence

import deal
import numpy as np

from . import metrics as m

LABELS: tuple[str, ...] = ("resistant", "susceptible")
POSITIVE = "resistant"
BOUNDED = ("accuracy", "macro_f1", "micro_f1", "weighted_f1", "resistant_recall", "resistant_precision",
           "susceptible_recall", "ece_10", "ece_15", "brier", "roc_auc")


def _post_ok(result) -> bool:
    C = np.asarray(result["confusion_matrix"])
    bounded = all((isinstance(result[k], float) and math.isnan(result[k])) or 0.0 <= result[k] <= 1.0
                  for k in BOUNDED)
    return bounded and (C >= 0).all() and int(C.sum()) == result["n"]


@deal.pre(lambda y_true, P, **kw: len(y_true) == len(P) > 0,
          message="y and predictions must have the same, non-zero length")
@deal.pre(lambda y_true, P, labels=LABELS, **kw: all(t in labels for t in y_true),
          message="gold label outside the label space")
@deal.pre(lambda y_true, P, **kw: np.allclose(np.asarray(P, float).sum(axis=1), 1.0, atol=1e-6, rtol=0)
          and (np.asarray(P, float) >= 0).all(), message="each probability row must sum to 1 within 1e-6")
@deal.pre(lambda y_true, P, labels=LABELS, grading_eligible=True, source="gold", **kw:
          (source == "gold") == bool(grading_eligible),
          message="graded/advisory violation: only source='gold' may be grading_eligible=True")
@deal.ensure(lambda y_true, P, labels=LABELS, grading_eligible=True, source="gold", result=None, **kw:
             _post_ok(result) and result["grading_eligible"] == bool(grading_eligible) and result["source"] == source,
             message="metric outside [0, 1], confusion matrix does not sum to n, or flags changed")
def evaluate_predictions(y_true: Sequence[str], P, labels: Sequence[str] = LABELS,
                         grading_eligible: bool = True, source: str = "gold") -> dict:
    """Scores stored probabilities (e.g. from predictions_mp9.jsonl). Prediction = argmax.
    Graded numbers: source="gold", grading_eligible=True. Silver pool: source="silver", grading_eligible=False."""
    P = np.asarray(P, float)
    labels = tuple(labels)
    y_idx = np.array([labels.index(t) for t in y_true])
    y_pred = [labels[i] for i in P.argmax(axis=1)]
    C = m.confusion(y_true, y_pred, labels)
    pc = m.per_class(C)
    pos = labels.index(POSITIVE)
    out = {"n": int(len(y_true)), **m.f1_family(C),
           "resistant_recall": float(pc["recall"][pos]), "resistant_precision": float(pc["precision"][pos]),
           "susceptible_recall": float(pc["recall"][1 - pos]),
           "ece_10": m.ece(y_idx, P, 10), "ece_15": m.ece(y_idx, P, 15), "brier": m.brier(y_idx, P),
           "roc_auc": m.roc_auc(y_idx == pos, P[:, pos]),
           "confusion_matrix": C.tolist(), "labels": list(labels),
           "grading_eligible": bool(grading_eligible), "source": source}
    return out


@deal.pre(lambda model, X, y, **kw: len(X) == len(y) > 0, message="X and y must have the same length")
def evaluate(model, X, y: Sequence[str], labels: Sequence[str] = LABELS, grading_eligible: bool = True,
             source: str = "gold") -> dict:
    """model: anything with predict_proba(X) -> (n, len(labels)) whose columns follow `labels`
    (the MP 7 Classifier interface, or the adapters in harness.importance)."""
    return evaluate_predictions(list(y), np.asarray(model.predict_proba(X), float), labels,
                                grading_eligible=grading_eligible, source=source)
