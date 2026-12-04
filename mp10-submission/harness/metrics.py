"""Metrics written from their definitions (checked against scikit-learn in tests/).

Classification (labels in a fixed order; per-class counts from the confusion matrix C, rows = true,
columns = predicted):  TP_c = C[c,c],  FP_c = sum_r C[r,c] - TP_c,  FN_c = sum_j C[c,j] - TP_c
    precision_c = TP_c / (TP_c + FP_c),  recall_c = TP_c / (TP_c + FN_c),
    F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)
    macro-F1    = mean_c F1_c                       (every class counts equally)
    weighted-F1 = sum_c (support_c / n) F1_c         (classes count by frequency)
    micro-F1    = 2 sum TP / (2 sum TP + sum FP + sum FN) = accuracy for single-label problems
Ranking (binary relevance rel_i of the item at rank i = 1..k):
    P@k = sum_{i<=k} rel_i / k,   Recall@k = sum_{i<=k} rel_i / R  (R = number of relevant items)
    RR = 1 / rank of the first relevant item (0 if none);  MRR = mean RR over queries
    DCG@k = sum_{i<=k} rel_i / log2(i + 1);  nDCG@k = DCG@k / IDCG@k  (IDCG: ideal ordering)
Calibration:  ECE = sum_b (|B_b| / n) |acc(B_b) - conf(B_b)|  over equal-width confidence bins.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def confusion(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[idx[t], idx[p]] += 1
    return C


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def per_class(C: np.ndarray) -> dict:
    tp = np.diag(C).astype(float)
    fp = C.sum(axis=0) - tp
    fn = C.sum(axis=1) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "support": C.sum(axis=1).astype(float),
            "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn), "f1": _div(2 * tp, 2 * tp + fp + fn)}


def f1_family(C: np.ndarray) -> dict:
    pc = per_class(C)
    n = C.sum()
    TP, FP, FN = pc["tp"].sum(), pc["fp"].sum(), pc["fn"].sum()
    return {"accuracy": float(TP / n) if n else 0.0,
            "macro_f1": float(pc["f1"].mean()),
            "weighted_f1": float((pc["support"] / n * pc["f1"]).sum()) if n else 0.0,
            "micro_f1": float(2 * TP / (2 * TP + FP + FN)) if n else 0.0}


def macro_f1(y_true, y_pred, labels) -> float:
    return f1_family(confusion(y_true, y_pred, labels))["macro_f1"]


def class_recall(y_true, y_pred, label) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = y_true == label
    return float(np.mean(y_pred[m] == label)) if m.any() else float("nan")


# ---- ranking -------------------------------------------------------------------------
def precision_at_k(rels: Sequence[int], k: int) -> float:
    return float(np.sum(np.asarray(rels[:k], float)) / k)


def recall_at_k(rels: Sequence[int], k: int, n_relevant: int) -> float:
    return float(np.sum(np.asarray(rels[:k], float)) / n_relevant) if n_relevant > 0 else float("nan")


def reciprocal_rank(rels: Sequence[int]) -> float:
    for i, r in enumerate(rels, start=1):
        if r > 0:
            return 1.0 / i
    return 0.0


def mrr(list_of_rels: Sequence[Sequence[int]]) -> float:
    return float(np.mean([reciprocal_rank(r) for r in list_of_rels]))


def dcg_at_k(rels: Sequence[float], k: int) -> float:
    r = np.asarray(rels[:k], float)
    return float(np.sum(r / np.log2(np.arange(2, len(r) + 2))))


def ndcg_at_k(rels: Sequence[float], k: int, all_rels: Sequence[float] | None = None) -> float:
    """all_rels: relevance of every judged item for the query (defaults to `rels`), used for the ideal order."""
    ideal = sorted(all_rels if all_rels is not None else rels, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(rels, k) / idcg if idcg > 0 else float("nan")


# ---- probabilities ------------------------------------------------------------------
def reliability_table(y_true_idx: np.ndarray, P: np.ndarray, n_bins: int) -> list[dict]:
    """Top-label reliability: confidence = max probability, correct = (argmax == true)."""
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == np.asarray(y_true_idx)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for j in range(n_bins):
        m = b == j
        rows.append({"bin": j, "lo": edges[j], "hi": edges[j + 1], "n": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return rows


def ece(y_true_idx, P, n_bins: int = 10) -> float:
    rows = reliability_table(np.asarray(y_true_idx), np.asarray(P, float), n_bins)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["accuracy"] - r["confidence"]) for r in rows if r["n"]))


def brier(y_true_idx, P) -> float:
    P = np.asarray(P, float)
    Y = np.eye(P.shape[1])[np.asarray(y_true_idx)]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)) / 2)   # /2 -> in [0, 1] for two classes


def roc_auc(y_pos: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney form: P(score of a random positive > score of a random negative), ties = 1/2."""
    y_pos, score = np.asarray(y_pos, bool), np.asarray(score, float)
    pos, neg = score[y_pos], score[~y_pos]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))
