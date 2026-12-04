"""Local, retrieval-based explanations for misclassified isolates: the nearest 2013-2019 exemplars in the
MP 7 FAISS index, their lab labels and similarity, and which resistances they share with the query."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _resistant_set(row: pd.Series, codes: Sequence[str]) -> set:
    return {c for c in codes if row.get(c) == "R"}


def retrieval_explanations(items, preds: dict, probs: dict, index, frame_items: pd.DataFrame,
                           frame_pool: pd.DataFrame, pool_labels: dict, k: int = 5,
                           positive: str = "resistant") -> pd.DataFrame:
    """items: Example records (gold) that were misclassified. index: mp9_narms.ExemplarIndex.
    frame_*: mp9_narms.lf_frame outputs (drug code -> R/S/I). Returns one row per item with a
    neighbour summary and a rule-based reading of the failure."""
    codes = [c for c in frame_items.columns if c != "host"]
    rows = []
    for e in items:
        hits = index.search(e.text, k)
        q = frame_items.loc[e.item_id]
        qR = _resistant_set(q, codes)
        nb = []
        for ex, sim in hits:
            p = frame_pool.loc[ex.item_id]
            pR = _resistant_set(p, codes)
            nb.append({"id": ex.item_id, "label": pool_labels[ex.item_id], "sim": round(sim, 3),
                       "same_host": p["host"] == q["host"], "shared_R": sorted(qR & pR),
                       "only_query_R": sorted(qR - pR), "only_neighbour_R": sorted(pR - qR)})
        share_pos = float(np.mean([n["label"] == positive for n in nb]))
        nb_major = positive if share_pos > 0.5 else "susceptible" if share_pos < 0.5 else "tie"
        pred, gold = preds[e.item_id], e.label
        if nb_major == pred and nb_major != gold:
            reading = ("neighbours agree with the WRONG prediction: the query's profile looks like isolates "
                       "of the other phenotype (features carry little signal for this isolate)")
        elif nb_major == gold:
            reading = ("neighbours mostly carry the GOLD label but the model still erred: the classifier did "
                       "not follow the retrieved evidence (prior / position / calibration effect)")
        else:
            reading = "neighbours split evenly: ambiguous profile"
        if not qR:
            reading += "; query is pan-susceptible to the other drugs, so the record has almost no signal"
        rows.append({"item_id": e.item_id, "gold": gold, "pred": pred, "p_resistant": round(probs[e.item_id], 3),
                     "host": q["host"], "query_R": sorted(qR), "neighbour_share_resistant": share_pos,
                     "mean_sim": round(float(np.mean([n["sim"] for n in nb])), 3),
                     "neighbours": nb, "reading": reading})
    return pd.DataFrame(rows)
