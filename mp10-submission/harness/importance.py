"""Global importance by permutation, plus model adapters that take a DataFrame of isolates.

Permutation importance of feature f = score(original) - score(with column f shuffled across items),
repeated n_repeats >= 30 times. The text-model adapter re-serializes the permuted rows and caches
probabilities per distinct record text, so permuting a 3-valued S/I/R column costs few new LLM calls."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .evaluate import LABELS


class TextModelAdapter:
    """Wraps any MP 7 / MP 9 Classifier (predict_proba over record texts) so it scores DataFrame rows."""

    def __init__(self, clf, serialize: Callable[[pd.Series], str], name: str = ""):
        self.clf, self.serialize, self.name = clf, serialize, name or getattr(clf, "name", "model")
        self.cache: dict[str, np.ndarray] = {}
        self.calls = 0

    def texts(self, X: pd.DataFrame) -> list[str]:
        return [self.serialize(r) for _, r in X.iterrows()]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        T = self.texts(X)
        todo = [t for t in dict.fromkeys(T) if t not in self.cache]
        if todo:
            P = np.asarray(self.clf.predict_proba(todo), float)
            self.calls += len(todo)
            self.cache.update(zip(todo, P))
        return np.stack([self.cache[t] for t in T])


class LogisticAdapter:
    """The proposal's logistic regression (one-hot S/I/R per drug, host, production type; year numeric),
    fit on 2013-2019 isolates. Exposes linear-term contributions for local explanations."""

    def __init__(self, drug_cols: Sequence[str], cat_cols: Sequence[str], num_cols: Sequence[str] = (),
                 C: float = 1.0, name: str = "logreg"):
        self.drug_cols, self.cat_cols, self.num_cols = list(drug_cols), list(cat_cols), list(num_cols)
        self.C, self.name = C, name

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[self.drug_cols + self.cat_cols].astype(str).replace({"nan": "NA", "None": "NA"})
        for c in self.num_cols:
            d[c] = X[c].astype(float)
        return d

    def fit(self, X: pd.DataFrame, y: Sequence[str]) -> "LogisticAdapter":
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), self.drug_cols + self.cat_cols)]
                                + ([("num", StandardScaler(), self.num_cols)] if self.num_cols else []))
        self.pipe = Pipeline([("pre", pre), ("lr", LogisticRegression(C=self.C, max_iter=2000,
                                                                       class_weight="balanced"))])
        self.pipe.fit(self._frame(X), np.asarray(y))
        self.classes_ = list(self.pipe.classes_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        P = self.pipe.predict_proba(self._frame(X))
        return P[:, [self.classes_.index(l) for l in LABELS]]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per item and ORIGINAL feature: summed coefficient x encoded value, in log-odds of 'resistant'.
        Intercept reported separately. Positive = pushes towards resistant."""
        pre, lr = self.pipe.named_steps["pre"], self.pipe.named_steps["lr"]
        Z = pre.transform(self._frame(X))
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        sign = 1.0 if lr.classes_[1] == "resistant" else -1.0
        terms = Z * lr.coef_[0] * sign
        names = pre.get_feature_names_out()
        orig = []
        for nm in names:
            nm = nm.split("__", 1)[1]
            orig.append(next((c for c in self.drug_cols + self.cat_cols + self.num_cols
                              if nm == c or nm.startswith(c + "_")), nm))
        out = pd.DataFrame(terms, columns=names, index=X.index).T.groupby(orig).sum().T
        out["(intercept)"] = sign * lr.intercept_[0]
        return out


def permutation_importance(model, X: pd.DataFrame, y: Sequence[str], features: Sequence[str],
                           score: Callable[[np.ndarray, np.ndarray], float], n_repeats: int = 30,
                           seed: int = 0, groups: dict[str, Sequence[str]] | None = None) -> pd.DataFrame:
    """score(y_true, P) -> higher is better. `groups` lets several columns be permuted together
    (e.g. {"production": ["_prod"]}). Returns mean drop, sd and a 95% interval over repeats."""
    assert n_repeats >= 30, "MP 10 requires at least 30 repeats"
    y = np.asarray(y)
    base = score(y, model.predict_proba(X))
    rng = np.random.default_rng(seed)
    feats = {f: [f] for f in features}
    feats.update(groups or {})
    rows = []
    for name, cols in feats.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for c in cols:
                Xp[c] = X[c].values[perm]
            drops.append(base - score(y, model.predict_proba(Xp)))
        d = np.array(drops)
        rows.append({"feature": name, "importance_mean": d.mean(), "importance_sd": d.std(ddof=1),
                     "q2.5": np.percentile(d, 2.5), "q97.5": np.percentile(d, 97.5), "n_repeats": n_repeats})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True) \
        .assign(baseline_score=base)
