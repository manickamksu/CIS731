"""Reproduce the headline metric (test ROC-AUC of the default model) on CPU."""
import json, sys, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
m = json.load(open("manifest.json")); cfg = m["config"]
df = pd.read_csv("data/processed/isolates_clean.csv")
feats = m["features"]["A"]; drugs = [f for f in feats if f.startswith("drug_")]
prep = ColumnTransformer([("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["host", "source_type"]),
                          ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["year"]),
                          ("drug", SimpleImputer(strategy="most_frequent"), drugs)])
p = {k.replace("clf__", ""): v for k, v in m["default_model"]["best_params"].items()}
n_est = 100 if cfg["fast_mode"] else 200
pipe = Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=n_est, class_weight="balanced", random_state=cfg["seed"], n_jobs=-1, **p))])
tr, te = df[df.year <= cfg["temporal_train_end"]], df[df.year > cfg["temporal_train_end"]]
pipe.fit(tr[feats], tr["label"])
auc = roc_auc_score(te["label"], pipe.predict_proba(te[feats])[:, 1])
ref = m["headline_metric"]
print(f"reproduced test ROC-AUC = {auc:.4f}  (reported {ref['value']:.4f}, tolerance {ref['tolerance']})")
sys.exit(0 if abs(auc - ref["value"]) <= ref["tolerance"] else 1)
