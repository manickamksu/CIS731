"""Predict tetracycline resistance for E. coli isolates.
Usage:  python predict.py --input isolates.csv [--output predictions.csv]"""
import argparse, json, sys, joblib, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True); ap.add_argument("--output")
    ap.add_argument("--model", default=str(HERE / "models/tet_rf.joblib"))
    ap.add_argument("--schema", default=str(HERE / "models/feature_schema.json"))
    a = ap.parse_args(argv)
    schema = json.load(open(a.schema)); model = joblib.load(a.model)
    X = pd.read_csv(a.input)
    missing = [c for c in schema["features"] if c not in X.columns]
    if missing:
        sys.exit(f"Input is missing columns: {missing}")
    out = X[["isolate_id"]].copy() if "isolate_id" in X else pd.DataFrame(index=X.index)
    out["prob_resistant"] = model.predict_proba(X[schema["features"]])[:, 1].round(4)
    out["prediction"] = (out["prob_resistant"] >= schema["threshold"]).map({True: "R", False: "S"})
    out.to_csv(a.output, index=False) if a.output else print(out.to_csv(index=False))

if __name__ == "__main__":
    main()
