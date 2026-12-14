import json, pandas as pd, pytest
M = json.load(open("manifest.json"))
DF = pd.read_csv("data/processed/isolates_clean.csv")

def test_required_columns():
    for c in ["isolate_id", "label", "host", "year", "source_type"]:
        assert c in DF.columns

def test_label_is_binary():
    assert set(DF["label"].unique()) <= {0, 1}

def test_year_range():
    assert DF["year"].min() >= 2013 and DF["year"].max() <= 2030

def test_hosts():
    assert set(DF["host"].unique()) <= {"Chicken", "Cattle", "Swine", "Turkey"}

def test_no_tetracycline_leakage():
    banned = ['CTC', 'DOX', 'MIN', 'OXY', 'TET', 'TGC']
    assert not any(f.replace("drug_", "") in banned for f in M["features"]["A"])

def test_drug_features_binary():
    for f in M["features"]["A"]:
        if f.startswith("drug_"):
            assert set(DF[f].dropna().unique()) <= {0.0, 1.0}

def test_processed_data_hash():
    import hashlib
    h = hashlib.sha256(open("data/processed/isolates_clean.csv", "rb").read()).hexdigest()
    assert h == M["processed_data_sha256"]
