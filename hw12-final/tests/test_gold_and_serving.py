import subprocess, sys, io, pandas as pd

def test_gold_standard_size_gate():
    g = pd.read_csv("outputs/tables/gold_standard.csv")
    assert 50 <= len(g) <= 200

def test_cli_smoke():
    r = subprocess.run([sys.executable, "predict.py", "--input", "smoke_input.csv"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = pd.read_csv(io.StringIO(r.stdout))
    assert len(out) == 5 and out.prob_resistant.between(0, 1).all()
