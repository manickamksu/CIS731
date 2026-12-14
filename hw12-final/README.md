# CIS731 Term Project - Tetracycline resistance prediction (hw12-final)
* `notebook/CIS731_Tetracycline_Project.ipynb` - full analysis (runs in Google Colab)
* `make verify` - lockfile and Docker digest checks, contract tests, gold-standard gate (50-200), headline metric reproduction
* `python predict.py --input smoke_input.csv` - CLI serving path
* `mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db` - run lineage and registered model `tet-resistance-rf`
* `DRIFT_RUNBOOK.md` - PSI/KS drift monitoring
* Data: FDA NARMS Cecal 2013-present (public). Raw file SHA-256 in `manifest.json`.
