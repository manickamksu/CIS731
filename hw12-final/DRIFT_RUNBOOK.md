# Drift-monitoring runbook (PSI / KS)

**What is monitored.** Each new year of NARMS cecal E. coli data (the "current" batch) is compared to the training
reference (years <= 2019) for the default model `tet-resistance-rf`.

| Check | Statistic | Green | Amber | Red |
|---|---|---|---|---|
| Input features (host, source_type, each antibiotic) | PSI | < 0.10 | 0.10-0.25 | > 0.25 |
| Model scores (predicted probability) | PSI (10 equal-width bins) and KS test | PSI < 0.10 and KS p >= 0.01 | PSI 0.10-0.25 | PSI > 0.25 or KS p < 0.01 with KS stat > 0.1 |
| Label prevalence (once lab results arrive) | PSI on % resistant | < 0.10 | 0.10-0.25 | > 0.25 |
| Performance (once lab results arrive) | resistant-class recall, ROC-AUC | within reported 95% CI | below CI lower bound | recall drops > 0.10 |

**Steps when a new batch arrives**
1. Download the new NARMS file, record URL/date/SHA-256 (Part 1 of the notebook), run the data contract (`make test`).
2. Run the drift cell (Part 7.3) with the new year as "current". Save `drift_psi.csv`.
3. Green: no action. Amber: note in the log, check whether the NARMS drug panel or breakpoints changed.
4. Red: (a) check the data dictionary for panel/breakpoint changes; (b) if the change is real, retrain on all
   available years with the same pipeline, log the run in MLflow, compare with the registered model on the newest
   year, and register a new version only if resistant-class recall is not worse; (c) record the decision.
5. Never use the model to replace laboratory testing; it is for screening/prioritisation only.

**Values at the time of the report:** score PSI = 0.491, KS = 0.168 (p = 2.3e-94),
label PSI = 0.004. Feature PSIs are in `outputs/tables/drift_psi.csv`.
