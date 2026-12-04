# MP 10: Data Science Interpretability & Metrics Scoring (NARMS *E. coli* tetracycline project track)

**Repository:** [(https://github.com/manickamksu/CIS731) · **Tag:** [`mp10-submission`](https://github.com/manickamksu/CIS731/tree/main/mp10-submission)

*Every number comes from `results.json`, which `notebooks/mp10_interpretability.ipynb` writes. Graded metrics use `gold_adjudicated.jsonl` (n = __). The silver pool is advisory only (`grading_eligible=False`). For each system, probabilities are averaged over the MP 9 seeds and the prediction is their argmax. (At most 4 pages.)*

## Metric Derivations
- **Definitions.** From the confusion matrix (rows = true class, columns = predicted): TP, FP and FN per class; F1 = 2TP / (2TP + FP + FN); macro-F1 is the unweighted mean of the per-class F1; weighted-F1 weights each class by its support; micro-F1 = accuracy for single-label data.
- **Worked example.** Paste the `derivations` lines for the best system (`results.derivations`). They show the per-class arithmetic for the resistant and susceptible classes and the three averages, each checked against scikit-learn.
- **Imbalance counterexample** (`imbalance_counterexample`), with 10 resistant and 90 susceptible isolates:
  - System A always predicts "susceptible": accuracy 0.90, macro-F1 0.474.
  - System B finds 8 of the 10 resistant isolates with 15 false alarms: accuracy 0.83, macro-F1 0.692.
  - Accuracy ranks A first and macro-F1 ranks B first. This is why macro-F1 and resistant-class recall are the headline metrics.
- **Ranking metrics:** P@k = rel(top k)/k; Recall@k = rel(top k)/R; MRR = mean of 1/rank of the first relevant item; nDCG@k = DCG/IDCG with a log₂(i+1) discount. Report the `ranking` table for k = 3, 5 and 10, with CIs.
- **WER:** not applicable (no audio track).

## Harness and Contracts
- **Interface.** `harness.evaluate(model, X, y)` takes any model with `predict_proba`. `evaluate_predictions(y, P)` scores stored probabilities.
- **`deal` contracts:**
  - Before the call: equal, non-zero lengths; gold labels in the label space; every probability row sums to 1 within 10⁻⁶.
  - **Graded vs. advisory separation:** `source="gold"` must be called with `grading_eligible=True`, and silver (or any other source) with `grading_eligible=False`. Any other combination fails the contract, and the result carries both flags. The silver-pool evaluation in §7 runs as advisory.
  - After the call: every bounded metric is in [0, 1] (NaN only where a metric is undefined), and the confusion matrix is non-negative and sums to n.
- **Unit tests** (`tests/test_harness.py`, 35 tests, result in `harness_unit_tests`):
  - every metric against scikit-learn;
  - hand-worked values for F1, P@k, Recall@k, MRR, nDCG, ECE, McNemar and Benjamini–Hochberg (BH);
  - inputs that violate a contract, and a post-condition with a bad confusion matrix;
  - calibration;
  - registration of the comparison family, and detection of later edits to it;
  - the graded/advisory flags and the 10⁻⁶ simplex tolerance;
  - the input-safety validator (prompt injection; used in PS 11);
  - permutation importance;
  - CI width shrinking as n grows.
- **Scorer audit.** Every probability-based metric (ECE, Brier, AUC) uses the probabilities. Only F1, accuracy and recall use the argmax label.

## Interpretability Analyses
- **Global.** Permutation importance with 30 repeats (drop in macro-F1 on the gold set) for the best system and for the logistic regression. Show `fig_permutation_importance.png`.
- **What to interpret:**
  - Which other drugs carry the signal (co-resistance).
  - Whether host and production type matter more than any single drug.
  - That most intervals cross 0 at n ≈ 50.
  - The number of LLM calls used (the cache).
- **Local.** Retrieval-based explanations for ≥ 10 misclassified **gold** isolates (`local_explanations`). If the best system misclassifies fewer than 10, the set is completed with gold isolates that other systems misclassified; the `system` column says which. For each one, give:
  - the 5 nearest isolates from 2013–2019, with their lab labels, similarity and shared resistances;
  - a reading of the failure: the neighbours support the wrong label, or the model ignored neighbours that carry the gold label, or the profile is pan-susceptible;
  - the top three logistic-regression contributions, in log-odds.
- **Summary.** Summarize the patterns in 3–4 sentences, for example: "most errors are isolates with no other resistance, where the record carries little signal."

## Calibration and Statistical Comparison
- **Reliability diagrams.** `fig_reliability.png`, with 10 and 15 bins.
- **ECE table** (`calibration`): ECE with 10 and 15 bins, before calibration and after cross-fitted temperature scaling or isotonic regression.
  - Cross-fitting uses 5 folds: each fold is calibrated by a map fit on the other folds, so the gold set is never used to calibrate itself.
  - Report the bin sensitivity. With n ≈ 50, the 15-bin ECE rests on bins holding 1–4 isolates.
- **Comparison family.** Registered **before** any test: `comparison_family.json`, with the SHA-256 and UTC time from `results.comparison`. It has 8 comparisons:
  - C1–C6: retrieval vs. fixed demonstrations, and balanced retrieval vs. fixed, at the same k (3, 5, 10);
  - C7: best vs. second (another classifier family);
  - C8: best vs. logistic regression.
- **Hypotheses**, for each comparison of systems A and B on the same gold isolates:
  - H₀: macro-F1(A) = macro-F1(B) for the 2020+ isolate population.
  - H₁: macro-F1(A) ≠ macro-F1(B) (two-sided).
- **Test:** a paired bootstrap, B = 10,000. Report Δ̂, the 95% percentile CI, the SE and a raw p from the null-centred bootstrap distribution.
  - Assumptions: the isolates are independent, and the gold set represents the population. No normality is assumed.
  - Why not Wilcoxon: macro-F1 is not a mean over items, so a per-item Wilcoxon or t-test does not apply.
- **Best pair, accuracy:** exact McNemar, with H₀: P(A right, B wrong) = P(A wrong, B right). Exact because the discordant count b + c is below 25 (`mcnemar_best_vs_second.discordant`).
- **Adjustment:** BH step-up at α = 0.05; report the q-values (`q_bh`) and the reject column (`comparison.tests`).

## Power, Stability, and Cohort Stratification
- **CI width vs. n** (`fig_ci_width.png`, `power`): subsamples of the silver pool (`grading_eligible=False`) at n ∈ {25, 50, 100, 250, 500, 1000}. Report the CI width at the gold n, and the n needed for widths of 0.10 and 0.05 from the fit width ≈ c/√n. Silver labels are the main target; lab labels are a check.
- **Minimum detectable effect δ** (`power.mde_80pct_power`): δ = (z₀.₉₇₅ + z₀.₈₀) × SE of the paired difference. State: "with n = __, a true macro-F1 difference smaller than δ ≈ __ has less than 80% chance of being detected at α = 0.05." 
- **Cohorts:** accuracy and resistant and susceptible recall by host and by year on the gold set, plus by host on the silver pool (advisory).
- **Disparity:** a permutation test of the maximum–minimum gap in resistant recall across hosts (`disparity_tests`).
- **What n ≤ 50 cannot support** (fill in from `power`):
  - Ranking systems whose macro-F1 differs by less than about the CI half-width (≈ __).
  - Any claim about a single host or year: there are 4–18 isolates per cohort, and some cohorts have no resistant isolate, so resistant recall is undefined there.
  - Fine-grained calibration (the 15-bin ECE).
  - Feature rankings beyond the top 2–3 features.

## GenAI Audit
I used the Generative AI Kit (Claude) to draft the harness code, tests and notebook and the structure of this report. I reviewed and ran every step; all results reproduce from the files under tag `mp10-submission`. The log is in `GenAI.pdf`.
