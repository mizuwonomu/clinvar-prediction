# Team decisions

Team-wide decisions only. Each entry records the date, the decision and the reason. Adding or changing an entry needs team consensus.

## 2026-11-23 — Target: predict `CLASS = 1`

**Decision:** every classifier predicts `CLASS = 1`, meaning laboratories gave **conflicting** interpretations of the variant, as in the Kaggle dataset. `CLASS` does not mean "pathogenic".

**Why:** this is how the dataset author defines the label (`CLASS = 1` when `CLNSIGCONF` is not null); it is the target used in Dương's feature study and report (`clinvar/feature_retained/BAO_CAO.md`).

## 2026-11-23 — Model families: Logistic Regression, Random Forest, Gradient Boosting; K-means dropped

**Decision:** the project compares three classifiers of `CLASS`: Logistic Regression, Random Forest and Gradient Boosting (implemented with LightGBM; details in `gradient_boosting.md`). K-means is removed from the project and its spec is deleted.

**Why:**
- K-means does not predict `CLASS`. Its spec already ruled out comparing it with LR/RF by AP or F1, so its only role was exploratory: describing how the conflict rate varies across clusters. Simple group summaries of the conflict rate by feature answer that more directly.
- Most of its cost (choosing $k$ by 5-fold CV, ARI stability across fold models, cluster profiling) did not serve the prediction task.
- Three classifiers share one selection contract and can be compared fold by fold. Gradient Boosting adds the boosting vs bagging comparison with Random Forest.

**What was dropped (the spec was never committed):** K-means on six numeric inputs (log ExAC AF, CADD PHRED, LoFtool, IMPACT rank, exon/intron position fraction, signed-log length change), median imputation and standard scaling fitted inside each fold, $k$ from 2 to 12 chosen on `variant_fold` by silhouette after filtering on smallest-cluster share (≥ 1%) and mean pairwise ARI (≥ 0.80), with `CLASS` used only to profile the clusters.

## 2026-11-23 — Model selection contract adopted

**Decision:** LR, RF and Gradient Boosting are tuned, logged and selected by `docs/specs/model_selection_contract.md`. Key rules:
- Selection uses only `variant_fold` from `clinvar/feature_retained/fold_assignments.csv`; `gene_fold` is a diagnostic and never used to select.
- Selection metric: Average Precision for `CLASS = 1` on the validation folds.
- Tolerance = max(SE of the best configuration, 0.002); pick the simplest configuration within tolerance. It replaces the baseline only if it gains at least 0.002 mean AP and wins at least 4 of 5 folds.
- At most 60 configurations per model family.
- Classification threshold: F1 maximum on out-of-fold predictions, fixed before the test set is used.
- The configuration and threshold are frozen and committed before the test set is scored once.
- Model code, configs and results live at the repository root (`configs/`, `src/`, `results/`, `notebooks/`, `tests/`, `checkpoints/`); `clinvar/` keeps only data and Dương's preprocessing.

**Why:** the positive class is about 25.2% of train, and AP summarises the precision–recall trade-off without fixing a threshold. AP and the 0.002 noise level are the ones Dương's feature study used (`MIN_GAIN` in `study_retained.py`), so model selection and feature selection rest on the same folds, metric and noise level.
