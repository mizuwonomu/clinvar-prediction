# Random Forest

## Design

- Shared handoff: `clinvar/study_retained.py:read_model_inputs` loads the 24 selected columns by `source_row`. The fold-local preprocessor comes from `configuration("RandomForest", "consequence_rare", lock)`, including rare-term multi-hot. Full-train fit uses 53 features; the selected variant folds used 53, 53, 53, 52, 53. The earlier RF adapter at `a4080ca` produced 94 columns on the same full train.
- `src/random_forest.py` has separate `validate` and `score` stages. Validation uses five fixed variant folds to choose parameters by AP and computes the F1 threshold on OOF probabilities. The final selection considers all complete variant-fold candidates and applies the baseline gate. Gene folds are diagnostic. The freeze at `9ffc150` records the config, cohort checksums, split, input and output schema, runtime, code checksums, positive class and threshold before scoring. The score stage verifies the freeze and refits the pipeline on full train. Use the freeze commit to reproduce the published score with the exact source checksum.
- Configuration: 100 trees, depth 24, leaf size 5, `max_features=sqrt`, Gini, balanced class weights, bootstrap, seed 42, threshold 0.4563374121014616. Variant AP 0.501380 vs baseline 0.487502, with 5/5 wins. Gene AP 0.459054. See `results/random_forest/cv_summary.csv` and `freeze_manifest.json`.
- Final holdout replay: AP 0.498696, ROC-AUC 0.777084, F1 0.552294. The test run checks checkpoint reload; the artifact stays local under `checkpoints/random_forest/`. `test_curves.npz` stores only aggregate curve coordinates. See the Vietnamese report and reproducibility commands in `docs/random_forest/`.

## Alternatives and evaluation scope

- The baseline uses the team's reference tree geometry and the same transforms and fixed options as the RF candidates. The sequential grid changes one hyperparameter at a time. Between configurations close in variant AP, it prefers less complexity. The final candidate beats both the minimum AP gain and the fold wins criterion.
- In `a4080ca`, the historical RF run records AP 0.505299 at threshold 0.483469 for the non-sequential search, followed by AP 0.510065 at threshold 0.512584 after correcting the search order. The data team's feature study also opened this holdout for an earlier configuration. The current score reuses the same split after switching to the shared preprocessor. It is a replay; the prior uses and differences in pipeline prevent causal cross-run conclusions.

## Open questions

- A fresh holdout from another source or a split with no gene overlap would be needed to independently estimate transfer. The current train and holdout share 1,581 known genes. A stronger generalization design is a team decision.
