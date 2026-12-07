# Gradient Boosting

Owner: Sơn. Third classifier family next to Logistic Regression and Random Forest (see `decisions.md`, 2026-11-23). Design is in progress; this note records what is settled and what is still open.

## Design (settled so far)

- **Task:** predict `CLASS = 1` (conflicting interpretations) and be compared with LR and RF on the same `variant_fold` folds.
- **Selection rules:** everything in `docs/specs/model_selection_contract.md` §2–11 applies unchanged: AP for `CLASS = 1` as the selection metric, at most 60 configurations, the tolerance / simplest-configuration rule, F1-max threshold on out-of-fold predictions, test set scored once.
- **Library:** LightGBM (`LGBMClassifier`). Log label `LightGBM`.
- **Locations (contract §5):** `configs/gradient_boosting.yaml`, `src/gradient_boosting.py`, `results/gradient_boosting/`, `checkpoints/gradient_boosting/`, `tests/test_gradient_boosting.py`.
- **Leakage rule specific to boosting:** the validation fold is never used for early stopping. If early stopping is used, the stopping set is carved out of the training part of each fold (contract §2).

## Decisions

### LightGBM first; CatBoost not used (2026-11-23)

Chose LightGBM as the only gradient boosting library for now and dropped CatBoost, because:

- CatBoost's main advantage is how it encodes **high-cardinality categorical features** (ordered target statistics, which avoid label leakage when encoding). The candidate input set, Dương's Random Forest set (`consequence_rare`, 24 inputs), has none. Its categorical inputs all have few levels in train: `CLNVC` 7, `IMPACT` 4, `BIOTYPE` 2 plus missing, `transcript_region` 4, and `Consequence` reduced to 14 multi-hot terms plus `rare_or_unseen` and `missing`. The high-cardinality columns where CatBoost would help, `SYMBOL` (2,242 genes in train) and `CHROM` (24), are not inputs.
- On inputs like these, LightGBM and CatBoost are two implementations of the same method. We expect their AP gap to fall within the contract's noise level (0.002). This is an expectation, not a measured result.
- Adding CatBoost costs a second 60-configuration tuning budget, another dependency and another theory section. The comparison that carries the report's message is boosting (LightGBM) against bagging (Random Forest), which the contract already supports fold by fold.

**Assumptions this rests on:** the GB input set contains no high-cardinality categorical column. **Revisit** if the input set gains `SYMBOL`, `CHROM` or another many-level categorical, or if LightGBM's handling of the categorical inputs turns out to be a problem.

### LightGBM rather than scikit-learn's `HistGradientBoostingClassifier` (2026-11-23)

`HistGradientBoostingClassifier` is the same family of algorithm (histogram-based boosting modelled on LightGBM) and is already in `scikit-learn==1.6.1`, so it needs no new dependency. The team chose LightGBM because it is the widely used, well-documented reference library, which suits the seminar's theory section, and it offers more tuning controls. Cost: `lightgbm` must be added to `pyproject.toml`, `uv.lock` and `clinvar/requirements.txt` in one commit, with Dương's agreement.

## Considered alternatives

| Alternative | Outcome and reason |
|---|---|
| CatBoost as a second boosting model | Not used; see the decision above |
| `HistGradientBoostingClassifier` (scikit-learn) | Not used; see the decision above. Remains the fallback if adding `lightgbm` to the environment is blocked |
| XGBoost | Not used: same family as LightGBM with no specific advantage on these inputs; one boosting library is enough for the comparison |
| K-means as the third model | Dropped by the team; see `decisions.md`, 2026-11-23 |

## Open questions

| Question | Who decides |
|---|---|
| Input set: Dương's RF set, the LR set, or a set of its own? Does any input need a transformation for boosting? Any change goes through Dương's selection rule on the same folds | Sơn with Dương |
| Categorical inputs: LightGBM's native categorical handling or Dương's fitted one-hot / multi-hot encoder, fitted inside each fold | Sơn |
| Number of trees: a grid with fixed `learning_rate`, or early stopping on a stopping set carved from each fold's training part | Sơn |
| Grid, `simplicity_order` and `baseline` for `configs/gradient_boosting.yaml` | Sơn |
| Class imbalance: `is_unbalance` / `scale_pos_weight`, or none (these distort predicted probabilities and log loss) | Sơn |
| Settings that make runs reproducible (`deterministic`, `force_row_wise`, fixed `n_jobs`), checked by the contract's reproducibility test | Sơn |
| Extra diagnostic columns in `cv_folds.csv` (e.g. trees actually used) | Sơn |
| Adding `lightgbm` to the environment | Sơn with Dương |
