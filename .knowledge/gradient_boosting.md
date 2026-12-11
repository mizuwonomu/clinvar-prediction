# Gradient Boosting

Owner: Sơn. Third classifier family next to Logistic Regression and Random Forest (see `decisions.md`, 2026-11-23). Design settled on 2026-12-02; the full design for the builder is `docs/specs/gradient_boosting_spec.md` (awaiting Sơn's approval). This note records the outcomes and why.

## Design

- **Task:** predict `CLASS = 1` (conflicting interpretations) and be compared with LR and RF on the same `variant_fold` folds.
- **Selection rules:** everything in `docs/specs/model_selection_contract.md` §2–11 applies unchanged: AP for `CLASS = 1` as the selection metric, the tolerance / simplest-configuration rule, F1-max threshold on out-of-fold predictions, test set scored once.
- **Library:** LightGBM (`LGBMClassifier`). Log label `LightGBM`.
- **Locations (contract §5):** `configs/gradient_boosting.yaml`, `results/gradient_boosting/`, `checkpoints/gradient_boosting/`. Code is the package `src/gradient_boosting/`, split by role: `model.py` (config, model, data loading), `metrics.py` (metrics and the tolerance rule), `evaluate.py` (CV runner, edge rule, final stages), `visualization.py` (shared figure tables and every plot); `src/paths.py` stays shared by the team. `notebooks/gradient_boosting.ipynb` is the diagnostics notebook (reads the results, draws the figures); `notebooks/gradient_boosting_run.ipynb` runs the stages (cv, freeze, report, test). Tests mirror the package in `tests/gradient_boosting/`: `test_model.py`, `test_metrics.py`, `test_evaluate.py`, `test_visualization.py`, with `support.py` and `fixtures/`; run with `uv run python -m unittest discover -s tests`.
- **Leakage rule specific to boosting:** the validation fold is never used for early stopping. If early stopping is used, the stopping set is carved out of the training part of each fold (contract §2).
- **Inputs:** Dương's Random Forest input set (`consequence_rare`, 24 columns), read raw from `clean_train.csv` with `read_model_inputs`. No feature transformation: trees only use the order of values, so log AF, `zero_AF_*` flags and scaling add nothing.
- **Preprocessing, two variants compared first:** A (baseline) is an unfitted clone of Dương's RF preprocessor, unchanged, as the LR branch uses it (median imputation, one-hot, rare-Consequence multi-hot). B is the same clone with numeric imputation set to passthrough, so LightGBM handles NaN itself; categorical encoding stays one-hot so that only one factor changes. Both are refitted inside each fold; the fitted `preprocessor.joblib` and `*_train.npz` are never used in CV because they were fitted on all 52,150 rows. B replaces A only if it gains ≥ 0.002 mean AP and wins ≥ 4/5 folds at default parameters; the pair is re-run at the final configuration for the report only.
- **Number of trees:** fixed `learning_rate`, one fit per fold up to the largest count, AP read at 50, 100, 150, …, 1000 trees with `predict_proba(num_iteration=k)`; each count is one configuration in the budget. Choose the smallest count within tolerance of the best mean (contract §8), extending the grid by the edge rule if the best sits at 1000. Order: tree curve at default parameters → other parameters with the count fixed → short re-check of the curve around the chosen count at the final configuration. The final model uses the chosen count unchanged (no ×1.25 scaling for the larger training set).
- **`learning_rate`:** fixed at 0.05 in `fixed`, not tuned (decision below).
- **Fixed settings (not tuned):** `objective` binary, `max_depth` -1 (leaf-wise growth, capacity set by `num_leaves`), `subsample_freq` 1 (LightGBM ignores `subsample` while it is 0), `random_state` 42, `deterministic` true with `force_row_wise` true and `n_jobs` 6, the number of performance cores of the owner's i5-13400F (thread count and the automatic row/column histogram choice change float summation order, which can change splits; the contract's reproducibility test needs identical reruns), `verbose` -1. Left at LightGBM defaults: `zero_as_missing` false, `min_split_gain` 0, `reg_alpha` 0, `min_child_weight`, `max_bin`, Exclusive Feature Bundling (lossless at the default conflict rate 0), plain GBDT sampling (no GOSS). Categorical inputs stay one-hot from the preprocessor; LightGBM's native categorical splits are not used.
- **Tuning rounds, in order, one parameter group at a time (contract §4.2):** tree curve 50–1000 → preprocessing B against A at the chosen count → `num_leaves` {15, 31, 63} × `min_child_samples` {20, 50, 100, 200} → `subsample` {1.0, 0.8, 0.6} × `colsample_bytree` {1.0, 0.8, 0.5} → `reg_lambda` {0, 1, 10} → class weighting {none, `is_unbalance`} → `num_leaves` re-check one step either side of the chosen value → short tree re-check at the chosen count ±50 and ±100. The two re-checks catch interactions that tuning one group at a time misses: `reg_lambda` shrinks each step (like a smaller learning rate on small leaves) and sampling adds noise, both of which can move the best tree count up, and once small leaves are damped the best number of leaves can rise. Each round keeps the earlier choices fixed and picks by the tolerance rule; the baseline comparison (contract §8.5) is applied to the final choice.
- **Simplicity order:** within noise, prefer less capacity or stronger regularisation, since that configuration is less likely to have won by fitting the noise of the 5 folds: fewer trees (in boosting, more trees can overfit), fewer leaves, larger `min_child_samples`, larger `reg_lambda`, smaller `subsample` and `colsample_bytree`. "Simpler" does not mean the model uses less information: with sampling every tree sees a different subset, and the ensemble still uses all rows and columns. This matches the contract's RF order (smaller `max_features`, larger `min_samples_leaf`) and can be checked with the §7 gap, which should narrow in the "simpler" direction. The one exception is class weighting, which changes the objective rather than regularising, so no weighting is simpler. Two-parameter grids are ordered by the first-named parameter, then the second, an approximation accepted because `num_leaves` is the main capacity control.
- **Baseline:** preprocessing A, `learning_rate` 0.05, 200 trees (the count the proxy curve picked on the 50-tree grid), every other parameter at LightGBM defaults. The baseline stays at 200 trees even if the official curve picks another count.
- **Budget:** about 49 new configurations before the edge rule (configurations equal to the current choice are not re-run). The 60-configuration cap was dropped on 2026-12-05 (see Decisions); the count is bounded only by the declared grid and the pre-declared expansion steps, at most two per side.
- **Diagnostics, not used for selection:** every fit grows to 1,000 trees, is scored at the chosen count for selection, and its validation and train AP at every 50-tree count go to a separate tree-curve file (so the 200-tree choice can be checked for each configuration); `gene_fold` is scored for the baseline and the selected configuration only. The notebook plots the tree curves (train and validation AP with fold error bars, the chosen count and the tolerance band) and saves figures to `figures/gradient_boosting/`, which is git-ignored; final figures are copied into `docs/` by hand after the test set is scored.

### Module links and tests

- **Dependency direction:** `model` ← `metrics` ← `evaluate` ← `visualization`; `metrics` imports `model` but never fits or writes files. Outside the package, `model` depends on `src/paths.py` (shared) and on Dương's `study_retained.read_model_inputs` and fitted `preprocessor.joblib` (also needed to unpickle `RareConsequence`), so a change to the RF input set or its preprocessor changes this module's inputs.
- **Hand-offs through files, not calls:** `evaluate` writes the logs in `results/gradient_boosting/` (`cv_folds`, `tree_curves`, `cv_summary`, `skipped_expansions`, `oof_predictions`, `report_only*`, `test_metrics`, `test_predictions`) and the `final` block of the config; `visualization` and `notebooks/gradient_boosting.ipynb` only read them. `notebooks/gradient_boosting_run.ipynb` is the only caller of the stages (`model` + `evaluate`).
- **What each test file guards** (one file per module):

| Test file | Behaviour it pins down |
|---|---|
| `test_model.py` | Config validation (types, `subsample_freq`, one class-weighting switch, data sizes, round rules), stable `config_id`, YAML save/load round-trip, train files aligned on `source_row`, preprocessor A's median equals the fold-train median and B keeps NaN, 53 columns only on full train, candidate generation for `params` and `relative` rounds |
| `test_metrics.py` | Classification and fold metrics against hand values, the summary's SE and folds-up counts, the simplicity key, the tolerance rule (SE vs floor, incomplete configs ineligible), `beats` (+gain and folds-won), F1-max threshold |
| `test_evaluate.py` | `num_iteration` scoring equals a short fit; the edge rule and budget projection; final-stage guards (freeze once, test stage refuses without `final` or on a second run, report-only needs `final`); smoke CV on a sample: outputs, resume, identical rerun, `needs_commit`, budget guard; refusal to run an uncommitted config |
| `test_visualization.py` | Figure tables against hand values and every plot function writes its PNG |

- **Test inputs:** tests read either the real `configs/gradient_boosting.yaml` (never written to) or `fixtures/gradient_boosting_test.yaml` (a small grid for smoke runs, copied into a temporary folder when a test writes to it), plus train rows and synthetic data. No test reads test-set labels: final-stage tests stop at the guards before `load_test`.

## Decisions

### LightGBM first; CatBoost not used (2026-11-23)

Chose LightGBM as the only gradient boosting library for now and dropped CatBoost, because:

- CatBoost's main advantage is how it encodes **high-cardinality categorical features** (ordered target statistics, which avoid label leakage when encoding). The candidate input set, Dương's Random Forest set (`consequence_rare`, 24 inputs), has none. Its categorical inputs all have few levels in train: `CLNVC` 7, `IMPACT` 4, `BIOTYPE` 2 plus missing, `transcript_region` 4, and `Consequence` reduced to 14 multi-hot terms plus `rare_or_unseen` and `missing`. The high-cardinality columns where CatBoost would help, `SYMBOL` (2,242 genes in train) and `CHROM` (24), are not inputs.
- On inputs like these, LightGBM and CatBoost are two implementations of the same method. We expect their AP gap to fall within the contract's noise level (0.002). This is an expectation, not a measured result.
- Adding CatBoost costs a second 60-configuration tuning budget, another dependency and another theory section. The comparison that carries the report's message is boosting (LightGBM) against bagging (Random Forest), which the contract already supports fold by fold.

**Assumptions this rests on:** the GB input set contains no high-cardinality categorical column. **Revisit** if the input set gains `SYMBOL`, `CHROM` or another many-level categorical, or if LightGBM's handling of the categorical inputs turns out to be a problem.

### LightGBM rather than scikit-learn's `HistGradientBoostingClassifier` (2026-11-23)

`HistGradientBoostingClassifier` is the same family of algorithm (histogram-based boosting modelled on LightGBM) and is already in `scikit-learn==1.6.1`, so it needs no new dependency. The team chose LightGBM because it is the widely used, well-documented reference library, which suits the seminar's theory section, and it offers more tuning controls. Cost: `lightgbm` must be added to `pyproject.toml`, `uv.lock` and `clinvar/requirements.txt` in one commit. Sơn decided on 2026-12-03 to add it (`lightgbm==4.7.0`, the latest release `uv` resolves for Python 3.13) without waiting for Dương's agreement, so the module is not blocked on it.

### Number of trees chosen by a 5-fold curve, not early stopping (2026-12-02)

Chose the curve method (also stated in the team report) because, on a proxy run (scikit-learn `HistGradientBoostingClassifier`, learning rate 0.05, 31 leaves, preprocessing A), the best count per fold varied widely (200, 300, 400, 400, 600 trees) while the 5-fold mean curve had a broad plateau (300–600 trees within 0.0002 AP). One count shared by all folds is more stable than per-fold stopping points, needs no data carved out of training, and the curve is the overfitting diagnostic the report needs (contract §7). Early stopping on each validation fold is ruled out: on the same run it inflated mean AP from 0.5072 to 0.5084 because each fold picked its own peak.

### `learning_rate` fixed at 0.05, not tuned (2026-12-02)

Proxy run as above, 5 folds, AP read every 10 trees, tolerance = max(SE, 0.002):

| learning_rate | Best mean AP (trees) | Within tolerance | Rule picks |
|---|---|---|---|
| 0.2 | 0.5000 (110) | 30–280 | 30 (0.4972) |
| 0.1 | 0.5061 (130) | 110–370 | 110 (0.5052) |
| 0.05 | 0.5074 (540) | 170–980 | 170 (0.5043) |
| 0.02 | 0.5087 (770) | 470–2,540 | 470 (0.5062) |

Why it is fixed rather than tuned:
- Learning rate and number of trees are close substitutes: each tree is multiplied by the learning rate before it is added, so halving it needs about twice the trees (learning rate × chosen trees stays between 6 and 11 while the learning rate changes tenfold). Tuning both tunes the same thing twice.
- There is no interior optimum: smaller is slightly better, with shrinking gains (0.2 → 0.1: +0.006; 0.1 → 0.05: +0.0013; 0.05 → 0.02: +0.0013, both below the 0.002 noise floor). Choosing it is a cost decision.
- Treating "larger learning rate" as "simpler" in the tolerance rule would pick 0.1, but a larger rate does not make the model simpler, only its steps coarser with a narrower plateau, so the rule's rationale does not apply.
- Budget: with the report's 50-tree grid, 0.02 needs counts up to about 2,500, i.e. about 50 of the 60 configurations for the tree curve alone; 0.05 needs about 20.

**Caveats:** numbers come from the scikit-learn proxy, not LightGBM. The gap between the rule-picked points of 0.05 and 0.02 (0.0019) is close to 0.002, so the final configuration is re-run at 0.02 and 0.1 for the report only; that run does not change the selection.

### Grid fixed from theory, no further pilot runs (2026-12-02)

The grids above were chosen from how each parameter acts, not from runs. Contract §4.1 requires the grid to be committed before the first CV run, and §4.3 notes that every configuration tried on the same 5 folds makes the winner's CV score more optimistic. There is no clean pilot set: re-splitting the training data is forbidden, and `gene_fold` is diagnostic only. A scikit-learn proxy does not avoid the problem, because it is the same method on the same folds. The edge rule (§4.4) corrects a grid that misses the optimum. The two proxy runs made earlier (tree count, learning rate) used the same folds and are reported as pilot runs.

### Number of trees fixed while the other groups are tuned (2026-12-02)

Picking a tree count per configuration would make every (configuration, count) pair a configuration: 12 complexity settings × 20 counts is 240, four times the budget. The count from the curve stays fixed in later rounds, as contract §4.2 requires. The tree-curve diagnostic shows whether a later choice moved the best count, and the final re-check round corrects the count if it did.

### Class weighting tried once, not expected to help (2026-12-02)

Train has 39,003 `CLASS = 0` and 13,147 `CLASS = 1` rows (25.2%, about 1 : 2.97), the same in every `variant_fold`. `is_unbalance` multiplies the gradient and hessian of each positive row by about 2.97, which pushes leaf values towards the positive class: a leaf at the true rate of 0.25 only stops moving at 0.5, so predicted odds are inflated about 3 times. Average Precision depends only on the ranking, so it should change little, while log loss and calibration get worse, and the threshold is already set by F1 on out-of-fold predictions (contract §9). It stays as a single round so that the comparison with the tuned Random Forest (`class_weight: balanced`) is fair; no weighting is simpler.

### Encoded width depends on the rows seen; budget projection is an upper bound (2026-12-03)

Two facts found while implementing the CV runner differ from what the spec assumed:

- **Encoded width.** The preprocessed matrix has 53 columns only when the preprocessor is fitted on all 52,150 train rows. Fitted inside a fold it can have 52 (seen in variant fold 4), because the one-hot and rare-Consequence vocabularies depend on the rows seen. Spec §4.1 states 53. This is expected behaviour of fitting inside each fold (contract §2), not a defect, so code and tests must not assume a fixed width inside a fold.
- **Budget projection.** The edge-rule check projected the remaining root rounds around the config entering the group. Later rounds actually run around the config chosen at the end of the group, so those candidates were new and the projection undercounted: a synthetic trace of the real config reached 62 configurations. The projection is now a conservative upper bound (remaining root rounds counted in full, minus the current config only where it lies in a grid, nothing subtracted for configs already used), and the CV runner stops before fitting any round that would push the logged variant configurations past 60. The cost is that an expansion can be skipped for budget when the real total would have fit; the skipped-expansion file records it.

### No 60-configuration cap; only num_leaves expands in the complexity round (2026-12-05)

Decided by Sơn after the first three CV rounds. In the complexity round AP moved only along `num_leaves` (about 0.013 from 15 to 63 leaves at 200 trees, best at the 63 edge, with validation log loss and ROC-AUC improving the same way), while `min_child_samples` moved AP by at most 0.002 at every leaf count. So the `min_child_samples` expansion was dropped from the config before it ran, and `num_leaves` keeps its declared steps (127, then 255) at 200 trees. With the cap at 60 the remaining rounds would have left about 4 configurations, so the second `num_leaves` step and any later expansion would have been skipped; the cap was removed (`selection.budget: null`) so that every pre-declared step can run. The grid and the expansion steps are still the ones committed before the first CV run, so the bound on the number of configurations is now the declared steps, not a total. The trade-off is the one contract §4.3 warns about: each extra configuration on the same 5 folds makes the winner's CV score slightly more optimistic, which the report states next to the final count. Note that the train/validation AP gap grows with more leaves (about 0.06 at 15 leaves, 0.11 at 31, 0.20 at 63, at 200 trees), so the expansion is justified by validation AP, log loss and ROC-AUC, not by a narrowing gap.

### Frozen configuration and results (2026-12-05)

- **Final = the baseline:** preprocessing A, 200 trees, 31 leaves, `min_child_samples` 20, `subsample` 1.0, `colsample_bytree` 1.0, `reg_lambda` 0, `is_unbalance` false, `learning_rate` 0.05. Frozen in commit `61fb75e`; F1-max threshold 0.2835 from out-of-fold predictions.
- **CV (`variant_fold`):** AP 0.5082 ± 0.0034 (prevalence π = 0.2521), ROC-AUC 0.779, log loss 0.467; 55 configurations, 165 fits. The tuned path ended at 63 leaves, 150 trees, `min_child_samples` 100, `subsample` 0.6, `colsample_bytree` 0.8, `reg_lambda` 10 with AP 0.5076: −0.0005 and 3/5 fold wins against the baseline, so the contract kept the baseline.
- **`gene_fold`:** AP 0.4628 ± 0.0046, ROC-AUC 0.747, lower in every fold although fold prevalence stays 0.24–0.27: part of the skill is gene-specific pattern that does not carry to unseen genes.
- **Test, scored once:** AP 0.5176, ROC-AUC 0.7815, log loss 0.4655; at the threshold precision 0.455, recall 0.691, F1 0.548, accuracy 0.713 (TN 7,025, FP 2,726, FN 1,015, TP 2,272). Close to the out-of-fold values (AP 0.508, precision 0.453, recall 0.704, F1 0.551), so CV did not overstate the model.
- **Test rerun (2026-12-07, contract §10.4):** the first test run (`f22ae4f`) kept only summary metrics, so no test PR/ROC curve could be drawn. The test stage now also writes `test_predictions.csv`, and Sơn chose to rerun it once rather than reload the checkpoint (`19f7b4a`, code `0efc949`). Every metric matched the first run exactly; only `git_commit` differs. No choice changed.
- **Report-only:** B 0.5035 against A 0.5082 at the final config; `learning_rate` 0.1 peaks at 0.5076 (200 trees), 0.02 reaches 0.5116 at 1,150 trees, within one SE of 0.05 at 200 trees for about six times the trees.

### Lessons from tuning (2026-12-05)

- **The hyperparameter surface is a plateau.** Excluding under-fitted tree counts, the 55 configurations span 0.498–0.511 AP with an interquartile range of 0.0027, while the baseline alone varies 0.501–0.519 across folds (SD 0.0076). The fold matters more than the configuration; the limit is the information in the 24 inputs and the noisy label, not the estimator.
- **Leaves and trees substitute for each other.** 15 leaves × 1,000 trees, 31 × 500 and 63 × 200 all reach about 0.508–0.511; more leaves peak earlier and fall faster. `min_child_samples` moved AP by at most 0.002.
- **A large train–validation gap did not mean worse validation AP.** From 200 to 1,000 trees train AP rose 0.62 → 0.83 while validation AP stayed 0.506–0.510; extra trees memorise noise that barely changes the ranking AP measures. Choose on validation AP, not on the gap.
- **Sequential tolerance rounds drift.** Each round picks the simplest config within max(SE, 0.002) of the round's best, comparing only with the config entering the round; small within-noise losses add up (0.5112 best in `complexity`, 0.5063 after `reg_lambda`). The final baseline check stops this from reaching the frozen model, but it explains why tuning returned the baseline.
- **The best of many configs is optimistic.** The top CV score (0.5112) is the maximum over 55 noisy estimates and would likely shrink on new data; the +0.002 / 4-of-5-wins rule is what guards against picking it.
- **Shrinkage plus a fixed tree count already regularises boosting,** so row/column sampling and `reg_lambda` on top traded bias for variance with no net AP gain. More AP has to come from new information (features), not from tuning.

## Considered alternatives

| Alternative | Outcome and reason |
|---|---|
| CatBoost as a second boosting model | Not used; see the decision above |
| `HistGradientBoostingClassifier` (scikit-learn) | Not used; see the decision above. Remains the fallback if adding `lightgbm` to the environment is blocked |
| XGBoost | Not used: same family as LightGBM with no specific advantage on these inputs; one boosting library is enough for the comparison |
| K-means as the third model | Dropped by the team; see `decisions.md`, 2026-11-23 |
| Early stopping on a stopping set carved from each fold's training part | Not used: per-fold stopping points are noisy, it trains on less data and needs an extra rule to set the final count |
| Early stopping on the validation fold | Not allowed (contract §2); inflates CV AP (see the tree-count decision) |
| Tuning `learning_rate` | Not used; see the learning-rate decision |
| Preprocessing of the tuned RF branch (median imputation with missing indicators) as baseline A | Not used: the team chose Dương's preprocessor unchanged, as the LR branch does. The RF–GB comparison therefore also includes this preprocessing difference; variant B shows how much missing-value information matters |
| Pilot runs of the complexity grid before committing it | Not used; see "Grid fixed from theory" |
| A tree curve per configuration, used for selection | Not used; see "Number of trees fixed while the other groups are tuned". Kept as a diagnostic |
| GOSS (`data_sample_strategy='goss'`) | Not used: its gain is speed on millions of rows, while a fold here has about 41,700. It builds each tree on the rows with the largest gradients plus a reweighted sample of the rest; with a noisy label this concentrates on hard or mislabelled rows, and early on it selects mostly positives, acting as implicit class weighting. It excludes row subsampling and adds two parameters |
| LightGBM native categorical splits | Not used: at the default `max_cat_to_onehot` = 4, `IMPACT`, `BIOTYPE` and `transcript_region` are split one-vs-rest anyway, leaving only `CLNVC` (7 levels); `Consequence` is multi-hot and cannot be one categorical column; one-hot keeps the A/B comparison to one factor and the inputs equal to RF and LR |
| Tuning `min_split_gain`, `reg_alpha`, `min_child_weight` | Not used: their effect overlaps with `min_child_samples` and `reg_lambda`, and the scale of `min_split_gain` depends on the loss gain, so no grid can be chosen without runs |
| `zero_as_missing` true | Not used: an allele frequency of 0 means "not observed in the population", a measured value at the rare end of the scale, while NaN means no information. In train no input has both NaN and zeros, so the setting would not merge two meanings today; the default protects columns added later |
| Training on the GPU (CUDA or OpenCL, RTX 3060) | Not used: LightGBM's `deterministic` applies only to the CPU, and GPU histograms are summed with atomic adds, so reruns differ and the contract's reproducibility test would fail; teammates without a GPU could not reproduce the numbers. A fold is about 17.7 MB dense, too small for the GPU to pay off. The PyPI wheel has no CUDA, and the installed `nvcc` 12.0 does not support `gcc` 13.3 |
| "Off is simpler" for sampling and `reg_lambda` (1.0, 0 first) | Not used: it ranks `reg_lambda` opposite to `min_child_samples`, which damps small leaves the same way, and contradicts the contract's RF order |
| `scale_pos_weight` or `class_weight: balanced` instead of `is_unbalance` | Same positive-to-negative weight ratio; `is_unbalance` chosen as LightGBM's own switch. Only one of them may be set |

## Open questions

| Question | Who decides |
|---|---|
| Approval of `docs/specs/gradient_boosting_spec.md`, including the calls listed at its end | Sơn |
| The 60-configuration cap in `docs/specs/model_selection_contract.md` §4.3 is team-wide; this module no longer applies it (2026-12-05). Does the team accept the exception, or should the contract change for every model? | Team (Sơn to raise) |
