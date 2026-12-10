# Architecture

> **Cross-cutting:** the data contract (`source_row` join key, the 52,150 / 13,038 train/test split, `variant_fold` in `clinvar/feature_retained/fold_assignments.csv`) is shared by every model module. Changing any stage listed under *Clean-data pipeline* changes the inputs of LR, RF and Gradient Boosting at once.

## Repository layout

| Path                                     | Contents                                                                                                                                      |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `clinvar/`                               | Preprocessing and feature-study scripts, their outputs, and tests (`test_*.py`, `unittest`)                                                   |
| `clinvar/source/clinvar_conflicting.csv` | Raw Kaggle CSV, 65,188 rows × 46 columns. Its SHA-256 is recorded in `clinvar/data/report.json` and checked before downstream scripts read it |
| `.knowledge/`                            | Durable team knowledge: this file, team decisions (`decisions.md`) and per-module notes (`<module>.md`)                                     |
| `configs/`                               | One YAML per family: `logistic_regression.yaml`, `random_forest.yaml`, `gradient_boosting.yaml`. Each records the tuning rounds, the baseline and the frozen final configuration with its threshold |
| `src/`                                   | `logistic_regression.py` and `random_forest.py` (single modules); `gradient_boosting/` (package: `model`, `metrics`, `evaluate`, `visualization`); `paths.py` (repo paths, and puts `clinvar/` on `sys.path`); `README.md` (Random Forest run instructions) |
| `tests/`                                 | `test_logistic_regression.py`, `test_random_forest.py`; `gradient_boosting/` (package, with `support.py` and `fixtures/`). Run from the root with `unittest` |
| `results/<family>/`                      | Committed outputs per family: CV folds and summaries, out-of-fold predictions, the selection record and test metrics. Logistic Regression also keeps `BAO_CAO.md` and `test_evaluation/`; Random Forest keeps `freeze_manifest.json`; Gradient Boosting keeps `test_predictions.csv` and the report-only curves |
| `notebooks/`                             | `gradient_boosting_run.ipynb` (runs the stages: CV, freeze, report-only, test) and `gradient_boosting.ipynb` (reads the results and draws the figures) |
| `checkpoints/<family>/`                  | Fitted models, git-ignored: each owner regenerates them locally from the frozen config |
| `docs/specs/`                            | Specs; `model_selection_contract.md` governs tuning, logging and selection for every classifier; `logistic_regression_tuning_proposal.md` applies it to LR |
| `docs/assets/gradient_boosting/`         | PNG figures of the Gradient Boosting report |
| `docs/random_forest/`                    | Random Forest report (Vietnamese): `random_forest_report.tex` and `.pdf`, `build_assets.py` (builds figures and tables from `results/random_forest/`), `assets/`, and the reproduction steps in `README.md` |
| `docs/`                                  | Also: `gradient_boosting_report.md` and its `.docx` summary, `[BAO CAO]_Logistic_Regression.pdf`, `LOGISTIC_REGRESSION_HANDOFF.md` |
| `pyproject.toml`, `uv.lock`, `.python-version` | Environment (uv): the source of truth, with Python 3.13.5 pinned. `clinvar/requirements.txt` mirrors the direct dependencies for pip |

## Modules and ownership

| Module | Owner | Branch | Location |
|---|---|---|---|
| Preprocessing and feature study (clean data, folds, LR/RF input sets) | Dương | `HDuong` | Existing scripts and output folders in `clinvar/` |
| Gradient Boosting (LightGBM) | Sơn | `son-feat/gradient-boosting` (merged via PR #3, branch deleted) | Notes in `.knowledge/gradient_boosting.md`; code in the package `src/gradient_boosting/` (tests in `tests/gradient_boosting/`), config `configs/gradient_boosting.yaml`, results `results/gradient_boosting/`, notebooks in `notebooks/`. No `__main__`: the stages are run from `notebooks/gradient_boosting_run.ipynb` |
| Logistic Regression | Thảo | `Thao_LogisticRegression` (merged via PR #4) | Notes in `.knowledge/logistic_regression.md`; code `src/logistic_regression.py` (run: `python -m src.logistic_regression`, `--mode diagnostic` or `tune`), config `configs/logistic_regression.yaml`, tests `tests/test_logistic_regression.py`, results `results/logistic_regression/`, report `results/logistic_regression/BAO_CAO.md` |
| Random Forest | Toàn | `Random_Forest` (merged via PR #5) | Notes in `.knowledge/random_forest.md`; code `src/random_forest.py` (run: `python -m src.random_forest validate` or `score`), config `configs/random_forest.yaml`, tests `tests/test_random_forest.py`, results `results/random_forest/`, report `docs/random_forest/` |
| Feature reviews (Vy, Thảo) | Vy, Thảo (documents kept outside the repo, linked from `clinvar/feature_study/vy_thao/DOI_CHIEU.md`) | — | `clinvar/feature_study/vy_thao/` holds the cross-check outputs |

## Clean-data pipeline (as of commit b5da9e9, 2026-12-03)

Stages run in order. Each later stage reads the earlier stage's outputs and asserts they are unchanged before continuing, so the stages form one chain, not independent scripts.

1. **Base split — `preprocess.py`** → `data/` (Consequence one-hot) and `data_multihot/` (multi-hot). Normalises variant keys (`CHROM`, `POS`, `REF`, `ALT` → `variant_id`), maps missing tokens to empty, excludes rows with invalid key or label or exact duplicates (0 rows in the current snapshot), and makes the 80/20 train/test split stratified on `CLASS`. `source_row` is the 1-based row number in the raw CSV after the header and becomes the index of every later file. Both folders must hold byte-identical `X`/`y`/`ids`/`source_rows` files; later stages check this.
2. **Feature study — `feature_study.py`** (`audit`, `cv`, `holdout`) → `feature_study/`. Adds derived columns (`prepare_features`), generates the 5 variant-grouped folds (`fold_assignments.csv`), locks a configuration (`locked.json`) and exports it to `feature_study/pipeline/`.
3. **Review cross-check — `evaluate_af_and_cadd.py`** → `feature_study/vy_thao/`. Re-runs the AF and CADD representations raised in the Vy/Thảo reviews on the same folds.
4. **Clean table and per-model inputs — `study_retained.py`** (with `retained_features.py`, `feature_documentation.py`) → `feature_retained/`. This is the hand-off point for all model modules:
   - `clean_{train,test}.csv`: one pre-imputation table (91 columns plus `source_row`) holding normalised keys, raw copies with a `_raw` suffix, parsed numeric values, per-field status columns (e.g. `AF_*_status`, `EXON_status`, `*_position_status`), presence flags, and derived columns (`log_AF_*`, `zero_AF_*`, `EXON_/INTRON_{index,total,fraction}`, `transcript_region`, `alt_minus_ref`, `IMPACT_rank`, `BLOSUM62_score`, …).
   - `y_{train,test}.csv`, `ids_{train,test}.csv`: label and key, indexed by `source_row`.
   - `fold_assignments.csv`: `variant_fold` (identical to the fold in `feature_study/fold_assignments.csv`, 10,430 rows per fold) and `gene_fold` (folds grouped by gene).
   - `LogisticRegression/`, `RandomForest/`: selected input columns, fitted preprocessor (`preprocessor.joblib`), encoded matrices, `source_rows_*.npy`. `selected.json` names the configuration per model; `read_model_inputs` in `study_retained.py` rebuilds a model's input frame from the clean CSV.
   - `column_dictionary.csv` (dtype per column) and `QUYET_DINH_46_COT.md` (where each of the 46 raw columns goes).
   - Raw columns that do not enter `clean_*.csv` at all: `CLNDISDB`, `CLNDISDBINCL`, `CLNDNINCL`, `CLNHGVS`, `CLNSIGINCL`, `CLNVI`, `MC`, `SSR`, `Allele`, `Feature_type`, `Feature`, `Codons`, `DISTANCE`, `STRAND`, `BAM_EDIT`, `MOTIF_NAME`, `MOTIF_POS`, `HIGH_INF_POS`, `MOTIF_SCORE_CHANGE`. `CLASS` goes only to `y_*.csv`.
5. **Optional analyses, not used by model modules.** `feature_thresholds.py` replays the feature selection rule on the training folds with other thresholds (paired comparison against `locked_24`). `study_endpoints.py` and `study_oof.py` write `feature_retained/endpoint_review/`; `retained_publication.py` writes `feature_retained/BAO_CAO.md` and its figures. These outputs are regenerated on demand and ignored by `clinvar/.gitignore`, not committed. The earlier reports, fitted study models and the K-means bundle were removed (`b5da9e9` and the commits before it on `HDuong`).

## Coupling to keep in mind

- `study_retained.py` loads `feature_study/pipeline/preprocessor_*.joblib` and `*_train.npz` and asserts the clean table reproduces them; `verify_written_inputs` reloads `feature_retained/*/preprocessor.joblib`. Deleting or regenerating those tracked artifacts breaks or changes the re-run of stage 4.
- Model modules read `variant_fold` from `feature_retained/fold_assignments.csv`; folds created at call time with `StratifiedGroupKFold` / `GroupKFold` differ from it.
- To reproduce the locked encoding (including the rare-Consequence multi-hot), build the preprocessor with `configuration()` in `study_retained.py` from `feature_study/locked.json` and refit it inside each fold, as the Logistic Regression module does. The encoded matrices in `feature_retained/*/X_*.npz` were fitted on all train rows and must not be used for CV.
- Read the clean CSVs with `keep_default_na=False, na_values=[""]` and the dtypes from `column_dictionary.csv` (as `read_model_inputs` does); default pandas parsing turns strings such as `NA` into missing values.
- Three model modules import `configuration` and `read_model_inputs` from `clinvar/study_retained.py`: `src/logistic_regression.py`, `src/random_forest.py` and `src/gradient_boosting/model.py` (the last also needs `RareConsequence` from there to unpickle). A change to either function's signature or output changes all three. `src/logistic_regression.py` also takes its F1-max threshold from `threshold_for` in `clinvar/study_endpoints.py`.
- The model modules reach `clinvar/` through `src/paths.py`, which adds it to `sys.path`. The documented way to run them is `python -m src.<module>` from the repo root.
