"""Five-fold solver diagnostic for the locked ClinVar Logistic Regression inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
import subprocess
import time
import warnings
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import PredefinedSplit
from threadpoolctl import threadpool_limits

from src.paths import CONFIGS, FEATURE_RETAINED, RESULTS, ROOT
from study_retained import configuration, read_model_inputs


MODEL = "LogisticRegression"
FOLD_COUNT = 5
TRAIN_ROWS = 52_150
FOLD_ROWS = 10_430
FOLD_COLUMNS = [
    "config_id", "params", "solver", "fold", "n_train", "n_valid", "positive_valid", "train_ap",
    "valid_ap", "valid_logloss", "n_iter", "converged", "fit_seconds",
    "convergence_warnings", "git_commit", "seed",
]
SUMMARY_COLUMNS = [
    "record_type", "solver", "fold", "mean_valid_ap", "std_valid_ap",
    "se_valid_ap", "mean_valid_logloss", "converged_folds",
    "delta_ap_liblinear_minus_lbfgs",
]

CV_COLUMNS = [
    "model", "config_id", "params", "round", "scheme", "fold", "n_train", "n_valid",
    "positive_valid", "train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc",
    "n_iter", "converged", "max_abs_coef", "oob_ap", "fit_seconds", "git_commit", "seed",
]
CV_SUMMARY_COLUMNS = [
    "model", "config_id", "params", "round", "scheme", "mean_train_ap", "std_train_ap",
    "se_train_ap", "mean_valid_ap", "std_valid_ap", "se_valid_ap", "mean_gap", "std_gap", "se_gap",
    "mean_valid_logloss", "std_valid_logloss", "se_valid_logloss", "mean_valid_roc_auc",
    "std_valid_roc_auc", "se_valid_roc_auc", "folds_up_vs_baseline", "converged_folds",
]


@dataclass
class TuningResult:
    folds: pd.DataFrame
    summary: pd.DataFrame
    selected: dict
    budget_used: int
    budget_ledger: list[dict]
    baseline_gate: dict
    round_log: list[dict]
    stop_reason: str


def load_config(path: Path | None = None) -> dict:
    """Read and validate the model config without evaluating any code in YAML."""
    config_path = path or CONFIGS / "logistic_regression.yaml"
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    required = {
        "model", "input_set", "fixed", "baseline", "rounds", "simplicity_order",
        "selection", "final",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"Config keys must be exactly {sorted(required)}.")
    if config["model"] != MODEL or config["fixed"] != {
        "solver": "liblinear", "max_iter": 3000, "random_state": 42,
    }:
        raise ValueError("Official LR solver/fixed parameters differ from the agreed config.")
    if config["input_set"] != "af_log+af_zero+consequence_rare":
        raise ValueError("LR input set does not match the locked feature selection.")
    diagnostic_round = next((r for r in config["rounds"] if r["type"] == "diagnostic"), None)
    if diagnostic_round is None or diagnostic_round["solvers"] != ["lbfgs", "liblinear"]:
        raise ValueError("Solver diagnostic must compare lbfgs and liblinear in this order.")
    expected_params = {
        "C": 1.0, "penalty": "l2", "class_weight": None,
        "max_iter": 3000, "random_state": 42,
    }
    if diagnostic_round["params"] != expected_params:
        raise ValueError("Solver diagnostic parameters must match exactly.")
    if config["baseline"] != {
        "C": 1.0, "penalty": "l2", "class_weight": None, "solver": "liblinear",
    }:
        raise ValueError("Official baseline must use C=1, L2, no class weighting, and liblinear.")
    return config


def load_training_data(feature_dir: Path = FEATURE_RETAINED):
    """Load the three contract train inputs and align them by source_row."""
    X = read_model_inputs(feature_dir, MODEL, "train")
    selected = json.loads((feature_dir / "selected.json").read_text(encoding="utf-8"))[MODEL]
    expected_columns = json.loads(
        (feature_dir / MODEL / "input_columns.json").read_text(encoding="utf-8")
    )
    if selected["configuration"] != "af_log+af_zero+consequence_rare" or selected["input_columns"] != 27:
        raise ValueError("Selected Logistic Regression feature input changed from the locked 27 columns.")
    if X.columns.tolist() != expected_columns or len(expected_columns) != 27:
        raise ValueError("Loaded model inputs differ from the locked 27-column order.")
    y_frame = pd.read_csv(feature_dir / "y_train.csv", index_col="source_row")
    folds = pd.read_csv(feature_dir / "fold_assignments.csv", index_col="source_row")
    if X.index.has_duplicates or y_frame.index.has_duplicates or folds.index.has_duplicates:
        raise ValueError("Duplicate source_row found in model inputs, labels, or folds.")
    if not X.index.difference(y_frame.index).empty or not y_frame.index.difference(X.index).empty:
        raise ValueError("X and y_train.csv do not contain the same source_row values.")
    if not X.index.difference(folds.index).empty or not folds.index.difference(X.index).empty:
        raise ValueError("X and fold_assignments.csv do not contain the same source_row values.")
    y_frame = y_frame.reindex(X.index)
    folds = folds.reindex(X.index)
    if y_frame.columns.tolist() != ["CLASS"] or "CLASS" not in folds:
        raise ValueError("Expected CLASS in y_train.csv and fold_assignments.csv.")
    y = y_frame["CLASS"].astype(np.int8)
    pd.testing.assert_series_equal(folds["CLASS"].astype(y.dtype), y)
    if set(y.unique()) != {0, 1}:
        raise ValueError("CLASS must contain exactly labels 0 and 1.")
    if "variant_fold" not in folds:
        raise ValueError("fold_assignments.csv is missing variant_fold.")
    variant_fold = folds["variant_fold"].astype(int)
    if len(X) != TRAIN_ROWS or set(variant_fold.unique()) != set(range(1, FOLD_COUNT + 1)):
        raise ValueError("Train row count or variant_fold values differ from the data contract.")
    sizes = variant_fold.value_counts().sort_index()
    if not sizes.eq(FOLD_ROWS).all():
        raise ValueError("Each existing variant_fold must contain 10,430 rows.")
    return X, y, variant_fold


def _config_key(params: dict, input_set: str, fold_values: pd.Series) -> str:
    """Stable identity for an effective model configuration and its data protocol."""
    fold_hash = sha256(np.asarray(fold_values, dtype=np.int8).tobytes()).hexdigest()
    identity = {"params": params, "input_set": input_set, "fold_sha256": fold_hash,
                "preprocessing": "study_retained.configuration-v1"}
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _config_id(params: dict) -> str:
    weight = "none" if params["class_weight"] is None else str(params["class_weight"])
    return (f"C={params['C']:g},penalty={params['penalty']},class_weight={weight},"
            f"solver={params['solver']}")


def evaluate_configuration(X, y, variant_fold, params: dict, round_name: str, git_commit: str,
                           pipeline_factory=None) -> pd.DataFrame:
    """Evaluate one unique configuration on the existing five variant folds."""
    if not X.index.equals(y.index) or not X.index.equals(variant_fold.index):
        raise ValueError("X, y, and variant_fold indexes must align on source_row.")
    pipeline_factory = pipeline_factory or _new_pipeline
    splits = make_predefined_splits(variant_fold)
    rows = []
    with threadpool_limits(limits=1):
        for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
            pipeline = pipeline_factory(params["solver"], params)
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                start = time.perf_counter()
                pipeline.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - start
            convergence = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
            train_probability = pipeline.predict_proba(X_train)[:, 1]
            valid_probability = pipeline.predict_proba(X_valid)[:, 1]
            estimator = pipeline.named_steps["model"]
            train_ap = float(average_precision_score(y_train, train_probability, pos_label=1))
            valid_ap = float(average_precision_score(y_valid, valid_probability, pos_label=1))
            rows.append({
                "model": MODEL, "config_id": _config_id(params),
                "params": json.dumps(params, sort_keys=True), "round": round_name,
                "scheme": "variant", "fold": fold_number, "n_train": len(train_idx),
                "n_valid": len(valid_idx), "positive_valid": int(y_valid.sum()),
                "train_ap": train_ap, "valid_ap": valid_ap, "gap": train_ap - valid_ap,
                "valid_logloss": float(log_loss(y_valid, valid_probability, labels=[0, 1])),
                "valid_roc_auc": float(roc_auc_score(y_valid, valid_probability)),
                "n_iter": int(np.max(estimator.n_iter_)), "converged": not convergence,
                "max_abs_coef": float(np.max(np.abs(estimator.coef_))), "oob_ap": np.nan,
                "fit_seconds": fit_seconds, "git_commit": git_commit,
                "seed": params["random_state"],
            })
    return pd.DataFrame(rows, columns=CV_COLUMNS)


def summarize_cv(folds: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold scores with arithmetic mean and sample standard error."""
    metric_map = {
        "train_ap": ("mean_train_ap", "std_train_ap", "se_train_ap"),
        "valid_ap": ("mean_valid_ap", "std_valid_ap", "se_valid_ap"),
        "gap": ("mean_gap", None, None),
        "valid_logloss": ("mean_valid_logloss", "std_valid_logloss", "se_valid_logloss"),
        "valid_roc_auc": ("mean_valid_roc_auc", "std_valid_roc_auc", "se_valid_roc_auc"),
    }
    baseline_group = folds[folds.config_id.eq(_config_id({
        "C": 1.0, "penalty": "l2", "class_weight": None, "solver": "liblinear",
        "max_iter": 3000, "random_state": 42,
    }))]
    baseline_ap = baseline_group.set_index("fold").valid_ap if not baseline_group.empty else pd.Series(dtype=float)
    rows = []
    group_cols = ["model", "config_id", "params", "round", "scheme"]
    for key, group in folds.groupby(group_cols, sort=False, dropna=False):
        row = dict(zip(group_cols, key))
        for source, (mean_col, std_col, se_col) in metric_map.items():
            values = group[source].to_numpy(dtype=float)
            row[mean_col] = float(np.mean(values))
            if source == "gap":
                row["std_gap"] = float(np.std(values, ddof=1))
                row["se_gap"] = row["std_gap"] / np.sqrt(len(values))
            if std_col:
                std = float(np.std(values, ddof=1))
                row[std_col] = std
                row[se_col] = std / np.sqrt(len(values))
        row["folds_up_vs_baseline"] = int(sum(
            group.set_index("fold").valid_ap.loc[fold] > baseline_ap.loc[fold]
            for fold in group.fold if fold in baseline_ap.index
        ))
        row["converged_folds"] = int(group.converged.sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=CV_SUMMARY_COLUMNS)


def _select_round(summary: pd.DataFrame, parameter: str, order) -> tuple[str, pd.Series]:
    valid = summary[summary.converged_folds.eq(FOLD_COUNT)].copy()
    if valid.empty:
        raise RuntimeError("No configuration converged on all five folds.")
    best = valid.mean_valid_ap.max()
    best_row = valid.loc[valid.mean_valid_ap.idxmax()]
    tolerance = max(float(best_row.se_valid_ap), 0.002)
    eligible = valid[valid.mean_valid_ap >= best - tolerance].copy()
    eligible["_parameter_value"] = eligible.params.map(json.loads).map(lambda values: values[parameter])
    if parameter == "C":
        eligible = eligible.sort_values("_parameter_value", ascending=True, kind="stable")
        chosen = eligible.iloc[0]
    else:
        rank = {value: index for index, value in enumerate(order)}
        eligible = eligible.assign(_simplicity=eligible._parameter_value.map(rank))
        if eligible._simplicity.isna().any():
            raise ValueError(f"Missing simplicity order values for {parameter}.")
        chosen = eligible.sort_values("_simplicity", kind="stable").iloc[0]
    return str(chosen.config_id), best_row


def _params_for(config: dict, C=None, penalty=None, class_weight=...):
    baseline = config["baseline"]
    return {
        "C": float(baseline["C"] if C is None else C),
        "penalty": baseline["penalty"] if penalty is None else penalty,
        "class_weight": baseline["class_weight"] if class_weight is ... else class_weight,
        "solver": config["fixed"]["solver"], "max_iter": config["fixed"]["max_iter"],
        "random_state": config["fixed"]["random_state"],
    }


def tune(X, y, variant_fold, config: dict, git_commit: str,
         pipeline_factory=None, prior_folds: pd.DataFrame | None = None) -> TuningResult:
    """Run sequential LR tuning, enforcing unique-configuration budget and gates."""
    pipeline_factory = pipeline_factory or _new_pipeline
    selection = config["selection"]
    budget_limit = int(selection["total_configuration_budget"])
    diagnostic = next(r for r in config["rounds"] if r["type"] == "diagnostic")
    diagnostic_keys = set()
    for solver in diagnostic["solvers"]:
        params = {**diagnostic["params"], "solver": solver}
        diagnostic_keys.add(_config_key(params, config["input_set"], variant_fold))
    counted = set(diagnostic_keys)
    cache: dict[str, pd.DataFrame] = {}
    used_keys: set[str] = set()
    ledger = [{"config_id": f"solver_diagnostic:{solver}", "kind": "diagnostic",
               "counted": True} for solver in diagnostic["solvers"]]
    rounds_log = []
    if prior_folds is not None:
        for config_id, group in prior_folds.groupby("config_id", sort=False):
            params = json.loads(group.params.iloc[0])
            key = _config_key(params, config["input_set"], variant_fold)
            cache[key] = group.reset_index(drop=True)
            if key not in counted:
                counted.add(key)
                ledger.append({"config_id": str(config_id), "kind": "previously_evaluated",
                               "counted": True})

    def evaluate(params, round_name):
        key = _config_key(params, config["input_set"], variant_fold)
        if key in cache:
            used_keys.add(key)
            return cache[key]
        if key not in counted:
            if len(counted) >= budget_limit:
                raise RuntimeError(f"Configuration budget ({budget_limit}) exhausted.")
            counted.add(key)
            ledger.append({"config_id": _config_id(params), "kind": "tuning", "counted": True})
        result = evaluate_configuration(X, y, variant_fold, params, round_name,
                                        git_commit, pipeline_factory)
        cache[key] = result
        used_keys.add(key)
        return result

    baseline_params = _params_for(config)
    baseline_key = _config_key(baseline_params, config["input_set"], variant_fold)
    # The historical diagnostic lacks ROC AUC, coefficients and current data provenance.
    # Recompute the canonical baseline row once, while charging its tuple only once.
    baseline = evaluate(baseline_params, "baseline")
    if not baseline.converged.all():
        raise RuntimeError(
            "The official baseline did not converge on all folds; increase max_iter in config "
            "according to the contract before selecting a model."
        )
    cache[baseline_key] = baseline
    carried_id = _config_id(baseline_params)
    all_folds = [baseline]
    round_specs = [r for r in config["rounds"] if r["type"] == "tuning"]
    stop_reason = "all_parameter_groups_completed"

    for spec in round_specs:
        parameter = spec["parameter"]
        if parameter == "C":
            values = list(map(float, spec["values"]))
            expansion_count = 0
            prior_selected_id = carried_id
            while True:
                round_name = spec["name"] if expansion_count == 0 else f"C_search_edge_{expansion_count}"
                candidates = []
                for value in values:
                    params = _params_for(config, C=value)
                    frame = evaluate(params, round_name)
                    if not any(frame is existing for existing in candidates):
                        candidates.append(frame)
                folds = pd.concat(candidates, ignore_index=True)
                summary = summarize_cv(folds)
                chosen_id, raw_best = _select_round(summary, "C", config["simplicity_order"]["C"])
                carried_before = next(
                    frame for frame in cache.values() if frame.config_id.iloc[0] == prior_selected_id
                )
                raw_best_id = str(raw_best.config_id)
                raw_best_mean = float(raw_best.mean_valid_ap)
                reference_mean = float(carried_before.valid_ap.mean())
                gain = raw_best_mean - reference_mean
                winner_value = float(json.loads(raw_best.params)["C"])
                edge = winner_value == min(values) or winner_value == max(values)
                rounds_log.append({"round": round_name, "parameter": parameter,
                                   "best_config_id": raw_best_id, "selected_config_id": chosen_id,
                                   "reference_config_id": prior_selected_id, "round_gain": gain,
                                   "edge_winner": edge, "grid": values.copy(),
                                   "expanded_value": None, "expanded_round": None})
                if edge and expansion_count < int(selection["maximum_edge_expansions"]):
                    expansion_count += 1
                    new_value = values[0] / 10.0 if winner_value == min(values) else values[-1] * 10.0
                    rounds_log[-1]["expanded_value"] = new_value
                    rounds_log[-1]["expanded_round"] = f"C_search_edge_{expansion_count}"
                    values = sorted(set(values + [new_value]))
                    prior_selected_id = chosen_id
                    continue
                carried_id = chosen_id
                if not edge and gain < float(selection["stop_if_interior_and_round_gain_below"]):
                    stop_reason = f"{round_name}:interior_gain_below_threshold"
                    break
                break
            if stop_reason != "all_parameter_groups_completed":
                break
        else:
            values = spec["values"]
            candidates = []
            carried_params = json.loads(next(
                frame.params.iloc[0] for frame in cache.values()
                if frame.config_id.iloc[0] == carried_id
            ))
            for value in values:
                if parameter == "penalty":
                    params = _params_for(config, C=carried_params["C"], penalty=value,
                                         class_weight=carried_params["class_weight"])
                elif parameter == "class_weight":
                    params = _params_for(config, C=carried_params["C"], penalty=carried_params["penalty"],
                                         class_weight=value)
                else:
                    raise ValueError(f"Unsupported tuning parameter: {parameter}")
                frame = evaluate(params, spec["name"])
                if not any(frame is existing for existing in candidates):
                    candidates.append(frame)
            folds = pd.concat(candidates, ignore_index=True)
            summary = summarize_cv(folds)
            chosen_id, raw_best = _select_round(
                summary, parameter, config["simplicity_order"][parameter]
            )
            reference_frame = next(frame for frame in cache.values()
                                   if frame.config_id.iloc[0] == carried_id)
            gain = float(raw_best.mean_valid_ap - reference_frame.valid_ap.mean())
            rounds_log.append({"round": spec["name"], "parameter": parameter,
                               "best_config_id": str(raw_best.config_id),
                               "selected_config_id": chosen_id,
                               "reference_config_id": carried_id, "round_gain": gain,
                               "edge_winner": False, "grid": list(values)})
            carried_id = chosen_id
            if gain < float(selection["stop_if_interior_and_round_gain_below"]):
                stop_reason = f"{spec['name']}:gain_below_threshold"
                break

    # Keep only one canonical row per full configuration, in first-evaluated round.
    unique_folds = pd.concat([cache[key] for key in cache if key in used_keys], ignore_index=True)
    baseline_rows = unique_folds[unique_folds.config_id.eq(_config_id(baseline_params))].set_index("fold")
    final_rows = next(frame for frame in cache.values() if frame.config_id.iloc[0] == carried_id).set_index("fold")
    wins = int((final_rows.valid_ap > baseline_rows.valid_ap).sum())
    mean_gain = float(final_rows.valid_ap.mean() - baseline_rows.valid_ap.mean())
    gate = {
        "candidate_config_id": carried_id, "baseline_config_id": _config_id(baseline_params),
        "mean_ap_gain": mean_gain, "required_mean_ap_gain": 0.002,
        "folds_up_vs_baseline": wins,
        "required_folds_up": int(selection["minimum_folds_up_vs_baseline"]),
        "passes": mean_gain >= 0.002 and wins >= int(selection["minimum_folds_up_vs_baseline"]),
    }
    if not gate["passes"]:
        carried_id = _config_id(baseline_params)
    chosen_frame = next(frame for frame in cache.values() if frame.config_id.iloc[0] == carried_id)
    params = json.loads(chosen_frame.params.iloc[0])
    config["final"] = {**params, "threshold": None}
    folds_out = unique_folds
    summary_out = summarize_cv(folds_out)
    return TuningResult(folds_out, summary_out, config["final"], len(counted), ledger, gate,
                        rounds_log, stop_reason)


def make_oof_predictions(X, y, variant_fold, params: dict, git_commit: str,
                         pipeline_factory=None) -> pd.DataFrame:
    """Generate exactly one out-of-fold probability per training source_row."""
    pipeline_factory = pipeline_factory or _new_pipeline
    splits = make_predefined_splits(variant_fold)
    probabilities = np.full(len(X), np.nan, dtype=float)
    with threadpool_limits(limits=1):
        for _, (train_idx, valid_idx) in enumerate(splits, start=1):
            pipeline = pipeline_factory(params["solver"], params)
            pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
            probabilities[valid_idx] = pipeline.predict_proba(X.iloc[valid_idx])[:, 1]
    if not np.isfinite(probabilities).all():
        raise RuntimeError("OOF predictions do not cover every training row exactly once.")
    return pd.DataFrame({
        "source_row": X.index.to_numpy(), "CLASS": y.to_numpy(dtype=np.int8),
        "variant_fold": variant_fold.to_numpy(dtype=np.int8),
        "oof_probability": probabilities,
    })


def select_f1_threshold(y, probabilities) -> tuple[float, float]:
    """Choose the maximum-F1 threshold, resolving exact ties toward the higher value."""
    from study_endpoints import threshold_for
    return threshold_for(np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float))


def make_predefined_splits(variant_fold: pd.Series):
    """Materialize and validate the existing 1-based variant assignments."""
    values = np.asarray(variant_fold, dtype=int)
    if set(np.unique(values)) != set(range(1, FOLD_COUNT + 1)):
        raise ValueError("variant_fold must contain exactly 1 through 5.")
    splitter = PredefinedSplit(test_fold=values - 1)
    splits = list(splitter.split())
    if len(splits) != FOLD_COUNT:
        raise ValueError("PredefinedSplit did not produce exactly five folds.")
    validation_seen = np.zeros(len(values), dtype=np.int8)
    for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
        if np.intersect1d(train_idx, valid_idx).size:
            raise ValueError(f"Train/validation overlap in fold {fold_number}.")
        validation_seen[valid_idx] += 1
    if not np.all(validation_seen == 1):
        raise ValueError("Every row must be validation exactly once.")
    return splits


def _new_pipeline(solver: str, params: dict):
    """Build the locked preprocessing pipeline fresh for each solver/fold fit."""
    selected_path = FEATURE_RETAINED / "selected.json"
    input_columns_path = FEATURE_RETAINED / MODEL / "input_columns.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))[MODEL]
    columns = json.loads(input_columns_path.read_text(encoding="utf-8"))
    if selected["configuration"] != "af_log+af_zero+consequence_rare" or selected["input_columns"] != 27:
        raise ValueError("Locked selected.json Logistic Regression input has changed.")
    # The established feature-study builder includes fold-fit imputation, scaling,
    # encoding, and RareConsequence; assert it still builds exactly the locked X.
    lock_path = ROOT / "clinvar" / "feature_study" / "locked.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    preprocessor, built_columns = configuration(MODEL, selected["configuration"], lock)
    if built_columns != columns:
        raise ValueError("Preprocessing builder columns differ from input_columns.json.")
    estimator = LogisticRegression(
        solver=solver,
        C=params["C"],
        penalty=params["penalty"],
        class_weight=params["class_weight"],
        max_iter=params["max_iter"],
        random_state=params["random_state"],
    )
    preprocessor.steps.append(("model", estimator))
    return preprocessor


def fit_final_checkpoint(output_dir: Path = ROOT / "checkpoints" / "logistic_regression"):
    """Fit and persist the frozen LR Pipeline using training inputs only."""
    output_dir = Path(output_dir)
    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "metadata.json"
    if model_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing LR checkpoint: {output_dir}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to write into a non-empty checkpoint directory: {output_dir}"
        )

    config = load_config()
    final = config["final"]
    if final is None:
        raise ValueError("A frozen final configuration is required before checkpointing.")
    expected = {
        "C": 1.0,
        "penalty": "l2",
        "class_weight": None,
        "max_iter": 3000,
        "random_state": 42,
        "solver": "liblinear",
    }
    if any(final.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen LR configuration differs from the agreed final parameters.")

    selection_path = RESULTS / "logistic_regression" / "model_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    cv_summary = pd.read_csv(RESULTS / "logistic_regression" / "cv_summary.csv")
    baseline_summary = cv_summary.loc[cv_summary["round"].eq("baseline")]
    if len(baseline_summary) != 1:
        raise ValueError("Expected exactly one official baseline row in cv_summary.csv.")
    X, y, _ = load_training_data()
    if len(X) != TRAIN_ROWS or not X.index.equals(y.index):
        raise ValueError("Training inputs and labels do not satisfy the source_row contract.")
    if X.columns.tolist() != json.loads(
        (FEATURE_RETAINED / MODEL / "input_columns.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Training feature order differs from the locked input column order.")

    params = {key: final[key] for key in expected if key != "solver"}
    pipeline = _new_pipeline(final["solver"], params)
    pipeline.fit(X, y)

    metadata = {
        "model_name": MODEL,
        "hyperparameters": final,
        "feature_set_id": config["input_set"],
        "feature_set_description": (
            "Theo mô tả thống nhất của nhóm: Feature Set của RF + các biến đổi AF af_log và af_zero. "
            "Trong danh sách cột, ba AF thô được thay bằng ba log_AF tương ứng; LR có thêm ba zero_AF."
        ),
        "input_columns": X.columns.tolist(),
        "n_train_rows": int(len(X)),
        "cv_mean_ap": float(baseline_summary.iloc[0]["mean_valid_ap"]),
        "cv_ap_standard_error": float(baseline_summary.iloc[0]["se_valid_ap"]),
        "oof_threshold": float(final["threshold"]),
        "oof_f1": float(selection["selected_oof_f1"]),
        "join_key": "source_row",
        "fold_assignment_source": "clinvar/feature_retained/fold_assignments.csv:variant_fold",
        "git_commit": current_git_commit(),
        "source_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version_pin": (ROOT / ".python-version").read_text(encoding="utf-8").strip(),
        "source_code_working_tree_modified": bool(subprocess.run(
            ["git", "status", "--porcelain", "--", str(Path(__file__).resolve())],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()),
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": version("scikit-learn"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "joblib": version("joblib"),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(model_path.relative_to(ROOT)),
        "artifact_format": "joblib serialized scikit-learn Pipeline",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return model_path, metadata_path


def run_solver_comparison(X, y, variant_fold, config: dict, git_commit: str):
    """Run only the two fixed solver diagnostics on the same five predefined folds."""
    if not X.index.equals(y.index) or not X.index.equals(variant_fold.index):
        raise ValueError("X, y, and variant_fold indexes are not identical.")
    diagnostic = next(r for r in config["rounds"] if r["type"] == "diagnostic")
    params = diagnostic["params"]
    splits = make_predefined_splits(variant_fold)
    rows = []
    with threadpool_limits(limits=1):
        for solver in diagnostic["solvers"]:
            for fold_number, (train_idx, valid_idx) in enumerate(splits, start=1):
                pipeline = _new_pipeline(solver, params)
                X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
                X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    start = time.perf_counter()
                    pipeline.fit(X_train, y_train)
                    fit_seconds = time.perf_counter() - start
                convergence = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
                train_probability = pipeline.predict_proba(X_train)[:, 1]
                valid_probability = pipeline.predict_proba(X_valid)[:, 1]
                estimator = pipeline.named_steps["model"]
                config_id = f"solver_diagnostic:{solver}"
                rows.append({
                    "config_id": config_id,
                    "params": json.dumps({**params, "solver": solver}, sort_keys=True),
                    "solver": solver,
                    "fold": fold_number,
                    "n_train": len(train_idx),
                    "n_valid": len(valid_idx),
                    "positive_valid": int(y_valid.sum()),
                    "train_ap": float(average_precision_score(y_train, train_probability, pos_label=1)),
                    "valid_ap": float(average_precision_score(y_valid, valid_probability, pos_label=1)),
                    "valid_logloss": float(log_loss(y_valid, valid_probability, labels=[0, 1])),
                    "n_iter": int(np.max(estimator.n_iter_)),
                    "converged": not convergence,
                    "fit_seconds": fit_seconds,
                    "convergence_warnings": " | ".join(str(w.message) for w in convergence),
                    "git_commit": git_commit,
                    "seed": params["random_state"],
                })
    result = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    if len(result) != len(diagnostic["solvers"]) * FOLD_COUNT:
        raise ValueError("Solver comparison did not produce both solvers on all folds.")
    return result


def summarize_comparison(folds: pd.DataFrame) -> pd.DataFrame:
    """Summarize solver metrics and paired per-fold AP differences without rounding."""
    expected_solvers = {"lbfgs", "liblinear"}
    if set(folds["solver"]) != expected_solvers:
        raise ValueError("Expected both lbfgs and liblinear results.")
    pivot = folds.pivot(index="fold", columns="solver", values="valid_ap")
    rows = []
    for solver, group in folds.groupby("solver", sort=False):
        values = group["valid_ap"].to_numpy(dtype=float)
        rows.append({
            "record_type": "solver_summary",
            "solver": solver,
            "fold": np.nan,
            "mean_valid_ap": float(np.mean(values)),
            "std_valid_ap": float(np.std(values, ddof=1)),
            "se_valid_ap": float(np.std(values, ddof=1) / np.sqrt(len(values))),
            "mean_valid_logloss": float(group["valid_logloss"].mean()),
            "converged_folds": int(group["converged"].sum()),
            "delta_ap_liblinear_minus_lbfgs": np.nan,
        })
    for fold_number, difference in (pivot["liblinear"] - pivot["lbfgs"]).items():
        rows.append({
            "record_type": "paired_fold_delta",
            "solver": "liblinear_minus_lbfgs",
            "fold": int(fold_number),
            "mean_valid_ap": np.nan,
            "std_valid_ap": np.nan,
            "se_valid_ap": np.nan,
            "mean_valid_logloss": np.nan,
            "converged_folds": np.nan,
            "delta_ap_liblinear_minus_lbfgs": float(difference),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def current_git_commit(root: Path = ROOT) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True,
    ).strip()


def save_comparison(folds: pd.DataFrame, summary: pd.DataFrame, output_dir: Path):
    """Write new diagnostic artifacts only; refuse to overwrite any existing result."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = output_dir / "solver_comparison.csv"
    summary_path = output_dir / "solver_comparison_summary.csv"
    existing = [path.name for path in (fold_path, summary_path) if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing solver diagnostic files: {existing}")
    folds.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)
    return fold_path, summary_path


def run(output_dir: Path = RESULTS / "logistic_regression", config_path: Path | None = None):
    config = load_config(config_path)
    X, y, variant_fold = load_training_data()
    folds = run_solver_comparison(X, y, variant_fold, config, current_git_commit())
    summary = summarize_comparison(folds)
    return save_comparison(folds, summary, output_dir)


def save_official_results(result: TuningResult, oof: pd.DataFrame, threshold: float,
                          threshold_f1: float, output_dir: Path, config_path: Path,
                          config: dict, git_commit: str):
    """Persist official CV, OOF and freeze artifacts without replacing old files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["cv_folds.csv", "cv_summary.csv", "oof_predictions.csv", "model_selection.json"]
    existing = [name for name in names if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing official artifacts: {existing}")

    final_params = {key: value for key, value in result.selected.items() if key != "threshold"}
    config["final"] = {**final_params, "threshold": float(threshold)}
    # Persist every performed C edge expansion as its own YAML round.
    base_rounds = [r for r in config["rounds"] if not r["name"].startswith("C_search_edge_")]
    edge_rounds = []
    for event in result.round_log:
        if event.get("expanded_round") is not None:
            value = event["expanded_value"]
            edge_rounds.append({
                "name": event["expanded_round"], "type": "tuning", "reason": "Mở rộng một bậc theo quy tắc mép đã duyệt.",
                "parameter": "C", "values": [float(value)],
                "hold_fixed": {"penalty": json.loads(next(
                    row.params for _, row in result.folds.drop_duplicates("config_id").iterrows()
                    if row.config_id == event["selected_config_id"]
                ))["penalty"], "class_weight": json.loads(next(
                    row.params for _, row in result.folds.drop_duplicates("config_id").iterrows()
                    if row.config_id == event["selected_config_id"]
                ))["class_weight"]},
            })
    rounds = []
    for round_spec in base_rounds:
        rounds.append(round_spec)
        if round_spec["name"] == "C_search":
            rounds.extend(edge_rounds)
    config["rounds"] = rounds
    selection_record = {
        "model": MODEL, "target": "CLASS", "positive_label": 1,
        "metric": "average_precision", "input_set": config["input_set"],
        "input_columns": 27, "fold_scheme": "variant_fold",
        "splitter": "PredefinedSplit(variant_fold - 1)", "solver": "liblinear",
        "baseline": config["baseline"], "selected": config["final"],
        "baseline_improvement_gate": result.baseline_gate,
        "selected_oof_f1": float(threshold_f1), "budget_used": result.budget_used,
        "budget_limit": int(config["selection"]["total_configuration_budget"]),
        "budget_ledger": result.budget_ledger, "rounds": result.round_log,
        "stop_reason": result.stop_reason, "git_commit": git_commit,
        "working_tree_state": "Code và cấu hình tại thời điểm chạy còn thay đổi chưa commit; git_commit là commit nền.",
    }
    pending = {
        "cv_folds.csv": lambda path: result.folds.to_csv(path, index=False),
        "cv_summary.csv": lambda path: result.summary.to_csv(path, index=False),
        "oof_predictions.csv": lambda path: oof.to_csv(path, index=False),
        "model_selection.json": lambda path: path.write_text(
        json.dumps(selection_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        ),
    }
    temp_paths = []
    for name, writer in pending.items():
        temp_path = output_dir / f".{name}.tmp"
        writer(temp_path)
        temp_paths.append((temp_path, output_dir / name))
    config_temp = config_path.with_name(f".{config_path.name}.tmp")
    config_temp.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for temp_path, final_path in temp_paths:
        temp_path.replace(final_path)
    config_temp.replace(config_path)
    return [output_dir / name for name in names]


def run_official_tuning(output_dir: Path = RESULTS / "logistic_regression",
                        config_path: Path | None = None,
                        prior_folds_path: Path | None = None):
    """Run official CV and OOF threshold selection using training inputs only."""
    path = config_path or CONFIGS / "logistic_regression.yaml"
    config = load_config(path)
    if config["final"] is not None:
        raise ValueError("Config already has a frozen final selection; refusing to rerun tuning.")
    X, y, variant_fold = load_training_data()
    commit = current_git_commit()
    prior_folds = (pd.read_csv(prior_folds_path) if prior_folds_path is not None else None)
    result = tune(X, y, variant_fold, config, commit, prior_folds=prior_folds)
    if prior_folds_path is not None:
        source_artifact = str(prior_folds_path.resolve().relative_to(ROOT))
        for item in result.budget_ledger:
            if item.get("kind") == "previously_evaluated":
                item["source_artifact"] = source_artifact
                if "penalty=l1" in item["config_id"]:
                    item["status"] = (
                        "evaluated after the stopping condition in a superseded attempt; "
                        "counted toward the budget but excluded from official model selection"
                    )
    chosen_params = {key: value for key, value in result.selected.items() if key != "threshold"}
    oof = make_oof_predictions(X, y, variant_fold, chosen_params, commit)
    threshold, threshold_f1 = select_f1_threshold(y, oof.oof_probability)
    save_official_results(result, oof, threshold, threshold_f1, output_dir, path,
                          config, commit)
    return result, oof, threshold, threshold_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("diagnostic", "tune"), default="diagnostic")
    parser.add_argument("--config", type=Path, default=CONFIGS / "logistic_regression.yaml")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "logistic_regression")
    parser.add_argument("--reuse-cv-cache", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "diagnostic":
        fold_path, summary_path = run(args.output_dir, args.config)
        print(f"Saved solver diagnostic folds: {fold_path.relative_to(ROOT)}")
        print(f"Saved solver diagnostic summary: {summary_path.relative_to(ROOT)}")
    else:
        result, _, threshold, threshold_f1 = run_official_tuning(
            args.output_dir, args.config, args.reuse_cv_cache,
        )
        print(f"Configurations used: {result.budget_used}")
        print(f"Selected: {result.selected}")
        print(f"OOF F1: {threshold_f1:.6f} at threshold {threshold:.6f}")


if __name__ == "__main__":
    main()
