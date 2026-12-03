"""LightGBM model family: config, data/pipeline, scoring, selection, CV runner."""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.paths import CONFIGS, FEATURE_RETAINED
from study_retained import read_model_inputs  # also provides RareConsequence for unpickling

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

MODEL_LABEL = "LightGBM"
TUNED_KEYS = ("preprocessing", "n_estimators", "num_leaves", "min_child_samples",
              "subsample", "colsample_bytree", "reg_lambda", "is_unbalance")
FOLD_COLUMNS = ["model", "config_id", "params", "round", "scheme", "fold", "n_train", "n_valid",
                "positive_valid", "train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc",
                "n_iter", "converged", "max_abs_coef", "oob_ap", "fit_seconds", "git_commit", "seed"]
CURVE_COLUMNS = ["config_id", "scheme", "fold", "n_trees", "train_ap", "valid_ap"]

PARAM_TYPES = {"preprocessing": str, "n_estimators": int, "num_leaves": int,
               "min_child_samples": int, "subsample": float, "colsample_bytree": float,
               "reg_lambda": float, "is_unbalance": bool}
TOP_LEVEL_KEYS = {"model", "input_set", "preprocessing", "fixed", "baseline", "rounds",
                  "simplicity_order", "selection", "report_only", "final"}
FINAL_KEYS = ("config_id", "params", "threshold", "cv_ap", "cv_ap_se")


def load_config(path: Path | None = None) -> dict:
    path = Path(path) if path else CONFIGS / "gradient_boosting.yaml"
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    validate_config(cfg)
    return cfg


def save_config(cfg: dict, path: Path) -> None:
    with Path(path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True)


def config_id(params: dict) -> str:
    def render(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float):
            return repr(value)
        return str(value)

    return ",".join(f"{key}={render(params[key])}" for key in TUNED_KEYS)


def validate_params(fixed: dict, params: dict) -> None:
    if params.get("subsample", 1.0) < 1 and fixed.get("subsample_freq", 0) == 0:
        raise ValueError("subsample < 1 has no effect while subsample_freq == 0")
    if params.get("is_unbalance") is True and "scale_pos_weight" in fixed:
        raise ValueError("is_unbalance=true cannot be combined with scale_pos_weight")


def _check_type(key: str, value, where: str) -> None:
    expected = PARAM_TYPES[key]
    if type(value) is not expected:
        raise ValueError(f"{where}: {key}={value!r} must be {expected.__name__}")


def round_candidates(rnd: dict, current: dict) -> list[dict]:
    """Cartesian product of the round's absolute params merged onto the current choice."""
    if "params" not in rnd:
        raise NotImplementedError("relative rounds are not supported yet")
    keys = list(rnd["params"])
    return [{**current, **dict(zip(keys, values))}
            for values in itertools.product(*(rnd["params"][key] for key in keys))]


def validate_config(cfg: dict) -> None:
    keys = set(cfg)
    if keys != TOP_LEVEL_KEYS:
        raise ValueError(f"config keys mismatch: missing {sorted(TOP_LEVEL_KEYS - keys)}, "
                         f"unexpected {sorted(keys - TOP_LEVEL_KEYS)}")
    if cfg["model"] != "LGBMClassifier":
        raise ValueError(f"model must be LGBMClassifier, got {cfg['model']!r}")
    if cfg["input_set"] != "RandomForest":
        raise ValueError(f"input_set must be RandomForest, got {cfg['input_set']!r}")
    if cfg["fixed"].get("random_state") != 42:
        raise ValueError("fixed.random_state must be 42")

    baseline = cfg["baseline"]
    if set(baseline) != set(TUNED_KEYS):
        raise ValueError(f"baseline must define exactly {list(TUNED_KEYS)}")
    for key, value in baseline.items():
        _check_type(key, value, "baseline")
    validate_params(cfg["fixed"], baseline)

    for rnd in cfg["rounds"]:
        where = f"round {rnd['name']}"
        for key, values in rnd.get("params", {}).items():
            if key not in PARAM_TYPES:
                raise ValueError(f"{where}: unknown param {key}")
            for value in values:
                _check_type(key, value, where)
        if "params" in rnd:
            for key, by_side in rnd.get("expand", {}).items():
                for batches in by_side.values():
                    for value in itertools.chain.from_iterable(batches):
                        _check_type(key, value, f"{where} expand")
            for candidate in round_candidates(rnd, baseline):
                validate_params(cfg["fixed"], candidate)

    first_ids = {config_id(c) for c in round_candidates(cfg["rounds"][0], baseline)}
    if config_id(baseline) not in first_ids:
        raise ValueError("baseline config_id is not among the first round's candidates")

    final = cfg["final"]
    if final is not None:
        missing = [key for key in FINAL_KEYS if key not in final]
        if missing:
            raise ValueError(f"final is missing keys {missing}")


# --------------------------------------------------------------------------
# Data and pipeline
# --------------------------------------------------------------------------

N_TRAIN = 52150
FOLD_SIZE = 10430


def load_train(feature_dir: Path = FEATURE_RETAINED) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Train inputs, labels and fold ids, all indexed by source_row and verified to align."""
    feature_dir = Path(feature_dir)
    X = read_model_inputs(feature_dir, "RandomForest", "train")
    y = pd.read_csv(feature_dir / "y_train.csv", index_col="source_row")["CLASS"].astype(int)
    folds = pd.read_csv(feature_dir / "fold_assignments.csv", index_col="source_row",
                        usecols=["source_row", "variant_fold", "gene_fold"])
    try:
        pd.testing.assert_index_equal(X.index, y.index)
        pd.testing.assert_index_equal(X.index, folds.index)
    except AssertionError as error:
        raise ValueError(f"train files do not align on source_row: {error}") from error
    if len(X) != N_TRAIN:
        raise ValueError(f"expected {N_TRAIN} train rows, got {len(X)}")
    if set(folds.variant_fold) != {1, 2, 3, 4, 5}:
        raise ValueError("variant_fold must take values 1..5")
    if not (folds.variant_fold.value_counts() == FOLD_SIZE).all():
        raise ValueError(f"each variant_fold must have {FOLD_SIZE} rows")
    return X, y, folds


def to_dense(X) -> np.ndarray:
    """Densify a (possibly sparse) matrix as float64, keeping NaN."""
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)


def build_preprocessor(kind: str) -> Pipeline:
    """Unfitted clone of the RF preprocessor; B skips numeric median imputation."""
    if kind not in ("A", "B"):
        raise ValueError(f"preprocessing must be 'A' or 'B', got {kind!r}")
    pre = clone(joblib.load(FEATURE_RETAINED / "RandomForest" / "preprocessor.joblib"))
    if kind == "B":
        pre.set_params(columns__numeric__impute="passthrough")
    return Pipeline([*pre.steps, ("dense", FunctionTransformer(to_dense))])


def build_pipeline(cfg: dict, params: dict, n_trees: int) -> Pipeline:
    validate_params(cfg["fixed"], params)
    tuned = {k: params[k] for k in TUNED_KEYS if k not in ("preprocessing", "n_estimators")}
    model = LGBMClassifier(**cfg["fixed"], **tuned, n_estimators=n_trees)
    return Pipeline([("preprocess", build_preprocessor(params["preprocessing"])), ("model", model)])


# --------------------------------------------------------------------------
# Tree-count scoring
# --------------------------------------------------------------------------

def curve_max_for(cfg: dict, candidates: list[dict]) -> int:
    """Largest tree count any listed round or candidate needs; report_only is excluded."""
    counts = [c["n_estimators"] for c in candidates]
    for rnd in cfg["rounds"]:
        if rnd["name"] == "n_estimators" or rnd.get("extends") == "n_estimators":
            counts += rnd["params"]["n_estimators"]
    return max(counts)


def curve_points(curve_max: int, step: int) -> list[int]:
    """step, 2*step, ... up to curve_max, always ending at curve_max."""
    points = list(range(step, curve_max + 1, step))
    if not points or points[-1] != curve_max:
        points.append(curve_max)
    return points


def fit_fold(cfg: dict, params: dict, X_tr, y_tr, X_va, y_va,
             curve_max: int, step: int, score_at: list[int]) -> dict:
    """Fit once with curve_max trees, then score every curve point and every score_at count."""
    too_big = [k for k in score_at if k > curve_max]
    if too_big:
        raise ValueError(f"score_at {too_big} exceeds curve_max={curve_max}")
    pipe = build_pipeline(cfg, params, curve_max)
    start = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - start
    Xt_tr = pipe["preprocess"].transform(X_tr)
    Xt_va = pipe["preprocess"].transform(X_va)
    model = pipe["model"]
    y_tr, y_va = np.asarray(y_tr), np.asarray(y_va)

    def proba(Xt, k):
        return model.predict_proba(Xt, num_iteration=k)[:, 1]

    curve = [{"n_trees": k,
              "train_ap": average_precision_score(y_tr, proba(Xt_tr, k)),
              "valid_ap": average_precision_score(y_va, proba(Xt_va, k))}
             for k in curve_points(curve_max, step)]
    scores = {}
    for k in score_at:
        p_tr, p_va = proba(Xt_tr, k), proba(Xt_va, k)
        scores[k] = {"train_ap": average_precision_score(y_tr, p_tr),
                     "valid_ap": average_precision_score(y_va, p_va),
                     "valid_logloss": log_loss(y_va, p_va),
                     "valid_roc_auc": roc_auc_score(y_va, p_va),
                     "valid_proba": p_va}
    return {"fit_seconds": fit_seconds, "curve": curve, "scores": scores}
