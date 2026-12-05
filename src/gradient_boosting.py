"""LightGBM model family: config, data/pipeline, scoring, selection, CV runner."""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.paths import CONFIGS, FEATURE_RETAINED, RESULTS, ROOT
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
TOP_LEVEL_KEYS = {"model", "input_set", "data", "preprocessing", "fixed", "baseline", "rounds",
                  "simplicity_order", "selection", "report_only", "final"}
DATA_KEYS = {"n_train", "n_test", "n_folds", "fold_size"}
FINAL_KEYS = ("config_id", "params", "threshold", "cv_ap", "cv_ap_se")


def load_config(path: Path | None = None) -> dict:
    path = Path(path) if path else CONFIGS / "gradient_boosting.yaml"
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    validate_config(cfg)
    return cfg


def save_config(cfg: dict, path: Path) -> None:
    with Path(path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True,
                       default_flow_style=None, width=1000)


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


def validate_config(cfg: dict) -> None:
    keys = set(cfg)
    if keys != TOP_LEVEL_KEYS:
        raise ValueError(f"config keys mismatch: missing {sorted(TOP_LEVEL_KEYS - keys)}, "
                         f"unexpected {sorted(keys - TOP_LEVEL_KEYS)}")
    if cfg["model"] != "LGBMClassifier":
        raise ValueError(f"model must be LGBMClassifier, got {cfg['model']!r}")
    if cfg["input_set"] != "RandomForest":
        raise ValueError(f"input_set must be RandomForest, got {cfg['input_set']!r}")
    data = cfg["data"]
    if not isinstance(data, dict) or set(data) != DATA_KEYS:
        raise ValueError(f"data must define exactly {sorted(DATA_KEYS)}")
    for key, value in data.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"data.{key}={value!r} must be a positive int")
    if data["n_train"] != data["n_folds"] * data["fold_size"]:
        raise ValueError("data.n_train must equal data.n_folds * data.fold_size")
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
        if rnd.get("rule") not in ("tolerance", "must_beat_current"):
            raise ValueError(f"{where}: rule {rnd.get('rule')!r} must be tolerance or must_beat_current")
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

def load_train(cfg: dict, feature_dir: Path = FEATURE_RETAINED) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Train inputs, labels and fold ids, all indexed by source_row and verified to align."""
    feature_dir, data = Path(feature_dir), cfg["data"]
    X = read_model_inputs(feature_dir, cfg["input_set"], "train")
    y = pd.read_csv(feature_dir / "y_train.csv", index_col="source_row")["CLASS"].astype(int)
    folds = pd.read_csv(feature_dir / "fold_assignments.csv", index_col="source_row",
                        usecols=["source_row", "variant_fold", "gene_fold"])
    try:
        pd.testing.assert_index_equal(X.index, y.index)
        pd.testing.assert_index_equal(X.index, folds.index)
    except AssertionError as error:
        raise ValueError(f"train files do not align on source_row: {error}") from error
    if len(X) != data["n_train"]:
        raise ValueError(f"expected {data['n_train']} train rows, got {len(X)}")
    if set(folds.variant_fold) != set(range(1, data["n_folds"] + 1)):
        raise ValueError(f"variant_fold must take values 1..{data['n_folds']}")
    if not (folds.variant_fold.value_counts() == data["fold_size"]).all():
        raise ValueError(f"each variant_fold must have {data['fold_size']} rows")
    return X, y, folds


def to_dense(X) -> np.ndarray:
    """Densify a (possibly sparse) matrix as float64, keeping NaN."""
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)


def build_preprocessor(kind: str, input_set: str) -> Pipeline:
    """Unfitted clone of the RF preprocessor; B skips numeric median imputation."""
    if kind not in ("A", "B"):
        raise ValueError(f"preprocessing must be 'A' or 'B', got {kind!r}")
    pre = clone(joblib.load(FEATURE_RETAINED / input_set / "preprocessor.joblib"))
    if kind == "B":
        pre.set_params(columns__numeric__impute="passthrough")
    return Pipeline([*pre.steps, ("dense", FunctionTransformer(to_dense))])


def build_pipeline(cfg: dict, params: dict, n_trees: int) -> Pipeline:
    validate_params(cfg["fixed"], params)
    tuned = {k: params[k] for k in TUNED_KEYS if k not in ("preprocessing", "n_estimators")}
    model = LGBMClassifier(**cfg["fixed"], **tuned, n_estimators=n_trees)
    return Pipeline([("preprocess", build_preprocessor(params["preprocessing"], cfg["input_set"])), ("model", model)])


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

    points = curve_points(curve_max, step)
    curve_by_k, scores = {}, {}
    for k in sorted(set(points) | set(score_at)):
        p_tr = model.predict_proba(Xt_tr, num_iteration=k)[:, 1]
        p_va = model.predict_proba(Xt_va, num_iteration=k)[:, 1]
        train_ap = average_precision_score(y_tr, p_tr)
        valid_ap = average_precision_score(y_va, p_va)
        if k in points:
            curve_by_k[k] = {"n_trees": k, "train_ap": train_ap, "valid_ap": valid_ap}
        if k in score_at:
            scores[k] = {"train_ap": train_ap, "valid_ap": valid_ap,
                         "valid_logloss": log_loss(y_va, p_va),
                         "valid_roc_auc": roc_auc_score(y_va, p_va),
                         "valid_proba": p_va}
    curve = [curve_by_k[k] for k in points]
    return {"fit_seconds": fit_seconds, "curve": curve, "scores": scores}


# --------------------------------------------------------------------------
# Selection (contract section 8)
# --------------------------------------------------------------------------

SUMMARY_METRICS = ["train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc", "fit_seconds"]


def summarize(folds: pd.DataFrame, baseline_id: str) -> pd.DataFrame:
    """One row per (config_id, scheme): mean/std/SE per metric and folds won against the baseline."""
    rows = []
    for (cid, scheme), group in folds.groupby(["config_id", "scheme"], sort=True):
        n = len(group)
        row = {"model": group["model"].iloc[0], "config_id": cid, "params": group["params"].iloc[0],
               "round": group["round"].iloc[0], "scheme": scheme, "folds": n}
        for metric in SUMMARY_METRICS:
            std = group[metric].std(ddof=1)
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = std
            row[f"{metric}_se"] = std / np.sqrt(n)
        rows.append(row)
    summary = pd.DataFrame(rows)

    base = folds[folds["config_id"] == baseline_id]
    ups = []
    for cid, scheme in zip(summary["config_id"], summary["scheme"]):
        ref = base[base["scheme"] == scheme].set_index("fold")["valid_ap"]
        if ref.empty:
            ups.append(np.nan)
            continue
        cand = folds[(folds["config_id"] == cid) & (folds["scheme"] == scheme)]
        cand = cand.set_index("fold")["valid_ap"]
        ups.append(int((cand > ref.reindex(cand.index)).sum()))
    summary["folds_up_vs_baseline"] = ups
    return summary


def simplicity_key(params: dict, varied: list[str], order: dict) -> tuple:
    """Sort key following `varied`: ascending -> value, descending -> -value, list -> index."""
    key = []
    for name in varied:
        rule = order[name]
        if rule == "ascending":
            key.append(params[name])
        elif rule == "descending":
            key.append(-params[name])
        else:
            key.append(list(rule).index(params[name]))
    return tuple(key)


def select_tolerance(pool: pd.DataFrame, varied: list[str], cfg: dict, n_folds: int) -> str:
    """Simplest eligible config whose mean AP is within max(best SE, floor) of the best."""
    eligible = pool[(pool["folds"] == n_folds) & np.isfinite(pool["valid_ap_mean"])]
    if eligible.empty:
        raise ValueError(f"no eligible configuration with {n_folds} finite folds")
    best = eligible.loc[eligible["valid_ap_mean"].idxmax()]
    tol = max(best["valid_ap_se"], cfg["selection"]["tolerance_floor"])
    band = eligible[eligible["valid_ap_mean"] >= best["valid_ap_mean"] - tol]
    order = cfg["simplicity_order"]
    ranked = sorted((simplicity_key(json.loads(p), varied, order), cid)
                    for p, cid in zip(band["params"], band["config_id"]))
    return ranked[0][1]


def beats(folds: pd.DataFrame, candidate_id: str, reference_id: str, cfg: dict) -> bool:
    """Candidate replaces reference: enough mean-AP gain and enough per-fold wins (variant scheme)."""
    variant = folds[folds["scheme"] == "variant"]
    series = {}
    for name, cid in (("candidate", candidate_id), ("reference", reference_id)):
        series[name] = variant[variant["config_id"] == cid].set_index("fold")["valid_ap"]
        if series[name].empty:
            raise ValueError(f"no variant rows for {name} {cid!r}")
    if set(series["candidate"].index) != set(series["reference"].index):
        raise ValueError("candidate and reference cover different folds")
    cand, ref = series["candidate"], series["reference"].reindex(series["candidate"].index)
    sel = cfg["selection"]
    return bool(cand.mean() - ref.mean() >= sel["min_gain_over_baseline"]
                and (cand > ref).sum() >= sel["min_folds_up_vs_baseline"])


# --------------------------------------------------------------------------
# Rounds and the pre-declared edge rule (spec section 4.4)
# --------------------------------------------------------------------------

def _relative_values(spec: dict, center: int, steps: list) -> list[int]:
    """Convert declared steps (ladder indices or tree offsets) into absolute values near `center`."""
    if "ladder" in spec:
        ladder = spec["ladder"]
        if center not in ladder:
            raise ValueError(f"{center} is not on the ladder {ladder}")
        at = ladder.index(center)
        return [ladder[at + s] for s in steps if 0 <= at + s < len(ladder)]
    return [center + o for o in steps if center + o >= spec["minimum"]]


def round_candidates(rnd: dict, current: dict) -> list[dict]:
    """Candidates of a round merged onto the current choice, in declared order.

    `params` rounds: Cartesian product. `relative` rounds: values around current[param]."""
    if "params" in rnd:
        keys = list(rnd["params"])
        return [{**current, **dict(zip(keys, values))}
                for values in itertools.product(*(rnd["params"][key] for key in keys))]
    out = []
    for key, spec in rnd["relative"].items():
        steps = spec["steps"] if "ladder" in spec else spec["offsets"]
        out += [{**current, key: value} for value in _relative_values(spec, current[key], steps)]
    return out


def group_rounds(cfg: dict, name: str) -> list[dict]:
    """Root round `name` and every round extending it, in file order."""
    return [r for r in cfg["rounds"] if r["name"] == name or r.get("extends") == name]


def projected_total(cfg: dict, used_ids: set[str], from_index: int, current: dict) -> int:
    """Upper bound on configs used once every root round from `from_index` on has run.

    Later rounds run around the config chosen at the end of the current group, which can differ
    from `current`, so their candidates are counted in full: a `params` round contributes its grid
    size (minus one when `current` lies in the grid), a `relative` round every declared step or
    offset (out-of-range values included). `used_ids` is not subtracted from future rounds."""
    total = len(used_ids)
    for rnd in cfg["rounds"][from_index:]:
        if "extends" in rnd:
            continue
        if "params" in rnd:
            size = int(np.prod([len(values) for values in rnd["params"].values()]))
            inside = all(current[key] in values for key, values in rnd["params"].items())
            total += size - int(inside)
        else:
            total += sum(len(spec["steps"] if "ladder" in spec else spec["offsets"])
                         for spec in rnd["relative"].values())
    return total


def _new_config_ids(rnd: dict, current: dict, used_ids: set[str]) -> set[str]:
    return {config_id(c) for c in round_candidates(rnd, current)} - set(used_ids) - {config_id(current)}


def propose_expansions(cfg: dict, group: str, pool: pd.DataFrame, current: dict,
                       used_ids: set[str], next_index: int) -> tuple[list[dict], list[dict]]:
    """Edge rule: new rounds when the best config of the group sits at the edge of a tried range.

    `current` is the choice entering the group. Returns (new rounds, skipped-for-budget notes)."""
    root = next(r for r in cfg["rounds"] if r["name"] == group)
    members = group_rounds(cfg, group)
    params = [json.loads(p) for p in pool["params"]]
    best = params[int(np.argmax(pool["valid_ap_mean"].to_numpy()))]
    budget = cfg["selection"]["budget"]
    base_total = projected_total(cfg, used_ids, next_index, current)
    accepted: set[str] = set()
    new_rounds, skipped = [], []

    for p, sides in root.get("expand", {}).items():
        tried = {row[p] for row in params}
        if len(tried) < 2:
            continue
        for side, edge in (("low", min(tried)), ("high", max(tried))):
            if best[p] != edge or side not in sides:
                continue
            k = sum(1 for r in members
                    if r.get("expansion", {}).get("param") == p and r["expansion"]["side"] == side)
            if k >= len(sides[side]):
                continue
            if "relative" in root:
                spec = root["relative"][p]
                values = _relative_values(spec, current[p], sides[side][k])
                if not values:
                    continue
                new_params = {p: values}
            else:
                new_params = {key: (list(sides[side][k]) if key == p else list(vals))
                              for key, vals in root["params"].items()}
            rnd = {"name": f"{group}_expand_{p}_{side}_{k + 1}", "extends": group,
                   "reason": f"Quy tắc mép: tốt nhất ở mép {side} của {p} ({best[p]})",
                   "rule": root["rule"],
                   "expansion": {"param": p, "side": side, "step": k + 1},
                   "params": new_params}
            fresh = _new_config_ids(rnd, current, used_ids) - accepted
            total = base_total + len(accepted) + len(fresh)
            if total > budget:
                skipped.append({"round": group, "param": p, "side": side,
                                "new_configs": len(fresh), "projected_total": total})
            else:
                accepted |= fresh
                new_rounds.append(rnd)
    return new_rounds, skipped


# --------------------------------------------------------------------------
# CV runner (spec sections 4.3 and 4.5)
# --------------------------------------------------------------------------

SKIPPED_COLUMNS = ["round", "param", "side", "new_configs", "projected_total"]
GENE_ROUND = "gene_diagnostic"


@dataclass
class CvOutcome:
    status: str  # "done" | "needs_commit"
    selected_id: str | None
    selected_params: dict | None
    baseline_id: str
    new_rounds: list[str] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)


def git_commit() -> str:
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True)
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def evaluate(cfg: dict, candidates: list[tuple[str, dict, str]], X, y, fold_col: pd.Series,
             scheme: str, commit: str, curve_max: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score (config_id, params, round) candidates; one fit per (group without n_estimators) x fold."""
    root = next(r for r in cfg["rounds"] if r["name"] == "n_estimators")
    step = root["curve_step"]
    if curve_max is None:
        curve_max = curve_max_for(cfg, [params for _, params, _ in candidates])
    groups: dict[str, list[tuple[str, dict, str]]] = {}
    for item in candidates:
        key = json.dumps({k: v for k, v in item[1].items() if k != "n_estimators"}, sort_keys=True)
        groups.setdefault(key, []).append(item)

    fold_rows, curve_rows = [], []
    fold_values = fold_col.to_numpy()
    for members in groups.values():
        counts = [params["n_estimators"] for _, params, _ in members]
        for fold in sorted(np.unique(fold_values)):
            valid = fold_values == fold
            out = fit_fold(cfg, members[0][1], X[~valid], y[~valid], X[valid], y[valid],
                           curve_max, step, counts)
            y_valid = np.asarray(y[valid])
            for cid, params, rnd in members:
                k = params["n_estimators"]
                score = out["scores"][k]
                logged = {**cfg["fixed"], **{key: params[key] for key in TUNED_KEYS}}
                fold_rows.append({
                    "model": MODEL_LABEL, "config_id": cid, "params": json.dumps(logged, sort_keys=True),
                    "round": rnd, "scheme": scheme, "fold": int(fold), "n_train": int((~valid).sum()),
                    "n_valid": int(valid.sum()), "positive_valid": int(y_valid.sum()),
                    "train_ap": score["train_ap"], "valid_ap": score["valid_ap"],
                    "gap": score["train_ap"] - score["valid_ap"],
                    "valid_logloss": score["valid_logloss"], "valid_roc_auc": score["valid_roc_auc"],
                    "n_iter": k, "converged": np.nan, "max_abs_coef": np.nan, "oob_ap": np.nan,
                    "fit_seconds": out["fit_seconds"], "git_commit": commit,
                    "seed": cfg["fixed"]["random_state"]})
                curve_rows += [{"config_id": cid, "scheme": scheme, "fold": int(fold), **point}
                               for point in out["curve"]]
    return (pd.DataFrame(fold_rows, columns=FOLD_COLUMNS), pd.DataFrame(curve_rows, columns=CURVE_COLUMNS))


TEXT_COLUMNS = ("config_id", "params", "round", "scheme", "git_commit")


def _read_log(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a log with identifier columns kept as text ('1234e56' must not become a float)."""
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype={c: str for c in TEXT_COLUMNS if c in columns})


def _append(frame: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return frame
    return new.reset_index(drop=True) if frame.empty else pd.concat([frame, new], ignore_index=True)


def _write_skipped(path: Path, notes: list[dict]) -> None:
    if not notes:
        return
    new = pd.DataFrame(notes, columns=SKIPPED_COLUMNS)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=SKIPPED_COLUMNS)
    key = ["round", "param", "side"]
    seen = {tuple(row) for row in old[key].itertuples(index=False, name=None)}
    fresh = new[[tuple(row) not in seen for row in new[key].itertuples(index=False, name=None)]]
    fresh = fresh.drop_duplicates(key, keep="first")
    if not fresh.empty or not path.exists():
        _append(old, fresh).to_csv(path, index=False)


def _next_root_index(cfg: dict, group: str) -> int:
    last = max(i for i, r in enumerate(cfg["rounds"]) if r["name"] == group or r.get("extends") == group)
    for i in range(last + 1, len(cfg["rounds"])):
        if "extends" not in cfg["rounds"][i]:
            return i
    return len(cfg["rounds"])


def run_cv(cfg: dict, config_path: Path, X, y, folds: pd.DataFrame, output_dir: Path) -> CvOutcome:
    """Run the rounds in order, skipping config_ids already logged; stop after writing expansions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path, curves_path = output_dir / "cv_folds.csv", output_dir / "tree_curves.csv"
    log = _read_log(folds_path, FOLD_COLUMNS)
    curves = _read_log(curves_path, CURVE_COLUMNS)
    commit = git_commit()
    n_folds = folds["variant_fold"].nunique()
    baseline_id = config_id(cfg["baseline"])

    def flush():
        log[FOLD_COLUMNS].to_csv(folds_path, index=False)
        curves[CURVE_COLUMNS].to_csv(curves_path, index=False)

    def logged_ids(scheme: str) -> set[str]:
        return set(log.loc[log["scheme"] == scheme, "config_id"])

    current = cfg["baseline"]
    for root in [r for r in cfg["rounds"] if "extends" not in r]:
        entering = current
        entering_id = config_id(entering)
        known = {entering_id: entering}
        group_ids: list[str] = []
        for rnd in group_rounds(cfg, root["name"]):
            candidates = round_candidates(rnd, entering)
            for params in candidates:
                known[config_id(params)] = params
                group_ids.append(config_id(params))
            done = logged_ids("variant")
            todo, queued = [], set()
            for params in candidates:
                cid = config_id(params)
                if cid not in done and cid not in queued:
                    queued.add(cid)
                    todo.append((cid, params, rnd["name"]))
            if todo:
                n_after = len(logged_ids("variant") | {cid for cid, _, _ in todo})
                if n_after > cfg["selection"]["budget"]:
                    raise RuntimeError(f"round {rnd['name']}: {n_after} variant configurations would "
                                       f"exceed the budget of {cfg['selection']['budget']}")
                new_folds, new_curves = evaluate(cfg, todo, X, y, folds["variant_fold"], "variant", commit)
                log, curves = _append(log, new_folds), _append(curves, new_curves)
            flush()

        summary = summarize(log, baseline_id)
        wanted = set(group_ids) | {entering_id}
        pool = summary[(summary["scheme"] == "variant") & summary["config_id"].isin(wanted)
                       & (summary["folds"] == n_folds)]
        if root["rule"] == "tolerance":
            varied = list(root.get("params") or root["relative"])
            chosen_id = select_tolerance(pool, varied, cfg, n_folds)
        else:
            others = sorted(set(group_ids) - {entering_id})
            if len(others) != 1:
                raise ValueError(f"round {root['name']}: must_beat_current needs exactly one challenger")
            chosen_id = others[0] if beats(log, others[0], entering_id, cfg) else entering_id

        new_rounds, skipped = propose_expansions(cfg, root["name"], pool, entering, logged_ids("variant"),
                                                 _next_root_index(cfg, root["name"]))
        _write_skipped(output_dir / "skipped_expansions.csv", skipped)
        if new_rounds:
            last = max(i for i, r in enumerate(cfg["rounds"])
                       if r["name"] == root["name"] or r.get("extends") == root["name"])
            cfg["rounds"][last + 1:last + 1] = new_rounds
            save_config(cfg, config_path)
            flush()
            return CvOutcome("needs_commit", None, None, baseline_id,
                             [r["name"] for r in new_rounds], skipped)
        current = known[chosen_id]

    current_id = config_id(current)
    selected = baseline_id if current_id == baseline_id else (
        current_id if beats(log, current_id, baseline_id, cfg) else baseline_id)
    selected_params = current if selected == current_id else cfg["baseline"]
    done = logged_ids("gene")
    scored = {baseline_id: cfg["baseline"], selected: selected_params}
    gene = [(cid, params, GENE_ROUND) for cid, params in scored.items() if cid not in done]
    if gene:
        new_folds, new_curves = evaluate(cfg, gene, X, y, folds["gene_fold"], "gene", commit)
        log, curves = _append(log, new_folds), _append(curves, new_curves)
    flush()
    summarize(log, baseline_id).to_csv(output_dir / "cv_summary.csv", index=False)
    return CvOutcome("done", selected, selected_params, baseline_id, [], [])


# --------------------------------------------------------------------------
# Threshold, freeze, report and test stages (spec section 4.6, contract sections 9-10)
# --------------------------------------------------------------------------

TEST_METRIC_COLUMNS = ["model", "config_id", "params", "threshold", "n_test", "accuracy", "precision",
                       "recall", "f1", "ap", "roc_auc", "log_loss", "tn", "fp", "fn", "tp",
                       "git_commit", "seed"]


def _config_is_uncommitted(path: Path) -> bool:
    done = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                          capture_output=True, text=True)
    return bool(done.stdout.strip())


def f1_max_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """First threshold reaching the highest F1 on the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[int(np.argmax(f1))])


def out_of_fold_proba(cfg: dict, params: dict, X, y, fold_col: pd.Series) -> np.ndarray:
    """Predicted P(CLASS=1) for every row from a model fitted on the other folds."""
    fold_values = np.asarray(fold_col)
    oof = np.full(len(X), np.nan)
    for fold in sorted(np.unique(fold_values)):
        valid = fold_values == fold
        pipe = build_pipeline(cfg, params, params["n_estimators"]).fit(X[~valid], y[~valid])
        oof[valid] = pipe.predict_proba(X[valid])[:, 1]
    if np.isnan(oof).any():
        raise ValueError("out-of-fold predictions contain NaN")
    return oof


def freeze(cfg: dict, config_path: Path, selected_id: str, params: dict, cv_ap: float,
           cv_ap_se: float, threshold: float) -> None:
    """Write the chosen configuration and threshold into the config's `final` block, once."""
    if cfg["final"] is not None:
        raise ValueError("final is already frozen")
    cfg["final"] = {"config_id": selected_id,
                    "params": {key: params[key] for key in TUNED_KEYS},
                    "threshold": float(threshold), "cv_ap": float(cv_ap), "cv_ap_se": float(cv_ap_se)}
    save_config(cfg, config_path)


def require_final_committed(cfg: dict, config_path: Path) -> None:
    if cfg["final"] is None:
        raise ValueError("final is not frozen yet: run freeze first")
    path = Path(config_path).resolve()
    if path.is_relative_to(ROOT.resolve()) and _config_is_uncommitted(path):
        raise RuntimeError(f"{path} has uncommitted changes: commit the frozen final before this stage")


def run_report_only(cfg: dict, config_path: Path, X, y, folds: pd.DataFrame, output_dir: Path) -> None:
    """Report-only variants at the frozen params; never touches the selection logs."""
    require_final_committed(cfg, config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params, commit = cfg["final"]["params"], git_commit()
    variants = [(f"preprocessing={kind}", cfg, {**params, "preprocessing": kind}, None)
                for kind in cfg["report_only"]["preprocessing"]]
    for spec in cfg["report_only"]["learning_rates"]:
        shifted = {**cfg, "fixed": {**cfg["fixed"], "learning_rate": spec["learning_rate"]}}
        variants.append((f"learning_rate={spec['learning_rate']}", shifted, params,
                         max(spec["curve_max"], params["n_estimators"])))

    fold_frames, curve_frames = [], []
    for label, variant_cfg, variant_params, curve_max in variants:
        candidate = [(config_id(variant_params), variant_params, "report_only")]
        new_folds, new_curves = evaluate(variant_cfg, candidate, X, y, folds["variant_fold"],
                                         "variant", commit, curve_max=curve_max)
        fold_frames.append(new_folds.assign(variant_label=label))
        curve_frames.append(new_curves.assign(variant_label=label))
    pd.concat(fold_frames, ignore_index=True)[[*FOLD_COLUMNS, "variant_label"]].to_csv(
        output_dir / "report_only.csv", index=False)
    pd.concat(curve_frames, ignore_index=True)[[*CURVE_COLUMNS, "variant_label"]].to_csv(
        output_dir / "report_only_curves.csv", index=False)


def final_fit_and_test(cfg: dict, config_path: Path, output_dir: Path, checkpoint_dir: Path,
                       feature_dir: Path = FEATURE_RETAINED) -> dict:
    """Refit on all train rows with the frozen params and score the test set exactly once."""
    require_final_committed(cfg, config_path)
    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    metrics_path = output_dir / "test_metrics.csv"
    if metrics_path.exists():
        raise FileExistsError(f"{metrics_path} exists: the test set is used only once")

    final = cfg["final"]
    X, y, _ = load_train(cfg, feature_dir)
    model = build_pipeline(cfg, final["params"], final["params"]["n_estimators"]).fit(X, y)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, checkpoint_dir / "lightgbm_model.joblib", compress=3)

    # First and only read of the test inputs and labels: threshold and model are already frozen.
    X_test = read_model_inputs(Path(feature_dir), cfg["input_set"], "test")
    y_test = pd.read_csv(Path(feature_dir) / "y_test.csv", index_col="source_row")["CLASS"].astype(int)
    try:
        pd.testing.assert_index_equal(X_test.index, y_test.index)
    except AssertionError as error:
        raise ValueError(f"test files do not align on source_row: {error}") from error
    n_test = cfg["data"]["n_test"]
    if len(X_test) != n_test:
        raise ValueError(f"expected {n_test} test rows, got {len(X_test)}")

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= final["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics = {"model": MODEL_LABEL, "config_id": final["config_id"],
               "params": json.dumps({**cfg["fixed"], **final["params"]}, sort_keys=True),
               "threshold": final["threshold"], "n_test": len(y_test),
               "accuracy": accuracy_score(y_test, pred),
               "precision": precision_score(y_test, pred, zero_division=0),
               "recall": recall_score(y_test, pred, zero_division=0),
               "f1": f1_score(y_test, pred, zero_division=0),
               "ap": average_precision_score(y_test, proba), "roc_auc": roc_auc_score(y_test, proba),
               "log_loss": log_loss(y_test, proba), "tn": int(tn), "fp": int(fp), "fn": int(fn),
               "tp": int(tp), "git_commit": git_commit(), "seed": cfg["fixed"]["random_state"]}
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics], columns=TEST_METRIC_COLUMNS).to_csv(metrics_path, index=False)
    return metrics


# --------------------------------------------------------------------------
# Notebook tables
# --------------------------------------------------------------------------

def _mean_se(group: pd.DataFrame, column: str) -> tuple[float, float]:
    return group[column].mean(), group[column].std(ddof=1) / np.sqrt(len(group))


def validation_curve_table(folds: pd.DataFrame, rounds: list[str], param: str) -> pd.DataFrame:
    """Train/valid AP (mean, SE over fold rows) per value of `param`, variant scheme, given rounds."""
    rows = folds[(folds["scheme"] == "variant") & folds["round"].isin(rounds)].copy()
    rows["value"] = [json.loads(text)[param] for text in rows["params"]]
    if (rows.groupby("value")["config_id"].nunique() > 1).any():
        raise ValueError(f"more than one config_id shares a {param} value: filter the other parameters first")
    out = []
    for value, group in rows.groupby("value", sort=True):
        train_mean, train_se = _mean_se(group, "train_ap")
        valid_mean, valid_se = _mean_se(group, "valid_ap")
        out.append({"value": value, "train_ap_mean": train_mean, "train_ap_se": train_se,
                    "valid_ap_mean": valid_mean, "valid_ap_se": valid_se, "gap_mean": group["gap"].mean()})
    return pd.DataFrame(out, columns=["value", "train_ap_mean", "train_ap_se", "valid_ap_mean",
                                      "valid_ap_se", "gap_mean"])


def tree_curve_table(curves: pd.DataFrame, config_id: str, scheme: str = "variant") -> pd.DataFrame:
    """Train/valid AP (mean, SE over folds) at each logged tree count of one config."""
    rows = curves[(curves["config_id"] == config_id) & (curves["scheme"] == scheme)]
    out = []
    for n_trees, group in rows.groupby("n_trees", sort=True):
        train_mean, train_se = _mean_se(group, "train_ap")
        valid_mean, valid_se = _mean_se(group, "valid_ap")
        out.append({"n_trees": n_trees, "train_ap_mean": train_mean, "train_ap_se": train_se,
                    "valid_ap_mean": valid_mean, "valid_ap_se": valid_se})
    return pd.DataFrame(out, columns=["n_trees", "train_ap_mean", "train_ap_se", "valid_ap_mean",
                                      "valid_ap_se"])


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

DEFAULT_CONFIG = CONFIGS / "gradient_boosting.yaml"
DEFAULT_OUTPUT = RESULTS / "gradient_boosting"
CHECKPOINT_DIR = ROOT / "checkpoints" / "gradient_boosting"


def _freeze_command(config_path: Path, output_dir: Path) -> None:
    cfg = load_config(config_path)
    X, y, folds = load_train(cfg)
    outcome = run_cv(cfg, config_path, X, y, folds, output_dir)
    if outcome.status != "done":
        sys.exit(f"cv is not finished (status {outcome.status}): commit new rounds and rerun cv first")
    oof = out_of_fold_proba(cfg, outcome.selected_params, X, y, folds["variant_fold"])
    threshold = f1_max_threshold(np.asarray(y), oof)
    summary = pd.read_csv(Path(output_dir) / "cv_summary.csv")
    row = summary[(summary["config_id"] == outcome.selected_id) & (summary["scheme"] == "variant")].iloc[0]
    freeze(cfg, config_path, outcome.selected_id, outcome.selected_params,
           row["valid_ap_mean"], row["valid_ap_se"], threshold)
    print(f"Frozen {outcome.selected_id}: threshold={threshold:.6f}, "
          f"CV AP={row['valid_ap_mean']:.6f} +/- {row['valid_ap_se']:.6f}")
    print("Next: commit the config, then record the config, threshold, CV AP +/- SE and the freeze "
          "commit in .knowledge/gradient_boosting.md")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="LightGBM tuning on ClinVar Conflicting")
    sub = parser.add_subparsers(dest="command", required=True)
    helps = {"cv": "run the resumable round-by-round CV",
             "freeze": "pick the threshold from out-of-fold predictions and write final",
             "report": "run the report-only variants at the frozen params",
             "test": "refit on all train rows and score the test set once"}
    for name, text in helps.items():
        command = sub.add_parser(name, help=text)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    if args.command in ("cv", "freeze") and config_path == DEFAULT_CONFIG.resolve() \
            and _config_is_uncommitted(config_path):
        sys.exit(f"{config_path} has uncommitted changes: commit the config before running {args.command}")
    if args.command == "freeze":
        _freeze_command(config_path, args.output_dir)
        return
    cfg = load_config(config_path)
    if args.command == "report":
        X, y, folds = load_train(cfg)
        run_report_only(cfg, config_path, X, y, folds, args.output_dir)
    elif args.command == "test":
        print(final_fit_and_test(cfg, config_path, args.output_dir, CHECKPOINT_DIR))
    else:
        X, y, folds = load_train(cfg)
        outcome = run_cv(cfg, config_path, X, y, folds, args.output_dir)
        print(outcome)
        if outcome.status == "needs_commit":
            print("New rounds written to the config, commit it and rerun: " + ", ".join(outcome.new_rounds))
            sys.exit(3)


if __name__ == "__main__":
    main()
