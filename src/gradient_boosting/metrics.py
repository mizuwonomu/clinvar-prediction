"""Evaluation metrics and selection rules for the LightGBM module (no fitting, no I/O).

Shared tables: `summarize` builds the per-config summary (cv_summary) from the fold log. The
tolerance rule in `src.gradient_boosting.evaluate` selects from it and `src.gradient_boosting.visualization` draws from it, so both
read the same numbers.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

SUMMARY_METRICS = ["train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc", "fit_seconds"]


def average_precision(y, proba) -> float:
    """AP cho lớp `CLASS = 1`, metric dùng để chọn cấu hình theo contract."""
    return average_precision_score(y, proba)


def fold_scores(y_tr, p_tr, y_va, p_va) -> dict:
    """Scores of one fold: AP on train and valid, log loss and ROC AUC on valid."""
    return {"train_ap": average_precision_score(y_tr, p_tr),
            "valid_ap": average_precision_score(y_va, p_va),
            "valid_logloss": log_loss(y_va, p_va),
            "valid_roc_auc": roc_auc_score(y_va, p_va)}


def classification_metrics(y, proba, threshold: float) -> dict:
    """Threshold metrics, ranking metrics and the confusion matrix of one prediction set."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "ap": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba),
            "log_loss": log_loss(y, proba), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "tp": int(tp)}


def mean_se(values) -> tuple[float, float]:
    """Mean and standard error (std with ddof=1 over sqrt(n))."""
    values = pd.Series(values)
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def summarize(folds: pd.DataFrame, baseline_id: str) -> pd.DataFrame:
    """One row per (config_id, scheme): mean/std/SE per metric and folds won against the baseline."""
    rows = []
    for (cid, scheme), group in folds.groupby(["config_id", "scheme"], sort=True):
        n = len(group)
        row = {"model": group["model"].iloc[0], "config_id": cid, "params": group["params"].iloc[0],
               "round": group["round"].iloc[0], "scheme": scheme, "folds": n}
        for metric in SUMMARY_METRICS:
            mean, se = mean_se(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = group[metric].std(ddof=1)
            row[f"{metric}_se"] = se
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


def f1_max_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """First threshold reaching the highest F1 on the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[int(np.argmax(f1))])
