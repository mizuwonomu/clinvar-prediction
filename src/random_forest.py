"""Contract-compliant Random Forest CV, selection, final fit, and one-time test score."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline

if __package__:
    from .paths import CLINVAR, CONFIGS, FEATURE_RETAINED, RESULTS, ROOT
else:
    from paths import CLINVAR, CONFIGS, FEATURE_RETAINED, RESULTS, ROOT

from study_retained import configuration, read_model_inputs

NAME = "random_forest"
MODEL = "RandomForest"
CONFIG = CONFIGS / f"{NAME}.yaml"
OUTPUT = RESULTS / NAME
CHECKPOINT = ROOT / "checkpoints" / NAME / "rf_model.joblib"
POSITIVE_CLASS = 1
FOLD_COLUMNS = ["model", "config_id", "params", "round", "scheme", "fold", "n_train", "n_valid",
                "positive_valid", "train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc",
                "n_iter", "converged", "max_abs_coef", "oob_ap", "fit_seconds", "git_commit", "seed"]


def load_config(path=None):
    path = Path(path) if path else CONFIG
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if cfg["model"] != MODEL or cfg["input_set"] != "selected":
        raise ValueError("Contract expects RandomForest and input_set=selected")
    budget = 1 + sum(len(rnd["values"]) + sum(map(len, rnd["edge_values"].values()))
                     for rnd in cfg["rounds"])
    if budget > 60:
        raise ValueError("The RF grid and predeclared expansions exceed 60 configurations")
    return cfg


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_pipeline(X, cfg, params):
    selected = read_json(FEATURE_RETAINED / "selected.json")[MODEL]["configuration"]
    lock = read_json(CLINVAR / "feature_study" / "locked.json")
    preprocess, columns = configuration(MODEL, selected, lock)
    if list(X.columns) != columns:
        raise ValueError("Random Forest input columns differ from the selected schema or order")
    return Pipeline([
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(**(cfg["fixed"] | params))),
    ])


def positive_probability(pipe, X):
    column = pipe.classes_.tolist().index(POSITIVE_CLASS)
    return pipe.predict_proba(X)[:, column]


def select_configuration(summary, baseline_id, cfg):
    """Choose simplest eligible candidate in the best-score tolerance band, else baseline."""
    valid = summary.loc[summary["folds"] == 5].copy()
    best = valid["valid_ap_mean"].max()
    best_row = valid.loc[valid.valid_ap_mean.idxmax()]
    tolerance = max(float(best_row.valid_ap_se), float(cfg["selection"]["tolerance_floor"]))
    eligible = valid.loc[valid.valid_ap_mean >= best - tolerance].copy()
    def simplicity_key(row):
        decoded = json.loads(row.params)
        ranks = []
        for key in ("n_estimators", "min_samples_leaf", "max_features", "max_depth"):
            order = cfg["simplicity_order"][key]
            def same(a, b): return a == b
            ranks.append(next((i for i, value in enumerate(order) if same(value, decoded[key])), len(order)))
        return tuple(ranks)
    chosen = min((row for _, row in eligible.iterrows()), key=simplicity_key)
    base = valid.loc[valid.config_id == baseline_id].iloc[0]
    if chosen.config_id != baseline_id:
        cand = folds_for(summary.attrs.get("folds_frame"), chosen.config_id)
        basf = folds_for(summary.attrs.get("folds_frame"), baseline_id)
        wins = int((cand.valid_ap.to_numpy() > basf.valid_ap.to_numpy()).sum())
        gain = float(chosen.valid_ap_mean - base.valid_ap_mean)
        if gain < float(cfg["selection"]["min_gain_over_baseline"]) or wins < int(cfg["selection"]["min_folds_up_vs_baseline"]):
            chosen = base
    return chosen


def folds_for(frame, config_id):
    return frame.loc[frame.config_id == config_id].sort_values("fold")


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_train():
    X = read_model_inputs(FEATURE_RETAINED, MODEL, "train")
    y = load_labels("train", X)
    assignments = pd.read_csv(FEATURE_RETAINED / "fold_assignments.csv", index_col="source_row")
    if len(X) != 52150 or not assignments.index.is_unique or not X.index.difference(assignments.index).empty \
            or len(assignments) != len(X):
        raise ValueError("Expected 52,150 uniquely aligned train rows and fold assignments")
    assignments = assignments.reindex(X.index)
    if not assignments.CLASS.eq(y).all():
        raise ValueError("Train labels differ from the fold manifest")
    if set(assignments.variant_fold) != {1, 2, 3, 4, 5} or not assignments.variant_fold.value_counts().eq(10430).all():
        raise ValueError("Expected five variant folds of 10,430 rows each")
    if set(assignments.gene_fold) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected five gene folds")
    return X, y, assignments


def load_labels(split, X):
    y = pd.read_csv(FEATURE_RETAINED / f"y_{split}.csv", index_col="source_row")["CLASS"]
    if not X.index.is_unique or not y.index.is_unique or len(X) != len(y) or not X.index.difference(y.index).empty:
        raise ValueError(f"{split} X and y do not align one-to-one by source_row")
    if set(y) != {0, 1}:
        raise ValueError(f"{split} CLASS must contain both 0 and 1")
    return y.reindex(X.index).astype(int)


def _id(params):
    return ",".join(f"{k}={json.dumps(v)}" for k, v in params.items())


def _evaluate(X, y, folds, cfg, configs, scheme="variant"):
    split = PredefinedSplit(folds[f"{scheme}_fold"].to_numpy() - 1)
    rows, probabilities, widths = [], {}, {}
    commit = _commit()
    for config_id, params, round_name in configs:
        pred = np.full(len(y), np.nan)
        widths[config_id] = {}
        for fold, (tr, va) in enumerate(split.split(), start=1):
            pipe = build_pipeline(X, cfg, params)
            start = time.perf_counter()
            pipe.fit(X.iloc[tr], y.iloc[tr])
            elapsed = time.perf_counter() - start
            widths[config_id][fold] = pipe.named_steps["model"].n_features_in_
            pva = positive_probability(pipe, X.iloc[va])
            ptr = positive_probability(pipe, X.iloc[tr])
            model = pipe.named_steps["model"]
            aptr = average_precision_score(y.iloc[tr], ptr)
            apva = average_precision_score(y.iloc[va], pva)
            oob = model.oob_decision_function_
            oob_mask = np.isfinite(oob).all(axis=1) & (oob.sum(axis=1) > 0)
            positive = model.classes_.tolist().index(POSITIVE_CLASS)
            oob_ap = (average_precision_score(y.iloc[tr].iloc[oob_mask], oob[oob_mask, positive])
                      if oob_mask.any() else np.nan)
            rows.append(dict(model="RandomForest", config_id=config_id, params=json.dumps(params, sort_keys=True),
                round=round_name, scheme=scheme, fold=fold, n_train=len(tr), n_valid=len(va),
                positive_valid=int(y.iloc[va].sum()), train_ap=aptr, valid_ap=apva, gap=aptr-apva,
                valid_logloss=log_loss(y.iloc[va], pva, labels=[0, 1]), valid_roc_auc=roc_auc_score(y.iloc[va], pva),
                n_iter=np.nan, converged=np.nan, max_abs_coef=np.nan, oob_ap=oob_ap,
                fit_seconds=elapsed, git_commit=commit, seed=cfg["fixed"]["random_state"]))
            pred[va] = pva
        probabilities[config_id] = pred
    frame = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    return frame, probabilities, widths


def _summary(frame):
    metrics = ["train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc", "oob_ap", "fit_seconds"]
    agg = frame.groupby(["model", "config_id", "params", "round", "scheme"], dropna=False)
    out = agg.size().rename("folds").to_frame()
    for metric in metrics:
        out[f"{metric}_mean"] = agg[metric].mean()
        out[f"{metric}_std"] = agg[metric].std(ddof=1)
        out[f"{metric}_se"] = out[f"{metric}_std"] / np.sqrt(out.folds)
    return out.reset_index()


def choose_round(stats, rnd, cfg):
    param = rnd["param"]
    best = stats.loc[stats.valid_ap_mean.idxmax()]
    tolerance = max(float(best.valid_ap_se), cfg["selection"]["tolerance_floor"])
    eligible = stats.loc[stats.valid_ap_mean >= best.valid_ap_mean - tolerance]
    candidates = set(eligible.params.map(lambda raw: json.loads(raw)[param]))
    order = cfg["simplicity_order"][param]
    if param == "n_estimators":
        means = dict(zip(stats.params.map(lambda raw: json.loads(raw)[param]), stats.valid_ap_mean))
        counts = sorted(means)
        elbow = next((first for first, second in zip(counts, counts[1:])
                      if means[second] - means[first] < cfg["selection"]["tolerance_floor"]), counts[-1])
        if elbow in candidates:
            return elbow
    return next(value for value in order if value in candidates)


def run_cv(output_dir=None, config_path=None):
    cfg = load_config(config_path)
    X, y, folds = load_train()
    baseline = dict(cfg["baseline"])
    baseline_id = _id(baseline)
    frame, probabilities, widths = _evaluate(X, y, folds, cfg, [(baseline_id, baseline, "baseline")])
    current = dict(baseline)
    current_id = baseline_id
    for rnd in cfg["rounds"]:
        param = rnd["param"]
        def evaluate_values(values, name):
            candidates = []
            for value in values:
                params = current | {param: value}
                candidates.append((f"{_id(params)} [{name}]", params, name))
            rows, scores, encoded_widths = _evaluate(X, y, folds, cfg, candidates)
            probabilities.update(scores)
            widths.update(encoded_widths)
            return rows

        values = list(rnd["values"])
        round_frame = evaluate_values(values, rnd["name"])
        for expansion in (1, 2):
            stats = _summary(round_frame)
            best = json.loads(stats.loc[stats.valid_ap_mean.idxmax(), "params"])[param]
            edge = "lower" if best == values[0] else "upper" if best == values[-1] else None
            if edge is None or not rnd["edge_values"][edge]:
                break
            available = [value for value in rnd["edge_values"][edge] if value not in values]
            if not available:
                break
            value = available[0]
            values.insert(0, value) if edge == "lower" else values.append(value)
            extra = evaluate_values([value], f"{rnd['name']}_expand_{edge}_{expansion}")
            round_frame = pd.concat([round_frame, extra], ignore_index=True)
            print(f"{rnd['name']} {edge} expansion: {value}", flush=True)
        frame = pd.concat([frame, round_frame], ignore_index=True)
        chosen = choose_round(_summary(round_frame), rnd, cfg)
        current[param] = chosen
        current_id = round_frame.loc[round_frame.params.map(lambda raw: json.loads(raw)[param] == chosen),
                                     "config_id"].iat[0]
        print(f"{rnd['name']}: {chosen}", flush=True)

    variant = _summary(frame)
    baseline_ap = folds_for(frame, baseline_id).valid_ap.to_numpy()
    variant["folds_up_vs_baseline"] = variant.config_id.map(
        lambda cid: int((folds_for(frame, cid).valid_ap.to_numpy() > baseline_ap).sum()))
    selected = variant.loc[variant.config_id == current_id].iloc[0]
    baseline_mean = baseline_ap.mean()
    if (selected.valid_ap_mean - baseline_mean < cfg["selection"]["min_gain_over_baseline"]
            or selected.folds_up_vs_baseline < cfg["selection"]["min_folds_up_vs_baseline"]):
        selected = variant.loc[variant.config_id == baseline_id].iloc[0]
    params = json.loads(selected.params)
    diagnostics = [(baseline_id, baseline, "baseline")]
    if selected.config_id != baseline_id:
        diagnostics.append((selected.config_id, params, selected["round"]))
    gene_frame, _, _ = _evaluate(X, y, folds, cfg, diagnostics, scheme="gene")
    gene = _summary(gene_frame)
    gene_baseline_ap = folds_for(gene_frame, baseline_id).valid_ap.to_numpy()
    gene["folds_up_vs_baseline"] = gene.config_id.map(
        lambda cid: int((folds_for(gene_frame, cid).valid_ap.to_numpy() > gene_baseline_ap).sum()))

    out = Path(output_dir) if output_dir else OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([frame, gene_frame], ignore_index=True).to_csv(out / "cv_folds.csv", index=False)
    pd.concat([variant, gene], ignore_index=True).to_csv(out / "cv_summary.csv", index=False)
    return cfg, X, y, folds, selected, probabilities[selected.config_id], widths[selected.config_id], out


def choose_threshold(y, oof):
    if not np.isfinite(oof).all():
        raise ValueError("The OOF prediction vector is incomplete")
    precision, recall, thresholds = precision_recall_curve(y, oof, pos_label=POSITIVE_CLASS)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[f1.argmax()])


def count_labels(y):
    return {"rows": len(y), "negative": int(y.eq(0).sum()), "positive": int(y.eq(POSITIVE_CLASS).sum())}


def read_group_keys(split, index):
    ids = pd.read_csv(FEATURE_RETAINED / f"ids_{split}.csv", index_col="source_row", usecols=["source_row", "variant_id"])
    genes = pd.read_csv(FEATURE_RETAINED / f"clean_{split}.csv", index_col="source_row", usecols=["source_row", "SYMBOL"],
                        keep_default_na=False, na_values=[""]).SYMBOL
    variants = ids.variant_id.loc[index]
    genes = genes.loc[index].replace("__MISSING__", np.nan)
    return variants, genes


def audit_folds(X, y, folds):
    variants, genes = read_group_keys("train", X.index)
    gene_groups = genes.fillna("unknown:" + variants)
    stats = {}
    for scheme in ("variant", "gene"):
        splitter = PredefinedSplit(folds[f"{scheme}_fold"].to_numpy() - 1)
        stats[scheme] = []
        for fold, (train, valid) in enumerate(splitter.split(), start=1):
            shared_variants = len(set(variants.iloc[train]) & set(variants.iloc[valid]))
            shared_genes = len(set(gene_groups.iloc[train]) & set(gene_groups.iloc[valid]))
            if shared_variants or (scheme == "gene" and shared_genes):
                raise ValueError(f"Group overlap violates {scheme} fold {fold}")
            stats[scheme].append({"fold": fold, "train": count_labels(y.iloc[train]),
                                  "validation": count_labels(y.iloc[valid]),
                                  "shared_variants": shared_variants, "shared_gene_groups": shared_genes})
    return stats


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def data_hashes():
    files = [
        CLINVAR / "source" / "clinvar_conflicting.csv",
        CLINVAR / "feature_study" / "locked.json",
        FEATURE_RETAINED / MODEL / "input_columns.json",
        FEATURE_RETAINED / MODEL / "feature_names.json",
        *(FEATURE_RETAINED / name for name in ("fold_assignments.csv", "selected.json", "column_dictionary.csv",
                                               "clean_train.csv", "clean_test.csv", "y_train.csv", "y_test.csv",
                                               "ids_train.csv", "ids_test.csv")),
    ]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def classification_metrics(y, p, threshold):
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, predicted), precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted, zero_division=0), f1=f1_score(y, predicted, zero_division=0),
                ap=average_precision_score(y, p), roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, p, labels=[0, 1]),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def validate(output_dir, config_path):
    cfg, X, y, folds, selected, oof, widths, out = run_cv(output_dir, config_path)
    threshold = choose_threshold(y, oof)
    cfg["final"] = {"params": json.loads(selected.params), "threshold": threshold,
                    "selection_config_id": selected.config_id, "cv_ap": float(selected.valid_ap_mean),
                    "cv_ap_se": float(selected.valid_ap_se)}
    (out / "candidate.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    manifest = {
        "validation_commit": _commit(),
        "files_sha256": data_hashes(),
        "config_sha256": sha256(out / "candidate.yaml"),
        "experiment_sha256": {path: sha256(ROOT / path) for path in ("src/random_forest.py", "uv.lock",
                              "clinvar/study_retained.py", "clinvar/feature_study.py", "clinvar/preprocess.py",
                              "clinvar/consequence_encoder.py", "clinvar/retained_features.py")},
        "selection_split": "PredefinedSplit(variant_fold - 1)",
        "diagnostic_split": "PredefinedSplit(gene_fold - 1)",
        "positive_class": POSITIVE_CLASS, "decision": "p >= threshold",
        "input_columns": X.columns.tolist(),
        "expected_full_train_schema": read_json(FEATURE_RETAINED / MODEL / "feature_names.json"),
        "selected_variant_fold_widths": widths,
        "train": count_labels(y), "missing_train": X.isna().sum().to_dict(),
        "fold_audit": audit_folds(X, y, folds),
        "oof": classification_metrics(y, oof, threshold),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    write_json(out / "freeze_manifest.json", manifest)
    print(f"Candidate: {selected.config_id}, CV AP {selected.valid_ap_mean:.6f}, threshold {threshold:.9f}")


def assert_committed(path):
    relative = path.resolve().relative_to(ROOT)
    committed = subprocess.check_output(["git", "show", f"HEAD:{relative.as_posix()}"], cwd=ROOT)
    if path.read_bytes() != committed:
        raise ValueError(f"Commit the frozen file before scoring: {relative}")


def score(output_dir, config_path, manifest_path, checkpoint):
    config_path = Path(config_path) if config_path else CONFIG
    manifest_path = Path(manifest_path) if manifest_path else OUTPUT / "freeze_manifest.json"
    for path in (config_path, manifest_path):
        assert_committed(path)
    cfg, manifest = load_config(config_path), read_json(manifest_path)
    if not cfg["final"] or sha256(config_path) != manifest["config_sha256"] or data_hashes() != manifest["files_sha256"]:
        raise ValueError("Frozen configuration or dataset differs from the validation manifest")
    if any(sha256(ROOT / path) != expected for path, expected in manifest["experiment_sha256"].items()):
        raise ValueError("Experiment code or environment lock differs from the validation manifest")
    if (platform.python_version(), sklearn.__version__) != (manifest["python"], manifest["scikit_learn"]):
        raise ValueError("Use the Python and scikit-learn versions recorded by validation")
    out = Path(output_dir) if output_dir else OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint) if checkpoint else CHECKPOINT
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_train()
    final = cfg["final"]
    model = build_pipeline(X, cfg, final["params"]).fit(X, y)
    names = model.named_steps["preprocess"].get_feature_names_out().tolist()
    if names != manifest["expected_full_train_schema"]:
        raise ValueError("Fitted feature order differs from the frozen full-train schema")
    joblib.dump(model, checkpoint, compress=3)
    reloaded = joblib.load(checkpoint)
    sample = X.iloc[:32]
    pd.testing.assert_index_equal(pd.Index(names), pd.Index(reloaded.named_steps["preprocess"].get_feature_names_out()))
    np.testing.assert_allclose(positive_probability(reloaded, sample), positive_probability(model, sample), rtol=0, atol=1e-12)

    Xt = read_model_inputs(FEATURE_RETAINED, MODEL, "test")
    yt = load_labels("test", Xt)
    if list(Xt.columns) != list(X.columns) or len(Xt) != 13038 or not X.index.intersection(Xt.index).empty:
        raise ValueError("Unexpected holdout size, schema, or overlapping source rows")
    p = positive_probability(reloaded, Xt)
    threshold = final["threshold"]
    metrics = {"model": MODEL, "config_id": final["selection_config_id"],
               "params": json.dumps(final["params"], sort_keys=True), "threshold": threshold,
               "n_test": len(yt), **classification_metrics(yt, p, threshold),
               "git_commit": _commit(), "seed": cfg["fixed"]["random_state"]}
    test_precision, test_recall, _ = precision_recall_curve(yt, p, pos_label=POSITIVE_CLASS)
    fpr, tpr, _ = roc_curve(yt, p, pos_label=POSITIVE_CLASS)
    train_variant, train_gene = read_group_keys("train", X.index)
    test_variant, test_gene = read_group_keys("test", Xt.index)
    write_json(out / "test_audit.json", {
        "test": count_labels(yt), "shared_source_rows": 0,
        "shared_variants": len(set(train_variant) & set(test_variant)),
        "shared_known_genes": len(set(train_gene.dropna()) & set(test_gene.dropna())),
        "missing_test": Xt.isna().sum().to_dict(), "encoded_width": len(names), "classes": model.classes_.tolist(),
        "reload_checked_train_rows": len(sample), "freeze_sha256": sha256(manifest_path),
    })
    np.savez_compressed(out / "test_curves.npz", precision=test_precision, recall=test_recall, fpr=fpr, tpr=tpr)
    pd.DataFrame([metrics]).to_csv(out / "test_metrics.csv", index=False)
    print(f"Holdout replay: AP {metrics['ap']:.6f}, ROC-AUC {metrics['roc_auc']:.6f}, F1 {metrics['f1']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    for name in ("validate", "score"):
        stage = subparsers.add_parser(name)
        stage.add_argument("--config")
        stage.add_argument("--output-dir")
    stage.add_argument("--manifest")
    stage.add_argument("--checkpoint")
    args = parser.parse_args()
    if args.stage == "validate":
        validate(args.output_dir, args.config)
    else:
        score(args.output_dir, args.config, args.manifest, args.checkpoint)


if __name__ == "__main__":
    main()
