"""Build report figures and LaTeX tables from aggregate Random Forest results."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
BLUE, ORANGE, GRAY = "#174d7a", "#b65b0a", "#667786"


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def test_figures(output, curves, test, positive_rate):
    threshold_point = test.fp / (test.tn + test.fp), test.recall
    for name, x, y, xlabel, ylabel, label, point in (
        ("precision_recall", curves["recall"], curves["precision"], "Recall", "Precision", f"AP = {test.ap:.4f}",
         (test.recall, test.precision)),
        ("roc", curves["fpr"], curves["tpr"], "False positive rate", "True positive rate",
         f"ROC-AUC = {test.roc_auc:.4f}", threshold_point),
    ):
        fig, ax = plt.subplots(figsize=(5, 3.8), layout="constrained")
        if name == "precision_recall":
            ax.step(x, y, where="post", color=BLUE, label=label)
            ax.axhline(positive_rate, linestyle="--", color=GRAY, label=f"Positive share = {positive_rate:.3f}")
        else:
            ax.plot(x, y, color=BLUE, label=label)
            ax.plot([0, 1], [0, 1], "--", color=GRAY, label="Random ranking")
        ax.scatter(*point, color=ORANGE, zorder=3, label=f"Frozen threshold = {test.threshold:.3f}")
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=.18)
        save(fig, output, name)

    fig, ax = plt.subplots(figsize=(4.4, 3.8), layout="constrained")
    matrix = np.array([[test.tn, test.fp], [test.fn, test.tp]], dtype=int)
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for (row, col), count in np.ndenumerate(matrix):
        prefix = (("TN", "FP"), ("FN", "TP"))[row][col]
        ax.text(col, row, f"{prefix}\n{count:,}", ha="center", va="center", fontsize=13,
                color="white" if count > matrix.max() / 2 else "#142a3b")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["CLASS 0", "CLASS 1"],
           yticklabels=["CLASS 0", "CLASS 1"], xlabel="Predicted", ylabel="Observed")
    save(fig, output, "confusion_matrix")


def validation_figure(output, summary, config):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.3), layout="constrained")
    for ax, rnd in zip(axes.flat, config["rounds"]):
        param = rnd["param"]
        same_round = summary["round"].eq(rnd["name"]) | summary["round"].str.startswith(rnd["name"] + "_expand_")
        rows = summary.loc[same_round & summary.scheme.eq("variant")].copy()
        rows["value"] = rows.params.map(lambda raw: json.loads(raw)[param])
        if param == "max_features":
            order = config["simplicity_order"][param]
            rows["rank"] = rows.params.map(lambda raw: order.index(json.loads(raw)[param]))
            rows = rows.sort_values("rank")
        else:
            rows = rows.sort_values("value", na_position="last")
        x = np.arange(len(rows))
        ax.errorbar(x, rows.train_ap_mean, yerr=rows.train_ap_se, fmt="o-", color=GRAY, capsize=3, label="Train")
        ax.errorbar(x, rows.valid_ap_mean, yerr=rows.valid_ap_se, fmt="o-", color=BLUE, capsize=3, label="Validation")
        ax.set(xticks=x, xticklabels=[str(value) if pd.notna(value) else "None" for value in rows.value],
               xlabel=param, ylabel="Average Precision")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(alpha=.18)
    axes.flat[0].legend(loc="best")
    save(fig, output, "validation_curves")


def write_tables(path, folds, summary, test, manifest, audit, config):
    final = config["final"]
    chosen = final["selection_config_id"]
    baseline = summary["round"].eq("baseline")
    variant = summary.scheme.eq("variant")
    variant_base = summary.loc[variant & baseline].iloc[0]
    variant_final = summary.loc[variant & summary.config_id.eq(chosen)].iloc[0]
    fields = {
        "TrainCount": manifest["train"]["rows"], "TrainPositive": manifest["train"]["positive"],
        "TrainNegative": manifest["train"]["negative"], "TestCount": audit["test"]["rows"],
        "TestPositive": audit["test"]["positive"], "TestNegative": audit["test"]["negative"],
        "TestVariantsShared": audit["shared_variants"], "TestGenesShared": audit["shared_known_genes"],
        "ValidationCommit": manifest["validation_commit"], "FreezeCommit": test.git_commit,
        "Threshold": f"{test.threshold:.6f}", "BaselineAP": f"{variant_base.valid_ap_mean:.4f}",
        "FinalAP": f"{variant_final.valid_ap_mean:.4f}", "FinalSE": f"{variant_final.valid_ap_se:.4f}",
        "GainAP": f"{variant_final.valid_ap_mean - variant_base.valid_ap_mean:+.4f}",
        "FoldsWon": int(variant_final.folds_up_vs_baseline), "TestAP": f"{test.ap:.4f}",
        "TestAUC": f"{test.roc_auc:.4f}", "TestPrecision": f"{test.precision:.4f}",
        "TestRecall": f"{test.recall:.4f}", "TestFOne": f"{test.f1:.4f}", "OofFOne": f"{manifest['oof']['f1']:.4f}",
        "TreeCount": final["params"]["n_estimators"], "TreeDepth": str(final["params"]["max_depth"]),
        "TreeLeaf": final["params"]["min_samples_leaf"], "TreeFeatures": final["params"]["max_features"],
        "InputWidth": len(manifest["input_columns"]), "EncodedWidth": audit["encoded_width"],
        "FoldWidths": ", ".join(map(str, manifest["selected_variant_fold_widths"].values())),
        "CandidateCount": int(variant.sum()),
    }
    lines = [r"% Generated by build_assets.py from committed result files."]
    lines += [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in fields.items()]
    rows = []
    for scheme in ("variant", "gene"):
        for model, condition in (("Mốc", baseline), ("Khóa", summary.config_id.eq(chosen))):
            row = summary.loc[summary.scheme.eq(scheme) & condition].iloc[0]
            rows.append(f"{scheme} & {model} & {row.train_ap_mean:.4f} & {row.valid_ap_mean:.4f} & "
                        f"{row.valid_ap_se:.4f} & {row.valid_roc_auc_mean:.4f} & "
                        f"{row.valid_logloss_mean:.4f} & {row.oob_ap_mean:.4f}")
    def table(name, rows):
        lines.append(rf"\newcommand{{\{name}}}{{%")
        lines.extend(row + r" \\" for row in rows)
        lines.append("}")
    table("CvRows", rows)

    base = folds.loc[folds.scheme.eq("variant") & folds["round"].eq("baseline")].set_index("fold")
    selected = folds.loc[folds.scheme.eq("variant") & folds.config_id.eq(chosen)].set_index("fold")
    table("FoldRows", [
        f"{fold} & {selected.loc[fold, 'n_valid']} & {selected.loc[fold, 'positive_valid']} & "
        f"{base.loc[fold, 'valid_ap']:.4f} & {selected.loc[fold, 'valid_ap']:.4f}"
        for fold in selected.index.sort_values()
    ])
    table("GeneRows", [
        f"{row['fold']} & {row['train']['rows']} & {row['validation']['rows']} & {row['validation']['positive']}"
        for row in manifest["fold_audit"]["gene"]
    ])
    table("TestRows", [
        f"{title} & {value:.4f}" for title, value in (
            ("Average Precision", test.ap), ("ROC-AUC", test.roc_auc), ("Log loss", test.log_loss),
            ("Accuracy", test.accuracy), ("Precision", test.precision), ("Recall", test.recall), ("F1", test.f1),
        )
    ])
    lines.append(rf"\newcommand{{\ConfusionCounts}}{{{int(test.tn)}, {int(test.fp)}, {int(test.fn)}, {int(test.tp)}}}")
    lines.append(rf"\newcommand{{\SourceHash}}{{{manifest['files_sha256']['clinvar/source/clinvar_conflicting.csv']}}}")
    lines.append(rf"\newcommand{{\FoldHash}}{{{manifest['files_sha256']['clinvar/feature_retained/fold_assignments.csv']}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "random_forest")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "random_forest.yaml")
    parser.add_argument("--output", type=Path, default=REPORT / "assets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    folds = pd.read_csv(args.results / "cv_folds.csv")
    summary = pd.read_csv(args.results / "cv_summary.csv")
    test = pd.read_csv(args.results / "test_metrics.csv").iloc[0]
    manifest = json.loads((args.results / "freeze_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((args.results / "test_audit.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    with np.load(args.results / "test_curves.npz") as curves:
        test_figures(args.output, curves, test, audit["test"]["positive"] / audit["test"]["rows"])
    validation_figure(args.output, summary, config)
    write_tables(args.output / "metrics.tex", folds, summary, test, manifest, audit, config)


if __name__ == "__main__":
    main()
