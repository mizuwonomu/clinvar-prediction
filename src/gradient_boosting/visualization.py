"""Shared figure tables and every plotting function of the LightGBM module.

Shared tables:
- `cv_summary.csv` comes from `metrics.summarize`; selection (`src.gradient_boosting.evaluate`) and the variant/gene
  figure read the same table.
- `validation_curve_table` and `tree_curve_table` are defined here and feed the validation-curve and
  tree-curve figures (and nothing else); `plot_all_validation_curves` redraws every validation curve and
  the learning-rate comparison as panels of one figure from the same tables.
- `threshold_metric_table` (out-of-fold vs test metrics) feeds the grouped-bar figure only.

This is the only module that draws. Each plot function takes the config and/or the logged results
plus `figures_dir`, saves one PNG per figure and returns the matplotlib figure(s). It never fits a
model and has no hyperparameter literals: tree counts, the tolerance floor and round names come
from the config and the logs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.gradient_boosting import evaluate
from src.gradient_boosting import model as gb
from src.gradient_boosting import metrics


def validation_curve_table(folds: pd.DataFrame, rounds: list[str], param: str) -> pd.DataFrame:
    """Train/valid AP (mean, SE over fold rows) per value of `param`, variant scheme, given rounds."""
    rows = folds[(folds["scheme"] == "variant") & folds["round"].isin(rounds)].copy()
    rows["value"] = [json.loads(text)[param] for text in rows["params"]]
    if (rows.groupby("value")["config_id"].nunique() > 1).any():
        raise ValueError(f"more than one config_id shares a {param} value: filter the other parameters first")
    out = []
    for value, group in rows.groupby("value", sort=True):
        train_mean, train_se = metrics.mean_se(group["train_ap"])
        valid_mean, valid_se = metrics.mean_se(group["valid_ap"])
        out.append({"value": value, "train_ap_mean": train_mean, "train_ap_se": train_se,
                    "valid_ap_mean": valid_mean, "valid_ap_se": valid_se, "gap_mean": group["gap"].mean()})
    return pd.DataFrame(out, columns=["value", "train_ap_mean", "train_ap_se", "valid_ap_mean",
                                      "valid_ap_se", "gap_mean"])


def tree_curve_table(curves: pd.DataFrame, config_id: str, scheme: str = "variant") -> pd.DataFrame:
    """Train/valid AP (mean, SE over folds) at each logged tree count of one config."""
    rows = curves[(curves["config_id"] == config_id) & (curves["scheme"] == scheme)]
    out = []
    for n_trees, group in rows.groupby("n_trees", sort=True):
        train_mean, train_se = metrics.mean_se(group["train_ap"])
        valid_mean, valid_se = metrics.mean_se(group["valid_ap"])
        out.append({"n_trees": n_trees, "train_ap_mean": train_mean, "train_ap_se": train_se,
                    "valid_ap_mean": valid_mean, "valid_ap_se": valid_se})
    return pd.DataFrame(out, columns=["n_trees", "train_ap_mean", "train_ap_se", "valid_ap_mean",
                                      "valid_ap_se"])


def tuned_params(params_json: str) -> dict:
    """The tuned parameters of a logged `params` JSON string."""
    logged = json.loads(params_json)
    return {key: logged[key] for key in gb.TUNED_KEYS}


def round_group(cfg: dict, variant_rows: pd.DataFrame, root_name: str) -> tuple[list[str], pd.DataFrame]:
    """Variant rows of a root round, its extension rounds and the entering config (logged earlier)."""
    group = evaluate.group_rounds(cfg, root_name)
    varied = list(group[0].get("params") or group[0]["relative"])
    names = [r["name"] for r in group]
    own = variant_rows[variant_rows["round"].isin(names)]

    def context(text):
        """Các tham số không được tune trong nhóm, dùng để lấy thêm những dòng cùng bối cảnh
        (vd cấu hình vào nhóm, đã chấm ở round trước)."""
        return json.dumps({k: v for k, v in tuned_params(text).items() if k not in varied}, sort_keys=True)

    contexts = {context(text) for text in own["params"]}
    return varied, variant_rows[[context(text) in contexts for text in variant_rows["params"]]]


def selected_config_id(cfg: dict, folds: pd.DataFrame | None, baseline_id: str) -> str:
    """Frozen `final` config if any, else the gene-diagnostic config other than the baseline, else the baseline."""
    if cfg["final"] is not None:
        return cfg["final"]["config_id"]
    if folds is not None:
        gene_ids = set(folds.loc[folds["scheme"] == "gene", "config_id"]) - {baseline_id}
        if gene_ids:
            return sorted(gene_ids)[0]
    return baseline_id


def selected_settings(cfg: dict, folds: pd.DataFrame | None, selected_id: str) -> tuple[dict | None, int]:
    """Tuned params of the selected config (None when unknown) and its number of trees."""
    params = None
    if folds is not None and (folds["config_id"] == selected_id).any():
        params = tuned_params(folds.loc[folds["config_id"] == selected_id, "params"].iloc[0])
    elif cfg["final"] is not None:
        params = cfg["final"]["params"]
    return params, params["n_estimators"] if params else cfg["baseline"]["n_estimators"]


def _save(fig, figures_dir: Path, name: str):
    """Lưu hình thành PNG 150 dpi trong `figures_dir` (tạo thư mục nếu chưa có) và trả lại hình."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures_dir / name, dpi=150)
    return fig


def _validation_tables(cfg: dict, folds: pd.DataFrame, selected_params: dict | None):
    """Yield (round name, varied parameter, curve table) for every parameter of every root round.

    Parameters of the round other than the plotted one stay at the selected config's value (if the
    round has it), else at the most frequent value.
    """
    variant = folds[folds["scheme"] == "variant"]
    for rnd in [r for r in cfg["rounds"] if "extends" not in r]:
        if variant[variant["round"] == rnd["name"]].empty:
            print(f"chưa có dòng log cho vòng {rnd['name']}")
            continue
        varied, subset = round_group(cfg, variant, rnd["name"])
        round_names = list(subset["round"].unique())
        for param in varied:
            frame = subset.copy()
            values = [json.loads(text) for text in frame["params"]]
            keep = pd.Series(True, index=frame.index)
            for other in varied:
                if other == param:
                    continue
                column = pd.Series([v[other] for v in values], index=frame.index)
                target = selected_params[other] if selected_params and (column == selected_params[other]).any() \
                    else column.mode().iloc[0]
                keep &= column == target
            yield rnd["name"], param, validation_curve_table(frame[keep], round_names, param)


def _draw_validation_curve(ax, table: pd.DataFrame, param: str, title: str, selected_value=None):
    """Train/valid AP (mean +- SE) against the values of `param`; dashed line at the selected value."""
    categorical = table["value"].map(lambda v: isinstance(v, str)).any()
    x = np.arange(len(table)) if categorical else table["value"]
    for col, label in (("train_ap", "train"), ("valid_ap", "valid")):
        ax.errorbar(x, table[f"{col}_mean"], yerr=table[f"{col}_se"], marker="o", capsize=3, label=label)
    if categorical:
        ax.set_xticks(x, table["value"].astype(str))
    if selected_value is not None and (table["value"] == selected_value).any():
        position = int(np.flatnonzero(table["value"] == selected_value)[0]) if categorical else selected_value
        ax.axvline(position, color="k", linestyle="--", linewidth=0.8, label="đã chọn")
    ax.set_xlabel(param)
    ax.set_ylabel("AP")
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_validation_curves(cfg: dict, folds: pd.DataFrame, selected_params: dict | None,
                           figures_dir: Path) -> list:
    """Train/valid AP per value of each parameter varied in each root round."""
    figures = []
    for round_name, param, table in _validation_tables(cfg, folds, selected_params):
        print(f"vòng {round_name} - {param}")
        print(table.to_string())
        fig, ax = plt.subplots(figsize=(6, 4))
        _draw_validation_curve(ax, table, param, f"vòng {round_name}")
        figures.append(_save(fig, figures_dir, f"validation_curve_{round_name}_{param}.png"))
    return figures


def plot_all_validation_curves(cfg: dict, folds: pd.DataFrame, report_curves: pd.DataFrame | None,
                               selected_params: dict | None, chosen_trees: int, figures_dir: Path,
                               columns: int = 3):
    """One figure: a panel per validation curve of `plot_validation_curves` (dashed line = selected
    value) plus a last panel with the learning-rate comparison of `plot_learning_rates`."""
    panels = list(_validation_tables(cfg, folds, selected_params))
    n_panels = len(panels) + (report_curves is not None)
    rows = -(-n_panels // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.5 * columns, 4 * rows), squeeze=False)
    flat = list(axes.ravel())
    for ax, (round_name, param, table) in zip(flat, panels):
        chosen = selected_params.get(param) if selected_params else None
        _draw_validation_curve(ax, table, param, f"vòng {round_name} - {param}", chosen)
    if report_curves is not None:
        ax = flat[len(panels)]
        _draw_learning_rates(ax, report_curves)
        ax.axvline(chosen_trees, color="k", linestyle="--", linewidth=0.8, label="số cây đã chọn")
        ax.set_title("so sánh learning rate (report-only)")
        ax.legend(fontsize=8)
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return _save(fig, figures_dir, "validation_curves_all.png")


def plot_tree_curves(cfg: dict, curves: pd.DataFrame, baseline_id: str, selected_id: str,
                     chosen_trees: int, figures_dir: Path):
    """Baseline and selected config: train/valid AP by tree count, tolerance band, chosen count."""
    floor = cfg["selection"]["tolerance_floor"]
    ids = [(baseline_id, "baseline")]
    if selected_id != baseline_id:
        ids.append((selected_id, "được chọn"))
    fig, axes = plt.subplots(1, len(ids), figsize=(6 * len(ids), 4), squeeze=False, sharey=True)
    for ax, (cid, label) in zip(axes[0], ids):
        table = tree_curve_table(curves, cid)
        if table.empty:
            print(f"không có đường cong cho {label}")
            continue
        for col, name in (("train_ap", "train"), ("valid_ap", "valid")):
            ax.plot(table["n_trees"], table[f"{col}_mean"], label=name)
            ax.fill_between(table["n_trees"], table[f"{col}_mean"] - table[f"{col}_se"],
                            table[f"{col}_mean"] + table[f"{col}_se"], alpha=0.2)
        best = table.loc[table["valid_ap_mean"].idxmax()]
        tol = max(best["valid_ap_se"], floor)
        ax.axhspan(best["valid_ap_mean"] - tol, best["valid_ap_mean"], color="gray", alpha=0.2,
                   label="tốt nhất - dung sai")
        if cid == selected_id:
            ax.axvline(chosen_trees, color="k", linestyle="--", label="số cây đã chọn")
        ax.set_title(label)
        ax.set_xlabel("số cây")
        ax.set_ylabel("AP")
        ax.legend()
    return _save(fig, figures_dir, "tree_curves_baseline_selected.png")


def plot_complexity_tree_curves(cfg: dict, folds: pd.DataFrame, curves: pd.DataFrame,
                                chosen_trees: int, figures_dir: Path):
    """Valid AP by tree count for every config of the `complexity` round; None when the round is absent."""
    complexity_rounds = [r["name"] for r in cfg["rounds"] if r["name"] == "complexity"]
    if not complexity_rounds:
        return None
    varied, pool = round_group(cfg, folds[folds["scheme"] == "variant"], complexity_rounds[0])
    # first varied parameter -> colour, second -> line style, so no two configs share a look
    entries = [(tuned_params(group["params"].iloc[0]), cid) for cid, group in pool.groupby("config_id")]
    axis_values = [sorted({params[k] for params, _ in entries}) for k in varied]
    colours = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(axis_values[0])))
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for params, cid in sorted(entries, key=lambda e: tuple(e[0][k] for k in varied)):
        table = tree_curve_table(curves, cid)
        colour = colours[axis_values[0].index(params[varied[0]])]
        style = styles[axis_values[1].index(params[varied[1]]) % len(styles)] if len(varied) > 1 else "-"
        ax.plot(table["n_trees"], table["valid_ap_mean"], color=colour, linestyle=style,
                label=", ".join(f"{k}={params[k]}" for k in varied))
    ax.axvline(chosen_trees, color="k", linestyle="--", linewidth=0.8)
    ax.set_xlabel("số cây")
    ax.set_ylabel("valid AP")
    ax.set_title("vòng complexity (màu: num_leaves, nét: min_child_samples)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, figures_dir, "tree_curves_complexity.png")


def _paired_by_fold(frame: pd.DataFrame, label_a: str, label_b: str, title: str, name: str, figures_dir: Path):
    """Vẽ valid AP của hai biến thể nối theo từng fold (mỗi fold một đường xám) và in bảng số.

    `frame` cần các cột `fold`, `label` (`label_a` hoặc `label_b`) và `valid_ap`."""
    wide = frame.pivot(index="fold", columns="label", values="valid_ap")
    print(title)
    print(wide.to_string())
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, row in wide.iterrows():
        ax.plot([0, 1], [row[label_a], row[label_b]], marker="o", color="gray")
    ax.set_xticks([0, 1], [label_a, label_b])
    ax.set_ylabel("valid AP")
    ax.set_title(title)
    return _save(fig, figures_dir, name)


def plot_preprocessing_pairs_cv(cfg: dict, folds: pd.DataFrame, figures_dir: Path) -> list:
    """Per-fold valid AP of each preprocessing kind, paired by fold, from the `preprocessing` round."""
    pre = folds[(folds["scheme"] == "variant") & (folds["round"] == "preprocessing")]
    if pre.empty:
        print("chưa có dòng log cho vòng preprocessing")
        return []
    kinds = cfg["rounds"][[r["name"] for r in cfg["rounds"]].index("preprocessing")]["params"]["preprocessing"]
    by_id = folds[folds["scheme"] == "variant"].drop_duplicates(["config_id", "fold"])
    rows = []
    for cid, group in pre.groupby("config_id"):
        params = tuned_params(group["params"].iloc[0])
        for kind in kinds:
            other = gb.config_id({**params, "preprocessing": kind})
            part = by_id[by_id["config_id"] == other]
            rows.append(part.assign(label=f"preprocessing={kind}", pair=cid))
    figures = []
    for _, frame in pd.concat(rows).groupby("pair"):
        labels = sorted(frame["label"].unique())
        if len(labels) == 2:
            figures.append(_paired_by_fold(frame, labels[0], labels[1], "vòng preprocessing (CV)",
                                           "preprocessing_pair_cv.png", figures_dir))
    return figures


def plot_preprocessing_pairs_report_only(report: pd.DataFrame, figures_dir: Path):
    """Per-fold valid AP of each preprocessing kind at the frozen config; None unless exactly two kinds."""
    rep = report[report["variant_label"].str.startswith("preprocessing=")].assign(
        label=lambda d: d["variant_label"])
    labels = sorted(rep["label"].unique())
    if len(labels) != 2:
        return None
    return _paired_by_fold(rep, labels[0], labels[1], "report-only tại cấu hình đóng băng",
                           "preprocessing_pair_report_only.png", figures_dir)


def plot_variant_vs_gene(summary: pd.DataFrame, baseline_id: str, selected_id: str, figures_dir: Path):
    """Valid AP mean +- SE of the baseline and the selected config under both fold schemes."""
    wanted = [(baseline_id, "baseline")] + ([(selected_id, "được chọn")] if selected_id != baseline_id else [])
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.35
    for i, scheme in enumerate(["variant", "gene"]):
        means, ses = [], []
        for cid, _ in wanted:
            row = summary[(summary["config_id"] == cid) & (summary["scheme"] == scheme)]
            means.append(row["valid_ap_mean"].iloc[0] if len(row) else np.nan)
            ses.append(row["valid_ap_se"].iloc[0] if len(row) else np.nan)
        ax.bar(np.arange(len(wanted)) + (i - 0.5) * width, means, width, yerr=ses, capsize=3, label=scheme)
    ax.set_xticks(np.arange(len(wanted)), [label for _, label in wanted])
    ax.set_ylabel("valid AP")
    ax.legend()
    print(summary[summary["config_id"].isin([c for c, _ in wanted])][
        ["config_id", "scheme", "valid_ap_mean", "valid_ap_se", "gap_mean"]].to_string())
    return _save(fig, figures_dir, "variant_vs_gene.png")


def _draw_learning_rates(ax, report_curves: pd.DataFrame):
    """Valid AP mean +- SE by tree count for each learning rate of the report-only run."""
    lr = report_curves[report_curves["variant_label"].str.startswith("learning_rate=")]
    for label, group in lr.groupby("variant_label"):
        table = tree_curve_table(group, group["config_id"].iloc[0])
        ax.plot(table["n_trees"], table["valid_ap_mean"], label=label)
        ax.fill_between(table["n_trees"], table["valid_ap_mean"] - table["valid_ap_se"],
                        table["valid_ap_mean"] + table["valid_ap_se"], alpha=0.2)
    ax.set_xlabel("số cây")
    ax.set_ylabel("valid AP")
    ax.legend()


def plot_learning_rates(report_curves: pd.DataFrame, figures_dir: Path):
    """Valid AP mean +- SE by tree count for each learning rate of the report-only run."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _draw_learning_rates(ax, report_curves)
    return _save(fig, figures_dir, "learning_rate_comparison.png")


def _confusion_ax(ax, counts: dict, title: str):
    """Confusion matrix heatmap: counts and share of the true class in each cell."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["dự đoán 0", "dự đoán 1"])
    ax.set_yticks([0, 1], ["thật 0\n(nhất quán)", "thật 1\n(conflicting)"])
    ax.set_title(title)


def _plot_curves_and_confusion(predictions: pd.DataFrame, threshold: float, label: str, title: str,
                               figures_dir: Path, name: str):
    """PR curve (area = AP) and ROC curve (area = ROC-AUC), both shaded, with the frozen F1-max
    threshold marked, and the confusion matrix at that threshold."""
    y, proba = predictions["y"].to_numpy(), predictions["proba"].to_numpy()
    scored = metrics.classification_metrics(y, proba, threshold)
    prevalence = y.mean()
    precision, recall, _ = precision_recall_curve(y, proba)
    fpr, tpr, _ = roc_curve(y, proba)
    fig, (ax_pr, ax_roc, ax_cm) = plt.subplots(1, 3, figsize=(16, 4.8))

    # AP is the step-wise sum of precision over recall increments, so draw and shade steps
    ax_pr.step(recall, precision, where="post", label=f"{label}, AP = {scored['ap']:.4f}")
    ax_pr.fill_between(recall, precision, step="post", alpha=0.25)
    ax_pr.axhline(prevalence, color="grey", linestyle=":", label=f"ngẫu nhiên: AP = π = {prevalence:.4f}")
    ax_pr.scatter([scored["recall"]], [scored["precision"]], color="red", zorder=3,
                  label=f"ngưỡng {threshold:.3f}: P = {scored['precision']:.3f}, R = {scored['recall']:.3f}")
    ax_pr.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title="Precision–Recall")
    ax_pr.legend(loc="upper right")

    point_fpr = scored["fp"] / (scored["fp"] + scored["tn"])
    ax_roc.plot(fpr, tpr, label=f"{label}, ROC-AUC = {scored['roc_auc']:.4f}")
    ax_roc.fill_between(fpr, tpr, alpha=0.25)
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle=":", label="ngẫu nhiên: AUC = 0.5")
    ax_roc.scatter([point_fpr], [scored["recall"]], color="red", zorder=3,
                   label=f"ngưỡng {threshold:.3f}: FPR = {point_fpr:.3f}, TPR = {scored['recall']:.3f}")
    ax_roc.set(xlabel="false positive rate", ylabel="true positive rate (recall)", xlim=(0, 1),
               ylim=(0, 1.02), title="ROC")
    ax_roc.legend(loc="lower right")

    _confusion_ax(ax_cm, scored, f"{title} tại ngưỡng {threshold:.3f}")
    print(pd.Series({**scored, "prevalence": prevalence}).to_string())
    return _save(fig, figures_dir, name)


def plot_oof_curves_and_confusion(oof: pd.DataFrame, threshold: float, figures_dir: Path):
    """Out-of-fold PR, ROC and confusion matrix at the frozen threshold."""
    return _plot_curves_and_confusion(oof, threshold, "OOF", "Out-of-fold", figures_dir,
                                      "oof_pr_roc_confusion.png")


def plot_test_curves_and_confusion(test_predictions: pd.DataFrame, threshold: float, figures_dir: Path):
    """Test PR, ROC and confusion matrix at the frozen threshold, from `test_predictions.csv`."""
    return _plot_curves_and_confusion(test_predictions, threshold, "Test", "Test", figures_dir,
                                      "test_pr_roc_confusion.png")


THRESHOLD_METRICS = ["f1", "accuracy", "ap", "recall", "precision"]


def threshold_metric_table(oof: pd.DataFrame, test_metrics: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Metric x {out-of-fold, test}: OOF scored at `threshold` (AP from the probabilities), test as logged."""
    scored = metrics.classification_metrics(oof["y"].to_numpy(), oof["proba"].to_numpy(), threshold)
    test_row = test_metrics.iloc[0]
    return pd.DataFrame({"out-of-fold": [scored[m] for m in THRESHOLD_METRICS],
                         "test": [float(test_row[m]) for m in THRESHOLD_METRICS]},
                        index=pd.Index(THRESHOLD_METRICS, name="metric"))


def plot_threshold_metrics(oof: pd.DataFrame, test_metrics: pd.DataFrame, threshold: float, figures_dir: Path):
    """Grouped bars of F1, accuracy, AP, recall and precision for out-of-fold and test at the frozen threshold."""
    table = threshold_metric_table(oof, test_metrics, threshold)
    print(table.to_string())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    x = np.arange(len(table))
    for i, group in enumerate(table.columns):
        bars = ax.bar(x + (i - 0.5) * width, table[group], width, label=group)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, [m.upper() if m in ("ap", "f1") else m for m in table.index])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("giá trị")
    ax.set_title(f"Chỉ số tại ngưỡng {threshold:.3f}")
    ax.legend()
    return _save(fig, figures_dir, "threshold_metrics_oof_vs_test.png")
