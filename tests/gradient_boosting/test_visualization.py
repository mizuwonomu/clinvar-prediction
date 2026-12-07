import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

from src.gradient_boosting import model as gb
from . import support

with warnings.catch_warnings():
    # matplotlib's font parser calls a pyparsing name that pyparsing deprecated; not our code
    warnings.filterwarnings("ignore", message=".*deprecated - use.*", category=DeprecationWarning)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.gradient_boosting import visualization as viz


class NotebookTableTests(unittest.TestCase):
    @staticmethod
    def fold_rows(leaves, valid_aps, train_aps, rnd="complexity", scheme="variant"):
        return [{"config_id": f"cfg{leaves}", "params": json.dumps({"num_leaves": leaves}),
                 "round": rnd, "scheme": scheme, "fold": i + 1, "train_ap": t, "valid_ap": v,
                 "gap": t - v}
                for i, (v, t) in enumerate(zip(valid_aps, train_aps))]

    def test_tree_curve_table_hand_values(self):
        # n_trees 50: valid_ap [0.4, 0.6] -> mean 0.5, std(ddof=1) = 0.1414, se = 0.1414 / sqrt(2) = 0.1
        rows = []
        for fold, (tr50, va50, tr10, va10) in enumerate([(0.9, 0.4, 0.7, 0.3), (0.7, 0.6, 0.5, 0.3)], 1):
            rows += [{"config_id": "a", "scheme": "variant", "fold": fold, "n_trees": 50,
                      "train_ap": tr50, "valid_ap": va50},
                     {"config_id": "a", "scheme": "variant", "fold": fold, "n_trees": 10,
                      "train_ap": tr10, "valid_ap": va10},
                     {"config_id": "b", "scheme": "variant", "fold": fold, "n_trees": 50,
                      "train_ap": 0.0, "valid_ap": 0.0},
                     {"config_id": "a", "scheme": "gene", "fold": fold, "n_trees": 50,
                      "train_ap": 0.0, "valid_ap": 0.0}]
        table = viz.tree_curve_table(pd.DataFrame(rows), "a")
        self.assertEqual(table.columns.tolist(),
                         ["n_trees", "train_ap_mean", "train_ap_se", "valid_ap_mean", "valid_ap_se"])
        self.assertEqual(table["n_trees"].tolist(), [10, 50])
        last = table.iloc[1]
        self.assertAlmostEqual(last["valid_ap_mean"], 0.5)
        self.assertAlmostEqual(last["valid_ap_se"], 0.1)
        self.assertAlmostEqual(last["train_ap_mean"], 0.8)
        self.assertAlmostEqual(last["train_ap_se"], 0.1)
        self.assertAlmostEqual(table.iloc[0]["valid_ap_se"], 0.0)

    def test_validation_curve_table_orders_values(self):
        rows = (self.fold_rows(63, [0.50, 0.54], [0.9, 0.9]) + self.fold_rows(15, [0.30, 0.34], [0.5, 0.5])
                + self.fold_rows(31, [0.40, 0.44], [0.7, 0.7])
                + self.fold_rows(99, [0.99, 0.99], [1.0, 1.0], rnd="other")
                + self.fold_rows(7, [0.99, 0.99], [1.0, 1.0], scheme="gene"))
        table = viz.validation_curve_table(pd.DataFrame(rows), ["complexity"], "num_leaves")
        self.assertEqual(table.columns.tolist(), ["value", "train_ap_mean", "train_ap_se",
                                                  "valid_ap_mean", "valid_ap_se", "gap_mean"])
        self.assertEqual(table["value"].tolist(), [15, 31, 63])
        np.testing.assert_allclose(table["valid_ap_mean"], [0.32, 0.42, 0.52])
        # std of (0.30, 0.34) with ddof=1 is 0.0282843; / sqrt(2) = 0.02
        np.testing.assert_allclose(table["valid_ap_se"], [0.02, 0.02, 0.02])
        np.testing.assert_allclose(table["gap_mean"], [0.18, 0.28, 0.38])

    def test_validation_curve_table_rejects_mixed_configs_per_value(self):
        mixed = pd.DataFrame(self.fold_rows(15, [0.3, 0.4], [0.5, 0.5]) +
                             [{**row, "config_id": "other"} for row in self.fold_rows(15, [0.5, 0.6], [0.7, 0.7])])
        with self.assertRaisesRegex(ValueError, "more than one config_id"):
            viz.validation_curve_table(mixed, ["complexity"], "num_leaves")


class PlotSmokeTests(unittest.TestCase):
    """Every plot function runs on small synthetic logs and writes its PNG."""

    def setUp(self):
        self.addCleanup(plt.close, "all")
        self.cfg = gb.load_config(support.FIXTURE)
        self.base = self.cfg["baseline"]

    def fold_frames(self):
        folds, curves, summary = [], [], []

        def add(params, rnd, scheme="variant"):
            cid = gb.config_id(params)
            logged = json.dumps({**self.cfg["fixed"], **params})
            for fold in (1, 2):
                valid = 0.30 + 0.01 * params["num_leaves"] / 31 + 0.01 * fold + (params["preprocessing"] == "B") * 0.02
                folds.append({"config_id": cid, "params": logged, "round": rnd, "scheme": scheme,
                              "fold": fold, "train_ap": valid + 0.2, "valid_ap": valid, "gap": 0.2})
                for n_trees in (50, 100):
                    curves.append({"config_id": cid, "scheme": scheme, "fold": fold, "n_trees": n_trees,
                                   "train_ap": valid + 0.2, "valid_ap": valid - 0.001 * (100 - n_trees)})
            summary.append({"config_id": cid, "scheme": scheme, "valid_ap_mean": 0.3, "valid_ap_se": 0.01,
                            "gap_mean": 0.2})
            return cid

        add({**self.base, "n_estimators": 50}, "n_estimators")
        add(self.base, "n_estimators")
        add({**self.base, "preprocessing": "B"}, "preprocessing")
        for leaves in (15, 31):
            for child in (20, 50):
                add({**self.base, "num_leaves": leaves, "min_child_samples": child}, "complexity")
        selected = {**self.base, "num_leaves": 15, "min_child_samples": 50}
        add(self.base, "gene_diagnostic", "gene")
        add(selected, "gene_diagnostic", "gene")
        return pd.DataFrame(folds), pd.DataFrame(curves), pd.DataFrame(summary), selected

    def test_every_plot_function_writes_its_png(self):
        folds, curves, summary, selected = self.fold_frames()
        baseline_id, selected_id = gb.config_id(self.base), gb.config_id(selected)
        self.assertEqual(viz.selected_config_id(self.cfg, folds, baseline_id), selected_id)
        params, chosen_trees = viz.selected_settings(self.cfg, folds, selected_id)
        self.assertEqual(chosen_trees, self.base["n_estimators"])

        report = pd.DataFrame([{"variant_label": f"preprocessing={kind}", "fold": fold,
                                "valid_ap": 0.3 + 0.01 * fold + 0.02 * (kind == "B")}
                               for kind in ("A", "B") for fold in (1, 2)])
        report_curves = pd.DataFrame([{"variant_label": f"learning_rate={rate}", "config_id": "c",
                                       "scheme": "variant", "fold": fold, "n_trees": n_trees,
                                       "train_ap": 0.5, "valid_ap": 0.3 + 0.001 * n_trees * rate}
                                      for rate in (0.1, 0.02) for fold in (1, 2) for n_trees in (50, 100)])
        # the plot functions print the tables they draw; keep the test output clean
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "figures"
            viz.plot_validation_curves(self.cfg, folds, params, out)
            viz.plot_tree_curves(self.cfg, curves, baseline_id, selected_id, chosen_trees, out)
            viz.plot_complexity_tree_curves(self.cfg, folds, curves, chosen_trees, out)
            viz.plot_preprocessing_pairs_cv(self.cfg, folds, out)
            viz.plot_preprocessing_pairs_report_only(report, out)
            viz.plot_variant_vs_gene(summary, baseline_id, selected_id, out)
            viz.plot_learning_rates(report_curves, out)
            self.assertEqual(sorted(path.name for path in out.glob("*.png")), [
                "learning_rate_comparison.png", "preprocessing_pair_cv.png",
                "preprocessing_pair_report_only.png", "tree_curves_baseline_selected.png",
                "tree_curves_complexity.png", "validation_curve_complexity_min_child_samples.png",
                "validation_curve_complexity_num_leaves.png",
                "validation_curve_n_estimators_n_estimators.png",
                "validation_curve_preprocessing_preprocessing.png", "variant_vs_gene.png"])


    def test_pr_roc_and_confusion_plots_write_their_pngs(self):
        oof = pd.DataFrame({"y": [0, 0, 1, 1, 0, 1], "proba": [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]})
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "figures"
            viz.plot_oof_curves_and_confusion(oof, 0.35, out)
            fig = viz.plot_test_curves_and_confusion(oof, 0.35, out)
            self.assertEqual(sorted(path.name for path in out.glob("*.png")),
                             ["oof_pr_roc_confusion.png", "test_pr_roc_confusion.png"])
        # ranking 0.9(1), 0.8(1), 0.4(0), 0.35(1): AP = (1 + 1 + 3/4) / 3; ROC-AUC = 8/9 (one swapped pair)
        # threshold 0.35 -> tp 3, fp 1, fn 0, tn 2
        ax_pr, ax_roc, ax_cm = fig.axes
        self.assertIn(f"Test, AP = {(1 + 1 + 3 / 4) / 3:.4f}", ax_pr.get_legend_handles_labels()[1])
        self.assertIn(f"Test, ROC-AUC = {8 / 9:.4f}", ax_roc.get_legend_handles_labels()[1])
        self.assertEqual([t.get_text() for t in ax_cm.texts],
                         ["2\n(66.7%)", "1\n(33.3%)", "0\n(0.0%)", "3\n(100.0%)"])
        self.assertEqual(ax_cm.get_title(), "Test tại ngưỡng 0.350")

    def test_all_validation_curves_has_one_panel_per_curve_plus_learning_rates(self):
        folds, _, _, selected = self.fold_frames()
        report_curves = pd.DataFrame([{"variant_label": f"learning_rate={rate}", "config_id": "c",
                                       "scheme": "variant", "fold": fold, "n_trees": n_trees,
                                       "train_ap": 0.5, "valid_ap": 0.3}
                                      for rate in (0.1, 0.02) for fold in (1, 2) for n_trees in (50, 100)])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "figures"
            fig = viz.plot_all_validation_curves(self.cfg, folds, report_curves, selected, 100, out)
            self.assertTrue((out / "validation_curves_all.png").exists())
        # 4 validation curves (n_estimators, preprocessing, num_leaves, min_child_samples) + 1 learning-rate
        # panel in a 2 x 3 grid: 5 visible, 1 hidden
        self.assertEqual(len(fig.axes), 6)
        self.assertEqual([ax.get_title() for ax in fig.axes if ax.get_visible()], [
            "vòng n_estimators - n_estimators", "vòng preprocessing - preprocessing",
            "vòng complexity - num_leaves", "vòng complexity - min_child_samples",
            "so sánh learning rate (report-only)"])

    def test_all_validation_curves_without_report_curves_has_only_validation_panels(self):
        folds, _, _, selected = self.fold_frames()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            fig = viz.plot_all_validation_curves(self.cfg, folds, None, selected, 100, Path(tmp))
        self.assertEqual(sum(ax.get_visible() for ax in fig.axes), 4)

    def test_threshold_metric_table_hand_values(self):
        # threshold 0.5: pred = [0, 0, 1, 1, 1, 0] vs y = [0, 1, 1, 0, 1, 0] -> tp 2, fp 1, fn 1, tn 2
        # precision = recall = 2/3, f1 = 2/3, accuracy = 4/6
        oof = pd.DataFrame({"y": [0, 1, 1, 0, 1, 0], "proba": [0.1, 0.4, 0.7, 0.8, 0.9, 0.2]})
        test_metrics = pd.DataFrame([{"accuracy": 0.7, "precision": 0.45, "recall": 0.69, "f1": 0.55, "ap": 0.52}])
        table = viz.threshold_metric_table(oof, test_metrics, 0.5)
        self.assertEqual(table.index.tolist(), ["f1", "accuracy", "ap", "recall", "precision"])
        self.assertEqual(table.columns.tolist(), ["out-of-fold", "test"])
        np.testing.assert_allclose(table["out-of-fold"][["f1", "accuracy", "recall", "precision"]],
                                   [2 / 3, 4 / 6, 2 / 3, 2 / 3])
        # AP: ranking 0.9(1), 0.8(0), 0.7(1), 0.4(1), 0.2(0), 0.1(0) -> precision at the 3 positives 1, 2/3, 3/4
        self.assertAlmostEqual(table.loc["ap", "out-of-fold"], (1 + 2 / 3 + 3 / 4) / 3)
        self.assertEqual(table["test"].tolist(), [0.55, 0.7, 0.52, 0.69, 0.45])

    def test_plot_threshold_metrics_draws_two_bars_per_metric_with_value_labels(self):
        oof = pd.DataFrame({"y": [0, 1, 1, 0, 1, 0], "proba": [0.1, 0.4, 0.7, 0.8, 0.9, 0.2]})
        test_metrics = pd.DataFrame([{"accuracy": 0.7, "precision": 0.45, "recall": 0.69, "f1": 0.55, "ap": 0.52}])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            fig = viz.plot_threshold_metrics(oof, test_metrics, 0.5, Path(tmp))
            self.assertTrue((Path(tmp) / "threshold_metrics_oof_vs_test.png").exists())
        ax = fig.axes[0]
        self.assertEqual(len(ax.patches), 10)
        self.assertIn("0.550", [t.get_text() for t in ax.texts])


if __name__ == "__main__":
    unittest.main()
