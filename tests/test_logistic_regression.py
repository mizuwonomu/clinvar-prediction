import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.logistic_regression import (
    FOLD_COLUMNS,
    SUMMARY_COLUMNS,
    load_config,
    load_training_data,
    make_predefined_splits,
    run_solver_comparison,
    save_comparison,
    summarize_comparison,
    CV_COLUMNS,
    CV_SUMMARY_COLUMNS,
    _select_round,
    _config_id,
    evaluate_configuration,
    fit_final_checkpoint,
    make_oof_predictions,
    save_official_results,
    select_f1_threshold,
    summarize_cv,
    tune,
)


ROOT = Path(__file__).resolve().parents[1]


class LogisticRegressionSolverDiagnosticTests(unittest.TestCase):
    def test_config_keeps_solver_diagnostic_separate_from_official_solver(self):
        config = load_config(ROOT / "configs" / "logistic_regression.yaml")
        diagnostic = next(r for r in config["rounds"] if r["type"] == "diagnostic")
        self.assertEqual(diagnostic["solvers"], ["lbfgs", "liblinear"])
        self.assertEqual(diagnostic["params"], {
            "C": 1.0, "penalty": "l2", "class_weight": None,
            "max_iter": 3000, "random_state": 42,
        })
        self.assertEqual(config["fixed"]["solver"], "liblinear")
        self.assertTrue(all(
            round_config.get("parameter") != "solver"
            for round_config in config["rounds"]
            if round_config["type"] == "tuning"
        ))

    def test_config_uses_safe_yaml_loader_and_expected_schema(self):
        config_path = ROOT / "configs" / "logistic_regression.yaml"
        with config_path.open(encoding="utf-8") as stream:
            parsed = yaml.safe_load(stream)
        self.assertEqual(set(parsed), {
            "model", "input_set", "fixed", "baseline", "rounds", "simplicity_order",
            "selection", "final",
        })
        self.assertEqual(load_config(config_path), parsed)

    def test_predefined_split_uses_existing_fold_ids_and_has_disjoint_rows(self):
        fold_values = pd.Series(np.repeat([1, 2, 3, 4, 5], 10))
        splits = make_predefined_splits(fold_values)
        reference = list(PredefinedSplit(fold_values.to_numpy() - 1).split())
        self.assertEqual(len(splits), 5)
        for (train, valid), (expected_train, expected_valid) in zip(splits, reference):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(valid, expected_valid)
            self.assertFalse(np.intersect1d(train, valid).size)

    def test_real_train_inputs_align_by_source_row_and_keep_all_variant_folds(self):
        X, y, variant_fold = load_training_data()
        self.assertEqual(len(X), 52_150)
        self.assertEqual(len(y), 52_150)
        self.assertTrue(X.index.equals(y.index))
        self.assertTrue(X.index.equals(variant_fold.index))
        self.assertFalse(X.index.has_duplicates)
        self.assertEqual(variant_fold.value_counts().sort_index().to_dict(),
                         {fold: 10_430 for fold in range(1, 6)})

    def test_metrics_and_paired_fold_deltas_are_calculated_without_rounding(self):
        labels = np.array([0, 1, 0, 1])
        probabilities = np.array([0.1, 0.8, 0.4, 0.6])
        self.assertEqual(
            average_precision_score(labels, probabilities, pos_label=1), 1.0,
        )
        self.assertAlmostEqual(log_loss(labels, probabilities, labels=[0, 1]),
                               -np.mean(np.log([0.9, 0.8, 0.6, 0.6])))

        rows = []
        for fold in range(1, 6):
            for solver, ap in (("lbfgs", 0.50 + fold / 100), ("liblinear", 0.51 + fold / 100)):
                rows.append({
                    "solver": solver, "fold": fold, "valid_ap": ap,
                    "valid_logloss": 0.4, "converged": True,
                })
        summary = summarize_comparison(pd.DataFrame(rows))
        self.assertEqual(summary.columns.tolist(), SUMMARY_COLUMNS)
        deltas = summary.query("record_type == 'paired_fold_delta'")
        self.assertEqual(len(deltas), 5)
        np.testing.assert_allclose(deltas.delta_ap_liblinear_minus_lbfgs, 0.01)

    def test_both_solvers_run_on_identical_data_folds_and_pipeline(self):
        columns = json.loads((ROOT / "clinvar" / "feature_retained" / "LogisticRegression"
                              / "input_columns.json").read_text(encoding="utf-8"))
        n_rows = 50
        index = pd.Index(np.arange(1001, 1001 + n_rows), name="source_row")
        numeric_columns = {
            "log_AF_ESP", "log_AF_EXAC", "log_AF_TGP", "CADD_RAW", "LoFtool",
            "EXON_index", "EXON_total", "EXON_fraction", "INTRON_index", "INTRON_total",
            "INTRON_fraction", "CDS_position_start", "CDS_position_span",
            "Protein_position_start", "Protein_position_span", "has_LoFtool", "has_SIFT",
            "has_PolyPhen", "has_BLOSUM62", "zero_AF_ESP", "zero_AF_EXAC", "zero_AF_TGP",
        }
        data = {}
        for column in columns:
            if column in numeric_columns:
                data[column] = np.linspace(0.0, 1.0, n_rows)
            else:
                data[column] = np.resize(
                    np.array(["single_nucleotide_variant", "missense_variant", "MODERATE", "protein_coding"]),
                    n_rows,
                )
        X = pd.DataFrame(data, index=index)[columns]
        y = pd.Series(np.tile([0, 1], n_rows // 2), index=index, name="CLASS")
        variant_fold = pd.Series(np.repeat([1, 2, 3, 4, 5], n_rows // 5), index=index)
        result = run_solver_comparison(X, y, variant_fold, load_config(), "test-commit")
        self.assertEqual(len(result), 10)
        self.assertEqual(set(result.solver), {"lbfgs", "liblinear"})
        for fold in range(1, 6):
            pair = result[result.fold.eq(fold)].set_index("solver")
            self.assertEqual(pair.loc["lbfgs", "n_train"], pair.loc["liblinear", "n_train"])
            self.assertEqual(pair.loc["lbfgs", "n_valid"], pair.loc["liblinear", "n_valid"])
            self.assertEqual(pair.loc["lbfgs", "positive_valid"], pair.loc["liblinear", "positive_valid"])
            lbfgs_params = json.loads(pair.loc["lbfgs", "params"])
            liblinear_params = json.loads(pair.loc["liblinear", "params"])
            self.assertEqual({k: v for k, v in lbfgs_params.items() if k != "solver"},
                             {k: v for k, v in liblinear_params.items() if k != "solver"})
            self.assertEqual(lbfgs_params["solver"], "lbfgs")
            self.assertEqual(liblinear_params["solver"], "liblinear")

    def test_result_writer_uses_separate_files_and_refuses_overwrite(self):
        folds = pd.DataFrame(columns=FOLD_COLUMNS)
        summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            fold_path, summary_path = save_comparison(folds, summary, output_dir)
            self.assertTrue(fold_path.exists())
            self.assertTrue(summary_path.exists())
            with self.assertRaises(FileExistsError):
                save_comparison(folds, summary, output_dir)


class LogisticRegressionTuningTests(unittest.TestCase):
    @staticmethod
    def tiny_data():
        rng = np.random.default_rng(42)
        values = rng.normal(size=(100, 3))
        labels = (values[:, 0] + 0.3 * values[:, 1] > 0).astype(np.int8)
        index = pd.Index(np.arange(10_001, 10_101), name="source_row")
        X = pd.DataFrame(values, index=index, columns=["a", "b", "c"])
        y = pd.Series(labels, index=index, name="CLASS")
        folds = pd.Series(np.repeat([1, 2, 3, 4, 5], 20), index=index, name="variant_fold")
        return X, y, folds

    @staticmethod
    def pipeline_factory(solver, params):
        return Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                solver=solver, C=params["C"], penalty=params["penalty"],
                class_weight=params["class_weight"], max_iter=params["max_iter"],
                random_state=params["random_state"],
            )),
        ])

    @staticmethod
    def tiny_config(C_values=(1.0,), penalties=("l2",), weights=(None,), budget=10):
        return {
            "model": "LogisticRegression", "input_set": "af_log+af_zero+consequence_rare",
            "fixed": {"solver": "liblinear", "max_iter": 3000, "random_state": 42},
            "baseline": {"C": 1.0, "penalty": "l2", "class_weight": None,
                         "solver": "liblinear"},
            "rounds": [
                {"name": "solver_diagnostic", "type": "diagnostic",
                 "params": {"C": 1.0, "penalty": "l2", "class_weight": None,
                            "max_iter": 3000, "random_state": 42},
                 "solvers": ["lbfgs", "liblinear"]},
                {"name": "C_search", "type": "tuning", "parameter": "C",
                 "values": list(C_values)},
                {"name": "penalty_search", "type": "tuning", "parameter": "penalty",
                 "values": list(penalties)},
                {"name": "class_weight_search", "type": "tuning", "parameter": "class_weight",
                 "values": list(weights)},
            ],
            "simplicity_order": {"C": "ascending", "penalty": ["l2", "l1"],
                                 "class_weight": [None, "balanced"]},
            "selection": {"metric": "average_precision", "positive_label": 1,
                          "tolerance_floor": 0.002, "minimum_folds_up_vs_baseline": 4,
                          "total_configuration_budget": budget, "maximum_edge_expansions": 0,
                          "stop_if_interior_and_round_gain_below": 0.002},
            "final": None,
        }

    def test_configuration_cache_reuses_duplicate_tuples_and_counts_diagnostic_once(self):
        X, y, folds = self.tiny_data()
        calls = []

        def factory(solver, params):
            calls.append((solver, params["C"], params["penalty"], params["class_weight"]))
            return self.pipeline_factory(solver, params)

        result = tune(X, y, folds, self.tiny_config(), "test-commit", factory)
        self.assertEqual(len(calls), 5)
        self.assertEqual(result.budget_used, 2)
        self.assertEqual(len(result.folds), 5)
        self.assertEqual(result.budget_ledger[0]["kind"], "diagnostic")

        calls.clear()
        resumed = tune(X, y, folds, self.tiny_config(), "test-commit", factory,
                       prior_folds=result.folds)
        self.assertEqual(calls, [])
        self.assertEqual(resumed.budget_used, 2)

    def test_interior_C_gain_below_threshold_stops_before_penalty(self):
        X, y, folds = self.tiny_data()
        config = self.tiny_config(C_values=(0.1, 1.0, 10.0))
        config["rounds"][2]["values"] = ["l2", "l1"]
        config["rounds"][3]["values"] = [None, "balanced"]

        def fake_evaluate(X_arg, y_arg, fold_arg, params, round_name, git_commit, pipeline_factory=None):
            ap = 0.5 if params["C"] == 1.0 else 0.49
            rows = []
            for fold in range(1, 6):
                rows.append({
                    "model": "LogisticRegression", "config_id": _config_id(params),
                    "params": json.dumps(params, sort_keys=True), "round": round_name,
                    "scheme": "variant", "fold": fold, "n_train": 80, "n_valid": 20,
                    "positive_valid": 10, "train_ap": ap, "valid_ap": ap, "gap": 0.0,
                    "valid_logloss": 0.5, "valid_roc_auc": 0.7, "n_iter": 5,
                    "converged": True, "max_abs_coef": 0.5, "oob_ap": np.nan,
                    "fit_seconds": 0.01, "git_commit": "test-commit", "seed": 42,
                })
            return pd.DataFrame(rows, columns=CV_COLUMNS)

        with patch("src.logistic_regression.evaluate_configuration", side_effect=fake_evaluate):
            result = tune(X, y, folds, config, "test-commit")
        self.assertEqual(result.stop_reason, "C_search:interior_gain_below_threshold")
        self.assertEqual([item["round"] for item in result.round_log], ["C_search"])


    def test_configuration_budget_stops_before_evaluating_over_limit_candidate(self):
        X, y, folds = self.tiny_data()
        config = self.tiny_config(C_values=(0.1,), budget=2)
        with self.assertRaisesRegex(RuntimeError, r"budget \(2\) exhausted"):
            tune(X, y, folds, config, "test-commit", self.pipeline_factory)

    def test_simplicity_order_selects_smallest_C_inside_tolerance(self):
        summary = pd.DataFrame([
            {"config_id": "C=0.1", "params": json.dumps({"C": 0.1}),
             "mean_valid_ap": 0.700, "se_valid_ap": 0.01, "converged_folds": 5},
            {"config_id": "C=1", "params": json.dumps({"C": 1.0}),
             "mean_valid_ap": 0.705, "se_valid_ap": 0.01, "converged_folds": 5},
        ])
        selected, best = _select_round(summary, "C", "ascending")
        self.assertEqual(selected, "C=0.1")
        self.assertEqual(best.config_id, "C=1")

        penalty_summary = pd.DataFrame([
            {"config_id": "penalty=l1", "params": json.dumps({"penalty": "l1"}),
             "mean_valid_ap": 0.701, "se_valid_ap": 0.01, "converged_folds": 5},
            {"config_id": "penalty=l2", "params": json.dumps({"penalty": "l2"}),
             "mean_valid_ap": 0.705, "se_valid_ap": 0.01, "converged_folds": 5},
        ])
        selected_penalty, _ = _select_round(penalty_summary, "penalty", ["l2", "l1"])
        self.assertEqual(selected_penalty, "penalty=l2")

    def test_preprocessing_is_fit_inside_each_training_fold_and_cv_schema_is_complete(self):
        X, y, folds = self.tiny_data()
        fitted = []

        def factory(solver, params):
            pipeline = self.pipeline_factory(solver, params)
            fitted.append(pipeline)
            return pipeline

        params = {"C": 1.0, "penalty": "l2", "class_weight": None,
                  "solver": "liblinear", "max_iter": 3000, "random_state": 42}
        rows = evaluate_configuration(X, y, folds, params, "baseline", "test-commit", factory)
        splits = make_predefined_splits(folds)
        self.assertEqual(rows.columns.tolist(), CV_COLUMNS)
        self.assertEqual(len(rows), 5)
        for pipeline, (train_idx, _) in zip(fitted, splits):
            np.testing.assert_allclose(pipeline.named_steps["scale"].mean_,
                                       X.iloc[train_idx].mean().to_numpy())
        summary = summarize_cv(rows)
        self.assertEqual(summary.columns.tolist(), CV_SUMMARY_COLUMNS)
        self.assertEqual(summary.loc[0, "converged_folds"], 5)

        repeated = evaluate_configuration(X, y, folds, params, "baseline", "test-commit",
                                          self.pipeline_factory)
        comparable = [column for column in CV_COLUMNS if column != "fit_seconds"]
        pd.testing.assert_frame_equal(rows[comparable], repeated[comparable], check_exact=True)

    def test_oof_is_complete_reproducible_and_threshold_tie_uses_higher_value(self):
        X, y, folds = self.tiny_data()
        params = {"C": 1.0, "penalty": "l2", "class_weight": None,
                  "solver": "liblinear", "max_iter": 3000, "random_state": 42}
        first = make_oof_predictions(X, y, folds, params, "test-commit", self.pipeline_factory)
        second = make_oof_predictions(X, y, folds, params, "test-commit", self.pipeline_factory)
        self.assertEqual(first.source_row.nunique(), len(X))
        np.testing.assert_allclose(first.oof_probability, second.oof_probability, rtol=0, atol=0)
        threshold, score = select_f1_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])
        self.assertAlmostEqual(score, 2 / 3)
        self.assertAlmostEqual(threshold, 0.9)

    def test_official_artifact_writer_emits_schema_and_refuses_overwrite(self):
        X, y, folds = self.tiny_data()
        config = self.tiny_config()
        result = tune(X, y, folds, config, "test-commit", self.pipeline_factory)
        params = {key: value for key, value in result.selected.items() if key != "threshold"}
        oof = make_oof_predictions(X, y, folds, params, "test-commit", self.pipeline_factory)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "logistic_regression.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            paths = save_official_results(result, oof, 0.5, 0.8, root / "results", config_path,
                                          config, "test-commit")
            self.assertEqual({path.name for path in paths}, {
                "cv_folds.csv", "cv_summary.csv", "oof_predictions.csv", "model_selection.json",
            })
            self.assertEqual(pd.read_csv(paths[0]).columns.tolist(), CV_COLUMNS)
            self.assertEqual(pd.read_csv(paths[1]).columns.tolist(), CV_SUMMARY_COLUMNS)
            with self.assertRaises(FileExistsError):
                save_official_results(result, oof, 0.5, 0.8, root / "results", config_path,
                                      config, "test-commit")

    def test_c_edge_expansion_records_a_new_named_round(self):
        X, y, folds = self.tiny_data()
        config = self.tiny_config(C_values=(100.0,), budget=10)
        config["selection"]["maximum_edge_expansions"] = 1
        result = tune(X, y, folds, config, "test-commit", self.pipeline_factory)
        expansion = next(event for event in result.round_log
                         if event.get("expanded_round") is not None)
        self.assertEqual(expansion["expanded_round"], "C_search_edge_1")
        self.assertEqual(expansion["expanded_value"], 10.0)
        params = {key: value for key, value in result.selected.items() if key != "threshold"}
        oof = make_oof_predictions(X, y, folds, params, "test-commit", self.pipeline_factory)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "logistic_regression.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            save_official_results(result, oof, 0.5, 0.8, root / "results", config_path,
                                  config, "test-commit")
            saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        edge_round = next(round_ for round_ in saved_config["rounds"]
                          if round_["name"] == "C_search_edge_1")
        self.assertEqual(edge_round["values"], [10.0])
        round_names = [round_["name"] for round_ in saved_config["rounds"]]
        self.assertLess(round_names.index("C_search"), round_names.index("C_search_edge_1"))
        self.assertLess(round_names.index("C_search_edge_1"), round_names.index("penalty_search"))


class LogisticRegressionCheckpointTests(unittest.TestCase):
    def test_checkpoint_writer_refuses_to_overwrite_existing_artifact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "logistic_regression"
            output_dir.mkdir()
            model_path = output_dir / "model.joblib"
            model_path.write_bytes(b"preserve existing artifact")

            with patch("src.logistic_regression.load_config") as load_config:
                with self.assertRaises(FileExistsError):
                    fit_final_checkpoint(output_dir)

            self.assertEqual(model_path.read_bytes(), b"preserve existing artifact")
            load_config.assert_not_called()


if __name__ == "__main__":
    unittest.main()
