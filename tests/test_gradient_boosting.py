import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification

import support
from src import gradient_boosting as gb
from src import metrics



class ConfigTests(unittest.TestCase):
    def test_real_config_loads(self):
        cfg = gb.load_config()
        self.assertIsNone(cfg["final"])
        self.assertEqual(cfg["fixed"]["random_state"], 42)
        self.assertEqual(len(gb.round_candidates(cfg["rounds"][0], cfg["baseline"])), 20)

    def test_config_file_is_save_config_fixed_point(self):
        real = gb.CONFIGS / "gradient_boosting.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "round_trip.yaml"
            gb.save_config(gb.load_config(real), out)
            self.assertEqual(out.read_bytes(), real.read_bytes())

    def test_rejects_subsample_without_freq(self):
        with self.assertRaisesRegex(ValueError, "subsample_freq"):
            gb.validate_params({"subsample_freq": 0}, {"subsample": 0.8})

    def test_rejects_both_class_weights(self):
        with self.assertRaisesRegex(ValueError, "scale_pos_weight"):
            gb.validate_params({"subsample_freq": 1, "scale_pos_weight": 3.0}, {"is_unbalance": True})

    def test_rejects_int_for_float_param(self):
        cfg = gb.load_config(support.FIXTURE)
        cfg["baseline"]["reg_lambda"] = 1
        with self.assertRaisesRegex(ValueError, "reg_lambda"):
            gb.validate_config(cfg)

    def test_rejects_data_sizes_that_do_not_multiply(self):
        cfg = gb.load_config(support.FIXTURE)
        cfg["data"]["fold_size"] += 1
        with self.assertRaisesRegex(ValueError, "data"):
            gb.validate_config(cfg)

    def test_rejects_unknown_round_rule(self):
        cfg = gb.load_config(support.FIXTURE)
        cfg["rounds"][1]["rule"] = "best_mean"
        with self.assertRaisesRegex(ValueError, "round preprocessing.*rule"):
            gb.validate_config(cfg)

    def test_config_id_is_stable(self):
        cfg = gb.load_config()
        self.assertEqual(
            gb.config_id(cfg["baseline"]),
            "preprocessing=A,n_estimators=200,num_leaves=31,min_child_samples=20,"
            "subsample=1.0,colsample_bytree=1.0,reg_lambda=0.0,is_unbalance=false")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = gb.load_config()
        cls.X_full, cls.y_full, cls.folds_full = gb.load_train(cls.cfg)
        cls.X = cls.X_full.sample(2000, random_state=42)
        cls.y = cls.y_full.loc[cls.X.index]
        cls.folds = cls.folds_full.loc[cls.X.index]

    def test_load_train_aligns(self):
        self.assertEqual(len(self.X_full), 52150)
        self.assertTrue(self.X_full.index.equals(self.y_full.index))
        self.assertEqual(self.y_full.name, "CLASS")
        self.assertEqual(self.y_full.dtype.kind, "i")
        self.assertEqual(self.folds_full.variant_fold.value_counts().tolist(), [10430] * 5)

    def test_preprocessor_a_median_is_fold_train_median(self):
        tr = (self.folds.variant_fold != 1).to_numpy()
        pre = gb.build_preprocessor("A", self.cfg["input_set"]).fit(self.X[tr], self.y[tr])
        numeric_tf = pre.named_steps["columns"].named_transformers_["numeric"]
        stats = numeric_tf.named_steps["impute"].statistics_
        numeric = list(pre.named_steps["columns"].transformers[0][2])
        train_median = self.X.loc[tr, numeric].median().to_numpy()
        full_median = self.X[numeric].median().to_numpy()
        np.testing.assert_allclose(stats, train_median)
        differs = np.flatnonzero(~np.isclose(train_median, full_median))
        self.assertGreater(len(differs), 0)
        column = differs[0]
        self.assertNotAlmostEqual(stats[column], full_median[column])

    def test_preprocessor_b_keeps_nan(self):
        Xa = gb.build_preprocessor("A", self.cfg["input_set"]).fit_transform(self.X, self.y)
        Xb = gb.build_preprocessor("B", self.cfg["input_set"]).fit_transform(self.X, self.y)
        self.assertFalse(np.isnan(Xa).any())
        self.assertTrue(np.isnan(Xb).any())
        self.assertEqual(Xa.shape, Xb.shape)
        self.assertEqual(Xb.dtype, np.float64)

    def test_preprocessor_has_53_columns_on_full_train(self):
        # the one-hot / rare-term vocabulary depends on the rows seen, so use all train rows
        encoded = gb.build_preprocessor("A", self.cfg["input_set"]).fit_transform(self.X_full, self.y_full)
        self.assertEqual(encoded.shape, (52150, 53))

    def test_build_pipeline_passes_tuned_params(self):
        cfg = gb.load_config()
        params = {**cfg["baseline"], "preprocessing": "B", "num_leaves": 7}
        model = gb.build_pipeline(cfg, params, 33)["model"]
        self.assertEqual((model.n_estimators, model.num_leaves, model.random_state), (33, 7, 42))

    def test_unknown_preprocessing_kind_rejected(self):
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            gb.build_preprocessor("C", self.cfg["input_set"])


class RoundCandidateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = gb.load_config()
        self.base = self.cfg["baseline"]

    def test_relative_rounds_drop_out_of_range(self):
        cfg, base = self.cfg, self.base
        rec = next(r for r in cfg["rounds"] if r["name"] == "n_estimators_recheck")
        vals = [c["n_estimators"] for c in gb.round_candidates(rec, {**base, "n_estimators": 100})]
        self.assertEqual(vals, [50, 150, 200])
        nl = next(r for r in cfg["rounds"] if r["name"] == "num_leaves_recheck")
        self.assertEqual([c["num_leaves"] for c in gb.round_candidates(nl, {**base, "num_leaves": 4})], [7])
        self.assertEqual([c["num_leaves"] for c in gb.round_candidates(nl, {**base, "num_leaves": 31})],
                         [15, 63])

    def test_relative_round_rejects_current_off_ladder(self):
        nl = next(r for r in self.cfg["rounds"] if r["name"] == "num_leaves_recheck")
        with self.assertRaisesRegex(ValueError, "ladder"):
            gb.round_candidates(nl, {**self.base, "num_leaves": 20})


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
        table = gb.tree_curve_table(pd.DataFrame(rows), "a")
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
        table = gb.validation_curve_table(pd.DataFrame(rows), ["complexity"], "num_leaves")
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
            gb.validation_curve_table(mixed, ["complexity"], "num_leaves")


if __name__ == "__main__":
    unittest.main()
