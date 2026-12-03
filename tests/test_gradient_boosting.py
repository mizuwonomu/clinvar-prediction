import unittest
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification

from src import gradient_boosting as gb

FIXTURE = Path(__file__).parent / "fixtures" / "gradient_boosting_test.yaml"


class ConfigTests(unittest.TestCase):
    def test_real_config_loads(self):
        cfg = gb.load_config()
        self.assertIsNone(cfg["final"])
        self.assertEqual(cfg["fixed"]["random_state"], 42)
        self.assertEqual(len(gb.round_candidates(cfg["rounds"][0], cfg["baseline"])), 20)

    def test_rejects_subsample_without_freq(self):
        with self.assertRaisesRegex(ValueError, "subsample_freq"):
            gb.validate_params({"subsample_freq": 0}, {"subsample": 0.8})

    def test_rejects_both_class_weights(self):
        with self.assertRaisesRegex(ValueError, "scale_pos_weight"):
            gb.validate_params({"subsample_freq": 1, "scale_pos_weight": 3.0}, {"is_unbalance": True})

    def test_rejects_int_for_float_param(self):
        cfg = gb.load_config(FIXTURE)
        cfg["baseline"]["reg_lambda"] = 1
        with self.assertRaisesRegex(ValueError, "reg_lambda"):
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
        cls.X_full, cls.y_full, cls.folds_full = gb.load_train()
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
        pre = gb.build_preprocessor("A").fit(self.X[tr], self.y[tr])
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
        Xa = gb.build_preprocessor("A").fit_transform(self.X, self.y)
        Xb = gb.build_preprocessor("B").fit_transform(self.X, self.y)
        self.assertFalse(np.isnan(Xa).any())
        self.assertTrue(np.isnan(Xb).any())
        self.assertEqual(Xa.shape, Xb.shape)
        self.assertEqual(Xb.dtype, np.float64)

    def test_preprocessor_has_53_columns_on_full_train(self):
        # the one-hot / rare-term vocabulary depends on the rows seen, so use all train rows
        encoded = gb.build_preprocessor("A").fit_transform(self.X_full, self.y_full)
        self.assertEqual(encoded.shape, (52150, 53))

    def test_build_pipeline_passes_tuned_params(self):
        cfg = gb.load_config()
        params = {**cfg["baseline"], "preprocessing": "B", "num_leaves": 7}
        model = gb.build_pipeline(cfg, params, 33)["model"]
        self.assertEqual((model.n_estimators, model.num_leaves, model.random_state), (33, 7, 42))

    def test_unknown_preprocessing_kind_rejected(self):
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            gb.build_preprocessor("C")


class TreeScoringTests(unittest.TestCase):
    def setUp(self):
        self.cfg = gb.load_config()

    def test_num_iteration_matches_short_fit(self):
        X, y = make_classification(n_samples=600, n_features=8, random_state=42)
        fixed = {**self.cfg["fixed"], "subsample_freq": 1}
        long = LGBMClassifier(**fixed, n_estimators=100, subsample=0.7).fit(X, y)
        short = LGBMClassifier(**fixed, n_estimators=40, subsample=0.7).fit(X, y)
        np.testing.assert_allclose(long.predict_proba(X, num_iteration=40), short.predict_proba(X),
                                   rtol=0, atol=1e-12)

    def test_curve_max_covers_requested_trees(self):
        cand = [{**self.cfg["baseline"], "n_estimators": 1100}]
        self.assertEqual(gb.curve_max_for(self.cfg, cand), 1100)
        self.assertEqual(gb.curve_points(1100, 50)[-1], 1100)
        self.assertEqual(len(gb.curve_points(100, 50)), 2)

    def test_fit_fold_scores_curve_and_requested_points(self):
        X_full, y_full = gb.load_train()[:2]
        X = X_full.sample(600, random_state=42)
        y = y_full.loc[X.index]
        tr, va = np.arange(600) < 450, np.arange(600) >= 450
        out = gb.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                          curve_max=100, step=50, score_at=[30, 100])
        self.assertEqual([row["n_trees"] for row in out["curve"]], [50, 100])
        self.assertEqual(sorted(out["scores"]), [30, 100])
        self.assertEqual(out["scores"][100]["valid_ap"], out["curve"][1]["valid_ap"])
        self.assertEqual(out["scores"][30]["valid_proba"].shape, (150,))
        with self.assertRaisesRegex(ValueError, "curve_max"):
            gb.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                        curve_max=100, step=50, score_at=[101])


if __name__ == "__main__":
    unittest.main()
