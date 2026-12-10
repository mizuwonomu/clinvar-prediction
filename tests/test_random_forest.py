import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import PredefinedSplit

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
import random_forest as rf


class RandomForestContractTests(unittest.TestCase):
    def test_selection_uses_simplicity_inside_tolerance(self):
        cfg = rf.load_config()
        rows = []
        for cid, params, score, se, wins in [
            ("complex", {"n_estimators": 200, "min_samples_leaf": 5, "max_features": "sqrt", "max_depth": 16}, .812, .003, 5),
            ("simple", {"n_estimators": 100, "min_samples_leaf": 10, "max_features": "sqrt", "max_depth": 12}, .811, .003, 5),
            ("baseline", cfg["baseline"], .800, .002, 0),
        ]:
            rows.append({"config_id": cid, "params": json.dumps(params), "valid_ap_mean": score,
                         "valid_ap_se": se, "folds": 5, "folds_up_vs_baseline": wins})
        frame = pd.DataFrame(rows)
        chosen = rf.select_configuration(frame, "baseline", cfg)
        self.assertEqual(chosen.config_id, "simple")

    def test_predefined_split_matches_variant_fold_contract(self):
        assignments = np.array([1, 2, 1, 2, 1, 2])
        split = PredefinedSplit(assignments - 1)
        pairs = list(split.split())
        self.assertEqual(len(pairs), 2)
        self.assertTrue(np.array_equal(pairs[0][1], [0, 2, 4]))

    def test_train_reader_does_not_read_test_labels(self):
        with (patch.object(rf, "read_model_inputs", wraps=rf.read_model_inputs) as reader,
              patch.object(rf, "load_labels", wraps=rf.load_labels) as labels):
            rf.load_train()
        self.assertEqual([call.args[2] for call in reader.call_args_list], ["train"])
        self.assertEqual([call.args[0] for call in labels.call_args_list], ["train"])

    def test_cv_csv_columns_are_contract_columns(self):
        path = ROOT / "results" / "random_forest" / "cv_folds.csv"
        self.assertTrue(path.exists(), "Run pipeline to create the contracted CV output")
        columns = pd.read_csv(path, nrows=1).columns.tolist()
        self.assertEqual(columns, rf.FOLD_COLUMNS)

    def test_preprocessing_is_inside_each_model_pipeline(self):
        X, _, _ = rf.load_train()
        sample = X.iloc[:4].copy()
        sample["AF_ESP"] = [1.0, np.nan, 3.0, 99.0]
        sample["Consequence"] = ["train_term", "train_term", "held_out", "held_out"]
        pipe = rf.build_pipeline(sample, rf.load_config(), {})
        prep = pipe.named_steps["preprocess"]
        columns = prep.named_steps["columns"]
        self.assertFalse(hasattr(columns, "transformers_"))
        columns.set_params(terms__min_count=2)
        prep.fit(sample.iloc[:2])
        numeric = columns.named_transformers_["numeric"].named_steps["impute"]
        self.assertEqual(numeric.statistics_[0], 1.0)
        self.assertNotEqual(numeric.statistics_[0], sample.AF_ESP.median())
        self.assertEqual(columns.named_transformers_["terms"].terms_, ["train_term"])

    def test_train_only_cv_writes_reproducible_fold_metrics(self):
        X, y, folds = rf.load_train()
        sampled = folds.groupby(["variant_fold", "CLASS"]).sample(n=16, random_state=42).index
        X, y, folds = X.loc[sampled], y.loc[sampled], folds.loc[sampled]
        cfg = rf.load_config()
        cfg["fixed"]["n_jobs"] = 1
        cfg["baseline"]["n_estimators"] = 32
        cfg["rounds"] = [{
            "name": "n_estimators",
            "param": "n_estimators",
            "values": [40],
            "edge_values": {"lower": [], "upper": []},
        }]
        cfg["simplicity_order"]["n_estimators"] = [32, 40]
        cfg["final"] = None
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "smoke.yaml"
            config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with patch.object(rf, "load_train", return_value=(X, y, folds)):
                for directory in ("first", "second"):
                    rf.run_cv(root / directory, config)
            first = pd.read_csv(root / "first" / "cv_folds.csv")
            second = pd.read_csv(root / "second" / "cv_folds.csv")

        variant = first.loc[first.scheme == "variant"]
        self.assertEqual(len(variant), 10)
        self.assertEqual(variant.groupby("config_id").fold.apply(list).tolist(), [list(range(1, 6))] * 2)
        self.assertTrue(variant.n_valid.eq(32).all())
        self.assertTrue(variant.n_train.eq(128).all())
        self.assertTrue(variant.positive_valid.eq(16).all())
        metrics = ["train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc", "oob_ap"]
        self.assertTrue(np.isfinite(first[metrics].to_numpy()).all())
        pd.testing.assert_frame_equal(first.drop(columns="fit_seconds"), second.drop(columns="fit_seconds"))

    def test_threshold_ties_keep_lowest_threshold(self):
        y = np.array([0, 0, 1, 0, 0, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertEqual(rf.choose_threshold(y, scores), 0.3)

    def test_positive_probability_finds_class_by_label(self):
        class ReorderedClasses:
            classes_ = np.array([1, 0])

            def predict_proba(self, X):
                return np.array([[0.75, 0.25]])

        np.testing.assert_array_equal(rf.positive_probability(ReorderedClasses(), [[0]]), [0.75])


if __name__ == "__main__":
    unittest.main()
