import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
import random_forest as rf


class RandomForestContractTests(unittest.TestCase):
    def test_selection_uses_simplicity_inside_tolerance(self):
        cfg = rf.load_config()
        rows = []
        for cid, params, score, se in [
            ("complex", {"n_estimators": 200, "min_samples_leaf": 5, "max_features": "sqrt", "max_depth": 16}, .812, .003),
            ("simple", {"n_estimators": 100, "min_samples_leaf": 10, "max_features": "sqrt", "max_depth": 12}, .811, .003),
            ("baseline", cfg["baseline"], .800, .002),
        ]:
            rows.append({"config_id": cid, "params": json.dumps(params), "valid_ap_mean": score,
                         "valid_ap_se": se, "folds": 5})
        frame = pd.DataFrame(rows)
        folds = pd.DataFrame([
            {"config_id": cid, "fold": f, "valid_ap": val}
            for cid, vals in [("complex", [.82]*5), ("simple", [.81]*5), ("baseline", [.80]*5)]
            for f, val in enumerate(vals, 1)])
        frame.attrs["folds_frame"] = folds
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
