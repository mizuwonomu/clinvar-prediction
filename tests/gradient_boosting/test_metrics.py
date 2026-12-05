import json
import math
import unittest

import numpy as np
import pandas as pd

from src.gradient_boosting import model as gb
from src.gradient_boosting import metrics


class ClassificationMetricsTests(unittest.TestCase):
    Y = np.array([0, 0, 1, 1])
    PROBA = np.array([0.1, 0.4, 0.35, 0.8])
    LOG_LOSS = -(math.log(0.9) + math.log(0.6) + math.log(0.35) + math.log(0.8)) / 4

    def test_classification_metrics_hand_values(self):
        # threshold 0.5 -> predictions [0, 0, 0, 1]: tn=2, fp=0, fn=1, tp=1
        # AP = 0.5 * 1 + 0.5 * 2/3; ROC AUC = 3 of 4 positive-negative pairs ordered correctly
        out = metrics.classification_metrics(self.Y, self.PROBA, 0.5)
        self.assertEqual((out["tn"], out["fp"], out["fn"], out["tp"]), (2, 0, 1, 1))
        self.assertAlmostEqual(out["accuracy"], 0.75)
        self.assertAlmostEqual(out["precision"], 1.0)
        self.assertAlmostEqual(out["recall"], 0.5)
        self.assertAlmostEqual(out["f1"], 2 / 3)
        self.assertAlmostEqual(out["ap"], 5 / 6)
        self.assertAlmostEqual(out["roc_auc"], 0.75)
        self.assertAlmostEqual(out["log_loss"], self.LOG_LOSS)

    def test_fold_scores_hand_values(self):
        # train ranks both positives first (AP 1); valid is the 4-row example above
        out = metrics.fold_scores(np.array([0, 1, 0, 1]), np.array([0.2, 0.9, 0.3, 0.6]),
                                  self.Y, self.PROBA)
        self.assertEqual(sorted(out), ["train_ap", "valid_ap", "valid_logloss", "valid_roc_auc"])
        self.assertAlmostEqual(out["train_ap"], 1.0)
        self.assertAlmostEqual(out["valid_ap"], 5 / 6)
        self.assertAlmostEqual(out["valid_logloss"], self.LOG_LOSS)
        self.assertAlmostEqual(out["valid_roc_auc"], 0.75)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = gb.load_config()
        self.varied = ["num_leaves", "min_child_samples"]

    def params(self, leaves, min_child):
        return {**self.cfg["baseline"], "num_leaves": leaves, "min_child_samples": min_child}

    def fold_rows(self, params, valid_aps, scheme="variant", rnd="complexity"):
        return [{"model": gb.MODEL_LABEL, "config_id": gb.config_id(params),
                 "params": json.dumps(params, sort_keys=True), "round": rnd, "scheme": scheme,
                 "fold": i + 1, "train_ap": 0.6, "valid_ap": ap, "gap": 0.6 - ap,
                 "valid_logloss": 0.5, "valid_roc_auc": 0.7, "fit_seconds": 1.0}
                for i, ap in enumerate(valid_aps)]

    def pool(self, specs):
        """specs: (leaves, min_child, mean, se, folds). APs [m+d, m-d, m+d, m-d, m] have sample
        std d, so se = d / sqrt(5); a 4-fold config keeps the first four."""
        rows = []
        for leaves, min_child, mean, se, n in specs:
            d = se * np.sqrt(5)
            aps = [mean + d, mean - d, mean + d, mean - d, mean][:n]
            rows += self.fold_rows(self.params(leaves, min_child), aps)
        summary = metrics.summarize(pd.DataFrame(rows), gb.config_id(self.cfg["baseline"]))
        return summary[summary.scheme == "variant"]

    SPECS = [(63, 20, 0.510, 0.001, 5), (31, 50, 0.509, 0.001, 5),
             (31, 200, 0.5085, 0.001, 5), (15, 200, 0.5079, 0.001, 5)]

    def cid(self, leaves, min_child):
        return gb.config_id(self.params(leaves, min_child))

    def test_summary_se_and_folds_up(self):
        base = self.params(31, 20)
        cand = self.params(63, 20)
        log = pd.DataFrame(self.fold_rows(base, [0.5] * 5)
                           + self.fold_rows(cand, [0.50, 0.51, 0.52, 0.53, 0.54]))
        out = metrics.summarize(log, gb.config_id(base)).set_index(["config_id", "scheme"])
        row = out.loc[(gb.config_id(cand), "variant")]
        self.assertAlmostEqual(row["valid_ap_mean"], 0.52, places=12)
        self.assertAlmostEqual(row["valid_ap_se"], 0.0070711, places=7)
        self.assertEqual(row["folds"], 5)
        self.assertEqual(row["folds_up_vs_baseline"], 4)
        self.assertEqual(out.loc[(gb.config_id(base), "variant"), "folds_up_vs_baseline"], 0)
        self.assertEqual(row["model"], gb.MODEL_LABEL)

    def test_summary_folds_up_nan_without_baseline_in_scheme(self):
        base = self.params(31, 20)
        log = pd.DataFrame(self.fold_rows(base, [0.5] * 5, scheme="variant")
                           + self.fold_rows(base, [0.6] * 5, scheme="gene"))
        out = metrics.summarize(log, "no_such_baseline")
        self.assertTrue(out["folds_up_vs_baseline"].isna().all())

    def test_simplicity_key_directions(self):
        order = self.cfg["simplicity_order"]
        varied = ["num_leaves", "min_child_samples", "preprocessing"]
        params = {**self.cfg["baseline"], "num_leaves": 31, "min_child_samples": 200,
                  "preprocessing": "B"}
        self.assertEqual(metrics.simplicity_key(params, varied, order), (31, -200, 1))

    def test_two_param_simplest_within_tolerance(self):
        # best=(63,20,0.510,se 0.001) -> tol=0.002 -> band >= 0.508: (31,50), (31,200), (63,20)
        # outside: (15,200,0.5079). leaves ascending then min_child descending -> (31,200)
        chosen = metrics.select_tolerance(self.pool(self.SPECS), self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(31, 200))

    def test_tolerance_uses_se_when_larger(self):
        # best se=0.004 -> tol=0.004 -> (15,200,0.5079) enters the band and wins
        specs = [(63, 20, 0.510, 0.004, 5)] + self.SPECS[1:]
        chosen = metrics.select_tolerance(self.pool(specs), self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(15, 200))

    def test_incomplete_config_ineligible(self):
        # a 4-fold config with the highest mean (0.530) is skipped
        pool = self.pool(self.SPECS + [(127, 5, 0.530, 0.001, 4)])
        chosen = metrics.select_tolerance(pool, self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(31, 200))

    def test_select_without_eligible_row_raises(self):
        pool = self.pool([(127, 5, 0.530, 0.001, 4)])
        with self.assertRaisesRegex(ValueError, "eligible"):
            metrics.select_tolerance(pool, self.varied, self.cfg, 5)

    def test_beats_needs_gain_and_four_wins(self):
        ref, cand = self.params(31, 20), self.params(63, 20)
        base_aps = [0.500] * 5

        def verdict(cand_aps):
            log = pd.DataFrame(self.fold_rows(ref, base_aps) + self.fold_rows(cand, cand_aps))
            return metrics.beats(log, gb.config_id(cand), gb.config_id(ref), self.cfg)

        # gain 0.003 (mean) but only 3 of 5 folds up -> False
        self.assertFalse(verdict([0.512, 0.512, 0.512, 0.4895, 0.4895]))
        # gain 0.0025, 4 of 5 folds up -> True
        self.assertTrue(verdict([0.5075, 0.5075, 0.5075, 0.5075, 0.4825]))
        # gain 0.0015, 5 of 5 folds up -> False
        self.assertFalse(verdict([0.5015] * 5))

    def test_beats_rejects_mismatched_folds(self):
        ref, cand = self.params(31, 20), self.params(63, 20)
        log = pd.DataFrame(self.fold_rows(ref, [0.5] * 5) + self.fold_rows(cand, [0.6] * 4))
        with self.assertRaisesRegex(ValueError, "folds"):
            metrics.beats(log, gb.config_id(cand), gb.config_id(ref), self.cfg)


class ThresholdTests(unittest.TestCase):
    def test_f1_threshold_hand_value(self):
        # F1 at 0.35 is 0.8, above 0.667 at 0.1/0.4 and 0.667 at 0.8
        threshold = metrics.f1_max_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        self.assertAlmostEqual(threshold, 0.35)


if __name__ == "__main__":
    unittest.main()
