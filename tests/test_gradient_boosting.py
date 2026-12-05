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

from src import gradient_boosting as gb

FIXTURE = Path(__file__).parent / "fixtures" / "gradient_boosting_test.yaml"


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
        cfg = gb.load_config(FIXTURE)
        cfg["baseline"]["reg_lambda"] = 1
        with self.assertRaisesRegex(ValueError, "reg_lambda"):
            gb.validate_config(cfg)

    def test_rejects_data_sizes_that_do_not_multiply(self):
        cfg = gb.load_config(FIXTURE)
        cfg["data"]["fold_size"] += 1
        with self.assertRaisesRegex(ValueError, "data"):
            gb.validate_config(cfg)

    def test_rejects_unknown_round_rule(self):
        cfg = gb.load_config(FIXTURE)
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
        X_full, y_full = gb.load_train(self.cfg)[:2]
        X = X_full.sample(600, random_state=42)
        y = y_full.loc[X.index]
        tr, va = np.arange(600) < 450, np.arange(600) >= 450
        out = gb.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                          curve_max=100, step=50, score_at=[30, 100])
        self.assertEqual([row["n_trees"] for row in out["curve"]], [50, 100])
        self.assertEqual(sorted(out["scores"]), [30, 100])
        self.assertEqual(out["scores"][100]["valid_ap"], out["curve"][1]["valid_ap"])
        self.assertEqual(out["scores"][100]["train_ap"], out["curve"][1]["train_ap"])
        self.assertEqual(out["scores"][30]["valid_proba"].shape, (150,))
        with self.assertRaisesRegex(ValueError, "curve_max"):
            gb.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                        curve_max=100, step=50, score_at=[101])

    def test_fit_fold_predicts_once_per_tree_count_and_side(self):
        X_full, y_full = gb.load_train(self.cfg)[:2]
        X = X_full.sample(600, random_state=42)
        y = y_full.loc[X.index]
        tr, va = np.arange(600) < 450, np.arange(600) >= 450
        with mock.patch.object(LGBMClassifier, "predict_proba", autospec=True,
                               side_effect=LGBMClassifier.predict_proba) as spy:
            gb.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                        curve_max=100, step=50, score_at=[30, 100])
        # tree counts {30, 50, 100}, each scored once on train and once on valid
        self.assertEqual(spy.call_count, 6)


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
        summary = gb.summarize(pd.DataFrame(rows), gb.config_id(self.cfg["baseline"]))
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
        out = gb.summarize(log, gb.config_id(base)).set_index(["config_id", "scheme"])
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
        out = gb.summarize(log, "no_such_baseline")
        self.assertTrue(out["folds_up_vs_baseline"].isna().all())

    def test_simplicity_key_directions(self):
        order = self.cfg["simplicity_order"]
        varied = ["num_leaves", "min_child_samples", "preprocessing"]
        params = {**self.cfg["baseline"], "num_leaves": 31, "min_child_samples": 200,
                  "preprocessing": "B"}
        self.assertEqual(gb.simplicity_key(params, varied, order), (31, -200, 1))

    def test_two_param_simplest_within_tolerance(self):
        # best=(63,20,0.510,se 0.001) -> tol=0.002 -> band >= 0.508: (31,50), (31,200), (63,20)
        # outside: (15,200,0.5079). leaves ascending then min_child descending -> (31,200)
        chosen = gb.select_tolerance(self.pool(self.SPECS), self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(31, 200))

    def test_tolerance_uses_se_when_larger(self):
        # best se=0.004 -> tol=0.004 -> (15,200,0.5079) enters the band and wins
        specs = [(63, 20, 0.510, 0.004, 5)] + self.SPECS[1:]
        chosen = gb.select_tolerance(self.pool(specs), self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(15, 200))

    def test_incomplete_config_ineligible(self):
        # a 4-fold config with the highest mean (0.530) is skipped
        pool = self.pool(self.SPECS + [(127, 5, 0.530, 0.001, 4)])
        chosen = gb.select_tolerance(pool, self.varied, self.cfg, 5)
        self.assertEqual(chosen, self.cid(31, 200))

    def test_select_without_eligible_row_raises(self):
        pool = self.pool([(127, 5, 0.530, 0.001, 4)])
        with self.assertRaisesRegex(ValueError, "eligible"):
            gb.select_tolerance(pool, self.varied, self.cfg, 5)

    def test_beats_needs_gain_and_four_wins(self):
        ref, cand = self.params(31, 20), self.params(63, 20)
        base_aps = [0.500] * 5

        def verdict(cand_aps):
            log = pd.DataFrame(self.fold_rows(ref, base_aps) + self.fold_rows(cand, cand_aps))
            return gb.beats(log, gb.config_id(cand), gb.config_id(ref), self.cfg)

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
            gb.beats(log, gb.config_id(cand), gb.config_id(ref), self.cfg)


class EdgeRuleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = gb.load_config()
        self.base = self.cfg["baseline"]
        names = [r["name"] for r in self.cfg["rounds"]]
        self.index = {name: names.index(name) for name in names}
        self.used30 = {f"dummy-{i}" for i in range(30)}

    def pool(self, rows):
        """rows: (params overrides, mean AP) -> the columns the edge rule reads."""
        params = [{**self.base, **overrides} for overrides, _ in rows]
        return pd.DataFrame({"config_id": [gb.config_id(p) for p in params],
                             "params": [json.dumps(p, sort_keys=True) for p in params],
                             "valid_ap_mean": [ap for _, ap in rows]})

    def grid(self, best, **axes):
        """Cartesian grid over the given axes; `best` (a dict of overrides) gets AP 0.6, others 0.5."""
        keys = list(axes)
        rows = []
        for values in itertools.product(*(axes[k] for k in keys)):
            overrides = dict(zip(keys, values))
            rows.append((overrides, 0.6 if overrides == best else 0.5))
        return self.pool(rows)

    def with_rounds(self, *rounds):
        cfg = dict(self.cfg)
        cfg["rounds"] = list(self.cfg["rounds"]) + list(rounds)
        return cfg

    def test_group_rounds_returns_root_then_extensions_in_file_order(self):
        ext = {"name": "complexity_expand_num_leaves_high_1", "extends": "complexity"}
        cfg = self.with_rounds(ext)
        self.assertEqual([r["name"] for r in gb.group_rounds(cfg, "complexity")],
                         ["complexity", "complexity_expand_num_leaves_high_1"])

    def test_projected_total_counts_new_candidates_of_remaining_root_rounds(self):
        # upper bound from sampling on, current = (31 leaves, 20): sampling grid 9 - 1 (current is in
        # it) = 8, reg_lambda 3 - 1 = 2, class_weight 2 - 1 = 1, num_leaves_recheck 2 steps,
        # n_estimators_recheck 4 offsets; extension rounds are not counted
        total = gb.projected_total(self.cfg, self.used30, self.index["sampling"], self.base)
        self.assertEqual(total, 30 + 8 + 2 + 1 + 2 + 4)

    def test_projected_total_counts_candidates_already_in_used_ids(self):
        # the 9 sampling configs are all logged already, yet later rounds run around the CHOSEN
        # config, so the projection still counts all 17 candidates of the remaining rounds
        used = {gb.config_id(c) for c in gb.round_candidates(self.cfg["rounds"][self.index["sampling"]],
                                                              self.base)}
        total = gb.projected_total(self.cfg, used, self.index["sampling"], self.base)
        self.assertEqual(total, 9 + 8 + 2 + 1 + 2 + 4)

    def test_projected_total_counts_relative_steps_that_fall_off_the_ladder(self):
        # num_leaves=4 is the ladder floor: num_leaves_recheck is projected with both steps (2)
        total = gb.projected_total(self.cfg, set(), self.index["num_leaves_recheck"],
                                   {**self.base, "num_leaves": 4})
        self.assertEqual(total, 2 + 4)

    def test_real_config_first_n_estimators_expansion_fits_the_budget(self):
        # 20 configs used after n_estimators; 29 projected for the rest; +5 for the expansion = 54
        used20 = {f"dummy-{i}" for i in range(20)}
        pool = self.pool([({"n_estimators": v}, 0.6 if v == 1000 else 0.5) for v in range(50, 1001, 50)])
        self.assertEqual(gb.projected_total(self.cfg, used20, self.index["preprocessing"], self.base), 49)
        new, skipped = gb.propose_expansions(self.cfg, "n_estimators", pool, self.base, used20,
                                             self.index["preprocessing"])
        self.assertEqual([r["name"] for r in new], ["n_estimators_expand_n_estimators_high_1"])
        self.assertEqual(skipped, [])

    def test_num_leaves_edge_expands_with_all_min_child_samples(self):
        pool = self.grid({"num_leaves": 63, "min_child_samples": 50},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        new, skipped = gb.propose_expansions(self.cfg, "complexity", pool, self.base,
                                             self.used30, self.index["sampling"])
        self.assertEqual([r["name"] for r in new], ["complexity_expand_num_leaves_high_1"])
        self.assertEqual(new[0]["params"],
                         {"num_leaves": [127], "min_child_samples": [20, 50, 100, 200]})
        self.assertEqual(new[0]["extends"], "complexity")
        self.assertEqual(new[0]["rule"], "tolerance")
        self.assertEqual(new[0]["expansion"], {"param": "num_leaves", "side": "high", "step": 1})
        self.assertEqual(new[0]["reason"], "Quy tắc mép: tốt nhất ở mép high của num_leaves (63)")
        self.assertEqual(skipped, [])

    def test_second_expansion_uses_next_declared_step(self):
        first = {"name": "complexity_expand_num_leaves_high_1", "extends": "complexity",
                 "expansion": {"param": "num_leaves", "side": "high", "step": 1}}
        pool = self.grid({"num_leaves": 127, "min_child_samples": 50},
                         num_leaves=[15, 31, 63, 127], min_child_samples=[20, 50, 100, 200])
        new, _ = gb.propose_expansions(self.with_rounds(first), "complexity", pool, self.base,
                                       self.used30, self.index["sampling"])
        self.assertEqual([r["name"] for r in new], ["complexity_expand_num_leaves_high_2"])
        self.assertEqual(new[0]["params"]["num_leaves"], [255])

    def test_second_expansion_then_stop(self):
        done = [{"name": f"complexity_expand_num_leaves_high_{k}", "extends": "complexity",
                 "expansion": {"param": "num_leaves", "side": "high", "step": k}} for k in (1, 2)]
        pool = self.grid({"num_leaves": 255, "min_child_samples": 50},
                         num_leaves=[15, 31, 63, 127, 255], min_child_samples=[20, 50, 100, 200])
        result = gb.propose_expansions(self.with_rounds(*done), "complexity", pool, self.base,
                                       self.used30, self.index["sampling"])
        self.assertEqual(result, ([], []))

    def test_subsample_upper_bound_not_expanded(self):
        pool = self.grid({"subsample": 1.0, "colsample_bytree": 0.8},
                         subsample=[1.0, 0.8, 0.6], colsample_bytree=[1.0, 0.8, 0.5])
        result = gb.propose_expansions(self.cfg, "sampling", pool, self.base,
                                       self.used30, self.index["reg_lambda"])
        self.assertEqual(result, ([], []))

    def test_subsample_lower_edge_expands_with_all_colsample_values(self):
        pool = self.grid({"subsample": 0.6, "colsample_bytree": 0.8},
                         subsample=[1.0, 0.8, 0.6], colsample_bytree=[1.0, 0.8, 0.5])
        new, _ = gb.propose_expansions(self.cfg, "sampling", pool, self.base,
                                       self.used30, self.index["reg_lambda"])
        self.assertEqual(new[0]["params"], {"subsample": [0.4], "colsample_bytree": [1.0, 0.8, 0.5]})

    def test_expansion_over_budget_is_skipped(self):
        pool = self.grid({"num_leaves": 63, "min_child_samples": 50},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        used58 = {f"dummy-{i}" for i in range(58)}
        new, skipped = gb.propose_expansions(self.cfg, "complexity", pool, self.base,
                                             used58, len(self.cfg["rounds"]))
        self.assertEqual(new, [])
        self.assertEqual(skipped, [{"round": "complexity", "param": "num_leaves", "side": "high",
                                    "new_configs": 4, "projected_total": 62}])

    def test_simultaneous_expansions_are_budgeted_cumulatively(self):
        # best at num_leaves=63 (high) and min_child_samples=20 (low): 4 + 3 new configs
        pool = self.grid({"num_leaves": 63, "min_child_samples": 20},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        used54 = {f"dummy-{i}" for i in range(54)}
        new, skipped = gb.propose_expansions(self.cfg, "complexity", pool, self.base,
                                             used54, len(self.cfg["rounds"]))
        self.assertEqual([r["name"] for r in new], ["complexity_expand_num_leaves_high_1"])
        self.assertEqual(skipped, [{"round": "complexity", "param": "min_child_samples",
                                    "side": "low", "new_configs": 3, "projected_total": 61}])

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

    def test_num_leaves_recheck_expands_in_ladder_steps_from_recheck_center(self):
        pool = self.pool([({"num_leaves": 15}, 0.5), ({"num_leaves": 31}, 0.5), ({"num_leaves": 63}, 0.6)])
        new, _ = gb.propose_expansions(self.cfg, "num_leaves_recheck", pool, self.base,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(new[0]["name"], "num_leaves_recheck_expand_num_leaves_high_1")
        self.assertEqual(new[0]["params"], {"num_leaves": [127]})
        # a later pool whose best is 127 -> step 2 = +3 ladder steps from the same center = 255
        first = {"name": new[0]["name"], "extends": "num_leaves_recheck", "expansion": new[0]["expansion"]}
        pool = self.pool([({"num_leaves": v}, 0.6 if v == 127 else 0.5) for v in (15, 31, 63, 127)])
        again, _ = gb.propose_expansions(self.with_rounds(first), "num_leaves_recheck", pool, self.base,
                                         self.used30, len(self.cfg["rounds"]))
        self.assertEqual(again[0]["params"], {"num_leaves": [255]})

    def test_n_estimators_recheck_expands_in_trees_from_recheck_center(self):
        pool = self.pool([({"n_estimators": v}, 0.6 if v == 300 else 0.5)
                          for v in (100, 150, 200, 250, 300)])
        new, _ = gb.propose_expansions(self.cfg, "n_estimators_recheck", pool, self.base,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(new[0]["params"], {"n_estimators": [350]})

    def test_relative_expansion_outside_ladder_is_dropped_silently(self):
        current = {**self.base, "num_leaves": 127}
        pool = self.pool([({"num_leaves": v}, 0.6 if v == 255 else 0.5) for v in (63, 127, 255)])
        result = gb.propose_expansions(self.cfg, "num_leaves_recheck", pool, current,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(result, ([], []))


class FinalStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.config_path = self.tmp / "config.yaml"
        shutil.copy(FIXTURE, self.config_path)
        self.cfg = gb.load_config(self.config_path)
        self.params = self.cfg["baseline"]

    def with_final(self):
        cfg = gb.load_config(self.config_path)
        gb.freeze(cfg, self.config_path, gb.config_id(self.params), self.params, 0.51, 0.003, 0.35)
        return gb.load_config(self.config_path)

    def test_f1_threshold_hand_value(self):
        # F1 at 0.35 is 0.8, above 0.667 at 0.1/0.4 and 0.667 at 0.8
        threshold = gb.f1_max_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        self.assertAlmostEqual(threshold, 0.35)

    def test_freeze_writes_once(self):
        cfg = self.with_final()
        self.assertEqual(cfg["final"], {"config_id": gb.config_id(self.params),
                                        "params": self.params, "threshold": 0.35,
                                        "cv_ap": 0.51, "cv_ap_se": 0.003})
        with self.assertRaises(ValueError):
            gb.freeze(cfg, self.config_path, "id", self.params, 0.51, 0.003, 0.35)

    def test_test_stage_refuses_without_final(self):
        with self.assertRaisesRegex(ValueError, "final"):
            gb.final_fit_and_test(self.cfg, self.config_path, self.tmp, self.tmp)

    def test_test_stage_refuses_second_run(self):
        cfg = self.with_final()
        (self.tmp / "test_metrics.csv").write_text("model\n")
        with self.assertRaises(FileExistsError):
            gb.final_fit_and_test(cfg, self.config_path, self.tmp, self.tmp)

    def test_report_only_refuses_without_final(self):
        with self.assertRaisesRegex(ValueError, "final"):
            gb.run_report_only(self.cfg, self.config_path, None, None, None, self.tmp)

    def test_report_only_curve_covers_frozen_tree_count(self):
        X, y, folds = gb.load_train(self.cfg)
        X = X.sample(300, random_state=42)
        y, folds = y.loc[X.index], folds.loc[X.index].copy()
        folds["variant_fold"] = folds["variant_fold"] % 2 + 1
        params = {**self.params, "n_estimators": 150}
        cfg = gb.load_config(self.config_path)
        gb.freeze(cfg, self.config_path, gb.config_id(params), params, 0.5, 0.01, 0.3)
        gb.run_report_only(gb.load_config(self.config_path), self.config_path, X, y, folds, self.tmp / "out")
        curves = pd.read_csv(self.tmp / "out" / "report_only_curves.csv")
        top = curves[curves["variant_label"] == "learning_rate=0.1"]["n_trees"].max()
        self.assertEqual(top, 150)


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


class SmokeTests(unittest.TestCase):
    """End-to-end CV on 2,000 train rows with two folds and the small fixture config."""

    @classmethod
    def setUpClass(cls):
        X, y, folds = gb.load_train(gb.load_config(FIXTURE))
        cls.X = X.sample(2000, random_state=42)
        cls.y = y.loc[cls.X.index]
        cls.folds = folds.loc[cls.X.index].copy()
        for column in ("variant_fold", "gene_fold"):
            cls.folds[column] = (cls.folds[column] % 2) + 1
        cls._shared = tempfile.TemporaryDirectory()
        cls.shared = Path(cls._shared.name)
        cls.shared_out = cls.run_fixture(cls.shared)
        cls.shared_folds = pd.read_csv(cls.shared / "out" / "cv_folds.csv")

    @classmethod
    def tearDownClass(cls):
        cls._shared.cleanup()

    @classmethod
    def run_fixture(cls, tmp):
        config_path = Path(tmp) / "config.yaml"
        shutil.copy(FIXTURE, config_path)
        cfg = gb.load_config(config_path)
        return gb.run_cv(cfg, config_path, cls.X, cls.y, cls.folds, Path(tmp) / "out")

    @staticmethod
    def cfg_baseline():
        return gb.load_config(FIXTURE)["baseline"]

    def test_smoke_cv_outputs(self):
        out, tmp = self.shared_out, self.shared / "out"
        self.assertEqual(out.status, "done")
        folds = self.shared_folds
        self.assertEqual(folds.columns.tolist(), gb.FOLD_COLUMNS)
        v = folds[folds.scheme == "variant"]
        self.assertEqual(len(v), 6 * 2)  # 2 (trees) + 1 (B) + 3 (new complexity) configs x 2 folds
        self.assertFalse(v[["train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc"]]
                         .isna().any().any())
        g = folds[folds.scheme == "gene"]
        self.assertNotEqual(out.selected_id, out.baseline_id)
        self.assertEqual(len(g), 2 * 2)  # baseline + selected configs x 2 folds
        self.assertEqual(set(g.config_id), {out.baseline_id, out.selected_id})
        self.assertEqual(set(g["round"]), {"gene_diagnostic"})
        curves = pd.read_csv(tmp / "tree_curves.csv")
        self.assertTrue((curves[curves.scheme == "variant"].groupby(["config_id", "fold"]).size() == 2).all())
        self.assertTrue((pd.read_csv(tmp / "cv_summary.csv").groupby(["config_id", "scheme"]).size() == 1).all())

    def test_current_choice_in_pool_not_rerun(self):
        # the (31 leaves, min_child 20) config entering `complexity` is logged once, under the
        # earlier round that fitted it, yet it is still one of the pool rows complexity selects from
        current_id = gb.config_id({**self.cfg_baseline(), "n_estimators": 50})
        v = self.shared_folds[self.shared_folds.scheme == "variant"]
        rows = v[v.config_id == current_id]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows["round"].iloc[0], "n_estimators")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gb, "select_tolerance", wraps=gb.select_tolerance) as spy:
            self.run_fixture(tmp)
        pools = [call.args[0] for call in spy.call_args_list
                 if call.args[1] == ["num_leaves", "min_child_samples"]]
        self.assertEqual(len(pools), 1)
        self.assertEqual(len(pools[0]), 4)  # 3 new complexity configs + current
        self.assertIn(current_id, set(pools[0]["config_id"]))

    def test_resume_skips_logged_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_fixture(tmp)
            first = pd.read_csv(Path(tmp) / "out" / "cv_folds.csv")
            self.run_fixture(tmp)
            second = pd.read_csv(Path(tmp) / "out" / "cv_folds.csv")
        pd.testing.assert_frame_equal(first, second)

    def test_rerun_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_fixture(tmp)
            other = pd.read_csv(Path(tmp) / "out" / "cv_folds.csv")
        pd.testing.assert_frame_equal(self.shared_folds.drop(columns="fit_seconds"),
                                      other.drop(columns="fit_seconds"))

    def test_needs_commit_inserts_expansion_round(self):
        expansion = {"name": "complexity_expand_num_leaves_high_1", "extends": "complexity",
                     "reason": "test", "rule": "tolerance",
                     "expansion": {"param": "num_leaves", "side": "high", "step": 1},
                     "params": {"num_leaves": [63], "min_child_samples": [20, 50]}}

        def propose(cfg, group, *args):
            return ([expansion], []) if group == "complexity" else ([], [])

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gb, "git_commit", return_value="1234e56"):
            with mock.patch.object(gb, "propose_expansions", side_effect=propose):
                out = self.run_fixture(tmp)
            saved = gb.load_config(Path(tmp) / "config.yaml")
            before = gb._read_log(Path(tmp) / "out" / "cv_folds.csv", gb.FOLD_COLUMNS)
            # resume on the saved config, real expansion rule, a different commit
            with mock.patch.object(gb, "git_commit", return_value="abcdef0"), \
                    mock.patch.object(gb, "select_tolerance", wraps=gb.select_tolerance) as spy:
                resumed = gb.run_cv(saved, Path(tmp) / "config.yaml", self.X, self.y, self.folds,
                                    Path(tmp) / "out")
            after = gb._read_log(Path(tmp) / "out" / "cv_folds.csv", gb.FOLD_COLUMNS)
        self.assertEqual((out.status, out.new_rounds), ("needs_commit", [expansion["name"]]))
        self.assertEqual([r["name"] for r in saved["rounds"]],
                         ["n_estimators", "preprocessing", "complexity", expansion["name"]])
        self.assertEqual(len(before), 6 * 2)
        self.assertEqual(set(before["round"]), {"n_estimators", "preprocessing", "complexity"})
        self.assertEqual(resumed.status, "done")
        # earlier rows unchanged (git_commit kept as the string "1234e56", fit_seconds kept)
        pd.testing.assert_frame_equal(after.iloc[:len(before)], before)
        self.assertEqual(set(before["git_commit"]), {"1234e56"})
        new_rows = after.iloc[len(before):]
        variant_new = new_rows[new_rows.scheme == "variant"]
        self.assertEqual(set(variant_new["round"]), {expansion["name"]})
        self.assertEqual(len(variant_new), 2 * 2)  # (63, 20) and (63, 50) x 2 folds
        self.assertEqual(set(variant_new["git_commit"]), {"abcdef0"})
        pools = [c.args[0] for c in spy.call_args_list if c.args[1] == ["num_leaves", "min_child_samples"]]
        self.assertEqual(len(pools), 1)
        self.assertEqual(len(pools[0]), 6)  # current + 3 complexity + 2 expansion configs
        self.assertEqual(set(variant_new["config_id"]) - set(pools[0]["config_id"]), set())

    def test_budget_guard_stops_before_fitting_a_round_that_would_exceed_it(self):
        cfg = gb.load_config(FIXTURE)
        cfg["selection"]["budget"] = 3  # n_estimators 2 + preprocessing 1 = 3; complexity adds 3
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            gb.save_config(cfg, config_path)
            with self.assertRaisesRegex(RuntimeError, "complexity.*6"):
                gb.run_cv(cfg, config_path, self.X, self.y, self.folds, Path(tmp) / "out")
            logged = pd.read_csv(Path(tmp) / "out" / "cv_folds.csv")
        self.assertEqual(set(logged["round"]), {"n_estimators", "preprocessing"})


class LogHandlingTests(unittest.TestCase):
    def test_write_skipped_dedupes_on_round_param_side_keeping_first(self):
        note = {"round": "complexity", "param": "num_leaves", "side": "high", "new_configs": 4}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skipped.csv"
            gb._write_skipped(path, [{**note, "projected_total": 62}])
            gb._write_skipped(path, [{**note, "projected_total": 70},
                                     {**note, "side": "low", "projected_total": 65}])
            rows = pd.read_csv(path)
        self.assertEqual(rows[["side", "projected_total"]].values.tolist(), [["high", 62], ["low", 65]])


if __name__ == "__main__":
    unittest.main()
