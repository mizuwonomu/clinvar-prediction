import copy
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

from src.gradient_boosting import evaluate as ev
from src.gradient_boosting import model as gb
from src.gradient_boosting import metrics
from . import support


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
        self.assertEqual(ev.curve_max_for(self.cfg, cand), 1100)
        self.assertEqual(ev.curve_points(1100, 50)[-1], 1100)
        self.assertEqual(len(ev.curve_points(100, 50)), 2)

    def test_fit_fold_scores_curve_and_requested_points(self):
        X_full, y_full = gb.load_train(self.cfg)[:2]
        X = X_full.sample(600, random_state=42)
        y = y_full.loc[X.index]
        tr, va = np.arange(600) < 450, np.arange(600) >= 450
        out = ev.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                          curve_max=100, step=50, score_at=[30, 100])
        self.assertEqual([row["n_trees"] for row in out["curve"]], [50, 100])
        self.assertEqual(sorted(out["scores"]), [30, 100])
        self.assertEqual(out["scores"][100]["valid_ap"], out["curve"][1]["valid_ap"])
        self.assertEqual(out["scores"][100]["train_ap"], out["curve"][1]["train_ap"])
        self.assertEqual(out["scores"][30]["valid_proba"].shape, (150,))
        with self.assertRaisesRegex(ValueError, "curve_max"):
            ev.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                        curve_max=100, step=50, score_at=[101])

    def test_fit_fold_predicts_once_per_tree_count_and_side(self):
        X_full, y_full = gb.load_train(self.cfg)[:2]
        X = X_full.sample(600, random_state=42)
        y = y_full.loc[X.index]
        tr, va = np.arange(600) < 450, np.arange(600) >= 450
        with mock.patch.object(LGBMClassifier, "predict_proba", autospec=True,
                               side_effect=LGBMClassifier.predict_proba) as spy:
            ev.fit_fold(self.cfg, self.cfg["baseline"], X[tr], y[tr], X[va], y[va],
                        curve_max=100, step=50, score_at=[30, 100])
        # tree counts {30, 50, 100}, each scored once on train and once on valid
        self.assertEqual(spy.call_count, 6)


class EdgeRuleTests(unittest.TestCase):
    def setUp(self):
        # the declared grid: drop extension rounds the CV run has written into the live config,
        # and pin a 60-config cap so the budget mechanism is tested whatever the live value is
        self.cfg = copy.deepcopy(gb.load_config())
        self.cfg["rounds"] = [r for r in self.cfg["rounds"] if "extends" not in r]
        self.cfg["selection"]["budget"] = 60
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
        self.assertEqual([r["name"] for r in ev.group_rounds(cfg, "complexity")],
                         ["complexity", "complexity_expand_num_leaves_high_1"])

    def test_projected_total_counts_new_candidates_of_remaining_root_rounds(self):
        # upper bound from sampling on, current = (31 leaves, 20): sampling grid 9 - 1 (current is in
        # it) = 8, reg_lambda 3 - 1 = 2, class_weight 2 - 1 = 1, num_leaves_recheck 2 steps,
        # n_estimators_recheck 4 offsets; extension rounds are not counted
        total = ev.projected_total(self.cfg, self.used30, self.index["sampling"], self.base)
        self.assertEqual(total, 30 + 8 + 2 + 1 + 2 + 4)

    def test_projected_total_counts_candidates_already_in_used_ids(self):
        # the 9 sampling configs are all logged already, yet later rounds run around the CHOSEN
        # config, so the projection still counts all 17 candidates of the remaining rounds
        used = {gb.config_id(c) for c in gb.round_candidates(self.cfg["rounds"][self.index["sampling"]],
                                                              self.base)}
        total = ev.projected_total(self.cfg, used, self.index["sampling"], self.base)
        self.assertEqual(total, 9 + 8 + 2 + 1 + 2 + 4)

    def test_projected_total_counts_relative_steps_that_fall_off_the_ladder(self):
        # num_leaves=4 is the ladder floor: num_leaves_recheck is projected with both steps (2)
        total = ev.projected_total(self.cfg, set(), self.index["num_leaves_recheck"],
                                   {**self.base, "num_leaves": 4})
        self.assertEqual(total, 2 + 4)

    def test_real_config_first_n_estimators_expansion_fits_the_budget(self):
        # 20 configs used after n_estimators; 29 projected for the rest; +5 for the expansion = 54
        used20 = {f"dummy-{i}" for i in range(20)}
        pool = self.pool([({"n_estimators": v}, 0.6 if v == 1000 else 0.5) for v in range(50, 1001, 50)])
        self.assertEqual(ev.projected_total(self.cfg, used20, self.index["preprocessing"], self.base), 49)
        new, skipped = ev.propose_expansions(self.cfg, "n_estimators", pool, self.base, used20,
                                             self.index["preprocessing"])
        self.assertEqual([r["name"] for r in new], ["n_estimators_expand_n_estimators_high_1"])
        self.assertEqual(skipped, [])

    def test_num_leaves_edge_expands_with_all_min_child_samples(self):
        pool = self.grid({"num_leaves": 63, "min_child_samples": 50},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        new, skipped = ev.propose_expansions(self.cfg, "complexity", pool, self.base,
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
        new, _ = ev.propose_expansions(self.with_rounds(first), "complexity", pool, self.base,
                                       self.used30, self.index["sampling"])
        self.assertEqual([r["name"] for r in new], ["complexity_expand_num_leaves_high_2"])
        self.assertEqual(new[0]["params"]["num_leaves"], [255])

    def test_second_expansion_then_stop(self):
        done = [{"name": f"complexity_expand_num_leaves_high_{k}", "extends": "complexity",
                 "expansion": {"param": "num_leaves", "side": "high", "step": k}} for k in (1, 2)]
        pool = self.grid({"num_leaves": 255, "min_child_samples": 50},
                         num_leaves=[15, 31, 63, 127, 255], min_child_samples=[20, 50, 100, 200])
        result = ev.propose_expansions(self.with_rounds(*done), "complexity", pool, self.base,
                                       self.used30, self.index["sampling"])
        self.assertEqual(result, ([], []))

    def test_subsample_upper_bound_not_expanded(self):
        pool = self.grid({"subsample": 1.0, "colsample_bytree": 0.8},
                         subsample=[1.0, 0.8, 0.6], colsample_bytree=[1.0, 0.8, 0.5])
        result = ev.propose_expansions(self.cfg, "sampling", pool, self.base,
                                       self.used30, self.index["reg_lambda"])
        self.assertEqual(result, ([], []))

    def test_subsample_lower_edge_expands_with_all_colsample_values(self):
        pool = self.grid({"subsample": 0.6, "colsample_bytree": 0.8},
                         subsample=[1.0, 0.8, 0.6], colsample_bytree=[1.0, 0.8, 0.5])
        new, _ = ev.propose_expansions(self.cfg, "sampling", pool, self.base,
                                       self.used30, self.index["reg_lambda"])
        self.assertEqual(new[0]["params"], {"subsample": [0.4], "colsample_bytree": [1.0, 0.8, 0.5]})

    def test_expansion_over_budget_is_skipped(self):
        pool = self.grid({"num_leaves": 63, "min_child_samples": 50},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        used58 = {f"dummy-{i}" for i in range(58)}
        new, skipped = ev.propose_expansions(self.cfg, "complexity", pool, self.base,
                                             used58, len(self.cfg["rounds"]))
        self.assertEqual(new, [])
        self.assertEqual(skipped, [{"round": "complexity", "param": "num_leaves", "side": "high",
                                    "new_configs": 4, "projected_total": 62}])

    def test_simultaneous_expansions_are_budgeted_cumulatively(self):
        # best at subsample=0.6 and colsample_bytree=0.5 (both low edges): 3 + 3 new configs;
        # 47 used + 9 projected (reg_lambda 2, class_weight 1, rechecks 2 + 4) + 3 = 59 fits, + 3 more = 62
        pool = self.grid({"subsample": 0.6, "colsample_bytree": 0.5},
                         subsample=[1.0, 0.8, 0.6], colsample_bytree=[1.0, 0.8, 0.5])
        used47 = {f"dummy-{i}" for i in range(47)}
        new, skipped = ev.propose_expansions(self.cfg, "sampling", pool, self.base,
                                             used47, self.index["reg_lambda"])
        self.assertEqual([r["name"] for r in new], ["sampling_expand_subsample_low_1"])
        self.assertEqual(skipped, [{"round": "sampling", "param": "colsample_bytree",
                                    "side": "low", "new_configs": 3, "projected_total": 62}])

    def test_no_budget_cap_when_budget_is_null(self):
        self.cfg["selection"]["budget"] = None
        pool = self.grid({"num_leaves": 63, "min_child_samples": 50},
                         num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100, 200])
        used58 = {f"dummy-{i}" for i in range(58)}
        new, skipped = ev.propose_expansions(self.cfg, "complexity", pool, self.base,
                                             used58, len(self.cfg["rounds"]))
        self.assertEqual([r["name"] for r in new], ["complexity_expand_num_leaves_high_1"])
        self.assertEqual(skipped, [])

    def test_num_leaves_recheck_expands_in_ladder_steps_from_recheck_center(self):
        pool = self.pool([({"num_leaves": 15}, 0.5), ({"num_leaves": 31}, 0.5), ({"num_leaves": 63}, 0.6)])
        new, _ = ev.propose_expansions(self.cfg, "num_leaves_recheck", pool, self.base,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(new[0]["name"], "num_leaves_recheck_expand_num_leaves_high_1")
        self.assertEqual(new[0]["params"], {"num_leaves": [127]})
        # a later pool whose best is 127 -> step 2 = +3 ladder steps from the same center = 255
        first = {"name": new[0]["name"], "extends": "num_leaves_recheck", "expansion": new[0]["expansion"]}
        pool = self.pool([({"num_leaves": v}, 0.6 if v == 127 else 0.5) for v in (15, 31, 63, 127)])
        again, _ = ev.propose_expansions(self.with_rounds(first), "num_leaves_recheck", pool, self.base,
                                         self.used30, len(self.cfg["rounds"]))
        self.assertEqual(again[0]["params"], {"num_leaves": [255]})

    def test_n_estimators_recheck_expands_in_trees_from_recheck_center(self):
        pool = self.pool([({"n_estimators": v}, 0.6 if v == 300 else 0.5)
                          for v in (100, 150, 200, 250, 300)])
        new, _ = ev.propose_expansions(self.cfg, "n_estimators_recheck", pool, self.base,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(new[0]["params"], {"n_estimators": [350]})

    def test_relative_expansion_outside_ladder_is_dropped_silently(self):
        current = {**self.base, "num_leaves": 127}
        pool = self.pool([({"num_leaves": v}, 0.6 if v == 255 else 0.5) for v in (63, 127, 255)])
        result = ev.propose_expansions(self.cfg, "num_leaves_recheck", pool, current,
                                       self.used30, len(self.cfg["rounds"]))
        self.assertEqual(result, ([], []))


class FinalStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.config_path = self.tmp / "config.yaml"
        shutil.copy(support.FIXTURE, self.config_path)
        self.cfg = gb.load_config(self.config_path)
        self.params = self.cfg["baseline"]

    def with_final(self):
        cfg = gb.load_config(self.config_path)
        ev.freeze(cfg, self.config_path, gb.config_id(self.params), self.params, 0.51, 0.003, 0.35)
        return gb.load_config(self.config_path)

    def test_freeze_writes_once(self):
        cfg = self.with_final()
        self.assertEqual(cfg["final"], {"config_id": gb.config_id(self.params),
                                        "params": self.params, "threshold": 0.35,
                                        "cv_ap": 0.51, "cv_ap_se": 0.003})
        with self.assertRaises(ValueError):
            ev.freeze(cfg, self.config_path, "id", self.params, 0.51, 0.003, 0.35)

    def test_test_stage_refuses_without_final(self):
        with self.assertRaisesRegex(ValueError, "final"):
            ev.final_fit_and_test(self.cfg, self.config_path, self.tmp, self.tmp)

    def test_test_stage_refuses_second_run(self):
        cfg = self.with_final()
        (self.tmp / "test_metrics.csv").write_text("model\n")
        with self.assertRaises(FileExistsError):
            ev.final_fit_and_test(cfg, self.config_path, self.tmp, self.tmp)

    def test_test_stage_refuses_when_only_predictions_exist(self):
        cfg = self.with_final()
        (self.tmp / "test_predictions.csv").write_text("source_row,y,proba\n")
        with self.assertRaisesRegex(FileExistsError, "test_predictions.csv"):
            ev.final_fit_and_test(cfg, self.config_path, self.tmp, self.tmp)

    def test_report_only_refuses_without_final(self):
        with self.assertRaisesRegex(ValueError, "final"):
            ev.run_report_only(self.cfg, self.config_path, None, None, None, self.tmp)

    def test_report_only_curve_covers_frozen_tree_count(self):
        X, y, folds = gb.load_train(self.cfg)
        X = X.sample(300, random_state=42)
        y, folds = y.loc[X.index], folds.loc[X.index].copy()
        folds["variant_fold"] = folds["variant_fold"] % 2 + 1
        params = {**self.params, "n_estimators": 150}
        cfg = gb.load_config(self.config_path)
        ev.freeze(cfg, self.config_path, gb.config_id(params), params, 0.5, 0.01, 0.3)
        ev.run_report_only(gb.load_config(self.config_path), self.config_path, X, y, folds, self.tmp / "out")
        curves = pd.read_csv(self.tmp / "out" / "report_only_curves.csv")
        top = curves[curves["variant_label"] == "learning_rate=0.1"]["n_trees"].max()
        self.assertEqual(top, 150)


class SmokeTests(unittest.TestCase):
    """End-to-end CV on 2,000 train rows with two folds and the small fixture config."""

    @classmethod
    def setUpClass(cls):
        X, y, folds = gb.load_train(gb.load_config(support.FIXTURE))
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
        shutil.copy(support.FIXTURE, config_path)
        cfg = gb.load_config(config_path)
        return ev.run_cv(cfg, config_path, cls.X, cls.y, cls.folds, Path(tmp) / "out")

    @staticmethod
    def cfg_baseline():
        return gb.load_config(support.FIXTURE)["baseline"]

    def test_smoke_cv_outputs(self):
        out, tmp = self.shared_out, self.shared / "out"
        self.assertEqual(out.status, "done")
        folds = self.shared_folds
        self.assertEqual(folds.columns.tolist(), ev.FOLD_COLUMNS)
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
                mock.patch.object(metrics, "select_tolerance", wraps=metrics.select_tolerance) as spy:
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
                mock.patch.object(ev, "git_commit", return_value="1234e56"):
            with mock.patch.object(ev, "propose_expansions", side_effect=propose):
                out = self.run_fixture(tmp)
            saved = gb.load_config(Path(tmp) / "config.yaml")
            before = ev._read_log(Path(tmp) / "out" / "cv_folds.csv", ev.FOLD_COLUMNS)
            # resume on the saved config, real expansion rule, a different commit
            with mock.patch.object(ev, "git_commit", return_value="abcdef0"), \
                    mock.patch.object(metrics, "select_tolerance", wraps=metrics.select_tolerance) as spy:
                resumed = ev.run_cv(saved, Path(tmp) / "config.yaml", self.X, self.y, self.folds,
                                    Path(tmp) / "out")
            after = ev._read_log(Path(tmp) / "out" / "cv_folds.csv", ev.FOLD_COLUMNS)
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
        cfg = gb.load_config(support.FIXTURE)
        cfg["selection"]["budget"] = 3  # n_estimators 2 + preprocessing 1 = 3; complexity adds 3
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            gb.save_config(cfg, config_path)
            with self.assertRaisesRegex(RuntimeError, "complexity.*6"):
                ev.run_cv(cfg, config_path, self.X, self.y, self.folds, Path(tmp) / "out")
            logged = pd.read_csv(Path(tmp) / "out" / "cv_folds.csv")
        self.assertEqual(set(logged["round"]), {"n_estimators", "preprocessing"})


class RunCvGuardTests(unittest.TestCase):
    def test_run_cv_refuses_a_repo_config_reported_uncommitted(self):
        config_path = ev.ROOT / "configs" / "gradient_boosting.yaml"
        cfg = gb.load_config(config_path)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with mock.patch.object(ev, "config_is_uncommitted", return_value=True):
                with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                    ev.run_cv(cfg, config_path, None, None, None, out)
            self.assertFalse(out.exists())

    def test_freeze_selected_refuses_when_cv_needs_a_commit(self):
        pending = ev.CvOutcome("needs_commit", None, None, "baseline", ["round_expand"], [])
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            shutil.copy(support.FIXTURE, config_path)
            cfg = gb.load_config(config_path)
            with mock.patch.object(ev, "run_cv", return_value=pending):
                with self.assertRaisesRegex(RuntimeError, "needs_commit"):
                    ev.freeze_selected(cfg, config_path, None, None, None, Path(tmp) / "out")
            self.assertIsNone(gb.load_config(config_path)["final"])


    def test_freeze_selected_saves_out_of_fold_predictions(self):
        params = gb.load_config(support.FIXTURE)["baseline"]
        done = ev.CvOutcome("done", gb.config_id(params), params, gb.config_id(params), [], [])
        X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]}, index=pd.Index([10, 11, 12, 13], name="source_row"))
        y = pd.Series([0, 1, 0, 1], index=X.index, name="CLASS")
        folds = pd.DataFrame({"variant_fold": [1, 2, 1, 2]}, index=X.index)
        proba = np.array([0.1, 0.8, 0.4, 0.35])
        with tempfile.TemporaryDirectory() as tmp:
            config_path, out = Path(tmp) / "config.yaml", Path(tmp) / "out"
            shutil.copy(support.FIXTURE, config_path)
            out.mkdir()
            pd.DataFrame([{"config_id": done.selected_id, "scheme": "variant", "valid_ap_mean": 0.5,
                           "valid_ap_se": 0.01}]).to_csv(out / "cv_summary.csv", index=False)
            with mock.patch.object(ev, "run_cv", return_value=done), \
                    mock.patch.object(ev, "out_of_fold_proba", return_value=proba):
                ev.freeze_selected(gb.load_config(config_path), config_path, X, y, folds, out)
            saved = pd.read_csv(out / "oof_predictions.csv")
        self.assertEqual(saved.columns.tolist(), ["source_row", "variant_fold", "y", "proba"])
        self.assertEqual(saved["source_row"].tolist(), [10, 11, 12, 13])
        self.assertEqual(saved["variant_fold"].tolist(), [1, 2, 1, 2])
        np.testing.assert_allclose(saved["proba"], proba)

class LogHandlingTests(unittest.TestCase):
    def test_write_skipped_dedupes_on_round_param_side_keeping_first(self):
        note = {"round": "complexity", "param": "num_leaves", "side": "high", "new_configs": 4}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skipped.csv"
            ev._write_skipped(path, [{**note, "projected_total": 62}])
            ev._write_skipped(path, [{**note, "projected_total": 70},
                                     {**note, "side": "low", "projected_total": 65}])
            rows = pd.read_csv(path)
        self.assertEqual(rows[["side", "projected_total"]].values.tolist(), [["high", 62], ["low", 65]])


if __name__ == "__main__":
    unittest.main()
