import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
