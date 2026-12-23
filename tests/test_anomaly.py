import unittest

import pandas as pd

from arthapulse.anomaly import bar_features, score_against_history
from scripts.evaluate_causal_ablation import generate_synthetic_universe


class TestAnomaly(unittest.TestCase):
    def test_features_do_not_use_the_future(self):
        df = next(iter(generate_synthetic_universe(1, 200).values()))
        full = bar_features(df)
        for k in (80, 140, 199):
            pd.testing.assert_frame_equal(bar_features(df.iloc[:k]), full.iloc[:k])

    def test_scores_against_history(self):
        items = [{"_active_df": d} for d in generate_synthetic_universe(8, 200).values()]
        score_against_history(items)
        self.assertTrue(all(i["anomaly_basis"] == "history" and 0 <= i["anomaly_score"] <= 100 for i in items))

    def test_zero_volume_symbol_is_marked_insufficient_data_not_imputed(self):
        synth = list(generate_synthetic_universe(8, 200).values())
        items = [{"_active_df": d} for d in synth]
        zero_vol = synth[0].copy()
        zero_vol["volume"] = 0.0
        items.append({"_active_df": zero_vol})
        score_against_history(items)
        self.assertEqual(items[-1]["anomaly_basis"], "insufficient_data")
        self.assertIsNone(items[-1]["anomaly_score"])
        self.assertFalse(items[-1]["is_anomaly"])
