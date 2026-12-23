"""Tests for the price check, equal-weight sector index, delivery dates, membership filter and renderer assets."""

import datetime as dt
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from walk_forward_anomaly import filter_members  # noqa: E402

import serve_engine  # noqa: E402
from arthapulse.data_quality import find_price_breaks, zero_volume_dates  # noqa: E402
from arthapulse.engine import delivery_usable  # noqa: E402
from arthapulse.quant_ml import equal_weight_index  # noqa: E402
from arthapulse.renderer import render_engine_html  # noqa: E402


def _closes(values, start="2026-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame({"close": values}, index=idx)


class TestPriceBreaks(unittest.TestCase):
    def test_bonus_like_drop_is_flagged_as_such(self):
        hits = find_price_breaks(_closes([100, 101, 100, 66.7, 66.5]))
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["looks_like"].startswith("possible split"))

    def test_normal_moves_are_not_flagged(self):
        self.assertEqual(find_price_breaks(_closes([100, 103, 99, 104, 101])), [])

    def test_zero_volume_market_wide_gap(self):
        idx = pd.bdate_range("2026-01-01", periods=3)
        d = {s: pd.DataFrame({"volume": [5, 0, 5]}, index=idx) for s in "ab"}
        self.assertEqual(zero_volume_dates(d), [idx[1]])


class TestEqualWeightIndex(unittest.TestCase):
    def test_late_joiner_does_not_move_the_index(self):
        a = _closes(np.linspace(100, 120, 60))["close"]
        b = _closes(np.linspace(50, 40, 60))["close"].copy()
        b.iloc[:30] = np.nan
        alone, both = equal_weight_index([a]), equal_weight_index([a, b])
        pd.testing.assert_series_equal(alone.iloc[:30], both.iloc[:30])
        self.assertLess(abs(both.iloc[30] / both.iloc[29] - 1), 0.05)  # no artificial jump on the join day


class TestDeliveryDates(unittest.TestCase):
    def test_rules(self):
        d = dt.date(2026, 12, 18)
        self.assertTrue(delivery_usable("2026-12-18", d, False))
        self.assertFalse(delivery_usable("2026-12-17", d, False))  # daily bar needs the same session
        self.assertTrue(delivery_usable("2026-12-17", d, True))  # intraday may use the previous session
        self.assertFalse(delivery_usable("2026-12-19", d, True))  # never from the future
        self.assertFalse(delivery_usable("2026-12-01", d, True))  # too old
        self.assertFalse(delivery_usable(None, d, False))


class TestMembership(unittest.TestCase):
    def test_only_member_days_are_kept(self):
        dates = pd.to_datetime(["2025-01-01", "2025-06-01", "2025-12-01"])
        panel = pd.DataFrame({"symbol": "ACC.NS", "date": dates, "y": 1.0})
        m = pd.DataFrame({"yf": ["ACC.NS"], "start": [pd.Timestamp("2015-01-01")], "end": [pd.Timestamp("2025-06-30")]})
        self.assertEqual(list(filter_members(panel, m)["date"]), list(dates[:2]))
        m_open = m.assign(end=pd.NaT)
        self.assertEqual(len(filter_members(panel, m_open)), 3)


class TestRendererAndServer(unittest.TestCase):
    def test_chart_script_has_integrity_hash(self):
        html = render_engine_html({"meta": {"title": "t"}})
        self.assertIn('integrity="sha384-', html)
        self.assertNotIn("@@", html)

    def test_background_task_set_exists(self):
        self.assertIsInstance(serve_engine._BG_TASKS, set)


if __name__ == "__main__":
    unittest.main()


class TestBreakSummary(unittest.TestCase):
    def test_counts(self):
        from arthapulse.data_quality import summarize_breaks

        data = {"A.NS": _closes([100, 101, 100, 66.7, 66.5]), "B.NS": _closes([100, 101, 102, 103, 104])}
        r = summarize_breaks(data)
        self.assertEqual((r["symbols_checked"], r["price_breaks"], r["split_like_breaks"]), (2, 1, 1))
        self.assertEqual(r["symbols_with_breaks"], ["A.NS"])
