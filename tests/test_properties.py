"""Property-based tests: Hypothesis generates many random price series to try to break the rules."""

import unittest

import numpy as np
import pandas as pd

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("hypothesis is not installed (pip install -r requirements-dev.txt)")

from arthapulse.anomaly import bar_features
from arthapulse.causal_smc import _causal_swings, _liquidity_pools, _order_blocks
from arthapulse.data_loader import drop_forming_bar

SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=list(HealthCheck))


@st.composite
def ohlcv(draw, min_len=70, max_len=130):
    n = draw(st.integers(min_len, max_len))
    rets = np.array(draw(st.lists(st.floats(-0.08, 0.08), min_size=n, max_size=n)))
    wick = np.array(draw(st.lists(st.floats(0.0, 0.03), min_size=n, max_size=n)))
    vol = np.array(draw(st.lists(st.integers(1_000, 5_000_000), min_size=n, max_size=n)), dtype=float)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - wick)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


class TestProperties(unittest.TestCase):
    @SETTINGS
    @given(ohlcv(), st.data())
    def test_features_never_use_the_future(self, df, data):
        k = data.draw(st.integers(40, len(df) - 1))
        pd.testing.assert_frame_equal(bar_features(df.iloc[:k]), bar_features(df).iloc[:k])

    @SETTINGS
    @given(ohlcv(), st.data())
    def test_zones_never_change_once_known(self, df, data):
        k = data.draw(st.integers(40, len(df) - 1))
        for fn in (_order_blocks, _liquidity_pools):
            def known(frame, at=None):
                w = frame.reset_index(drop=True)
                sw, conf = _causal_swings(w, 5)
                zs = fn(w, sw, conf)
                if at is None:
                    return {tuple(sorted((a, b) for a, b in z.items() if a != "end_idx")) for z in zs if z["confirmed_idx"] < k}
                return {tuple(sorted((a, b) for a, b in z.items() if a != "end_idx")) for z in zs}
            self.assertEqual(known(df.iloc[:k], at=k), known(df))

    @SETTINGS
    @given(ohlcv(), st.sampled_from(["1D", "1H", "15m"]), st.integers(0, 3_000))
    def test_forming_bar_filter_only_removes_the_last_bar(self, df, tf, minutes_after_open):
        now = df.index[-1].normalize() + pd.Timedelta(hours=9, minutes=15 + minutes_after_open % 500)
        out = drop_forming_bar(df, "TCS.NS", tf, now)
        self.assertIn(len(out), (len(df), len(df) - 1))
        pd.testing.assert_frame_equal(out, df.iloc[: len(out)])


if __name__ == "__main__":
    unittest.main()
