import unittest

import pandas as pd

from arthapulse.data_loader import drop_forming_bar


class TestFormingBar(unittest.TestCase):
    def _len(self, start, tf, now):
        df = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2026-12-17 09:15", start]))
        return len(drop_forming_bar(df, "TCS.NS", tf, pd.Timestamp(now)))

    def test_daily(self):
        self.assertEqual(self._len("2026-12-18", "1D", "2026-12-18 11:00"), 1)
        self.assertEqual(self._len("2026-12-18", "1D", "2026-12-18 15:31"), 2)

    def test_intraday_last_hour_closes_at_1530(self):
        self.assertEqual(self._len("2026-12-18 15:15", "1H", "2026-12-18 15:20"), 1)
        self.assertEqual(self._len("2026-12-18 15:15", "1H", "2026-12-18 15:30"), 2)
