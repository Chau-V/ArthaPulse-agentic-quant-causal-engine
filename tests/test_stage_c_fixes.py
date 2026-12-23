"""Tests for the lock wait, the daily opening range and the intraday fallback."""

import asyncio
import unittest
from unittest.mock import patch

import serve_engine
from arthapulse.causal_smc import compute_causal_smc
from scripts.evaluate_causal_ablation import generate_synthetic_universe


class _Stub:
    """Stand-in for the Redis backend: the lock is held by someone else."""

    enabled = True

    def __init__(self, cache_after, free_after=None):
        self.calls, self.cache_after, self.free_after = 0, cache_after, free_after
        self.locks = 0

    async def get_client(self):
        return object()

    async def get_json(self, key):
        self.calls += 1
        return {"ok": True} if self.cache_after and self.calls >= self.cache_after else None

    async def acquire_lock(self, name, ttl_ms=0):
        self.locks += 1
        return "tok" if self.free_after and self.locks >= self.free_after else None

    async def set_json(self, *a, **k):
        pass

    async def release_lock(self, *a, **k):
        pass


def _run(stub, timeout):
    with patch.object(serve_engine, "_DISTRIBUTED", stub), patch.object(serve_engine, "_ROUTE_TIMEOUT_SEC", timeout), \
         patch.object(serve_engine, "_get_snapshot_with_status", return_value=({"own": 1}, "MISS")) as scan:
        out = asyncio.run(serve_engine._async_get_snapshot("Equity Cash", "NIFTY 50", "1D", False))
        return out, scan.call_count


class TestLockWait(unittest.TestCase):
    def test_waiter_returns_the_other_workers_result(self):
        (snap, status), scans = _run(_Stub(cache_after=4), 5)
        self.assertEqual((status, scans), ("COALESCED", 0))

    def test_waiter_takes_over_if_holder_gives_up(self):
        (snap, status), scans = _run(_Stub(cache_after=None, free_after=3), 5)
        self.assertEqual((status, scans), ("MISS", 1))

    def test_waiter_times_out_instead_of_scanning_twice(self):
        with self.assertRaises(TimeoutError):
            _run(_Stub(cache_after=None), 0.6)


class TestOpeningRangeAndFallback(unittest.TestCase):
    def test_daily_bars_have_no_opening_range(self):
        df = next(iter(generate_synthetic_universe(1, 120).values()))
        res = compute_causal_smc(df, swing_length=5, intraday=False)
        self.assertIsNone(res["orh"])
        self.assertIsNone(res["orl"])

    def test_intraday_task_without_intraday_data_is_skipped(self):
        from arthapulse.engine import _analyze_instrument_task

        daily = next(iter(generate_synthetic_universe(1, 120).values()))
        it = {"symbol": "X", "yf_symbol": "X.NS", "sector": "S"}
        self.assertIsNone(_analyze_instrument_task((it, daily, None, True, 4, {}, {}, False, None)))


if __name__ == "__main__":
    unittest.main()
