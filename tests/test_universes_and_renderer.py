"""Tests for multi-asset universe resolution and HTML renderer output."""

from __future__ import annotations

import json
import re
import unittest

from arthapulse.config import ASSET_CLASSES, SECTOR_21, TIMEFRAMES, UNIVERSES_BY_ASSET
from arthapulse.renderer import render_engine_html
from arthapulse.universes import resolve_universe


class TestUniversesAndRenderer(unittest.TestCase):
    def test_resolve_universe_offline_all_asset_classes(self) -> None:
        for ac in ASSET_CLASSES:
            for univ in UNIVERSES_BY_ASSET[ac]:
                items = resolve_universe(ac, univ, use_live=False)
                self.assertGreater(len(items), 0, f"Empty universe for {ac} / {univ}")
                for it in items:
                    self.assertIn("symbol", it)
                    self.assertIn("yf_symbol", it)
                    self.assertIn("sector", it)

    def test_renderer_produces_valid_html_and_required_dom(self) -> None:
        minimal_snapshot = {
            "meta": {
                "title": "ArthaPulse",
                "subtitle": "Multi-Asset Quantitative Research Engine · Point-in-Time Market Structure, Unsupervised Anomaly Detection & Institutional Flows",
                "author": "Chau",
                "version": "1.0.0-phase1",
                "asset_class": "Equity Cash",
                "universe": "NIFTY 50",
                "timeframe": "1D",
                "available_asset_classes": list(ASSET_CLASSES),
                "universes_by_asset": {k: list(v) for k, v in UNIVERSES_BY_ASSET.items()},
                "available_timeframes": list(TIMEFRAMES),
                "data_source": "yfinance + Automated Flows",
                "generated_at": "16 Dec 2026, 15:30 IST",
                "last_bar_date": "2026-12-16",
                "market_status": "AFTER HOURS (EOD)",
            },
            "regime": {"label": "Confirmed uptrend", "risk_score": 15, "exposure_ceiling_pct": 100},
            "benchmarks": [],
            "institutional": {"fno_ban_list": [], "recent_deals": [], "nsdl_derivatives": {}},
            "options_summary": {},
            "counts": {"total_scanned": 2, "bullish_count": 1, "bearish_count": 1, "anomalies_count": 1},
            "sector_matrix": {
                "sectors": [
                    {
                        "key": s["key"],
                        "label": s["label"],
                        "change_1d_pct": 0.5,
                        "return_1m_pct": 1.2,
                        "quadrant": "Leading",
                        "breadth_pct": 60.0,
                        "rrg_score": 1.0,
                    }
                    for s in SECTOR_21
                ],
                "ranked_sectors": [
                    {"key": s["key"], "label": s["label"], "change_1d_pct": 0.5} for s in SECTOR_21
                ],
                "tilt": "Risk-on",
            },
            "flow_centerpiece": {
                "bullish_cards": [],
                "bearish_cards": [],
                "curves": [],
                "benchmark_curves": [],
                "spine_bars": {"bull_scores": [45.0], "bull_symbols": ["RELIANCE"], "bear_scores": [30.0], "bear_symbols": ["ITC"]},
            },
            "drilldowns": {},
        }
        html = render_engine_html(minimal_snapshot, live_api_base="", live_api_enabled=False)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("dispCanvas", html)
        self.assertIn("spineCanvas", html)
        self.assertIn("dotClusterCanvas", html)
        self.assertIn("btnRefreshNow", html)
        self.assertIn("markPendingRefresh", html)
        self.assertIn("positionEmbedModal", html)
        self.assertIn("footerLeft", html)
        self.assertIn("footerRight", html)
        self.assertIn("escHtml(", html)
        self.assertIn("const LIVE_API_ENABLED = false;", html)

        # Embedded snapshot JSON must round-trip cleanly
        m = re.search(r"let SNAPSHOT = (\{.*?\});\nconst API_BASE", html, re.S)
        self.assertIsNotNone(m)
        assert m is not None
        parsed = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertEqual(parsed["meta"]["universe"], "NIFTY 50")

        # Live server mode must explicitly enable API calls
        live_html = render_engine_html(minimal_snapshot, live_api_base="", live_api_enabled=True)
        self.assertIn("const LIVE_API_ENABLED = true;", live_html)

        # Title escaping must neutralize injected markup
        xss_snapshot = json.loads(json.dumps(minimal_snapshot))
        xss_snapshot["meta"]["title"] = "ArthaPulse <script>alert(1)</script>"
        xss_html = render_engine_html(xss_snapshot, live_api_base="", live_api_enabled=False)
        self.assertNotIn("<title>ArthaPulse <script>", xss_html)
        self.assertIn("&lt;script&gt;", xss_html)


if __name__ == "__main__":
    unittest.main()
