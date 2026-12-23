#!/usr/bin/env python3
"""Time a complete ArthaPulse scan several times and report the numbers (for the README speed figures).

The timing includes downloading prices, so it depends on your network and on Yahoo Finance.
Run 1 is the "cold" run (first use in this process); later runs are "warm".
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arthapulse.engine import run_radar  # noqa: E402
from arthapulse.renderer import render_engine_html  # noqa: E402
from arthapulse.reporting import finish_report, start_report  # noqa: E402
from arthapulse.tracking import log_run  # noqa: E402


def benchmark(asset_class: str, universe: str, timeframe: str, repeat: int, refresh_inst: bool) -> dict[str, Any]:
    times: list[float] = []
    snap: dict[str, Any] = {}
    for i in range(repeat):
        t = time.perf_counter()
        snap = run_radar(asset_class=asset_class, universe=universe, timeframe=timeframe, refresh_institutional=refresh_inst)
        times.append(time.perf_counter() - t)
        print(f"| scan run {i + 1} ({'cold' if i == 0 else 'warm'}) | {times[-1]:.2f} s |")
    t = time.perf_counter()
    html = render_engine_html(snap)
    render_ms = (time.perf_counter() - t) * 1000.0
    warm = times[1:] or times
    return {
        "scan_seconds_cold": times[0],
        "scan_seconds_warm_median": statistics.median(warm),
        "scan_seconds_min": min(times),
        "scan_seconds_max": max(times),
        "render_ms": render_ms,
        "page_kb": len(html.encode("utf-8")) / 1024.0,
        "symbols_scanned": snap["counts"]["total_scanned"],
        "anomalies": snap["counts"]["anomalies_count"],
        "price_check_breaks": snap.get("meta", {}).get("data_quality", {}).get("price_breaks"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-class", default="Equity Cash")
    ap.add_argument("--universe", default="NIFTY 50")
    ap.add_argument("--timeframe", default="1D")
    ap.add_argument("--repeat", type=int, default=3, help="number of scans to time (default 3)")
    ap.add_argument("--no-inst-refresh", action="store_true", help="use cached institutional feeds")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    report_path = None if a.no_save else start_report("benchmark")
    print(f"\nscan benchmark: {a.asset_class} | {a.universe} | {a.timeframe} | {a.repeat} runs\n\n| step | time |\n|---|---|")
    res = benchmark(a.asset_class, a.universe, a.timeframe, a.repeat, not a.no_inst_refresh)
    print(f"| page render | {res['render_ms']:.1f} ms |")
    print(f"\ncold {res['scan_seconds_cold']:.2f} s | warm median {res['scan_seconds_warm_median']:.2f} s | "
          f"range {res['scan_seconds_min']:.2f} to {res['scan_seconds_max']:.2f} s | page {res['page_kb']:.0f} KB | "
          f"{res['symbols_scanned']} symbols scanned")
    if a.mlflow:
        log_run("arthapulse-benchmark", {"asset_class": a.asset_class, "universe": a.universe, "timeframe": a.timeframe,
                                         "repeat": a.repeat}, res, artifacts=[str(report_path)] if report_path else None)
    finish_report(report_path, {"result": res})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
