"""Point-in-time swings, BOS/CHoCH, FVGs, order blocks and liquidity pools.

All detectors are append-only / bar-close confirmed and tested for prefix invariance:
- Swing high/low at bar t is only confirmed once bar (t + swing_length) closes.
- FVG centered at bar t is only confirmed once bar (t + 1) closes; mitigation is scanned strictly forward.
- BOS / CHoCH is only confirmed at max(BrokenIndex, swing_confirmed_idx).
- Order Block (OB) is only active after its causal impulse/break bar closes.
- Liquidity pools are formed strictly from confirmed swings and swept forward.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _causal_swings(df: pd.DataFrame, swing_length: int = 5) -> tuple[pd.DataFrame, dict[int, int]]:
    """Compute strictly causal confirmed swing highs and lows.

    A pivot at bar t depends ONLY on bars [t - L, t + L], so it is confirmed at bar t + L.
    Every confirmed pivot remains immutable once its window closes (never retroactively deleted).
    """
    n = len(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    hl = np.full(n, np.nan, dtype=float)
    lvl = np.full(n, np.nan, dtype=float)
    confirmed_at: dict[int, int] = {}

    if n < 2 * swing_length + 1:
        return pd.DataFrame({"HighLow": hl, "Level": lvl}, index=df.index), confirmed_at

    raw_pivots: list[tuple[int, int, float, int]] = []
    for t in range(swing_length, n - swing_length):
        win_h = highs[t - swing_length : t + swing_length + 1]
        win_l = lows[t - swing_length : t + swing_length + 1]
        is_hi = highs[t] >= np.max(win_h) and highs[t] > np.max(highs[t - swing_length : t])
        is_lo = lows[t] <= np.min(win_l) and lows[t] < np.min(lows[t - swing_length : t])
        if is_hi and not is_lo:
            raw_pivots.append((t, 1, float(highs[t]), t + swing_length))
        elif is_lo and not is_hi:
            raw_pivots.append((t, -1, float(lows[t]), t + swing_length))

    # Keep every confirmed pivot immutable once its [t-L, t+L] window closes (zero retroactive deletion)
    for t, pol, price, conf in raw_pivots:
        hl[t] = pol
        lvl[t] = price
        confirmed_at[t] = conf

    return pd.DataFrame({"HighLow": hl, "Level": lvl}, index=df.index), confirmed_at


def _causal_bos_choch(
    closes: np.ndarray,
    swings_df: pd.DataFrame,
    swing_conf: dict[int, int],
    orig_index: Any,
    intraday: bool,
) -> list[dict[str, Any]]:
    """Detect BOS/CHoCH strictly bar-by-bar using only already-confirmed swings."""
    n = len(closes)
    by_conf: dict[int, list[tuple[int, int, float]]] = {}
    hl_col = swings_df["HighLow"]
    lvl_col = swings_df["Level"]
    for sw_idx in range(n):
        pol_v = hl_col.iloc[sw_idx]
        if pd.notna(pol_v) and pol_v != 0:
            c_idx = swing_conf.get(sw_idx, n)
            if c_idx < n:
                by_conf.setdefault(c_idx, []).append((sw_idx, 1 if pol_v > 0 else -1, float(lvl_col.iloc[sw_idx])))

    events: list[dict[str, Any]] = []
    # active_hi / active_lo: (swing_idx, level, conf_idx, broken)
    active_hi: tuple[int, float, int, bool] | None = None
    active_lo: tuple[int, float, int, bool] | None = None
    trend = 0

    def _emit(kind_dir: int, sw_idx: int, lvl: float, brk_idx: int, conf_idx: int) -> None:
        nonlocal trend
        ev_type = "BOS" if (trend == 0 or trend == kind_dir) else "CHoCH"
        trend = kind_dir
        events.append(
            {
                "type": ev_type,
                "dir": kind_dir,
                "label": f"{'Bull' if kind_dir > 0 else 'Bear'} {ev_type}",
                "short": f"{'+' if kind_dir > 0 else '-'}{ev_type}",
                "level": round(lvl, 2),
                "swing_idx": sw_idx,
                "broken_idx": brk_idx,
                "confirmed_idx": conf_idx,
                "time": _chart_time(orig_index[brk_idx], intraday),
                "confirmed_time": _chart_time(orig_index[conf_idx], intraday),
                "broken_date": _iso_ts(orig_index[brk_idx]),
                "confirmed_date": _iso_ts(orig_index[conf_idx]),
                "date": _iso_ts(orig_index[conf_idx]),
            }
        )

    for t in range(n):
        if t in by_conf:
            for sw_idx, pol, lvl in by_conf[t]:
                # Check if price already closed beyond this newly confirmed swing between sw_idx+1 and t
                first_brk: int | None = None
                for b in range(sw_idx + 1, t + 1):
                    if (pol > 0 and closes[b] > lvl) or (pol < 0 and closes[b] < lvl):
                        first_brk = b
                        break
                if pol > 0:
                    if first_brk is not None:
                        _emit(1, sw_idx, lvl, first_brk, t)
                        active_hi = (sw_idx, lvl, t, True)
                    else:
                        active_hi = (sw_idx, lvl, t, False)
                else:
                    if first_brk is not None:
                        _emit(-1, sw_idx, lvl, first_brk, t)
                        active_lo = (sw_idx, lvl, t, True)
                    else:
                        active_lo = (sw_idx, lvl, t, False)

        c = float(closes[t])
        if active_hi is not None and not active_hi[3] and c > active_hi[1]:
            _emit(1, active_hi[0], active_hi[1], t, t)
            active_hi = (active_hi[0], active_hi[1], active_hi[2], True)
        if active_lo is not None and not active_lo[3] and c < active_lo[1]:
            _emit(-1, active_lo[0], active_lo[1], t, t)
            active_lo = (active_lo[0], active_lo[1], active_lo[2], True)

    return events


def _iso_ts(idx_val: Any) -> str:
    if isinstance(idx_val, pd.Timestamp):
        return idx_val.strftime("%Y-%m-%d %H:%M") if (idx_val.hour or idx_val.minute) else idx_val.strftime("%Y-%m-%d")
    return str(idx_val)


def _chart_time(idx_val: Any, intraday: bool) -> Any:
    if isinstance(idx_val, pd.Timestamp):
        if intraday:
            # Treat naive IST wall-clock timestamps as UTC epoch so Lightweight Charts
            # displays identical IST session times regardless of host OS timezone.
            ts = (
                idx_val.tz_localize("UTC")
                if idx_val.tzinfo is None
                else idx_val.tz_convert("Asia/Kolkata").tz_localize(None).tz_localize("UTC")
            )
            return int(ts.timestamp())
        return idx_val.strftime("%Y-%m-%d")
    return str(idx_val)


def _order_blocks(work: pd.DataFrame, swings: pd.DataFrame, conf: dict[int, int]) -> list[dict[str, Any]]:
    """Append-only order blocks. A zone is created on the bar whose close breaks a confirmed swing.

    Its bounds never change and it is never deleted; a later breach only records `end_idx`.
    """
    high, low, close, vol = (work[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume"))
    by_conf = {c: i for i, c in conf.items()}
    last: dict[int, int] = {}  # polarity -> latest confirmed, unbroken swing
    zones: list[dict[str, Any]] = []
    for t in range(len(work)):
        if t in by_conf:
            last[int(swings["HighLow"].iloc[by_conf[t]])] = by_conf[t]
        for d in (1, -1):
            j = last.get(d)
            if j is None or not (close[t] > high[j] if d > 0 else close[t] < low[j]):
                continue
            del last[d]
            seg = low[j + 1 : t] if d > 0 else -high[j + 1 : t]
            i = j + 1 + int(np.flatnonzero(seg == seg.min())[-1]) if len(seg) else t - 1
            top, bot = float(high[i]), float(low[i])
            breach = low[i + 1 :] < bot if d > 0 else high[i + 1 :] > top
            end = i + 1 + int(np.argmax(breach)) if breach.any() else None
            a, b = float(vol[max(t - 1, 0) : t + 1].sum()), float(vol[t - 2]) if t >= 2 else 0.0
            strength = 100.0 * min(a, b) / max(a, b) if max(a, b) > 0 else 100.0
            zones.append({"dir": d, "start_idx": i, "confirmed_idx": t, "top": top, "bottom": bot,
                          "end_idx": end, "strength": strength})
    return zones


def _liquidity_pools(
    work: pd.DataFrame, swings: pd.DataFrame, conf: dict[int, int], atr_mult: float = 0.5
) -> list[dict[str, Any]]:
    """Online grouping of near-equal confirmed swings.

    Tolerance is atr_mult x ATR(14), fixed when the first swing is confirmed. The level is frozen
    when the second swing is confirmed. A sweep only records `end_idx`.
    """
    high, low = work["high"].to_numpy(dtype=float), work["low"].to_numpy(dtype=float)
    prev = work["close"].shift(1)
    tr = pd.concat([work["high"] - work["low"], (work["high"] - prev).abs(), (work["low"] - prev).abs()], axis=1)
    atr = tr.max(axis=1).rolling(14, min_periods=1).mean().to_numpy(dtype=float)
    groups: list[dict[str, Any]] = []
    for j in sorted(conf):
        d = int(swings["HighLow"].iloc[j])
        price = float(swings["Level"].iloc[j])
        for g in groups:
            if (g["dir"] == d and g["confirmed_idx"] is None and (g["end_idx"] is None or j < g["end_idx"])
                    and abs(price - g["first"]) <= g["tol"]):
                g.update(confirmed_idx=conf[j], level=(g["first"] + price) / 2.0)
                break
            if (g["dir"] == d and g["confirmed_idx"] is not None and (g["end_idx"] is None or j < g["end_idx"])
                    and abs(price - g["first"]) <= g["tol"]):
                break  # further touch of an existing pool: leave it unchanged
        else:
            tol = atr_mult * float(atr[conf[j]])
            hit = high[j + 1 :] >= price + tol if d > 0 else low[j + 1 :] <= price - tol
            end = j + 1 + int(np.argmax(hit)) if hit.any() else None
            groups.append({"dir": d, "start_idx": j, "first": price, "tol": tol, "end_idx": end,
                           "confirmed_idx": None, "level": None})
    return sorted((g for g in groups if g["confirmed_idx"] is not None), key=lambda g: g["confirmed_idx"])


def _causal_fvgs(work: pd.DataFrame) -> list[dict[str, Any]]:
    """Pure-numpy causal 3-bar Fair Value Gap detector (append-only, prefix-invariant).

    An FVG centered at bar `i` (1 <= i <= n-2) is confirmed at bar `i + 1`:
    - Bullish: low[i + 1] > high[i - 1], zone [high[i - 1], low[i + 1]].
    - Bearish: high[i + 1] < low[i - 1], zone [high[i + 1], low[i - 1]].
    Mitigation is checked strictly on bars t >= i + 2 (full fill through the far edge).
    """
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)
    n = len(high)
    zones: list[dict[str, Any]] = []
    for i in range(1, n - 1):
        conf_idx = i + 1
        if low[i + 1] > high[i - 1]:
            d, top, bot = 1, float(low[i + 1]), float(high[i - 1])
            mit = low[conf_idx + 1 :] <= bot
        elif high[i + 1] < low[i - 1]:
            d, top, bot = -1, float(low[i - 1]), float(high[i + 1])
            mit = high[conf_idx + 1 :] >= top
        else:
            continue
        end = conf_idx + 1 + int(np.argmax(mit)) if mit.any() else None
        zones.append({"dir": d, "start_idx": i, "confirmed_idx": conf_idx, "top": top, "bottom": bot, "end_idx": end})
    return zones


def compute_causal_smc(
    df: pd.DataFrame,
    swing_length: int = 5,
    intraday: bool = False,
) -> dict[str, Any]:
    """Compute causal market structures, zones, liquidity, VWAP, Volume Delta, and distances."""
    if df is None or df.empty or len(df) < max(15, 2 * swing_length + 3):
        return {
            "bias": "NEUTRAL",
            "latest_structure": "RANGE",
            "latest_structure_dir": 0,
            "bos_events": [],
            "order_blocks": [],
            "fvgs": [],
            "liquidity_pools": [],
            "nearest_ob_pct": None,
            "nearest_fvg_pct": None,
            "nearest_liq_pct": None,
            "st_dist_pct": None,
            "pdh": None,
            "pdl": None,
            "orh": None,
            "orl": None,
            "vwap_series": [],
            "vol_delta_series": [],
            "latest_vwap": None,
            "vwap_is_volume_weighted": False,
            "latest_vol_delta": 0.0,
            "liq_status": "BALANCED",
        }

    work = df[["open", "high", "low", "close", "volume"]].copy()
    work.columns = ["open", "high", "low", "close", "volume"]
    orig_index = work.index
    work_int = work.reset_index(drop=True)
    n = len(work_int)
    last_close = float(work_int["close"].iloc[-1])

    swings_int, swing_conf = _causal_swings(work_int, swing_length=swing_length)

    # 1. BOS / CHoCH with strictly causal bar-by-bar confirmation
    bos_events = _causal_bos_choch(
        work_int["close"].to_numpy(dtype=float),
        swings_int,
        swing_conf,
        orig_index,
        intraday,
    )
    bos_events.sort(key=lambda x: x["confirmed_idx"])
    latest_ev = bos_events[-1] if bos_events else None

    # 2. Order Blocks (append-only, known at the break bar's close)
    order_blocks: list[dict[str, Any]] = []
    for z in _order_blocks(work_int, swings_int, swing_conf):
        i, end, mid = z["start_idx"], z["end_idx"], (z["top"] + z["bottom"]) / 2.0
        order_blocks.append(
            {
                "dir": z["dir"],
                "top": round(z["top"], 2),
                "bottom": round(z["bottom"], 2),
                "mid": round(mid, 2),
                "dist_pct": round(((last_close - mid) / last_close) * 100.0, 2) if last_close else 0.0,
                "start_idx": i,
                "confirmed_idx": z["confirmed_idx"],
                "mitigated": end is not None,
                "start_time": _chart_time(orig_index[i], intraday),
                "end_time": _chart_time(orig_index[n - 1 if end is None else end], intraday),
                "strength": round(z["strength"], 1),
            }
        )

    # 3. Fair Value Gaps (pure-numpy causal: confirmed at idx_i + 1, mitigated strictly forward)
    fvgs: list[dict[str, Any]] = []
    for z in _causal_fvgs(work_int):
        idx_i, end = z["start_idx"], z["end_idx"]
        top, bot = z["top"], z["bottom"]
        mid = (top + bot) / 2.0
        fvgs.append(
            {
                "dir": z["dir"],
                "top": round(top, 2),
                "bottom": round(bot, 2),
                "mid": round(mid, 2),
                "dist_pct": round(((last_close - mid) / last_close) * 100.0, 2) if last_close else 0.0,
                "start_idx": idx_i,
                "confirmed_idx": z["confirmed_idx"],
                "mitigated": end is not None,
                "start_time": _chart_time(orig_index[idx_i - 1], intraday),
                "end_time": _chart_time(orig_index[n - 1 if end is None else end], intraday),
            }
        )

    # 4. Liquidity Pools (online grouping of confirmed swings)
    liquidity_pools: list[dict[str, Any]] = []
    for z in _liquidity_pools(work_int, swings_int, swing_conf):
        i, end, lvl = z["start_idx"], z["end_idx"], z["level"]
        liquidity_pools.append(
            {
                "dir": z["dir"],
                "side": "BSL" if z["dir"] > 0 else "SSL",
                "level": round(lvl, 2),
                "dist_pct": round(((lvl - last_close) / last_close) * 100.0, 2) if last_close else 0.0,
                "confirmed_idx": z["confirmed_idx"],
                "swept": end is not None,
                "swept_recent": end is not None and end >= n - 5,
                "start_time": _chart_time(orig_index[i], intraday),
                "end_time": _chart_time(orig_index[n - 1 if end is None else end], intraday),
            }
        )

    # Active unmitigated zones
    active_obs = [o for o in order_blocks if not o["mitigated"]]
    active_fvgs = [f for f in fvgs if not f["mitigated"]]
    active_liqs = [q for q in liquidity_pools if not q["swept"]]

    nearest_ob = min(active_obs, key=lambda x: abs(x["dist_pct"])) if active_obs else None
    nearest_fvg = min(active_fvgs, key=lambda x: abs(x["dist_pct"])) if active_fvgs else None
    nearest_liq = min(active_liqs, key=lambda x: abs(x["dist_pct"])) if active_liqs else None

    # Distance to latest confirmed swing / structure level
    confirmed_swings = [
        (i, int(swings_int["HighLow"].iloc[i]), float(swings_int["Level"].iloc[i]))
        for i in range(n)
        if pd.notna(swings_int["HighLow"].iloc[i]) and swing_conf.get(i, n) < n
    ]
    st_dist_pct = None
    if latest_ev is not None and last_close:
        st_dist_pct = round(((last_close - latest_ev["level"]) / last_close) * 100.0, 2)
    elif confirmed_swings and last_close:
        st_dist_pct = round(((last_close - confirmed_swings[-1][2]) / last_close) * 100.0, 2)

    # PDH / PDL / Opening Range
    orh: float | None
    orl: float | None
    pdh: float | None = round(float(work["high"].iloc[-2]), 2) if n >= 2 else None
    pdl: float | None = round(float(work["low"].iloc[-2]), 2) if n >= 2 else None
    if intraday:
        # First bar of latest trading day
        dates = pd.Series(work.index).dt.date if isinstance(work.index, pd.DatetimeIndex) else None
        if dates is not None and len(dates) > 0:
            last_day = dates.iloc[-1]
            day_mask = (dates == last_day).to_numpy()
            day_bars = work.iloc[day_mask]
            prev_bars = work.iloc[~day_mask]
            if not day_bars.empty:
                orh = round(float(day_bars["high"].iloc[0]), 2)
                orl = round(float(day_bars["low"].iloc[0]), 2)
            else:
                orh, orl = pdh, pdl
            if not prev_bars.empty:
                prev_day = dates.iloc[~day_mask].iloc[-1]
                prev_day_bars = work.iloc[(dates == prev_day).to_numpy()]
                pdh = round(float(prev_day_bars["high"].max()), 2)
                pdl = round(float(prev_day_bars["low"].min()), 2)
        else:
            orh, orl = pdh, pdl
    else:
        # An opening range needs intraday bars; on daily bars it is not defined.
        orh, orl = None, None

    # VWAP (session VWAP for intraday, rolling 20-bar VWAP for daily)
    tp = (work["high"] + work["low"] + work["close"]) / 3.0
    has_real_volume = bool((work["volume"].fillna(0.0) > 0).any())
    vol = work["volume"].replace(0, np.nan).fillna(1.0)
    if intraday and isinstance(work.index, pd.DatetimeIndex):
        grp = work.index.date
        cum_pv = (tp * vol).groupby(grp).cumsum()
        cum_v = vol.groupby(grp).cumsum()
        vwap = (cum_pv / cum_v).ffill().bfill()
    else:
        cum_pv = (tp * vol).rolling(20, min_periods=1).sum()
        cum_v = vol.rolling(20, min_periods=1).sum()
        vwap = (cum_pv / cum_v).ffill().bfill()

    # Volume Delta proxy via Close Location Value (CLV): ((2C - H - L) / (H - L)) * volume
    rng = (work["high"] - work["low"]).replace(0, np.nan)
    clv = ((2.0 * work["close"] - work["high"] - work["low"]) / rng).fillna(0.0).clip(-1.0, 1.0)
    vdelta = clv * work["volume"].fillna(0.0)

    vwap_series = [
        {"time": _chart_time(work.index[i], intraday), "value": round(float(vwap.iloc[i]), 2)}
        for i in range(max(0, n - 120), n)
    ]
    vol_delta_series = [
        {
            "time": _chart_time(work.index[i], intraday),
            "value": round(float(vdelta.iloc[i]), 2),
            "color": "rgba(16, 185, 129, 0.72)" if float(vdelta.iloc[i]) >= 0 else "rgba(239, 68, 68, 0.72)",
        }
        for i in range(max(0, n - 120), n)
    ]

    # Liquidity status summary
    recent_sweeps = [q for q in liquidity_pools if q["swept_recent"]]
    if recent_sweeps:
        last_sw = recent_sweeps[-1]
        liq_status = "SSL SWEPT" if last_sw["dir"] < 0 else "BSL SWEPT"
    elif nearest_liq and abs(nearest_liq["dist_pct"]) <= 1.2:
        liq_status = f"NEAR {nearest_liq['side']}"
    else:
        liq_status = "BALANCED"

    bias = "BULLISH" if (latest_ev and latest_ev["dir"] > 0) else ("BEARISH" if (latest_ev and latest_ev["dir"] < 0) else "NEUTRAL")

    return {
        "bias": bias,
        "latest_structure": latest_ev["short"] if latest_ev else "RANGE",
        "latest_structure_label": latest_ev["label"] if latest_ev else "Consolidation",
        "latest_structure_dir": latest_ev["dir"] if latest_ev else 0,
        "bos_events": bos_events[-16:],
        "order_blocks": active_obs[-10:] + [o for o in order_blocks if o["mitigated"]][-4:],
        "fvgs": active_fvgs[-10:] + [f for f in fvgs if f["mitigated"]][-4:],
        "liquidity_pools": active_liqs[-8:] + recent_sweeps[-4:],
        "nearest_ob_pct": nearest_ob["dist_pct"] if nearest_ob else None,
        "nearest_ob": nearest_ob,
        "nearest_fvg_pct": nearest_fvg["dist_pct"] if nearest_fvg else None,
        "nearest_fvg": nearest_fvg,
        "nearest_liq_pct": nearest_liq["dist_pct"] if nearest_liq else None,
        "nearest_liq": nearest_liq,
        "st_dist_pct": st_dist_pct,
        "pdh": pdh,
        "pdl": pdl,
        "orh": orh,
        "orl": orl,
        "vwap_series": vwap_series,
        "vol_delta_series": vol_delta_series,
        "latest_vwap": round(float(vwap.iloc[-1]), 2),
        "vwap_is_volume_weighted": has_real_volume,
        "latest_vol_delta": round(float(vdelta.iloc[-1]), 2),
        "liq_status": liq_status,
        "confirmed_swings_count": len(confirmed_swings),
    }
