"""Price-series checks that catch likely data errors before they reach the analysis."""
from __future__ import annotations

from typing import Any

import pandas as pd

# Typical split / bonus price ratios (new price / old price), e.g. a 1:2 bonus gives 2/3.
COMMON_RATIOS = {"about 2/3, e.g. a 1:2 bonus": 2 / 3, "about 1/2, e.g. a 1:1 bonus or 2:1 split": 0.5, "about 1/3, e.g. a 3:1 split": 1 / 3,
                 "about 1/4, e.g. a 4:1 split": 0.25, "about 1/5, e.g. a 5:1 split": 0.2, "about 1/10, e.g. a 10:1 split": 0.1,
                 "about 0.6, e.g. a 3:2 bonus or a demerger": 0.6}


def find_price_breaks(df: pd.DataFrame, threshold: float = 0.25, tolerance: float = 0.04) -> list[dict[str, Any]]:
    """Dates where the close moves by more than `threshold` in one bar.

    Each hit says whether the ratio looks like a split or bonus that was not adjusted correctly.
    A real crash can also trigger it, so treat hits as "check this", not as proof of an error.
    """
    close = df["close"].astype(float)
    ratio = close / close.shift(1)
    hits = []
    sel = ratio[(ratio - 1).abs() > threshold].dropna()
    for ts, r in zip(pd.DatetimeIndex(sel.index), sel.to_numpy()):
        label = next((k for k, v in COMMON_RATIOS.items() if abs(r - v) <= tolerance * v or abs(r - 1 / v) <= tolerance / v), None)
        hits.append({"date": ts, "ratio": round(float(r), 4), "looks_like": f"possible split, bonus or demerger, ratio {label}" if label else "large move"})
    return hits


def find_all_breaks(data: dict[str, pd.DataFrame], **kw: Any) -> dict[str, list[dict[str, Any]]]:
    return {s: b for s, d in data.items() if (b := find_price_breaks(d, **kw))}


def summarize_breaks(data: dict[str, pd.DataFrame], **kw: Any) -> dict[str, Any]:
    """Counts for logging: how many symbols were checked and how many one-day jumps were flagged."""
    breaks = find_all_breaks(data, **kw)
    return {
        "symbols_checked": len(data),
        "price_breaks": sum(len(v) for v in breaks.values()),
        "split_like_breaks": sum(1 for v in breaks.values() for h in v if h["looks_like"].startswith("possible split")),
        "symbols_with_breaks": sorted(breaks),
    }


def format_breaks(breaks: dict[str, list[dict[str, Any]]]) -> str:
    if not breaks:
        return "price check: no suspicious one-day jumps"
    lines = ["price check: suspicious one-day jumps (verify; exclude with --exclude if it is a data error)"]
    for sym, hits in breaks.items():
        for h in hits:
            lines.append(f"  {sym} {h['date']:%Y-%m-%d} ratio {h['ratio']} ({h['looks_like']})")
    return "\n".join(lines)


def zero_volume_dates(data: dict[str, pd.DataFrame], min_share: float = 0.9) -> list[pd.Timestamp]:
    """Dates on which almost every symbol shows zero volume (a data gap or a market holiday)."""
    z = pd.concat({s: (d["volume"] <= 0) for s, d in data.items()}, axis=1)
    share = z.mean(axis=1)
    return [pd.Timestamp(i) for i in share[share >= min_share].index]



