"""Point-in-time anomaly scoring: judge each bar against past bars, not against today's peers."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .quant_ml import score_isolation_forest

FEATURES = ["abs_ret_z", "vol_z", "range_atr", "clv", "gap_atr"]
FLAG_PERCENTILE = 95.0


def mad_volume_zscore_series(volumes: pd.Series, window: int = 60, min_periods: int = 20) -> pd.Series:
    """Canonical prior-window robust MAD Volume Z-score series (strictly excludes current bar).

    Uses positive trailing volumes shifted by 1 bar: (V_t - median) / max(1.4826 * MAD, 0.15 * median, 1.0).
    Returns NaN when fewer than `min_periods` prior positive bars exist or V_t <= 0.
    """
    v = volumes.astype(float).where(volumes.astype(float) > 0)
    past = v.shift(1).rolling(window, min_periods=min_periods)
    med = past.median()
    mad = past.apply(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True)
    scale = np.maximum(np.maximum(1.4826 * mad, 0.15 * med), 1.0)
    return ((v - med) / scale).clip(-4.0, 12.0).replace([np.inf, -np.inf], np.nan)


def bar_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per bar. Every scale uses earlier bars only (shift(1))."""
    o, h, lo, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    ret, prev = c.pct_change(), c.shift(1)
    std = ret.shift(1).rolling(30, min_periods=20).std(ddof=0).clip(lower=0.004)
    tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1, skipna=False)
    atr = tr.shift(1).rolling(14, min_periods=14).mean().clip(lower=1e-6)
    out = pd.DataFrame(
        {
            "abs_ret_z": (ret.abs() / std).clip(upper=8),
            "vol_z": mad_volume_zscore_series(v, window=60, min_periods=20),
            "range_atr": ((h - lo) / atr).clip(upper=5),
            "clv": (2 * c - h - lo) / (h - lo).clip(lower=1e-6),
            "gap_atr": ((o - prev).abs() / atr).clip(upper=5),
        }
    )
    return out.replace([np.inf, -np.inf], np.nan)


def fit_forest(train: np.ndarray) -> tuple[IsolationForest, np.ndarray]:
    clf = IsolationForest(n_estimators=200, random_state=42).fit(train)
    return clf, np.sort(-clf.score_samples(train))


def score_against_history(items: list[dict[str, Any]], lookback: int = 250, min_rows: int = 500) -> None:
    """anomaly_score = percentile of today's bar among past bars of all scanned symbols.

    Symbols whose latest feature row contains NaN (e.g., zero-volume index or short history)
    are explicitly marked `insufficient_data` instead of silently imputing 0.0.
    """
    feats = [bar_features(it["_active_df"]) for it in items]
    past = [f.iloc[:-1].dropna().tail(lookback) for f in feats]
    train = np.vstack([p.to_numpy() for p in past]) if past else np.empty((0, len(FEATURES)))
    if len(train) < min_rows:
        score_isolation_forest(items)  # too little history: fall back to the relative score
        for it in items:
            it["anomaly_basis"] = "cross-section"
        return
    clf, ref = fit_forest(train)
    for it, f in zip(items, feats):
        row = f.iloc[[-1]]
        if row.isna().any(axis=1).iloc[0]:
            it["anomaly_score"] = None
            it["is_anomaly"] = False
            it["anomaly_basis"] = "insufficient_data"
            continue
        x = row.to_numpy()
        pct = 100.0 * np.searchsorted(ref, -clf.score_samples(x)[0], side="right") / len(ref)
        it["anomaly_score"] = int(round(pct))
        it["is_anomaly"] = bool(pct >= FLAG_PERCENTILE)
        it["anomaly_basis"] = "history"
