"""Walk-forward study: are flagged bars followed by unusually large price moves?

Fixed before looking at results: top 5% flag rate (threshold from training data), target =
mean |return| over the next h bars divided by the trailing 20-bar mean |return|.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arthapulse.anomaly import FEATURES, bar_features, fit_forest  # noqa: E402
from arthapulse.reporting import finish_report, start_report  # noqa: E402
from arthapulse.tracking import log_run  # noqa: E402


def load_membership(path):
    """Rows: current_symbol, start, end (empty end = still a member)."""
    m = pd.read_csv(path, parse_dates=["start", "end"])
    m["yf"] = m["current_symbol"].str.strip() + ".NS"
    return m


def filter_members(panel, membership):
    """Keep only stock-days on which the stock was an index member (point-in-time universe)."""
    keep = pd.Series(False, index=panel.index)
    for yf, g in membership.groupby("yf"):
        sel = panel["symbol"] == yf
        for _, r in g.iterrows():
            keep |= sel & (panel["date"] >= r["start"]) & (panel["date"] <= (r["end"] if pd.notna(r["end"]) else pd.Timestamp.max))
    return panel[keep]


def requested_symbols(membership):
    """Companies whose membership overlaps the last five years (the others left the index earlier)."""
    recent = membership[membership["end"].isna() | (membership["end"] >= pd.Timestamp.now() - pd.DateOffset(years=5))]
    return sorted(recent["yf"].unique())


def load(snapshot, membership=None):
    if snapshot:
        out = {}
        for sym, d in json.loads(Path(snapshot).read_text(encoding="utf-8"))["drilldowns"].items():
            c = d["timeframes"].get("1D", {}).get("candles")
            if c and len(c) >= 100:
                out[sym] = pd.DataFrame(c).set_index(pd.to_datetime([x["time"] for x in c]))
        return out
    from arthapulse.data_loader import batch_download_ohlcv
    from arthapulse.universes import FALLBACK_NIFTY50

    if membership is not None:  # everyone who was a member in the last five years, not just today's 50
        return batch_download_ohlcv(requested_symbols(membership), timeframe="1D", period_override="5y")
    syms = [row[0] for row in FALLBACK_NIFTY50]  # rows are tuples; symbol first
    return batch_download_ohlcv([f"{s}.NS" for s in syms], timeframe="1D", period_override="5y")


def save_prices(data, folder="data/snapshots"):
    """Write a dated copy of the prices used; an existing file is never overwritten."""
    path = Path(folder) / f"walk_forward_prices_{pd.Timestamp.now():%Y-%m-%d_%H%M%S}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [df.rename_axis("date").reset_index().assign(symbol=sym) for sym, df in data.items()]
    pd.concat(frames).to_csv(path, index=False, mode="x", compression="gzip")
    return path


def load_prices(path):
    all_rows = pd.read_csv(path, parse_dates=["date"])
    return {s: g.drop(columns="symbol").set_index("date") for s, g in all_rows.groupby("symbol", sort=False)}


def build_panel(data, h):
    rows = []
    for sym, df in data.items():
        f = bar_features(df)
        move = df["close"].astype(float).pct_change().abs()
        base = move.rolling(20).mean()
        f["recent_vol"] = move.rolling(5).mean() / base
        f["y"] = move.rolling(h).mean().shift(-h) / base  # future: outcome only, never an input
        f["date"], f["symbol"] = df.index, sym
        rows.append(f.reset_index(drop=True))
    return pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna()


def walk_forward(panel, train_len, step):
    dates = np.sort(panel["date"].unique())
    tests = []
    for s in range(train_len, len(dates), step):
        train = panel[panel["date"].isin(dates[s - train_len : s])]
        test = panel[panel["date"].isin(dates[s : s + step])].copy()
        clf, ref = fit_forest(train[FEATURES].to_numpy())
        test["isolation_forest"] = -clf.score_samples(test[FEATURES].to_numpy()) > np.quantile(ref, 0.95)

        def max_rank(frame):  # simplest multi-feature rival: largest training percentile
            cols = [np.searchsorted(np.sort(train[c].abs()), frame[c].abs()) / len(train) for c in FEATURES]
            return np.max(cols, axis=0)

        test["max_feature"] = max_rank(test) > np.quantile(max_rank(train), 0.95)
        test["volume_z"] = test["vol_z"] > train["vol_z"].quantile(0.95)
        test["recent_volatility"] = test["recent_vol"] > train["recent_vol"].quantile(0.95)
        tests.append(test)
    return pd.concat(tests)


def evaluate(test, h, n_boot=2000, seed=0, label=""):
    """Lift = mean outcome of flagged bars minus mean of all bars; 95% CI by block bootstrap of dates."""
    methods = ["isolation_forest", "max_feature", "volume_z", "recent_volatility"]
    days = [g for _, g in test.groupby("date")]
    tot = np.array([[g["y"].sum(), len(g)] for g in days])
    flg = {m: np.array([[g.loc[g[m], "y"].sum(), g[m].sum()] for g in days]) for m in methods}
    rng, T, block = np.random.default_rng(seed), len(days), max(5, 2 * h)

    def lift(m, idx):
        n = flg[m][idx, 1].sum()
        return flg[m][idx, 0].sum() / n - tot[idx, 0].sum() / tot[idx, 1].sum() if n else np.nan

    draws = [
        ((rng.integers(0, T, int(np.ceil(T / block)))[:, None] + np.arange(block)) % T).ravel()[:T]
        for _ in range(n_boot)
    ]
    boot = {m: np.array([lift(m, i) for i in draws]) for m in methods}
    tag, rows = f"{h} {label}".strip(), []
    for m in methods:
        lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
        pt = lift(m, np.arange(T))
        rows.append({"horizon": h, "period": label, "method": m, "lift": float(pt), "lo": float(lo), "hi": float(hi)})
        print(f"| {tag} | {m} | {int(flg[m][:, 1].sum())} | {pt:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    for rival in ("volume_z", "max_feature"):  # max_feature comparison added after the first full run
        pt_diff = lift("isolation_forest", np.arange(T)) - lift(rival, np.arange(T))
        lo, hi = np.nanpercentile(boot["isolation_forest"] - boot[rival], [2.5, 97.5])
        rows.append({"horizon": h, "period": label, "method": f"forest_minus_{rival}", "lift": float(pt_diff), "lo": float(lo), "hi": float(hi)})
        print(f"| {tag} | forest minus {rival} | | {pt_diff:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", help="use bundled candles instead of downloading 5 years")
    ap.add_argument("--train", type=int, default=250)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--exclude", nargs="*", default=[], help="symbols to leave out, e.g. TRENT.NS")
    ap.add_argument("--prices", help="rerun from a saved price file instead of downloading")
    ap.add_argument("--from-date", help="also report test days from this date (YYYY-MM-DD) separately")
    ap.add_argument("--membership", help="CSV of index membership dates; keeps only stock-days when the stock was a member")
    ap.add_argument("--no-save", action="store_true", help="do not write a report file to reports/")
    ap.add_argument("--mlflow", action="store_true", help="log this run to MLflow")
    a = ap.parse_args()
    report_path = None if a.no_save else start_report("walk_forward")
    membership = load_membership(a.membership) if a.membership else None
    if a.prices:
        data, source = load_prices(a.prices), Path(a.prices)
    else:
        data = load(a.snapshot, membership)
        if not data:
            sys.exit("No price data loaded.")
        source = Path(a.snapshot) if a.snapshot else save_prices(data)
        if not a.snapshot:
            data = load_prices(source)  # analyse exactly what was saved
    loaded = set(data)
    data = {k: v for k, v in data.items() if k not in a.exclude}
    from arthapulse.data_quality import find_all_breaks, format_breaks, zero_volume_dates

    print(f"excluded: {a.exclude or 'none'}")
    print(f"price file: {source.name}\nsha256: {hashlib.sha256(source.read_bytes()).hexdigest()}")
    print(format_breaks(find_all_breaks(data)))
    if membership is not None:
        asked = requested_symbols(membership)
        missing = sorted(set(asked) - loaded)
        print(f"membership: prices found for {len(asked) - len(missing)} of {len(asked)} companies that were members in the last 5 years "
              f"({membership['yf'].nunique() - len(asked)} others left the index earlier and were not requested); "
              f"{len(a.exclude)} excluded by you")
        if missing:
            print(f"membership: no prices for {', '.join(missing)} (delisted or merged; this leaves a small survivorship bias)")
    print(f"symbols: {len(data)}\n\n| h | method | flags | lift | 95% CI |\n|---|---|---|---|---|")
    all_rows = []
    for h in (1, 5):
        panel = build_panel(data, h)
        if membership is not None:
            panel = filter_members(panel, membership)
        test = walk_forward(panel, a.train, a.step)
        all_rows += evaluate(test, h)
        print(f"| {h} | test days: {test['date'].nunique()} | {len(test)} rows | | |")
        if a.from_date:
            recent = test[test["date"] >= pd.Timestamp(a.from_date)]
            days = recent["date"].nunique()
            if days >= 40:
                all_rows += evaluate(recent, h, label=f"(from {a.from_date})")
            print(f"| {h} (from {a.from_date}) | test days: {days} | {len(recent)} rows | | |")
    if a.mlflow:
        dq = {"price_breaks_total": sum(len(v) for v in find_all_breaks(data).values()),
              "symbols_with_price_breaks": len(find_all_breaks(data)), "symbols_used": len(data),
              "symbols_excluded": len(a.exclude), "zero_volume_dates": len(zero_volume_dates(data))}
        metrics = {**dq, **{f"lift_h{r['horizon']}_{r['period'] or 'all'}_{r['method']}" + suffix: r[key]
                   for r in all_rows for suffix, key in (("", "lift"), ("_lo", "lo"), ("_hi", "hi"))}}
        log_run("arthapulse-walk-forward", {"train": a.train, "step": a.step, "from_date": a.from_date,
                "exclude": ",".join(a.exclude), "membership": a.membership, "price_file": source.name,
                "price_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}, metrics,
                tags={"git_commit": "see report"}, artifacts=[str(report_path)] if report_path else None)
    finish_report(report_path, {"rows": all_rows})
