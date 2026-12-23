# Do anomaly flags predict larger next-day price moves? A walk-forward test on NIFTY 50

*ArthaPulse research note. Code: `scripts/walk_forward_anomaly.py`. Data: 50 NIFTY 50 stocks, 5 years of daily adjusted prices from Yahoo Finance (file `walk_forward_prices_2026-12-21_210837.csv.gz`, SHA-256 `3bf665f62a67c0bf00b3ffd4cbcbab922f32f89cdcf0158563395166142d1dfe`).*

## 1. Question
Can an unsupervised detector, trained only on past bars, flag stock-days that are followed by unusually large price moves, and does it beat simple rules?

## 2. Method
- **Features per bar (5):** absolute return, volume, high-low range, close position within the range and opening gap. Return, range and gap are scaled by trailing volatility (ATR); volume by a robust median/MAD score over the previous 60 bars. Every scale uses earlier bars only (tested for look-ahead).
- **Detector:** Isolation Forest (200 trees) trained on the previous 250 trading days of all 50 stocks; a bar is flagged if its score is in the top 5% of the training scores.
- **Walk-forward:** train on 250 days, test on the next 20, roll forward: 963 test days, 48,098 stock-days. No outcome is used in training, so labels cannot leak.
- **Outcome:** mean absolute return over the next *h* days (1 and 5) divided by the stock's trailing 20-day mean absolute return.
- **Effect:** lift = mean outcome of flagged bars minus the mean of all bars. 95% intervals use a block bootstrap over dates (blocks of at least 5 days) to respect day-to-day dependence.
- **Baselines:** volume Z-score only, recent volatility only, and a "largest-feature" rule (the most extreme training percentile among the five features), each flagging the top 5%.
- Settings were fixed before the first run. The forest-versus-largest-feature comparison was added afterwards.

## 3. Results
| Horizon | Method | Lift | 95% interval |
|---|---|---|---|
| 1 day | Isolation Forest | +0.264 | +0.140 to +0.421 |
| 1 day | Largest-feature rule | +0.214 | +0.095 to +0.366 |
| 1 day | Volume Z-score only | +0.122 | +0.056 to +0.188 |
| 1 day | Recent volatility only | +0.088 | +0.019 to +0.158 |
| 5 days | Isolation Forest | +0.051 | −0.002 to +0.105 |
| 5 days | Volume Z-score only | −0.018 | −0.057 to +0.023 |

Paired differences (forest minus rival): versus volume Z-score +0.050 to +0.266 (1 day) and +0.034 to +0.109 (5 days); versus the largest-feature rule +0.004 to +0.095 (1 day) and −0.019 to +0.040 (5 days).

**Example.** For a stock that typically moves 1% a day, the day after a forest flag the move was about 0.26 percentage points larger than on an average day.

Robustness: removing TRENT.NS, which has a price-adjustment break on 2026-01-01, changes the 1-day lift to +0.260 and leaves the conclusions unchanged.

**Robustness across stock lists.** The same fixed settings were run on three stock lists. Lift = extra size of the next move after a flag (the forest's lift, with 95% interval); "vs volume" and "vs largest-feature" are the forest minus that rival, with 95% interval.

| Stock list | 1-day lift | vs volume | vs largest-feature | 5-day lift |
|---|---|---|---|---|
| A. Today's NIFTY 50 (50 stocks) | +0.264 (+0.140 to +0.421) | +0.050 to +0.266 | +0.004 to +0.095 | +0.051 (−0.002 to +0.105) |
| B. Index members at the time, all 63 with prices | +0.266 (+0.139 to +0.415) | +0.040 to +0.244 | +0.018 to +0.109 | +0.049 (−0.006 to +0.105) |
| C. As B, excluding TRENT.NS and TMPV.NS (61 stocks) | **+0.274 (+0.149 to +0.426)** | +0.056 to +0.255 | +0.015 to +0.108 | +0.053 (−0.003 to +0.107) |

Recent period (from 2026-06-01, about 140 test days), 1-day: A +0.201 (+0.040 to +0.382), B +0.153 (+0.011 to +0.311), C +0.183 (+0.039 to +0.346). Forest minus volume in that period: A +0.012 to +0.286, B −0.011 to +0.226, C +0.016 to +0.264. Forest minus largest-feature: A −0.037 to +0.247, B −0.080 to +0.188, C −0.074 to +0.220. 5-day lift in this period is about zero in all three.

**Reading.** The 1-day result is stable across all three lists, and the forest beats the volume-only rule over the full period in each. Its edge over the largest-feature rule is small (lower interval ends +0.004 to +0.018) and absent in the recent period. The 5-day effect is never established (every interval's lower end is at or below zero). In the recent period the forest's edge over volume is borderline (two of three lists). TRENT.NS (2026-01-01) and TMPV.NS (2025-10-14, the Tata Motors demerger) were excluded in C because their prices contain unadjusted corporate-action breaks, a decision based on the price check and company announcements, not on the results; HDFC (merged in 2023) has no prices in B and C. Reports: `reports/walk_forward_2026-12-22_183907.txt` (list C, price file `walk_forward_prices_2026-12-22_181234.csv.gz`, SHA-256 `960cc5f3…795500c7`); list A uses `walk_forward_prices_2026-12-21_210837.csv.gz`, SHA-256 `3bf665f6…142d1dfe`. List C is the preferred specification because it addresses both survivorship and known data breaks.


## 4. Interpretation
- Flagged bars are followed by larger next-day moves, and the forest beats the volume-only rule.
- The forest is not clearly better than the simple largest-feature rule; the interval sits close to zero.
- A five-day effect is not established.
- The study concerns the *size* of price moves, not their direction, and says nothing about trading profit.

## 5. Limitations
Survivorship bias (today's index members); Yahoo adjusted prices that can be revised; many comparisons with no multiple-testing correction; one market and one period, with no clean hold-out set (the recent-period check was made after seeing the full results); clustering of volatility may explain part of the lift, since high-volatility days tend to follow each other, although the outcome is scaled by trailing volatility; the point-in-time structure tools (swings, BOS/CHoCH, zones) are audited for repainting but are not part of this study.

## 6. Next steps
Hold-out period and stricter pre-registration; survivorship-adjusted stock lists; time-of-day normalisation for intraday bars; comparison with GARCH-style volatility forecasts and other detectors (Local Outlier Factor, robust Mahalanobis distance); multiple-testing correction.
