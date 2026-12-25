# ArthaPulse — Point-in-Time Market-Structure & Unsupervised ML Engine

**Multi-Asset Quantitative Research Engine · Point-in-Time Market Structure, Unsupervised Anomaly Detection & Institutional Flows**

*Built by Chau* · [Repository](https://github.com/Chau-V/ArthaPulse-agentic-quant-causal-engine) · [Live Interactive Web View (GitHub Pages)](https://chau-v.github.io/ArthaPulse-agentic-quant-causal-engine/) · [Live Streamlit App](https://arthapulse-agentic-quant-causal-engine.streamlit.app/)

ArthaPulse is an applied AI research and ML systems engine investigating **non-anticipative causal representation**, **unsupervised anomaly detection**, and **deterministic analysis tools** on noisy, non-stationary time series (evaluated empirically across Indian equity, derivatives, and commodity microstructure). Rather than relying on black-box predictors or look-ahead-biased indicators, ArthaPulse integrates a **strictly $\mathcal{F}_t$-measurable bar-close structural engine** ([causal_smc.py](arthapulse/causal_smc.py)), **5-D point-in-time historical IsolationForest anomaly scoring with prior-window Robust MAD scale estimation** ([anomaly.py](arthapulse/anomaly.py); with 6-D cross-sectional fallback in [quant_ml.py](arthapulse/quant_ml.py) when history is short), **deterministic JSON-contract skills, ready for agent use** ([.agents/skills/](.agents/skills/)), and **dual-mode distributed serving (not distributed training)** (Starlette/Uvicorn, Redis distributed locks, ARQ workers, Prometheus metrics, and Docker Compose) alongside 21-sector Relative Rotation Graphs (RRG) and automated institutional flow pipelines.

---

## Applied AI Research Focus & Hypotheses

ArthaPulse serves as an applied research testbed for **non-anticipative, reproducible quantitative intelligence** in non-stationary financial markets, structured around three testable hypotheses:

- **RQ1 — Non-Anticipative Filtration vs. Look-Ahead Repainting:** Standard market-structure indicators rely on centered rolling windows (`.shift(-L)`), causing historical pivots and breaks to mutate retroactively as future bars arrive. Does a strict $\mathcal{F}_t$-measurable bar-close wrapper (`_causal_swings`, `_causal_bos_choch`, and confirmed FVGs) achieve **0.0%** prefix-truncation violation without sacrificing structural recall — including order blocks and liquidity pools implemented as append-only state machines?
- **RQ2 — Anomaly Detection Against History:** Does an IsolationForest trained on past bars (5 ATR- and MAD-normalized features, no labels) flag bars that are followed by unusually large price moves, and does it beat simpler rules? See the walk-forward study below.
- **RQ3 (future work, not yet evaluated) — Agent-Tool Decoupling:** Does isolating agentic skill orchestration ([.agents/skills/](.agents/skills/)) behind deterministic Python `--json` numerical engines prevent LLM arithmetic and time-series hallucination?

---

## Methodological Foundations (Implemented in Phase 1)

The Phase 1 quantitative engine is grounded in three core statistical and machine-learning principles:

- **Non-Anticipative Filtration ($\mathcal{F}_t$):** Structural state updates depend strictly on information realized up to bar close $t$, eliminating forward-window look-ahead bias common in centered extremum detectors.
- **Robust Non-Parametric Scale Estimation:** Normal-consistent Median Absolute Deviation ($1.4826 \cdot \text{MAD}$) computed strictly over prior trailing bars prevents outlier volume spikes from masking themselves (Rousseeuw & Croux, 1993).
- **Unsupervised Tree-Based Anomaly Isolation:** IsolationForest (primary: 5-D trained on trailing historical bars; fallback: 6-D cross-sectional when history is short) isolates rare multi-dimensional institutional flow regimes without requiring labeled ground-truth targets, with training complexity $O(t \cdot \psi \log \psi)$ ($\psi = \min(256, N_{\text{train}})$) and scoring $O(N \cdot t \log \psi)$ (Liu, Ting & Zhou, 2008).

---

## System Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#f8fafc', 'primaryBorderColor': '#cbd5e1', 'primaryTextColor': '#0f172a', 'lineColor': '#64748b', 'clusterBkg': 'transparent', 'clusterBorder': '#cbd5e1'}}}%%
flowchart LR
    subgraph Ingestion["1. Automated Data & Institutional Pipelines"]
        YF["yfinance OHLCV (auto_adjust=True)"]
        NSDL["fpi.nsdl.co.in (FPI Cash & Derivatives)"]
        NSE["nselib (Participant OI, Delivery %, Bulk/Block, Ban, VIX)"]
        BSE["BSE Corp Actions Hook (stubbed / planned)"]
    end

    subgraph Cache["2. Fault-Tolerant & Distributed Cache Layer"]
        IC["data/institutional_cache.json (Atomic 15m TTL)"]
        UC["data/universe_cache.json (Atomic 12h TTL)"]
        SC["Single-Flight In-Memory / Redis Cache & SET NX PX Locks"]
    end

    subgraph Core["3. Skill-Orchestrated Causal & ML Engine"]
        CSMC["causal_smc.py (Bar-Close Causal Structure)"]
        QML["quant_ml.py (MAD Z-Score, IsolationForest, Displacement)"]
        SK["Deterministic Domain Skills (.agents/skills/)"]
        ENG["engine.py (Parallel run_radar Orchestrator)"]
    end

    subgraph Surfaces["4. Delivery & Worker Surfaces"]
        CLI["run_pipeline.py -> output/arthapulse_report.html"]
        SRV["serve_engine.py (Multi-Worker API, /ready, /metrics, /api/jobs)"]
        WRK["worker.py (ARQ Async Redis Worker & Cron)"]
        ST["streamlit_app.py (Streamlit Cloud)"]
        NB["arthapulse_lab.ipynb (JupyterLab)"]
        GHP["GitHub Actions CI/CD -> GitHub Pages (15m IST)"]
    end

    YF --> ENG
    NSDL --> IC --> ENG
    NSE --> IC
    NSE --> UC --> ENG
    BSE --> IC
    ENG --> CSMC
    ENG --> QML
    SK --> QML
    ENG --> SC
    ENG --> WRK --> SC
    ENG --> CLI
    ENG --> SRV
    ENG --> ST
    ENG --> NB
    CLI --> GHP
```

### Distributed Execution, Concurrency & Fault Tolerance
- **Dual-Mode Architecture (Standalone + Distributed):** When `REDIS_URL` is configured (e.g., via Docker Compose), [serve_engine.py](serve_engine.py) shares snapshots, drilldowns, atomic `SET NX PX` locks, refresh cooldowns, and async `ARQ` background jobs ([worker.py](worker.py)) across multi-worker Uvicorn processes. When `REDIS_URL` is unset (GitHub Actions, Streamlit Community Cloud, single-node local runs), ArthaPulse degrades gracefully to hardened in-process `SingleFlightCache` coalescing without external dependencies.
- **Atomic Cache I/O & Parallel Ingestion:** Disk JSON caches use temp-file + `os.fsync` + `os.replace` ([cache_utils.py](arthapulse/cache_utils.py)) with per-path locks and Windows NTFS retry guards; institutional feeds run concurrently across 6 worker threads; per-symbol causal/ML inference supports parallel thread and process execution pools (`ARTHAPULSE_PARALLEL_MODE`).
- **Observability & Readiness Probes:** Exposes `X-Request-ID` & `X-Process-Time-Ms` headers, structured JSON access logs, liveness (`/health`), dependency-aware readiness (`/ready`, returning HTTP 503 if configured Redis is unreachable), non-blocking async job endpoints (`POST /api/jobs/scan`, `GET /api/jobs/{job_id}`), and Prometheus metrics (`/metrics`).
- **Asymmetric Disk Warmup (1800s):** Isolates [serve_engine.py](serve_engine.py)'s lazy 1D warmup (data/latest_snapshot.json) from Streamlit's batch multi-timeframe warmup (data/latest_snapshot_mtf.json) so running both surfaces locally never triggers cache thrashing.

---

## Data Science & AI/ML Architecture

### 1. Point-in-Time Market Structure ([arthapulse/causal_smc.py](arthapulse/causal_smc.py))

Conventional swing/structure implementations rely on centered rolling extrema (`.shift(-L)`), which retroactively repaint past pivots and structure breaks when future candles arrive. [causal_smc.py](arthapulse/causal_smc.py) enforces strict **bar-close temporal invariance**:

- **Causal Swing Detection (`_causal_swings`):** A pivot at bar $t$ depends solely on $[t - L, t + L]$ ($L = 5$ daily, $L = 4$ intraday), becomes observable strictly at confirmation index $c_{\text{swing}}(t) = t + L$, and remains immutable once confirmed (never erased by subsequent same-polarity extrema).
- **Confirmed Structural Events (`_causal_bos_choch`, `_causal_fvgs`, OB, Liquidity):** BOS/CHoCH breaks are evaluated strictly left-to-right across already-confirmed swings (`confirmed_idx = max(broken_idx, c_swing)`), exposing both `broken_date` and `confirmed_date` (with `confirmed_date` as the observable signal timestamp). FVGs use a pure-numpy causal 3-bar detector confirming at $c_{\text{fvg}}(t) = t + 1$ with mitigation scanned strictly forward ($t \ge c_{\text{fvg}} + 1$). Intraday timestamps serialize deterministically across host OS timezones (Windows IST and Linux UTC). Order blocks and liquidity pools are built bar by bar: a zone is never deleted or resized, and a breach or sweep is only recorded on it. Liquidity tolerance is 0.5 × ATR(14), a design choice that has not been tuned or validated.
- **Intraday & Order-Flow Microstructure:** Computes session/rolling VWAP, signed Volume Delta ($\text{CLV} \times V_t$), PDH/PDL & ORH/ORL reference levels, and normalized percentage distances (ST/OB/FVG/LIQ).

**Prefix Equivalence Invariant** (verified in [tests/test_causal_smc.py](tests/test_causal_smc.py)): For any prefix truncation $k < T$ of an OHLCV series $X_{1:T}$, an observable event $e$ satisfies

```math
\mathcal{E}(X_{1:k}) = \lbrace e \in \mathcal{E}(X_{1:T}) : c(e) < k \rbrace
```

### 2. Unsupervised Anomaly Detection ([arthapulse/anomaly.py](arthapulse/anomaly.py) & [arthapulse/quant_ml.py](arthapulse/quant_ml.py))

The live engine ([anomaly.py](arthapulse/anomaly.py)) scores each bar **against trailing historical bars** (`lookback=250`, `n_estimators=200`, flagged at the 95th percentile of training scores) using **5 prior-window scaled features** (`abs_ret_z`, `vol_z`, `range_atr`, `clv`, `gap_atr`). Every scale uses `.shift(1)` (strictly earlier bars). Symbols whose active feature row contains `NaN` (e.g., zero-volume indices or short histories) are explicitly tagged `anomaly_basis="insufficient_data"` with `anomaly_score=None` rather than silently imputed with `0.0`. Evaluation: `python scripts/walk_forward_anomaly.py`.

**Short-history fallback ([quant_ml.py](arthapulse/quant_ml.py)):** When fewer than `min_rows=500` historical training rows exist, `score_against_history` falls back to a **6-dimensional cross-sectional IsolationForest** (`n_estimators=120, contamination=0.14, random_state=42`, tagged `anomaly_basis="cross-section"`):

```math
\mathbf{x}_i = \left[\, z_{|r|,i},\;\; Z_{\text{MAD},i},\;\; \frac{H_i - L_i}{\text{ATR}_{14,i}},\;\; \text{CLV}_i,\;\; \frac{|O_i - C_{i-1}|}{\text{ATR}_{14,i}},\;\; \frac{\Delta\text{Deliv\%}_i}{10} \,\right]
```

- **Feature Vector ($\mathbf{x}_i \in \mathbb{R}^6$):**
  1. `abs_ret_z`: Prior-window volatility-normalized absolute return ($|r_t| / \max(\sigma_{30,\text{prior}}, 0.004)$, excluding bar $t$ to prevent self-masking, capped at $8.0$).
  2. `mad_vol_z`: Prior-window Robust MAD Volume Z-Score.
  3. `range_atr`: Intrabar high-low range normalized by prior 14-bar True Range ATR (excluding bar $t$, capped at $5.0$).
  4. `clv`: Close Location Value $\frac{2C_t - H_t - L_t}{H_t - L_t} \in [-1, 1]$.
  5. `gap_atr`: Overnight opening gap $|O_t - C_{t-1}|$ normalized by prior 14-bar True Range ATR (capped at $5.0$).
  6. `delivery_delta`: Day-over-day change in NSE delivery percentage (scaled by $10$).

- **Output:** Relative min-max normalized 0–100 `anomaly_score` from `-decision_function(X)` within the current cross-section and `is_anomaly` flag (with a deterministic MAD Z-score fallback when universe size $N < 6$). Because `contamination=0.14` and min-max scaling operate per batch, scores rank relative unusualness within the cross-section rather than absolute historical tail probabilities.

### 3. Robust Non-Parametric Statistics & Exhaustion Modeling

**Prior-Window Robust MAD Volume Z-Score (`compute_mad_volume_zscore`):**  
Computed strictly from the trailing $W=60$ **prior** sessions $V_{t-W:t-1}$ (excluding the current bar $V_t$ to prevent self-masking):

```math
\text{MAD}_t = \mathrm{median}\left(\left|V_{t-W:t-1} - \tilde{V}_{t-W:t-1}\right|\right), \quad \sigma_{\text{rob},t} = \max\left(1.4826 \cdot \text{MAD}_t,\; 0.15\,\tilde{V}_{t-W:t-1},\; 1.0\right)
```

```math
Z_{\text{MAD},t} = \mathrm{clip}\left(\frac{V_t - \tilde{V}_{t-W:t-1}}{\sigma_{\text{rob},t}},\; -4.0,\; 12.0\right)
```

**ATR-Normalized Displacement Curves (`compute_displacement_curve`):**  
Computes volume-weighted signed displacement around a $0$ equilibrium baseline alongside a 12-bar directional dot matrix (+1 / 0 / -1):

```math
D_t = \mathrm{clip}\left(\frac{C_t - \text{EMA}_{20,t}}{\text{ATR}_{14,t}} \sqrt{\mathrm{clip}\left(\frac{V_t}{\mathrm{median}_{20}(V)},\; 0.5,\; 2.5\right)},\; -4.5,\; 4.5\right)
```

**Climax & Exhaustion Scoring:**  
Integrates [exhaustion.py](.agents/skills/exhaustion-reversal/scripts/exhaustion.py) to compute a 0–100 parabolic climax score and stage (*not extended*, *EXTENDED*, *climax*, *reversal confirmed*).

### 4. Macro Regime State-Machine & Modular Agent Skills (.agents/skills/)

- **Macro Regime Engine ([regime.py](.agents/skills/market-regime/scripts/regime.py)):** Evaluates NIFTY, BANKNIFTY, and SENSEX (with ETF volume proxies NIFTYBEES.NS / BANKBEES.NS and live India VIX) to classify market regimes (*Confirmed uptrend*, *Uptrend under pressure*, *Rally attempt*, *Correction*) with a 0–100 risk score, exposure ceiling %, and max new positions.
- **21-Sector RRG Engine ([sectors.py](.agents/skills/sector-rotation/scripts/sectors.py)):** Computes weekly RS-Ratio, RS-Momentum, RRG quadrant transitions, cyclical-vs-defensive tilt, and member breadth across all 21 NSE sectors/themes.
- **Skill-Driven Decoupling:** Domain modules (breakout-planner, exhaustion-reversal, fii-dii-flows, indian-market-structure, market-regime, momentum-scanner, sector-rotation, technical-analysis, broker-integration) execute deterministically in Python rather than inside LLM context.

---

## Empirical Leakage & Anomaly Benchmarks

To check these guarantees on real equities, [scripts/evaluate_causal_ablation.py](scripts/evaluate_causal_ablation.py) cuts each price history at many points and re-runs the engine. The figures below use **5 years of daily prices for all 50 NIFTY 50 constituents** (saved file `walk_forward_prices_2026-12-21_210837.csv.gz`, SHA-256 `3bf665f6…142d1dfe`), $L=5$, 40 cuts per symbol = **2,000 prefix evaluations**. Reproduce: `python scripts/evaluate_causal_ablation.py --prices <saved file> --prefixes 40`.

| Benchmark Dimension | Centered Baseline (`swing_highs_lows`) | ArthaPulse Causal + ML Engine |
| --- | --- | --- |
| **Prefix-Truncation Violations — Swings & BOS/CHoCH** | **124 / 2,000** cuts (6.2%) changed an earlier pivot (28% of symbols); the library's forced first/last-bar pivots are excluded | **0** violations |
| **Zone-Level Prefix Audit** (same 2,000 cuts, including mitigation `end_idx`) | — | Fair value gaps: **0** · Order blocks: **0** · Liquidity pools: **0** violations |
| **Anomaly usefulness** | — | See the walk-forward study below (the earlier feature-separation check was circular and has been removed) |
| **Single-Pass Pipeline Latency (50 symbols)** | — | **1y live** (`causal_audit_2026-12-23_143345.txt`): Structure+Features **1.378 s** · Cross-section IF **146.95 ms** · History IF **1,297.37 ms** · Warm render **195.2 ms** <br> **5y saved** (2,000-cut audit, pure-numpy FVG): Structure+Features **4.659 s** · Cross-section IF **141.38 ms** · History IF **2,714.45 ms** · Warm render **142.3 ms** |

*Note:* the zone audit tests repainting (creation and mitigation timestamps) only, not whether zones are useful. Fair value gaps, order blocks, and liquidity pools are built append-only bar by bar; liquidity tolerance (0.5 × ATR) is an untuned design choice.

### Algorithmic Complexity & Measured Latency
- **Time Complexity:** `_causal_swings` and `_causal_bos_choch` run in single-pass **$O(N \cdot T \cdot L)$** time across $N$ instruments, $T$ bars, and constant pivot radius $L \in \{4, 5\}$ (linear **$O(N \cdot T)$** for fixed $L$, avoiding naive $O(N \cdot T^2)$ prefix re-evaluation). IsolationForest trains in **$O(t \cdot \psi \log \psi)$** ($\psi = \min(256, N_{\text{train}})$, $t=200$ historical / $t=120$ cross-sectional fallback) and scores in **$O(N \cdot t \log \psi)$**.
- **End-to-End Inference Speed** ([benchmark_2026-12-23_143648.txt](reports/benchmark_2026-12-23_143648.txt), includes Yahoo downloads): Cold 1D NIFTY 50 scan executes in **15.38 s**, warm median executes in **14.78 s** (range **14.57–15.38 s**, HTML page **5,590 KB**), and standalone page rendering completes in **82.4 ms**.

---

## Walk-Forward Anomaly Study & Limitations

**Question.** Are bars flagged by the anomaly detector followed by larger-than-usual price moves? **Method** ([scripts/walk_forward_anomaly.py](scripts/walk_forward_anomaly.py)): train on the previous 250 trading days of all stocks, test on the next 20, roll forward (963 test days, 48,098 stock-days). A bar is flagged if it is in the top 5% of training scores. **Outcome:** mean absolute return over the next *h* days divided by the stock's trailing 20-day mean absolute return. **Lift** = mean outcome of flagged bars minus the mean of all bars; 95% intervals come from a block bootstrap over dates. Settings were fixed before the first run.

| Horizon | Method | Lift | 95% interval |
|---|---|---|---|
| 1 day | Isolation Forest | **+0.264** | +0.140 to +0.421 |
| 1 day | Largest-feature rule | +0.214 | +0.095 to +0.366 |
| 1 day | Volume Z-score only | +0.122 | +0.056 to +0.188 |
| 1 day | Recent volatility only | +0.088 | +0.019 to +0.158 |
| 5 days | Isolation Forest | +0.051 | −0.002 to +0.105 |
| 5 days | Volume Z-score only | −0.018 | −0.057 to +0.023 |

Forest minus volume Z-score: +0.050 to +0.266 (1 day), +0.034 to +0.109 (5 days). Forest minus largest-feature rule: +0.004 to +0.095 (1 day, **added after the first run**), −0.019 to +0.040 (5 days).

**Reading.** Flagged bars are followed by larger next-day moves, and the forest beats the volume-only rule. It is not clearly better than the simple largest-feature rule, and a five-day effect is not established. The result is about the *size* of moves, not their direction or profit.

**Robustness.** One stock (TRENT.NS) has a price-adjustment break on 2026-01-01 (a false one-day drop of about 33%). Without it the 1-day lift is +0.260 (+0.134 to +0.416), the 5-day lift +0.061 (+0.007 to +0.113), and forest minus largest-feature −0.002 to +0.090; the conclusions do not change.

**Robustness across stock lists.** The same fixed settings were run on three stock lists. Lift = extra size of the next move after a flag (the forest's lift, with 95% interval); "vs volume" and "vs largest-feature" are the forest minus that rival, with 95% interval.

| Stock list | 1-day lift | vs volume | vs largest-feature | 5-day lift |
|---|---|---|---|---|
| A. Today's NIFTY 50 (50 stocks) | +0.264 (+0.140 to +0.421) | +0.050 to +0.266 | +0.004 to +0.095 | +0.051 (−0.002 to +0.105) |
| B. Index members at the time, all 63 with prices | +0.266 (+0.139 to +0.415) | +0.040 to +0.244 | +0.018 to +0.109 | +0.049 (−0.006 to +0.105) |
| C. As B, excluding TRENT.NS and TMPV.NS (61 stocks) | **+0.274 (+0.149 to +0.426)** | +0.056 to +0.255 | +0.015 to +0.108 | +0.053 (−0.003 to +0.107) |

Recent period (from 2026-06-01, about 140 test days), 1-day: A +0.201 (+0.040 to +0.382), B +0.153 (+0.011 to +0.311), C +0.183 (+0.039 to +0.346). Forest minus volume in that period: A +0.012 to +0.286, B −0.011 to +0.226, C +0.016 to +0.264. Forest minus largest-feature: A −0.037 to +0.247, B −0.080 to +0.188, C −0.074 to +0.220. 5-day lift in this period is about zero in all three.

**Reading.** The 1-day result is stable across all three lists, and the forest beats the volume-only rule over the full period in each. Its edge over the largest-feature rule is small (lower interval ends +0.004 to +0.018) and absent in the recent period. The 5-day effect is never established (every interval's lower end is at or below zero). In the recent period the forest's edge over volume is borderline (two of three lists). TRENT.NS (2026-01-01) and TMPV.NS (2025-10-14, the Tata Motors demerger) were excluded in C because their prices contain unadjusted corporate-action breaks, a decision based on the price check and company announcements, not on the results; HDFC (merged in 2023) has no prices in B and C. Reports: `reports/walk_forward_2026-12-22_183907.txt` (list C, price file `walk_forward_prices_2026-12-22_181234.csv.gz`, SHA-256 `960cc5f3…795500c7`); list A uses `walk_forward_prices_2026-12-21_210837.csv.gz`, SHA-256 `3bf665f6…142d1dfe`. List C is the preferred specification because it addresses both survivorship and known data breaks.

**Limitations.**
- The default stock list is today's NIFTY 50, so it favours survivors. `--membership reference/nifty50_membership_intervals.csv` restricts each day to the companies that were members then (third-party reconstruction, see `reference/README.md`); results of that run are reported above.
- Prices are Yahoo adjusted prices, which can change; the exact file used is saved and fingerprinted.
- Several methods, horizons and variants were compared with no multiple-comparison correction.
- One market and one period. The recent-period check above is not a clean hold-out; a true hold-out needs data that did not exist when the settings were fixed (rerun the unchanged script on later months).
- Conviction weights and thresholds in `engine.py` are hand-set heuristics, not fitted or validated; the anomaly term was rescaled to keep the old dot distribution.
- Intraday scores do not adjust for time of day.
- Delivery change is not an anomaly feature, as it has no history.

Reproduce List A (50 stocks): `python scripts/walk_forward_anomaly.py --prices data/snapshots/walk_forward_prices_2026-12-21_210837.csv.gz`  
Reproduce List C (preferred, 61 stocks): `python scripts/walk_forward_anomaly.py --prices data/snapshots/walk_forward_prices_2026-12-22_181234.csv.gz --membership reference/nifty50_membership_intervals.csv --from-date 2026-06-01 --exclude TRENT.NS TMPV.NS`

## Technical Specifications & Data Hygiene

| Dimension | Implementation / Design Choice | Why It Matters in Production |
| --- | --- | --- |
| **Point-in-Time Structure** | Bar-close confirmation wrapper (`_causal_swings`, `_causal_bos_choch`, confirmed FVG); append-only order blocks and liquidity pools | Prevents future-bar repainting and overstated signal quality |
| **Corporate-Action Hygiene** | `auto_adjust=True` historical OHLCV ([data_loader.py](arthapulse/data_loader.py)) + automated one-day jump detection ([data_quality.py](arthapulse/data_quality.py)); BSE corporate-action API hook is currently stubbed (`[]`) | Flags artificial structural breaks on splits, bonuses, and demergers |
| **Non-Parametric Outliers** | Prior-window 60-bar MAD Volume Z-score + IsolationForest scored against past bars (cross-sectional fallback) | Captures multi-dimensional flow anomalies under heavy-tailed equity volume |
| **Automated Institutional Feeds** | NSDL FPI and nselib OI/delivery/bulk deals cached to `data/institutional_cache.json` (BSE corporate-actions hook currently stubbed) | Eliminates manual CSV uploads with graceful offline/rate-limit fallback |
| **Multi-Surface Delivery** | Static Batch Pipeline ([run_pipeline.py](run_pipeline.py)), Starlette/Uvicorn Server ([serve_engine.py](serve_engine.py)), Streamlit ([streamlit_app.py](streamlit_app.py)), Jupyter ([arthapulse_lab.ipynb](arthapulse_lab.ipynb)), GitHub Actions ([deploy.yml](.github/workflows/deploy.yml)) | One `run_radar` snapshot pipeline ([engine.py](arthapulse/engine.py)) powers research, local live server, and cloud deployments |
| **Empirical Caveats (Phase 1)** | Public yfinance feeds; IsolationForest scored against trailing bars; no clean prospective hold-out period yet (List C uses point-in-time membership intervals, excluding delisted HDFC); DII cash flow & BSE corporate actions degrade gracefully to null / empty when public endpoints are unavailable | Built for EOD/intraday swing research rather than tick-level execution; Phase 2 targets log-volume / time-of-day normalization, a prospective hold-out test period, and stronger volatility baselines |

---

## Key Capabilities

- **Multi-Asset & Multi-Timeframe Controls:** Equity Cash *(default)*, Futures, Options, Commodities across NIFTY 50, NIFTY Next 50, NIFTY 100, and Top F&O Liquid 150 (1D, 1H, 15m, 5m), with synchronized Manual (hold-off until *Apply & Refresh*) and Auto refresh modes.
- **21-Sector RRG & Breadth Heatmap:** All 21 NSE sectors/themes (BANK, PVTBANK, PSUBANK, FINSERV, IT, AUTO, PHARMA, HEALTHCARE, FMCG, METAL, REALTY, ENERGY, OILGAS, INFRA, PSE, CPSE, DEFENCE, CAPMKT, CONSUMPTION, MNC, MEDIA) with RRG quadrant, breadth %, and click-to-filter support.
- **Signature Flow Radar & Ranked Signal Cards:** Lagging vs. Leading Sector Dot-Cluster Strip, ATR-normalized green-over-red displacement curves with 3-way synchronized hover highlighting (wave + spine bar/Bezier cable + card), traveling 0-baseline pulse, dense tapered spine waterfall, and 4-column ranked Bullish/Bearish cards (01..12).
- **Interactive Drill-Down Chart Modal:** TradingView Lightweight Charts (with zero-dependency HTML5 Canvas fallback), 15m/1H/1D live/preloaded switching, and toggleable Order Block, FVG, Structure, Liquidity, VWAP, Volume Delta, PDH/PDL, and ORH/ORL overlays with a 4-section sidebar.

---

## Reproducible Unit Tests & CI

Deterministic, offline-safe unit tests live in [tests/](tests/):
- [tests/test_causal_smc.py](tests/test_causal_smc.py): Proves prefix equivalence (`_causal_swings`, `_causal_bos_choch`, FVG), `confirmed_date` consistency, OS-timezone-independent intraday timestamps, short-series safety, and VWAP / Volume Delta validity.
- [tests/test_quant_ml.py](tests/test_quant_ml.py): Verifies self-bar exclusion & outlier resistance in `compute_mad_volume_zscore`, gap-aware True Range & zero self-masking in `extract_anomaly_features`, cross-sectional IsolationForest shock detection, and displacement polarity.
- [tests/test_universes_and_renderer.py](tests/test_universes_and_renderer.py): Verifies multi-asset offline `resolve_universe`, required DOM/JSON round-trip integrity, explicit static-vs-live API flag, and HTML/XSS escaping in `render_engine_html`.
- [tests/test_ablation.py](tests/test_ablation.py): Verifies zero causal prefix violations across swings, BOS/CHoCH, and FVGs plus IsolationForest cross-sectional flagging via `run_ablation(offline=True)`.
- [tests/test_stage_a_concurrency.py](tests/test_stage_a_concurrency.py): Verifies atomic JSON I/O under concurrent readers/writers, 10-thread single-flight coalescing & cooldown, parallel symbol task determinism, symbol-alias & slice allowlist validation, and ASGI `/health` & `/ready` headers.
- [tests/test_stage_b_distributed.py](tests/test_stage_b_distributed.py): Verifies Redis distributed locks & token release, shared cache hits, `ARQ` worker job lifecycle, `/metrics` Prometheus exposition, and `503` degraded readiness checks using `fakeredis`.
- Additional suites: [test_anomaly.py](tests/test_anomaly.py) (historical scoring & zero-volume `insufficient_data` guard), [test_properties.py](tests/test_properties.py) (Hypothesis random-series invariance), [test_zones.py](tests/test_zones.py) (FVG/OB/liquidity prefix checks), [test_forming_bar.py](tests/test_forming_bar.py), [test_stage_c_fixes.py](tests/test_stage_c_fixes.py), [test_stage_d.py](tests/test_stage_d.py), and [test_tracking_and_reports.py](tests/test_tracking_and_reports.py) (**48 tests total**).

Every push to `main` and every pull request runs `ruff`, `mypy`, and `pytest` (including Hypothesis and offline ablation checks) in [.github/workflows/ci.yml](.github/workflows/ci.yml). [.github/workflows/deploy.yml](.github/workflows/deploy.yml) deploys GitHub Pages only after `ci.yml` succeeds, and also refreshes the live page every 15 minutes during NSE market hours without re-running tests.

---

## Tech Stack

- **Core & Machine Learning:** Python 3.11+, pandas, numpy, scikit-learn (IsolationForest)
- **Market & Institutional Feeds:** yfinance, nselib, requests, BeautifulSoup4, lxml
- **Agentic & Quantitative Architecture:** Modular Deterministic Skills ([.agents/skills/](.agents/skills/)), [causal_smc.py](arthapulse/causal_smc.py), [quant_ml.py](arthapulse/quant_ml.py), [engine.py](arthapulse/engine.py)
- **Visualization & Interfaces:** Starlette + Uvicorn, Streamlit, TradingView Lightweight Charts (with HTML5 Canvas fallback), Jupyter Notebook ([arthapulse_lab.ipynb](arthapulse_lab.ipynb))
- **Distributed Systems, Observability & CI/CD:** Redis, ARQ Async Worker Queue, Prometheus Metrics, Docker / Docker Compose (amd64 & arm64), GitHub Actions, [GitHub Pages](https://chau-v.github.io/ArthaPulse-agentic-quant-causal-engine/), [Streamlit Community Cloud](https://arthapulse-agentic-quant-causal-engine.streamlit.app/)

---

## Project Structure

```text
ArthaPulse-agentic-quant-causal-engine/
├── arthapulse/
│   ├── __init__.py
│   ├── anomaly.py               # 5-D point-in-time historical IsolationForest & canonical MAD Vol Z
│   ├── assets/                  # engine.html, engine.css, engine.js
│   ├── config.py                # Asset classes, universes, 21-sector taxonomy
│   ├── cache_utils.py           # Atomic file I/O (fsync + os.replace) & SingleFlightCache
│   ├── data_quality.py          # Corporate-action jump & zero-volume gap checks
│   ├── distributed.py           # Pluggable Redis cache, SET NX PX locks, cooldown & ARQ pool
│   ├── metrics.py               # Prometheus counters & latency histograms (/metrics)
│   ├── reporting.py             # Reproducible report writer (stdout tee + JSON copy)
│   ├── tracking.py              # Optional MLflow experiment logging wrapper
│   ├── universes.py             # Automated NSE constituent lists & sector mapper
│   ├── institutional_feeds.py   # Concurrent NSDL FPI, nselib, rolling cache (corp-actions stubbed)
│   ├── causal_smc.py            # Pure-numpy causal swings, BOS/CHoCH, FVG, OB, liquidity + VWAP
│   ├── quant_ml.py              # Regime, 21-sector RRG, exhaustion, cross-sectional IF fallback
│   ├── data_loader.py           # Batch yfinance OHLCV loader (auto_adjust=True) + forming-bar guard
│   ├── engine.py                # Parallel run_radar inference orchestrator
│   └── renderer.py              # Self-contained HTML/Canvas/SVG + Lightweight Charts renderer
├── docs/
│   ├── RESEARCH_NOTE.md         # Walk-forward anomaly study write-up
│   └── RUNBOOK.md               # Operational commands and test catalog
├── reference/                   # Point-in-time NIFTY 50 membership intervals CSV
├── scripts/
│   ├── benchmark_pipeline.py    # End-to-end cold/warm scan latency benchmark
│   ├── evaluate_causal_ablation.py # Reproducible leakage, IsolationForest & latency ablation
│   ├── run_test_suite.py        # pytest + Ruff + mypy runner with JUnit & MLflow summary
│   └── walk_forward_anomaly.py  # Walk-forward anomaly lift study with block bootstrap CIs
├── tests/                       # Deterministic & property-based unit tests (48 tests)
├── .agents/skills/              # Modular deterministic domain skills
├── .devcontainer/               # Reproducible Python 3.11 dev-container configuration
├── .streamlit/config.toml       # Dark theme configuration for Streamlit Community Cloud
├── .github/workflows/ci.yml     # CI lint, type-check, and pytest workflow
├── .github/workflows/deploy.yml # 15-min NSE market-hours GitHub Pages deploy (gated by ci.yml)
├── Dockerfile                   # Multi-arch (amd64 & arm64) production image
├── docker-compose.yml           # Redis + multi-worker API + scalable ARQ worker stack
├── worker.py                    # ARQ background worker & scheduled NIFTY 50 warmup
├── run_pipeline.py              # CLI batch causal & ML pipeline -> HTML report
├── serve_engine.py              # Starlette + Uvicorn live inference, jobs & metrics server (:5678)
├── streamlit_app.py             # Streamlit Community Cloud entrypoint
├── arthapulse_lab.ipynb         # Interactive Jupyter Notebook (arthapulse kernel)
└── requirements.txt
```

---

## Running Locally

Clone the repository and install dependencies in your Python / Conda environment (Python 3.11+ recommended):

```bash
git clone https://github.com/Chau-V/ArthaPulse-agentic-quant-causal-engine.git
cd ArthaPulse-agentic-quant-causal-engine
pip install -r requirements.txt
```

From the cloned repository root, on **Windows PowerShell** enforce UTF-8 before running:

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

1. **Run Reproducible Unit Tests & Empirical Ablation Benchmark:**
   ```powershell
   python -m unittest discover -s tests -v
   python scripts/evaluate_causal_ablation.py
   ```
2. **Run Local Live Inference & Radar Server (Port 5678):**
   ```powershell
   python serve_engine.py --host 127.0.0.1 --port 5678
   ```
3. **Run Standalone Batch Pipeline (output/arthapulse_report.html):**
   ```powershell
   python run_pipeline.py --asset-class "Equity Cash" --universe "NIFTY 50" --timeframe "1D" --out output/arthapulse_report.html
   ```
4. **Run Distributed Multi-Container Stack (Redis + Multi-Worker API + Scaled Workers):**
   ```powershell
   docker compose up --build --scale worker=2
   ```
5. **Run Streamlit App or Jupyter Lab:**
   ```powershell
   streamlit run streamlit_app.py
   ```
   ```powershell
   jupyter lab arthapulse_lab.ipynb
   ```

---

## Data Provenance & Limits

- **Prices come from Yahoo Finance's adjusted series**, which Yahoo can revise later (for example after a split, bonus or demerger) and which can contain errors. This cannot be removed with free data, so it is managed instead:
  - every study run saves the exact prices it used (`data/snapshots/…csv.gz`) and prints their SHA-256 fingerprint, so a result can be reproduced from the same file;
  - `arthapulse/data_quality.py` flags suspicious one-day jumps (such as the unadjusted Trent bonus and the Tata Motors demerger) on every download and at the top of each study report;
  - known corporate-action breaks can be excluded (`--exclude`), and the report states which were excluded;
  - a possible future cross-check is to compare recent closes with NSE's official daily bhavcopy files (already used for delivery data via `nselib`).
- **Survivorship bias:** the study can use the companies that were index members on each date (`--membership`). Companies that were delisted or merged and no longer have Yahoo prices (HDFC in the current run) cannot be included, so a small residual bias remains.
- **Institutional flow history in the automated build:** the 20-day FII/DII totals need prior days' data, which lives in `data/institutional_cache.json` (ignored by Git). The GitHub workflow now restores and re-saves that file between runs with `actions/cache`, so history accumulates. The snapshot reports the number of days actually available (`fii_history_days`); right after the cache is first created, or if GitHub evicts it, the totals cover fewer than 20 days.

## Reproducing the Numbers

Each command saves a report to `reports/` (screen output plus a `.json` copy) and can log to MLflow with `--mlflow`.

| What | Command |
|---|---|
| Repainting audit on saved real prices | `python scripts/evaluate_causal_ablation.py --prices <saved price file> --prefixes 40` |
| Repainting audit and timing, live NIFTY 50, 1 year | `python scripts/evaluate_causal_ablation.py` |
| Full-scan speed (cold and warm), includes price download | `python scripts/benchmark_pipeline.py --repeat 3` |
| Walk-forward anomaly study | `python scripts/walk_forward_anomaly.py --prices <saved price file> --membership reference/nifty50_membership_intervals.csv --from-date 2026-06-01 --exclude TRENT.NS TMPV.NS` |

Speed figures depend on your machine and network; see `reports/` for the latest timestamped runs.

## Experiment Tracking (MLflow)

Add `--mlflow` to `scripts/walk_forward_anomaly.py`, `scripts/evaluate_causal_ablation.py`, `scripts/benchmark_pipeline.py` or `run_pipeline.py` to record the run's settings and numbers in a local database (`mlruns.db`, ignored by Git). Experiments: `arthapulse-walk-forward`, `arthapulse-causal-audit`, `arthapulse-benchmark`, `arthapulse-daily-scan`, `arthapulse-test-suite`. View them with `mlflow ui --backend-store-uri sqlite:///mlruns.db` and open http://127.0.0.1:5000.

## Development Checks & Reproducible Installs

- Install the exact tested versions: `pip install -r requirements.txt -c requirements.lock.txt` (the lock file was generated for Python 3.11 and later; regenerate with `uv pip compile requirements.txt --python-version 3.11 --universal -o requirements.lock.txt`).
- Developer tools: `pip install -r requirements-dev.txt`, then `ruff check .`, `mypy` (type-checks 45 files: the `arthapulse` package, the scripts, the tests, the seven skill scripts, `serve_engine.py`, `streamlit_app.py`, `run_pipeline.py` and `worker.py`). `python scripts/run_test_suite.py --with-checks --mlflow` runs the tests, Ruff and mypy together and records the result. A full list of tests and commands is in [docs/RUNBOOK.md](docs/RUNBOOK.md) and `python -m pytest -q`. The same checks run in `.github/workflows/ci.yml`.
- `tests/test_properties.py` uses Hypothesis to generate many random price series and try to break the no-look-ahead rules.
- The page's HTML, CSS and JavaScript live in `arthapulse/assets/`; `arthapulse/renderer.py` assembles them.

## Phase 2 Research Roadmap (Agentic MCP & Derivatives Microstructure)

Phase 2 extends ArthaPulse into **agentic Model Context Protocol (MCP) tool-use** and higher-dimensional **derivatives & cross-asset microstructure modeling**:

- **Agentic Tool-Grounded Inference via MCP:** Integrate live broker MCP telemetry (e.g., Zerodha Kite MCP) as deterministic observation tools so agentic reasoning workflows ground liquidity, volatility, and regime diagnostics in streaming market state without numeric hallucination.
- **Implied Volatility Surface & Option-Chain Tensor Features:** Expand the 5-D point-in-time IsolationForest feature space with strike-wise open-interest gradients, put-call skew, implied-volatility term structure, and gamma-exposure concentration metrics for non-stationary regime-shift detection.
- **Cross-Asset Basis & Carry Modeling:** Extend causal structure and anomaly scoring to live index/equity futures basis dynamics, term-structure roll yield, and INR-denominated commodity futures (MCX) cross-correlations.
- **Empirical Validation & Leakage-Free Backtesting:** Benchmark causal vs. non-causal feature pipelines under realistic reporting lags, survivorship-adjusted constituent histories, and multi-horizon out-of-sample walk-forward evaluation.

_Educational analysis only — not SEBI-registered investment advice._
