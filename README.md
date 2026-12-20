# ArthaPulse — Agentic Causal Market-Structure & Unsupervised ML Engine

**Agentic Multi-Asset Quantitative Engine · Zero-Look-Ahead Causal Market Structure, Unsupervised Anomaly Detection & Institutional Flows**

*Built by Chau* · [Repository](https://github.com/Chau-V/ArthaPulse-agentic-quant-causal-engine) · [Live Interactive Web View (GitHub Pages)](https://chau-v.github.io/ArthaPulse-agentic-quant-causal-engine/)

ArthaPulse is an applied AI research and distributed ML systems engine investigating **non-anticipative causal representation**, **unsupervised cross-sectional anomaly detection**, and **tool-grounded agentic inference** on noisy, non-stationary time series (evaluated empirically across Indian equity, derivatives, and commodity microstructure). Rather than relying on black-box predictors or look-ahead-biased indicators, ArthaPulse integrates a **strictly $\mathcal{F}_t$-measurable bar-close structural engine** ([causal_smc.py](arthapulse/causal_smc.py)), **6-D unsupervised IsolationForest outlier scoring with prior-window Robust MAD scale estimation** ([quant_ml.py](arthapulse/quant_ml.py)), **deterministic JSON-contract agentic skills** ([.agents/skills/](.agents/skills/)), and **dual-mode distributed serving** (Starlette/Uvicorn, Redis distributed locks, ARQ workers, Prometheus metrics, and Docker Compose) alongside 21-sector Relative Rotation Graphs (RRG) and automated institutional flow pipelines.

---

## Applied AI Research Focus & Hypotheses

ArthaPulse serves as an applied research testbed for **non-anticipative, reproducible quantitative intelligence** in non-stationary financial markets, structured around three testable hypotheses:

- **RQ1 — Non-Anticipative Filtration vs. Look-Ahead Repainting:** Standard market-structure indicators rely on centered rolling windows (`.shift(-L)`), causing historical pivots and breaks to mutate retroactively as future bars arrive. Does a strict $\mathcal{F}_t$-measurable bar-close wrapper (`_causal_swings`, `_causal_bos_choch`, and confirmed FVGs) achieve **0.0%** prefix-truncation violation without sacrificing structural recall — and where do wrapped third-party `ob` / `liquidity` routines still leak retroactively?
- **RQ2 — Unsupervised Cross-Sectional Microstructure Discovery:** Can a 6-dimensional ATR- and MAD-normalized feature vector scored via cross-sectional IsolationForest reliably isolate multi-feature institutional participation shocks without supervised label leakage or single-metric volume fragility?
- **RQ3 — Neuro-Symbolic Agent-Tool Decoupling:** Does isolating agentic skill orchestration ([.agents/skills/](.agents/skills/)) behind deterministic Python `--json` numerical engines prevent LLM arithmetic and time-series hallucination?

---

## Methodological Foundations (Implemented in Phase 1)

The Phase 1 quantitative engine is grounded in three core statistical and machine-learning principles:

- **Non-Anticipative Filtration ($\mathcal{F}_t$):** Structural state updates depend strictly on information realized up to bar close $t$, eliminating forward-window look-ahead bias common in centered extremum detectors.
- **Robust Non-Parametric Scale Estimation:** Normal-consistent Median Absolute Deviation ($1.4826 \cdot \text{MAD}$) computed strictly over prior trailing bars prevents outlier volume spikes from masking themselves (Rousseeuw & Croux, 1993).
- **Unsupervised Tree-Based Anomaly Isolation:** Cross-sectional IsolationForest isolates rare multi-dimensional institutional flow regimes without requiring labeled ground-truth targets, with training complexity $O(t \cdot \psi \log \psi)$ ($\psi = \min(256, N)$) and scoring $O(N \cdot t \log \psi)$ (Liu, Ting & Zhou, 2008).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Automated Data & Institutional Pipelines"]
        YF["yfinance OHLCV (auto_adjust=True)"]
        NSDL["fpi.nsdl.co.in (FPI Cash & Derivatives)"]
        NSE["nselib (Participant OI, Delivery %, Bulk/Block, Ban, VIX)"]
        BSE["api.bseindia.com (Corporate Actions)"]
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

### 1. Zero-Look-Ahead Causal Market Structure ([arthapulse/causal_smc.py](arthapulse/causal_smc.py))

Conventional swing/structure implementations rely on centered rolling extrema (`.shift(-L)`), which retroactively repaint past pivots and structure breaks when future candles arrive. [causal_smc.py](arthapulse/causal_smc.py) enforces strict **bar-close temporal invariance**:

- **Causal Swing Detection (`_causal_swings`):** A pivot at bar $t$ depends solely on $[t - L, t + L]$ ($L = 5$ daily, $L = 4$ intraday), becomes observable strictly at confirmation index $c_{\text{swing}}(t) = t + L$, and remains immutable once confirmed (never erased by subsequent same-polarity extrema).
- **Confirmed Structural Events (`_causal_bos_choch`, FVG, OB, Liquidity):** BOS/CHoCH breaks are evaluated strictly left-to-right across already-confirmed swings (`confirmed_idx = max(broken_idx, c_swing)`), exposing both `broken_date` and `confirmed_date` (with `confirmed_date` as the observable signal timestamp). FVGs confirm at $c_{\text{fvg}}(t) = t + 1$; mitigation/sweep checks invalidate any zone breached before or at confirmation to prevent stale "active" zones. Intraday timestamps serialize deterministically across host OS timezones (Windows IST and Linux UTC). Residual retroactive pruning inside upstream `ob` / `liquidity` routines is explicitly quantified in [scripts/evaluate_causal_ablation.py](scripts/evaluate_causal_ablation.py) rather than hidden.
- **Intraday & Order-Flow Microstructure:** Computes session/rolling VWAP, signed Volume Delta ($\text{CLV} \times V_t$), PDH/PDL & ORH/ORL reference levels, and normalized percentage distances (ST/OB/FVG/LIQ).

**Prefix Equivalence Invariant** (verified in [tests/test_causal_smc.py](tests/test_causal_smc.py)): For any prefix truncation $k < T$ of an OHLCV series $X_{1:T}$, an observable event $e$ satisfies

```math
\mathcal{E}(X_{1:k}) = \lbrace e \in \mathcal{E}(X_{1:T}) : c(e) < k \rbrace
```

### 2. Unsupervised Cross-Sectional Anomaly Detection ([arthapulse/quant_ml.py](arthapulse/quant_ml.py))

To surface abnormal institutional participation without supervised label leakage, `extract_anomaly_features` builds a **6-dimensional microstructure feature vector** $\mathbf{x}_i \in \mathbb{R}^6$ per constituent and fits a cross-sectional scikit-learn **IsolationForest** (`n_estimators=120, contamination=0.14, random_state=42`):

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

To verify theoretical guarantees on real non-stationary equities rather than synthetic assumptions alone, [scripts/evaluate_causal_ablation.py](scripts/evaluate_causal_ablation.py) benchmarks ArthaPulse across all **50 NIFTY 50 constituents** (1y daily OHLCV, $L=5$, 12 trailing prefix truncations per symbol = **600 prefix evaluations**):

| Benchmark Dimension | Centered Baseline (`swing_highs_lows`) | ArthaPulse Causal + ML Engine |
| --- | --- | --- |
| **Prefix-Truncation Repaint Rate — Swings & BOS/CHoCH (600 checks)** | **94.67%** (568 / 600 prefixes mutated) | **0.0%** (0 / 600 violations) |
| **Symbols Exhibiting Swing Repainting (N=50)** | **100.0%** (50 / 50 equities) | **0.0%** (0 / 50 equities) |
| **Zone-Level Prefix Audit (600 checks, raw pre-sliced)** | — | FVG: **0 / 600 (0.0%)** · Upstream OB: **107 / 600 (17.8%)** · Upstream LIQ: **29 / 600 (4.8%)** |
| **IsolationForest Internal Feature Separation (N=50, 7 flagged / 14.0%)** | — | Mean &#124;MAD Vol Z&#124;: **7.70** (anomaly) vs. **0.54** (normal) · Mean &#124;Ret Z&#124;: **2.23** vs. **0.53** |
| **Single-Pass Pipeline Latency (50 symbols)** | — | Causal Structure + Features: **1.771 s** · IsolationForest: **129.66 ms** · Warm Cache + Render: **26.4 ms** |

*Methodological note:* Mean `|MAD Vol Z|` and `|Ret Z|` above are **internal feature-separation sanity checks** (not external label accuracy, since both features are model inputs). The zone-level audit explicitly surfaces residual retroactive pruning inside upstream `ob` / `liquidity` routines so Phase 2 can replace them with a fully causal bar-by-bar state machine.

### Algorithmic Complexity & Measured Latency
- **Time Complexity:** `_causal_swings` and `_causal_bos_choch` run in single-pass **$O(N \cdot T \cdot L)$** time across $N$ instruments, $T$ bars, and constant pivot radius $L \in \{4, 5\}$ (linear **$O(N \cdot T)$** for fixed $L$, avoiding naive $O(N \cdot T^2)$ prefix re-evaluation). Cross-sectional IsolationForest (`n_estimators=120`) trains in **$O(t \cdot \psi \log \psi)$** ($\psi = \min(256, N)$) and scores in **$O(N \cdot t \log \psi)$** (effectively $O(N \log N)$ for $N \le 256$).
- **End-to-End Inference Speed:** Cold 1D NIFTY 50 scan executes in ~9s, multi-TF batch preload (1D + 1H + 15m across all 53 benchmark + equity symbols) executes in ~21s, and warm disk-cached rendering completes in **26.4 ms**.

---

## Technical Specifications & Data Hygiene

| Dimension | Implementation / Design Choice | Why It Matters in Production |
| --- | --- | --- |
| **Zero Look-Ahead Bias** | Bar-close confirmation wrapper (`_causal_swings`, `_causal_bos_choch`, confirmed FVG/OB) | Prevents future-bar repainting and overstated signal quality |
| **Corporate-Action Hygiene** | `auto_adjust=True` historical OHLCV ([data_loader.py](arthapulse/data_loader.py)) + BSE corporate-action awareness | Prevents artificial structural breaks on splits and bonuses |
| **Non-Parametric Outliers** | Prior-window 60-bar MAD Volume Z-score + cross-sectional IsolationForest | Captures multi-dimensional flow anomalies under heavy-tailed equity volume |
| **Automated Institutional Feeds** | NSDL FPI, nselib OI/delivery/bulk deals, BSE actions cached to data/institutional_cache.json | Eliminates manual CSV uploads with graceful offline/rate-limit fallback |
| **Multi-Surface Delivery** | Static Batch Pipeline ([run_pipeline.py](run_pipeline.py)), Starlette/Uvicorn Server ([serve_engine.py](serve_engine.py)), Streamlit ([streamlit_app.py](streamlit_app.py)), Jupyter ([arthapulse_lab.ipynb](arthapulse_lab.ipynb)), GitHub Actions ([deploy.yml](.github/workflows/deploy.yml)) | One `run_radar` snapshot pipeline ([engine.py](arthapulse/engine.py)) powers research, local live server, and cloud deployments |
| **Empirical Caveats (Phase 1)** | Public `yfinance` feeds + current index constituents; single-day cross-sectional IsolationForest (min-max relative scores); upstream `ob` / `liquidity` residual pruning measured above; DII cash flow & BSE corporate actions degrade gracefully to `null`/`[]` when public endpoints are unavailable | Built for EOD/intraday swing research rather than tick-level execution; Phase 2 targets native causal OB/Liquidity state machines, historical `N × T` panel anomaly baselines with log-volume / time-of-day normalization, and survivorship-adjusted walk-forward backtests |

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

Every push to main and every 15-minute NSE market-hours run in [.github/workflows/deploy.yml](.github/workflows/deploy.yml) executes `python -m unittest discover -s tests -v` before generating and deploying GitHub Pages.

---

## Tech Stack

- **Core & Machine Learning:** Python 3.11+, pandas, numpy, scikit-learn (IsolationForest), smartmoneyconcepts (causal bar-close wrapper)
- **Market & Institutional Feeds:** yfinance, nselib, bseindia, requests, BeautifulSoup4, lxml
- **Agentic & Quantitative Architecture:** Modular Deterministic Skills ([.agents/skills/](.agents/skills/)), [causal_smc.py](arthapulse/causal_smc.py), [quant_ml.py](arthapulse/quant_ml.py), [engine.py](arthapulse/engine.py)
- **Visualization & Interfaces:** Starlette + Uvicorn, Streamlit, TradingView Lightweight Charts (with HTML5 Canvas fallback), Jupyter Notebook ([arthapulse_lab.ipynb](arthapulse_lab.ipynb))
- **Distributed Systems, Observability & CI/CD:** Redis, ARQ Async Worker Queue, Prometheus Metrics, Docker / Docker Compose (amd64 & arm64), GitHub Actions, GitHub Pages, Streamlit Community Cloud

---

## Project Structure

```text
ArthaPulse-agentic-quant-causal-engine/
├── arthapulse/
│   ├── __init__.py
│   ├── config.py                # Asset classes, universes, 21-sector taxonomy
│   ├── cache_utils.py           # Atomic file I/O (fsync + os.replace) & SingleFlightCache
│   ├── distributed.py           # Pluggable Redis cache, SET NX PX locks, cooldown & ARQ pool
│   ├── metrics.py               # Prometheus counters & latency histograms (/metrics)
│   ├── universes.py             # Automated NSE constituent lists & sector mapper
│   ├── institutional_feeds.py   # Concurrent NSDL FPI, nselib, BSE actions, rolling cache
│   ├── causal_smc.py            # Zero-look-ahead causal market structure + VWAP/VolDelta
│   ├── quant_ml.py              # Regime, 21-sector RRG, MAD Vol Z, IsolationForest, Exhaustion
│   ├── data_loader.py           # Batch yfinance OHLCV loader (auto_adjust=True)
│   ├── engine.py                # Parallel run_radar inference orchestrator
│   └── renderer.py              # Self-contained HTML/Canvas/SVG + Lightweight Charts renderer
├── scripts/
│   └── evaluate_causal_ablation.py # Reproducible leakage, IsolationForest & latency ablation
├── tests/                       # Deterministic unit tests (causal, ML, concurrency, distributed)
├── .agents/skills/              # Modular deterministic domain skills
├── .devcontainer/               # Reproducible Python 3.11 dev-container configuration
├── .streamlit/config.toml       # Dark theme configuration for Streamlit Community Cloud
├── .github/workflows/deploy.yml # CI unit tests + 15-min NSE market-hours GitHub Pages deploy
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

## Phase 2 Research Roadmap (Agentic MCP & Derivatives Microstructure)

Phase 2 extends ArthaPulse into **agentic Model Context Protocol (MCP) tool-use** and higher-dimensional **derivatives & cross-asset microstructure modeling**:

- **Agentic Tool-Grounded Inference via MCP:** Integrate live broker MCP telemetry (e.g., Zerodha Kite MCP) as deterministic observation tools so agentic reasoning workflows ground liquidity, volatility, and regime diagnostics in streaming market state without numeric hallucination.
- **Implied Volatility Surface & Option-Chain Tensor Features:** Expand the 6-D unsupervised IsolationForest feature space with strike-wise open-interest gradients, put-call skew, implied-volatility term structure, and gamma-exposure concentration metrics for non-stationary regime-shift detection.
- **Cross-Asset Basis & Carry Modeling:** Extend causal structure and anomaly scoring to live index/equity futures basis dynamics, term-structure roll yield, and INR-denominated commodity futures (MCX) cross-correlations.
- **Empirical Validation & Leakage-Free Backtesting:** Benchmark causal vs. non-causal feature pipelines under realistic reporting lags, survivorship-adjusted constituent histories, and multi-horizon out-of-sample walk-forward evaluation.

_Educational analysis only — not SEBI-registered investment advice._
