# ArthaPulse runbook: every test and check, with exact commands

All commands are run from the project folder in PowerShell with your environment active (the prompt shows `(arthapulse)`).

## 0. One-time setup

```powershell
pip install -r requirements-dev.txt -c requirements.lock.txt
```

If a command says `ModuleNotFoundError: arthapulse`, you are in the wrong folder: `cd` to the folder that contains `README.md`.

## 1. The automated tests (48 tests in 13 files)

| File | Tests | What it checks, in plain words |
|---|---|---|
| `test_ablation.py` | 1 | Cutting history at many points never changes earlier swings, structure breaks, fair value gaps, order blocks or liquidity pools (synthetic data) |
| `test_anomaly.py` | 3 | Anomaly features never use future bars; scores against history are 0 to 100; zero-volume symbols are marked `insufficient_data` instead of imputed |
| `test_causal_smc.py` | 5 | Structure breaks and gaps do not repaint; swings are stable; intraday chart times do not depend on the computer's time zone; too little data gives a neutral result; VWAP and volume delta are valid |
| `test_forming_bar.py` | 2 | An unfinished daily or hourly candle is dropped; the last hour closes at 15:30 |
| `test_properties.py` | 3 | Hypothesis generates many random price series: features never use the future, the unfinished-candle filter removes at most the last bar, zones never change once known |
| `test_quant_ml.py` | 4 | Displacement curve and dots; anomaly features and forest; true range with no self-masking; volume Z-score excludes today and is clipped |
| `test_stage_a_concurrency.py` | 5 | Safe file writing under simultaneous use; threaded scans equal serial scans; health endpoints and timing headers; repeated requests share one calculation; symbol names and slices are validated |
| `test_stage_b_distributed.py` | 4 | Redis lock, cooldown and JSON round trip; server reports not-ready if Redis is unreachable; Redis hits, jobs and metrics; worker stores results |
| `test_stage_c_fixes.py` | 5 | A waiting server uses the other's result, takes over if it gives up, or times out; daily charts have no opening range; intraday scans skip stocks with no intraday data |
| `test_stage_d.py` | 9 | Price-jump check; zero-volume gap dates; sector index has no jump when a stock joins; delivery-date rules; membership filter; background tasks are kept; chart script has its integrity hash; price-break counts |
| `test_tracking_and_reports.py` | 4 | MLflow logging never crashes a run; metrics are recorded and bad numbers skipped; benchmark reports cold and warm runs; test-suite summary reader |
| `test_universes_and_renderer.py` | 2 | The page is valid HTML with the expected parts; every asset class resolves its stock list offline |
| `test_zones.py` | 1 | Fair value gaps, order blocks, and liquidity pools are identical at every cut point (including mitigation `end_idx`) |

**Commands**

| Purpose | Command |
|---|---|
| All tests, quick | `python -m pytest -q` |
| All tests with a per-file table, Ruff and mypy counts, saved report and MLflow record | `python scripts/run_test_suite.py --with-checks --mlflow` |
| One file | `python -m pytest -q tests/test_zones.py` |
| Tests whose name contains a word | `python -m pytest -q -k prefix` |
| Alternative via standard-library unittest | `python -m unittest discover -s tests` |
| Style check (whole repository) | `ruff check .` |
| Type check (45 files: package, scripts, tests, skill scripts, server, apps) | `mypy` |

Expected result: `48 passed`. In the GitHub build, tests that need developer tools (Hypothesis, MLflow) are skipped.

## 2. Research and data checks

| Check | Command | Saved to |
|---|---|---|
| Repainting audit, synthetic data (fast) | `python scripts/evaluate_causal_ablation.py --offline --prefixes 40` | `reports/causal_audit_*.txt` |
| Repainting audit, saved real prices | `python scripts/evaluate_causal_ablation.py --prices data/snapshots/<price file> --prefixes 40` | same |
| Repainting audit and timing, live NIFTY 50 | `python scripts/evaluate_causal_ablation.py` | same |
| Walk-forward study, list A (today's NIFTY 50, downloads 5 years) | `python scripts/walk_forward_anomaly.py --from-date 2026-06-01` | `reports/walk_forward_*.txt`, `data/snapshots/` |
| Walk-forward study, list C (preferred) | `python scripts/walk_forward_anomaly.py --prices data/snapshots/walk_forward_prices_2026-12-22_181234.csv.gz --membership reference/nifty50_membership_intervals.csv --from-date 2026-06-01 --exclude TRENT.NS TMPV.NS` | `reports/walk_forward_*.txt` |

Add `--mlflow` to any of them to record the run. The price-check counts appear at the top of each walk-forward report.

## 3. Speed steps (benchmarking)

"Speed figures" are the numbers in the README that say how long things take (seconds or milliseconds). Run these steps whenever you want fresh measurements after code changes:

1. Open PowerShell in the project folder and make sure `(arthapulse)` shows.
2. Use a steady internet connection, close heavy programs, and keep a laptop plugged in. Scan time includes downloading prices, so it varies with your network.
3. Create the snapshot the audit uses for its page-render timing: `python run_pipeline.py --json-out data/latest_snapshot.json`
4. Run the audit on live data: `python scripts/evaluate_causal_ablation.py --mlflow`
5. Run the scan benchmark: `python scripts/benchmark_pipeline.py --repeat 3 --mlflow`
6. Optional: repeat steps 4 and 5 at another time of day, for example once while the market is open.
7. Compare the new `causal_audit_*.txt` and `benchmark_*.txt` files in `reports/` against the figures in `README.md`.

What the numbers mean: "cold" is the first scan in a fresh run; "warm" is later scans; "page render" is how long it takes to build the web page from a scan; "scoring vs history" is the time for the anomaly step the engine really uses.

## 4. Experiment tracking with MLflow

1. Record a run by adding `--mlflow` to a command above. A file `mlruns.db` appears in the project folder.
2. In the same folder run: `mlflow ui --backend-store-uri sqlite:///mlruns.db`
3. Open http://127.0.0.1:5000. Press Ctrl+C in PowerShell to stop it. An empty page means you started it from another folder.
4. Choose an experiment on the left. Each row is one run. Tick two or more and press Compare. Click a run to see its settings, numbers and attached report.

| Experiment | Recorded by | Main numbers |
|---|---|---|
| `arthapulse-walk-forward` | `walk_forward_anomaly.py --mlflow` | lift (with range) per method, horizon and period; price-break counts; stocks used and excluded |
| `arthapulse-causal-audit` | `evaluate_causal_ablation.py --mlflow` | violation counts, repaint rate, timings |
| `arthapulse-benchmark` | `benchmark_pipeline.py --mlflow` | cold and warm scan seconds, render time, page size, price-break count |
| `arthapulse-daily-scan` | `run_pipeline.py --mlflow` | scan seconds, counts, price-check counts, market regime |
| `arthapulse-test-suite` | `run_test_suite.py --mlflow` | tests passed, failed and skipped (per file), duration, Ruff and mypy counts |

## 5. If something goes wrong

- **No internet or Yahoo errors:** wait and retry; use `--prices` with a saved file to avoid downloading.
- **PowerShell `Tee-Object` output looks odd:** you no longer need it; reports are saved automatically (`--no-save` turns it off).
- **A skill script cannot start:** verify that `.agents/skills/position-sizing/scripts/risk.py` exists locally if referenced by `exhaustion`, `momentum`, or `breakout` scripts.
