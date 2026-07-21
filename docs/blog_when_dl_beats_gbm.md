# When does deep learning actually beat LightGBM on energy data?

**Short answer:** On this run — it doesn't. But the interesting part is *why*, and the conditions under which the answer might flip.

This post is the narrative companion to the reproducible comparison in [dl-vs-gbm-energy](https://github.com/mehmetertac/dl-vs-gbm-energy-). All numbers, splits, and scripts are in the repo; figures live under `results/figures/`.

---

## The question

Energy forecasting teams face a recurring pitch: swap the gradient-boosted baseline for a neural architecture — DeepAR, N-HiTS, Temporal Fusion Transformer — and unlock better probabilistic forecasts for trading and dispatch.

The pitch is plausible. Deep learning *does* win on some forecasting benchmarks. The catch is that most of those benchmarks are not your DE-LU day-ahead load desk, with calendar features, tight retrain latency, and imbalance charges tied to every megawatt of error.

So we asked a narrower question:

> On **identical test windows**, with **equal tuning budget** for deep learning and a strong tabular baseline, does any DL model beat LightGBM on point error, probabilistic score, and calibration — without paying a 1,000× training-time tax?

If the answer is no, that is useful engineering signal. If yes, we want to know *when* and *by how much*, not just that PyTorch ran.

---

## The fair setup

We forecast **hourly electricity load** (`load_mw`) for the **DE_LU** bidding zone, **24 hours ahead**, using data reused verbatim from Week 1 (`energy-ts-fundamentals`).

### Same data

| Field | Value |
|-------|-------|
| Variable | Hourly actual total load |
| Zone | DE_LU (ENTSO-E Transparency) |
| Timezone | `Europe/Berlin` |
| Artifact | `data/raw/de_lu_load_hourly.parquet` |
| Features | Calendar + lags + target-encoded seasonality (GBM); calendar covariates for DL |

No weather, no holidays beyond what the calendar encodes — a deliberate constraint that mirrors many production baselines and keeps the comparison honest.

### Same test windows

Rolling-origin backtest pinned from Week 1 notebook `06_backtesting.ipynb`:

| Parameter | Value |
|-----------|-------|
| Horizon | 24 h |
| Folds | 8 |
| Step | 24 h |
| Test slices | Eight identical 24-hour out-of-sample days per model |

Every model is scored on the **same eight test days**. Point and probabilistic metrics are means across folds.

### Same metrics

Shared harness in `src/evaluation/`:

- **Point:** MAE, RMSE, MAPE on P50
- **Probabilistic:** pinball loss (P10/P50/P90), 80% PI coverage (P10–P90), CRPS (trapezoidal pinball integration)
- **Operational:** wall-clock train time per fold, deployment complexity (qualitative)

### Equal tuning budget (with one documented deviation)

| Model | Tuning | Train window |
|-------|--------|--------------|
| **LightGBM-quantile** | Published defaults (no search) | Sliding 1,440 h (60 days) |
| **DeepAR** | 15 min Optuna wall-clock, CRPS objective | Expanding history |
| **N-HiTS** | 15 min Optuna wall-clock, CRPS objective | Expanding history |
| **N-BEATS** | Defaults (point reference) | Expanding history |

**Tuning honesty:** Each DL model received a **15-minute Optuna budget** optimizing CRPS on folds 1, 4, and 8. In practice, a single trial took ~58 minutes and consumed the entire budget (`results/tuning/budget_manifest.json`). Treat DL numbers as **fair-effort but shallow search**, not a fully tuned production stack.

**Training-window deviation:** GBM uses a 60-day sliding window; DL uses expanding history. Test windows are identical; only train length differs. This is the one principled asymmetry — 60 days is too short to train a neural net meaningfully, and hiding that would be less honest than documenting it.

### Contenders

| Model | Library | Role |
|-------|---------|------|
| LightGBM-quantile | `lightgbm` | Strong tabular baseline, native quantile objective |
| DeepAR | `gluonts` | Canonical autoregressive probabilistic RNN (Student-t samples) |
| N-HiTS | `darts` | Modern hierarchical interpolation + QuantileRegression head |
| N-BEATS | `darts` | Point reference (MSELoss; degenerate P10/P50/P90) |

N-BEATS is intentionally **not** probabilistic. It exists to show what happens when you deploy point DL without a quantile head — relevant for dispatch desks that need tail risk, not just P50.

---

## Results

Eight-fold means from `py scripts/run_fast_path.py` (July 2026).

### Point forecast

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Train time (8 folds) | Deploy complexity |
|-------|----------|-----------|----------|----------------------|-------------------|
| **LightGBM-quantile** | **969** | **1,250** | **1.9** | **6.8 s** | Low (CPU, single binary) |
| N-HiTS | 3,723 | 4,266 | 7.1 | 2.6 h | Medium (PyTorch + Darts) |
| N-BEATS (point) | 3,931 | 4,372 | 7.6 | 1.8 h | Medium (reference only) |
| DeepAR | 4,238 | 4,880 | 8.2 | 2.4 h | Medium (PyTorch + GluonTS) |

GBM wins on every point metric by a **multi-gigawatt** margin — not noise, not a tie within confidence intervals.

### Probabilistic forecast

| Model | Pinball (q=0.5) | CRPS | 80% PI coverage | Train time / fold |
|-------|-----------------|------|-------------------|-------------------|
| **LightGBM-quantile** | **484** | **563** | **70.3%** | 0.9 s mean |
| N-HiTS | 1,862 | 2,282 | 52.1% | 1,184 s mean |
| DeepAR | 2,119 | 2,759 | 41.1% | 1,065 s mean |
| N-BEATS (point) | 1,965 | 3,145 | 0.0% (degenerate) | 821 s mean |

GBM intervals are **under-calibrated** (70% vs 80% nominal). But DL did not fix that — N-HiTS landed at 52%, DeepAR at 41%. The probabilistic models lost on **both** median error and tail calibration.

### Reliability (empirical vs nominal quantile coverage)

Pooled out-of-fold predictions across all eight folds:

| Model | q10 (nom → emp) | q50 (nom → emp) | q90 (nom → emp) |
|-------|-----------------|-----------------|-----------------|
| LightGBM | 10% → **21%** | 50% → **58%** | 90% → **92%** |
| N-HiTS | 10% → **35%** | 50% → **74%** | 90% → **88%** |
| DeepAR | 10% → **41%** | 50% → **58%** | 90% → **82%** |
| N-BEATS | 65% → 65% | 65% → 65% | 65% → 65% |

On a reliability diagram, well-calibrated models hug the diagonal. GBM is over-confident (intervals too narrow). N-HiTS pushes the median empirical coverage to **74%** — load exceeds P50 too often. N-BEATS collapses to a single forecast level.

![Reliability diagram](../results/figures/reliability_diagram.png)

### Forecast bands on representative CV days

Multi-model overlays for folds 1, 4, and 8:

| Fold 1 | Fold 4 | Fold 8 |
|--------|--------|--------|
| ![Fold 1](../results/figures/forecast_fold_1.png) | ![Fold 4](../results/figures/forecast_fold_4.png) | ![Fold 8](../results/figures/forecast_fold_8.png) |

GBM tracks actual load closely; DL forecasts lag and miss level shifts on these calendar-only features.

---

## The honest answer

### When DL wins (in theory — and what would need to be true)

Deep learning tends to earn its complexity when at least one of these holds:

1. **Long horizons** where autoregressive structure and learned seasonality compound over many steps. Our horizon is 24 h — short enough that engineered lags and calendar features carry most of the signal.

2. **Many related series** (cross-learning across zones, assets, or meters). We forecast **one** zone with **one** target. GBM with rich features already captures most of the exploitable structure.

3. **Rich covariates** — weather, holidays, industrial schedules, price signals — where neural architectures integrate heterogeneous inputs more naturally than hand-built tabular features. Our parquet has **calendar features only**. That is the most plausible path for DL to flip the result; it was out of scope for this run.

4. **Tail calibration at extreme quantiles** when parametric or sample-based uncertainty genuinely beats quantile regression. Here, DL **worsened** PI coverage and CRPS relative to GBM.

None of these gates were met on measured numbers.

### When it doesn't (this run — and likely yours if the setup matches)

1. **Single series, limited exogenous data.** DE_LU load with calendar + lag features is a textbook GBM sweet spot. Measured DL MAE was **+2,755 to +3,270 MW worse** than GBM.

2. **Limited data relative to model capacity.** Even with expanding train windows, calendar-only DL underfit or mis-calibrated relative to a tuned tabular pipeline. Shallow Optuna search (one trial) hurts DL more than GBM — but even generous tuning is unlikely to close a multi-GW gap.

3. **Tight latency and retrain budgets.** GBM retrains all eight folds in **6.8 seconds** on CPU. DL takes **1.8–2.6 hours**. For intraday or daily refresh, that is not a rounding error — it is a platform decision.

4. **Probabilistic requirements without a quantile head.** N-BEATS shows the trap: reasonable-ish P50, **zero** usable PI coverage. Point DL is not a drop-in for reserve sizing.

### What we would do differently before declaring DL dead

- Add **weather and holiday** features (the highest-priority uplift experiment).
- Run **deeper tuning** with per-trial timeouts so the 15-minute budget explores more than one configuration.
- Fix **GBM calibration** (conformal scaling) to hit 80% PI coverage — the baseline is already best-in-class on error; making its intervals honest may be cheaper than any architecture swap.

---

## Dispatch and market takeaway

Forecast error is not a leaderboard statistic. It moves money.

### Trader (P50 / day-ahead bidding)

At **969 MW MAE (~1.9% MAPE)**, GBM is already operationally strong on calendar features. The best DL model (N-HiTS) adds **+2,755 MW** of average error — material at any plausible imbalance price. **Stay on LightGBM** for P50 until a challenger beats it on identical test slices with richer features or deeper tuning.

Illustrative imbalance proxy at EUR 80/MWh:

- Incremental value of Δ MAE improvement: **EUR 1,920 × Δ MW per day**
- Ops-cost breakeven vs EUR 50k/yr DL platform: **~0.1 MW** — economics alone won't save a bad model, but the measured DL gap is **thousands of MW**, not tenths.

### Dispatcher (P10–P90 / reserves)

GBM's 70.3% PI coverage is **too narrow** for an 80% nominal band — a known calibration gap, not a reason to switch architectures. DL made tails **worse**: N-HiTS 52%, DeepAR 41%. **Fix GBM calibration first** (wider quantiles, conformal methods). Do not pay the PyTorch tax for worse intervals.

### Platform owner

Concurrent losses on MAE, CRPS, coverage, and train time. DL complexity (PyTorch, GluonTS/Darts, GPU ops, drift monitoring) is **not justified** on calendar-only DE_LU load with this tuning budget.

Revisit when:

- Weather/holiday features are in the pipeline **and** DL beats GBM on CRPS with PI coverage in the 78–82% band, **or**
- Horizon or portfolio scope expands to multi-zone / multi-horizon problems where cross-series DL has room to shine.

---

## Reproduce it

From a clean clone (Python 3.11 required):

```powershell
git clone https://github.com/mehmetertac/dl-vs-gbm-energy-.git
cd dl-vs-gbm-energy-
.\scripts\setup.ps1
.venv\Scripts\Activate.ps1
pre-commit install
pytest -q

# Full pipeline (~4–9 h CPU): tune → 8-fold CV → tables + calibration + plots
py scripts/run_fast_path.py -v

# Refresh dispatch bullets
py scripts/print_tradeoff.py --imbalance-eur 80 --annual-ops-eur 50000
```

Artifacts: `results/comparison_table.md`, `results/calibration_table.csv`, `results/figures/reliability_diagram.png`, `results/figures/forecast_fold_{1,4,8}.png`.

Further reading: [`dispatch_narrative.md`](dispatch_narrative.md) (trader/dispatcher translation), [`README.md`](../README.md) (methodology and architecture).

---

## Closing thought

The senior signal in energy ML is not picking the newest architecture. It is running an apples-to-apples comparison, documenting where you gave each model a fair shot, and saying clearly when the baseline wins.

On DE_LU hourly load with calendar features and equal DL tuning budget: **LightGBM wins.** Deep learning might still win on *your* problem — but only if you change the problem shape (more series, richer covariates, longer horizons, tail calibration that actually works). Measure that before you migrate the forecast stack.
