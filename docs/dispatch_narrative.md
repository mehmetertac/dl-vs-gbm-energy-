# What this means in dispatch and market terms

This note translates the numbers in [`results/comparison_table.csv`](../results/comparison_table.csv) into decisions a **dispatcher** (reserve / balancing) or **trader** (day-ahead bidding) might care about. All four models are scored on identical rolling-origin test windows after the fast-path run (`py scripts/run_fast_path.py`).

**Status:** Full comparison complete — LightGBM, DeepAR, N-HiTS, and N-BEATS (point reference). See [`results/comparison_table.md`](../results/comparison_table.md), [`results/calibration_table.csv`](../results/calibration_table.csv), and [`results/figures/reliability_diagram.png`](../results/figures/reliability_diagram.png).

---

## Setup

We forecast **DE_LU hourly load** (`load_mw`) **24 hours ahead** on eight identical rolling-origin test days ([`src/evaluation/cv.py`](../src/evaluation/cv.py)). Every model is judged on the same out-of-sample windows; training length may differ (GBM: 1,440 h sliding; DL: expanding history).

**Tuning honesty:** DeepAR and N-HiTS each received a **15 min Optuna wall-clock budget** optimizing **CRPS** on folds 1, 4, 8 ([`results/tuning/budget_manifest.json`](../results/tuning/budget_manifest.json)). GBM used published defaults (no tuning). In practice each DL model completed **one trial** (~58 min) because a single trial exceeded the cap. Treat DL numbers as **fair-effort but shallow search**, not fully tuned production models.

---

## Point error → money

### Measured comparison (8-fold means)

| Model | MAE (MW) | MAPE | Δ MAE vs GBM | Train (8 folds, CPU) |
|-------|----------|------|--------------|----------------------|
| **LightGBM-quantile** | **969** | **1.9%** | — | **6.8 s** |
| N-HiTS | 3,723 | 7.1% | +2,755 MW worse | 2.6 h |
| N-BEATS (point) | 3,931 | 7.6% | +2,962 MW worse | 1.8 h |
| DeepAR | 4,238 | 8.2% | +3,270 MW worse | 2.4 h |

At ~2% MAPE on calendar-only features, the tabular baseline is already **strong** for day-ahead scheduling. All three DL challengers are **materially worse** on P50 — not marginal noise, but multi-GW degradation.

### Imbalance cost proxy (illustrative)

**Assumption:** EUR **80/MWh** as a round-number imbalance / regulation price proxy (not a live DE-LU quote).

| Quantity | Formula | Value |
|----------|---------|------:|
| **Incremental benefit** of Δ MAE improvement | Δ MW × 24 h × EUR 80/MWh | EUR **1,920 × Δ** per day |
| **Breakeven Δ MAE** vs EUR 50k/yr DL ops | (50k ÷ 365) ÷ (24 × 80) | **~0.1 MW** |
| **Upper-bound exposure proxy** (GBM) | 969 × 24 × 80 | **~EUR 1.86M/day** |

The last row is **not** a forecast of actual imbalance charges—it scales total MAE as if all forecast error were settled at the proxy price. Real netting, gate closures, and bid structure reduce cash impact.

**Breakeven on ops cost alone is a low bar (~0.1 MW):** economics alone won't justify bad engineering. The measured DL gap is **thousands of MW**, not tens.

Regenerate bullets from current CSV:

```powershell
py scripts/print_tradeoff.py --imbalance-eur 80 --annual-ops-eur 50000
```

---

## Probabilistic error → reserves and bidding

Point MAE alone under-specifies risk for dispatch.

### PI coverage (P10–P90 interval)

| Model | PI coverage | Nominal | Verdict |
|-------|------------:|--------:|---------|
| **LightGBM-quantile** | **70.3%** | 80% | Too narrow, **best of four** |
| N-HiTS | 52.1% | 80% | Worse — intervals far too tight |
| DeepAR | 41.1% | 80% | Worse |
| N-BEATS (point) | 0.0% | 80% | Degenerate (P10=P50=P90 by design) |

GBM intervals are **under-calibrated** (70% vs 80% target), but DL probabilistic models **did not fix this**—they made tail risk worse on the same test slices.

### Reliability (empirical vs nominal quantile coverage)

From pooled OOF across all 8 folds ([`results/calibration_table.csv`](../results/calibration_table.csv)):

| Model | q10 (nom → emp) | q50 (nom → emp) | q90 (nom → emp) |
|-------|-----------------|-----------------|-----------------|
| LightGBM | 10% → **21%** | 50% → **58%** | 90% → **92%** |
| N-HiTS | 10% → **35%** | 50% → **74%** | 90% → **88%** |
| DeepAR | 10% → **41%** | 50% → **58%** | 90% → **82%** |
| N-BEATS | 65% → 65% | 65% → 65% | 65% → 65% |

**Reading the reliability diagram:** points on the diagonal = well calibrated. GBM is **over-confident** (empirical coverage above nominal at q10/q50, meaning intervals too narrow). N-HiTS pushes q50 empirical to **74%** (median forecast too low — load exceeds P50 too often). N-BEATS collapses to a single point (degenerate bands).

### CRPS (lower is better)

| Model | CRPS | vs GBM |
|-------|-----:|--------|
| **LightGBM-quantile** | **563** | — |
| N-HiTS | 2,282 | 4.1× worse |
| DeepAR | 2,759 | 4.9× worse |
| N-BEATS (point) | 3,145 | 5.6× worse |

CRPS integrates pinball loss across P10/P50/P90 ([`src/evaluation/metrics.py`](../src/evaluation/metrics.py)). It penalizes **both** median miss and miscalibrated tails. DL did not trade MAE for better tails — it lost on **both**.

### N-BEATS point reference

[`src/models/nbeats.py`](../src/models/nbeats.py) deliberately collapses P10=P50=P90 (MSELoss only). It confirms the **probabilistic gap**: point DL without a quantile head cannot support interval-based reserve rules.

---

## Complexity tax

| Cost | LightGBM (measured) | Deep learning (measured) |
|------|--------------------:|-------------------------:|
| Train (8 folds, CPU) | **6.8 s** | **1.8–2.6 h** (820–1,184 s/fold) |
| Serve | Single binary, ms latency | PyTorch + GluonTS/Darts, versioning, drift monitoring |
| Team | sklearn / LightGBM fluency | GPU ops, calibration dashboards, retraining pipelines |
| Dependencies | Low | Medium ([`comparison_table.csv`](../results/comparison_table.csv) `deploy_complexity` column) |

**Measured fact:** GBM retrains the full backtest in **under 10 seconds** on CPU. DL retrains take **~1,000× longer per fold**. The fast path avoided a second OOF retrain pass by collecting predictions during CV.

---

## Decision (measured, July 2026 run)

With **all four models scored** on calendar-only Week 1 features:

1. **Trader (P50 bidding):** **Stay on LightGBM-quantile.** Best MAE (969 MW), best MAPE (1.9%), fastest retrain. N-HiTS is the least-bad DL model but still **+2,755 MW** worse — not deployable for day-ahead bidding on this feature set.
2. **Dispatcher (tail risk):** GBM intervals are under-calibrated (70% vs 80%), but **DL made calibration worse**, not better. Fix GBM calibration (conformal scaling, wider quantiles) before paying any DL complexity tax. No DL model approached the 78–82% PI coverage band.
3. **Platform owner:** **DL complexity is not justified** on this dataset and tuning budget. Concurrent losses on MAE, CRPS, and coverage. Revisit only with richer features (weather, holidays) or substantially deeper tuning.

---

## When DL might flip the answer

Each hypothesis maps to a **measurable threshold** — none met in this run:

| Hypothesis | Metric gate | This run |
|------------|-------------|----------|
| Longer history helps DL | MAE beats GBM by ≥ ~50 MW | **Failed** — DL +2,755 to +3,270 MW |
| Rich exogenous features | Requires weather/holidays not in parquet | **Not tested** |
| Better tail calibration | PI coverage 78–82%, CRPS ≤ 563 | **Failed** — best DL 52% coverage, CRPS 2,282 |
| Probabilistic DL vs point DL | N-HiTS/DeepAR CRPS < 563 | **Failed** |

---

## Update this doc

After re-running the pipeline:

```powershell
py scripts/run_fast_path.py -v
py scripts/print_tradeoff.py --imbalance-eur 80 --annual-ops-eur 50000
```

Refresh tables from [`results/comparison_table.md`](../results/comparison_table.md) and [`results/calibration_table.csv`](../results/calibration_table.csv).
