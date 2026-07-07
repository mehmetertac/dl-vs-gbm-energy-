# What this means in dispatch and market terms

This note translates the numbers in [`results/comparison_table.csv`](../results/comparison_table.csv) into decisions a **dispatcher** (reserve / balancing) or **trader** (day-ahead bidding) might care about. It uses measured metrics where available and explicit assumptions everywhere else.

**Status:** Only **LightGBM-quantile** is scored today. DeepAR, N-HiTS, and N-BEATS rows are empty until you run the remaining `run_*.py` scripts and `py scripts/build_comparison.py`. The framework below updates automatically when those rows fill in.

---

## Setup

We forecast **DE_LU hourly load** (`load_mw`) **24 hours ahead** on eight identical rolling-origin test days ([`src/evaluation/cv.py`](../src/evaluation/cv.py)). Every model is judged on the same out-of-sample windows; training length may differ (GBM: 1,440 h sliding; DL: expanding history).

---

## Point error → money

### Measured baseline (LightGBM-quantile)

| Metric | Value |
|--------|------:|
| MAE (P50) | **969 MW** |
| MAPE | **1.9%** |
| Implied mean load (MAE ÷ MAPE) | **~51,400 MW** |
| Train time (8 folds, CPU) | **18 s** |

At ~2% MAPE on calendar-only features, the tabular baseline is already **strong** for day-ahead scheduling. A trader bidding near P50 is rarely more than ~1 GW wrong on average across the 24-hour strip—material at DE scale, but not catastrophic without compounding other errors.

### Imbalance cost proxy (illustrative)

**Assumption:** EUR **80/MWh** as a round-number imbalance / regulation price proxy (not a live DE-LU quote).

| Quantity | Formula | Value |
|----------|---------|------:|
| **Incremental benefit** of Δ MAE improvement | Δ MW × 24 h × EUR 80/MWh | EUR **1,920 × Δ** per day |
| **Breakeven Δ MAE** vs EUR 50k/yr DL ops | (50k ÷ 365) ÷ (24 × 80) | **~0.1 MW** |
| **Upper-bound exposure proxy** if every MW of MAE cleared at full price | 969 × 24 × 80 | **~EUR 1.86M/day** |

The last row is **not** a forecast of actual imbalance charges—it scales total MAE as if all forecast error were settled at the proxy price. Real netting, gate closures, and bid structure reduce cash impact. Use it for **order-of-magnitude**, not P&L.

**Breakeven on ops cost alone is a low bar (~0.1 MW):** at EUR 50k/year incremental DL MLOps, almost any measurable MAE win pays back on paper. The harder gates are below: **tail calibration**, **serving complexity**, and **whether DL beats 969 MW at all** (unknown until scored).

Regenerate bullets from current CSV:

```powershell
py scripts/print_tradeoff.py --imbalance-eur 80 --annual-ops-eur 50000
```

---

## Probabilistic error → reserves and bidding

Point MAE alone under-specifies risk for dispatch.

### PI coverage (P10–P90)

| Model | PI coverage | Nominal |
|-------|------------:|--------:|
| LightGBM-quantile | **70.3%** | 80% |

The GBM interval is **too narrow**: actual load falls outside P10–P90 roughly **30%** of the time instead of the target **20%**. For a dispatcher sizing **spinning reserve** or a trader hedging **tail risk**, that is **under-coverage**—you would hold **less** safety margin than the forecast claims.

**Decision:** Even if DL matched GBM on MAE, it would need **PI coverage in the 78–82% band** without MAE regression to justify a switch on probabilistic grounds.

### CRPS (563 for GBM)

CRPS integrates pinball loss across P10/P50/P90 ([`src/evaluation/metrics.py`](../src/evaluation/metrics.py)). Lower is better. It penalizes **both** median miss and miscalibrated tails—closer to how reserve desks think than MAE alone.

Compare CRPS across models once DeepAR and N-HiTS rows exist. A DL model that shaves 20 MW off MAE but widens tail error can still **lose** on CRPS.

### N-BEATS point reference

[`src/models/nbeats.py`](../src/models/nbeats.py) deliberately collapses P10=P50=P90 (MSELoss only). It may achieve reasonable P50 MAE but provides **no usable uncertainty** for interval-based reserve rules—expect ~0% effective PI coverage on quantile metrics. It exists to show the **probabilistic gap**, not to deploy.

---

## Complexity tax

| Cost | LightGBM (measured) | Deep learning (expected) |
|------|--------------------:|-------------------------|
| Train (8 folds, CPU) | **18 s** | **10²–10³×** (PyTorch + Lightning; see DeepAR tuning note) |
| Serve | Single binary, ms latency | PyTorch + GluonTS/Darts, versioning, drift monitoring |
| Team | sklearn / LightGBM fluency | GPU ops, calibration dashboards, retraining pipelines |
| Dependencies | Low | Medium ([`comparison_table.csv`](../results/comparison_table.csv) `deploy_complexity` column) |

**Measured fact:** GBM retrains the full backtest in **under 20 seconds** on CPU. DL retrains for **plot folds alone** take **minutes to hours** per model ([`scripts/build_comparison.py`](../scripts/build_comparison.py) `--export-oof`).

---

## Decision (today)

With **only GBM scored** and **no demonstrated DL uplift**:

1. **Trader (P50 bidding):** Stay on **LightGBM-quantile** until a challenger shows a **material MAE reduction** (tens of MW, not 0.1 MW) **on the same test windows**.
2. **Dispatcher (tail risk):** GBM intervals are **not** well calibrated (70% vs 80% target). Fix calibration (wider quantiles, conformal scaling, or a better probabilistic head) before debating architecture. DL must prove **CRPS and PI coverage**, not just MAE.
3. **Platform owner:** **Extra DL complexity is not justified** on calendar-only Week 1 features until [`comparison_table.csv`](../results/comparison_table.csv) shows concurrent gains on **MAE + CRPS + coverage**.

---

## When DL might flip the answer

Each hypothesis maps to a **measurable threshold** in the comparison table:

| Hypothesis | Metric gate |
|------------|-------------|
| Longer history helps DL | MAE beats GBM by **> ~0.1 MW** (ops breakeven) **and** by **≥ ~50 MW** (material trading impact) |
| Rich exogenous features | Requires weather/holidays **not in Week 1 parquet**—out of scope for current scoreboard |
| Better tail calibration | **PI coverage 78–82%** with CRPS **≤ GBM** and MAE **≤ GBM** |
| Probabilistic DL vs point DL | N-HiTS / DeepAR CRPS **< 563**; N-BEATS excluded (degenerate bands) |

---

## Update this doc

After scoring all models:

```powershell
py scripts/run_deepar.py -v
py scripts/run_nhits.py -v
py scripts/run_nbeats.py -v
py scripts/build_comparison.py --skip-plots
py scripts/print_tradeoff.py
```

Paste refreshed bullets into the sections above or rerun this doc’s tables from [`results/comparison_table.md`](../results/comparison_table.md).
