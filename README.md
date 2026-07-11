# When does deep learning actually beat LightGBM on energy data?

**Honest answer: rarely, and here's when.**

Head-to-head comparison on the **same load-forecasting problem**: LightGBM-quantile vs DeepAR vs N-HiTS — scored on point + probabilistic metrics, training time, and deployment complexity.

> **Blog-post deliverable.** This repo is the reproducible backbone for an honest write-up aimed at engineers who know *when not* to reach for deep learning. A flashy DL model is a weaker senior signal than a rigorous, apples-to-apples comparison that admits when GBMs win.

---

## Why it matters

In dispatch and balancing, a day-ahead load forecast error does not stay in a notebook — it moves money and stability decisions:

- **Imbalance charges** when forecasts miss and traders buy back in real-time markets.
- **Reserve sizing** when operators hold extra spinning capacity against forecast uncertainty.
- **Redispatch** when unexpected load shifts cause congestion on transmission lines.

Recruiters and hiring managers value engineers who can **choose the right tool**, not the trendiest one. This project makes that choice explicit and reproducible.

---

## Problem statement

Forecast **hourly electricity load** (MW) for the Germany–Luxembourg bidding zone (DE_LU, ENTSO-E Transparency) with a **24-hour horizon**, using three families of models:

| Model | Library | Role |
|-------|---------|------|
| **LightGBM-quantile** | `lightgbm` | Strong tabular baseline with native quantile objective |
| **DeepAR** | `gluonts` | Canonical autoregressive probabilistic RNN |
| **N-HiTS** | `darts` | Modern neural hierarchical interpolation architecture |

All models are evaluated on **identical test windows** from a rolling-origin backtest shared with Week 1 (`energy-ts-fundamentals`).

---

## Dataset

Reused verbatim from Week 1 — no new data pull required for the comparison.

| Field | Value |
|-------|-------|
| **Variable** | Hourly actual total load (`load_mw`) |
| **Zone** | DE_LU (ENTSO-E Transparency) |
| **Timezone** | `Europe/Berlin` |
| **Artifact** | `data/raw/de_lu_load_hourly.parquet` |
| **Preprocessing** | Sort, `1h` grid, interpolate gaps (`limit_direction="both"`) |

Override path with env var `ENERGY_TS_LOAD_PARQUET` if the parquet lives elsewhere.

---

## Methodology / fairness

### Rolling-origin splits (apples-to-apples test windows)

Pinned config from Week 1 notebook `06_backtesting.ipynb`, exposed in [`src/data.py`](src/data.py):

| Parameter | Value |
|-----------|-------|
| Horizon `h` | 24 h |
| Folds | 8 |
| Step | 24 h |
| Window | Sliding |
| Train window | 1,440 h (60 calendar days) |

Every model is scored on the **same eight 24-hour test slices**. Point metrics are means across folds (`aggregate["mean"]`).

### Training-window deviation (documented, principled)

Classical models (LightGBM) use the **1,440 h sliding window** above. Deep learning models (DeepAR, N-HiTS) may use a **longer training context** because 60 days is too short to train a neural net meaningfully. This is the **one principled deviation** — test windows stay identical; only train length may differ. An expanding-window sensitivity check is planned.

### Metrics (shared harness)

All models are scored through [`src/evaluation/`](src/evaluation/) — ported from `wind-quantile-forecast` and locked to Week 1 split geometry:

| Metric | Module | Notes |
|--------|--------|-------|
| Pinball loss (P10/P50/P90) | `evaluation.metrics` | Per-quantile; lower is better |
| PI coverage (P10–P90) | `evaluation.metrics` | Nominal target 80 % |
| CRPS | `evaluation.metrics` | Trapezoidal pinball integration over quantile knots |
| MAE / RMSE / MAPE | `evaluation.metrics` | Point errors on P50 |
| Training time | `evaluation.cv` | Wall-clock per fold (`train_time_sec`) |

Run the LightGBM baseline: `py scripts/run_lgbm_baseline.py -v` → [`results/metrics.csv`](results/metrics.csv).

Run DeepAR (GluonTS, Student-t, calendar covariates, expanding train): `py scripts/run_deepar.py -v` → appends to [`results/metrics.csv`](results/metrics.csv). Weather covariates are not available in the Week 1 load parquet; calendar features match the GBM exogenous set.

Run N-HiTS (Darts, QuantileRegression P10/P50/P90, expanding train): `py scripts/run_nhits.py -v` → appends to [`results/metrics.csv`](results/metrics.csv).

Run N-BEATS point reference (Darts, MSELoss — degenerate P10/P50/P90): `py scripts/run_nbeats.py -v` → appends to [`results/metrics.csv`](results/metrics.csv). N-BEATS is intentionally **not** probabilistic; it shows the gap in pinball tails and PI coverage vs N-HiTS and DeepAR.

**Operational:** deployment complexity (dependencies, GPU need, serialization) — qualitative column in results tables below.

---

## Results

Per-fold metrics: [`results/metrics.csv`](results/metrics.csv) (`fold=0` row = mean across 8 folds).

**Master comparison table** (generated): [`results/comparison_table.csv`](results/comparison_table.csv) and [`results/comparison_table.md`](results/comparison_table.md) — one row per model with MAE, RMSE, MAPE, pinball (P10/P50/P90), PI coverage, CRPS, train time, and deploy complexity.

**Forecast-band plots** (optional): `results/figures/forecast_fold_{1,4,8}.png` — all models overlaid on representative CV days.

**Dispatch / market narrative:** [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md) — quantified trade-off (MAE → € proxy, PI coverage, breakeven vs DL ops complexity). Regenerate bullets: `py scripts/print_tradeoff.py`.

**Week 4 reflection:** [`WEEK_04_REFLECTION.md`](WEEK_04_REFLECTION.md).

```powershell
# Fast path (recommended): tune DL → 8-fold CV with inline OOF → table + calibration + plots
# Skips slow build_comparison --export-oof retrain pass (~1–2 h saved)
py scripts/run_fast_path.py -v

# Options:
py scripts/run_fast_path.py --skip-tuning -v      # reuse results/tuning/*_best.json
py scripts/run_fast_path.py --skip-nbeats -v      # omit point reference
py scripts/run_fast_path.py --skip-plots -v       # table + calibration only

# Manual / slow path:
py scripts/build_comparison.py --skip-plots          # table only (fast)
py scripts/build_comparison.py --export-oof --folds 1,4,8 -v   # retrains for OOF (slow)
```

**Calibration artifacts:** `results/calibration_table.csv` and `results/figures/reliability_diagram.png` (empirical vs nominal coverage per quantile, all models). Tuning honesty record: `results/tuning/budget_manifest.json` (15 min/model CRPS search; GBM untuned).

### Master comparison (excerpt)

See [`results/comparison_table.md`](results/comparison_table.md) for the full table. Columns: `mae`, `rmse`, `mape`, `pinball_q10`, `pinball_q50`, `pinball_q90`, `pi_coverage`, `crps`, `train_time_sec_total`, `train_time_sec_mean`, `deploy_complexity`.

Until all four model scripts have run, missing models appear with blank metrics and a warning in the build log.

**Latest run (July 2026):** all four models scored via `py scripts/run_fast_path.py`. GBM wins on MAE, CRPS, PI coverage (least bad), and train time.

### Point forecast comparison

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Train time (8 folds) | Deployment complexity |
|-------|----------|-----------|----------|----------------------|----------------------|
| LightGBM-quantile | **969** | **1,250** | **1.9** | **6.8 s** (CPU) | Low (CPU, single binary) |
| N-HiTS | 3,723 | 4,266 | 7.1 | 2.6 h | Medium (PyTorch + Darts) |
| N-BEATS (point) | 3,931 | 4,372 | 7.6 | 1.8 h | Medium (PyTorch + Darts; reference only) |
| DeepAR | 4,238 | 4,880 | 8.2 | 2.4 h | Medium (PyTorch + GluonTS) |

### Probabilistic forecast comparison

| Model | Pinball (q=0.5) | CRPS | 80% PI coverage | Train time / fold |
|-------|-----------------|------|-----------------|-------------------|
| LightGBM-quantile | **484** | **563** | **70.3%** | 0.9 s mean |
| N-HiTS | 1,862 | 2,282 | 52.1% | 1,184 s mean |
| DeepAR | 2,119 | 2,759 | 41.1% | 1,065 s mean |
| N-BEATS (point) | 1,965 | 3,145 | 0.0% (degenerate) | 821 s mean |

*PI coverage uses P10–P90 interval (nominal 80%). See [`results/calibration_table.csv`](results/calibration_table.csv) and [`results/figures/reliability_diagram.png`](results/figures/reliability_diagram.png) for per-quantile reliability. DL tuned with 15 min Optuna budget (1 trial each); GBM untuned defaults.*

### Probabilistic vs point DL

N-HiTS and DeepAR produce genuine uncertainty (quantile or sample-based intervals). The vanilla N-BEATS baseline uses MSELoss and collapses all quantile keys to the same point forecast — expect reasonable MAE on P50 but poor pinball at P10/P90 and near-zero PI coverage. That contrast is the intended “probabilistic gap” demonstration.

### When DL might win (hypotheses to test)

- Longer history available (expanding window) where neural nets capture slow regime shifts GBMs miss.
- Rich exogenous features (weather, holidays) where DL architectures integrate covariates more naturally.
- Multi-horizon probabilistic calibration at extreme quantiles (tails matter for reserve sizing).

---

## Setup

**Requirements:** Python **3.11** (recommended) or **3.12**. Python 3.13 is **not supported** — `torch<2.5` and `numpy<2.0` have no compatible wheels, so `pip install` fails with compiler or version errors.

```powershell
cd dl-vs-gbm-energy

# One-time: install Python 3.11 if needed
winget install Python.Python.3.11

# Create .venv with 3.11 and install all deps
.\scripts\setup.ps1
.venv\Scripts\Activate.ps1
pre-commit install
```

Manual equivalent:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pre-commit install
```

Verify the interpreter before installing DL libs: `py scripts/check_python_version.py` (exit 0 = OK).

**Dependency note:** `darts`, `gluonts`, and `pytorch-forecasting` can conflict on PyTorch / Lightning versions. [`requirements.txt`](requirements.txt) pins a compatible stack tested on Python 3.11. If `pip install` fails, run `.\scripts\setup.ps1` to ensure the venv is not on 3.13.

---

## Reproducibility

1. **Verify data + splits:** open [`notebooks/01_setup_and_splits.ipynb`](notebooks/01_setup_and_splits.ipynb).
2. **Run tests:** `pytest -q` (also enforced by pre-commit).
3. **Run LightGBM baseline:** `py scripts/run_lgbm_baseline.py -v` → `results/metrics.csv`.
4. **Run DeepAR:** `py scripts/run_deepar.py -v` → appends DeepAR rows to `results/metrics.csv`.
5. **Run N-HiTS:** `py scripts/run_nhits.py -v` → appends N-HiTS rows to `results/metrics.csv`.
6. **Run N-BEATS (optional point reference):** `py scripts/run_nbeats.py -v` → appends `nbeats-point` rows.
7. **Fast path (tune + score + figures):** `py scripts/run_fast_path.py -v` — or run steps 3–7 manually.
8. **Dispatch narrative / trade-off bullets:** read [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md); refresh with `py scripts/print_tradeoff.py`.

---

## Repository layout

```
dl-vs-gbm-energy/
├── AGENTS.md              # Governance: file-size, docs, tests, hooks
├── README.md              # This file (thesis + methodology + results stubs)
├── requirements.txt       # Runtime deps (GBM + DL stack)
├── requirements-dev.txt   # pytest, ruff, pre-commit
├── pyproject.toml         # pytest + ruff config
├── .pre-commit-config.yaml
├── data/raw/              # de_lu_load_hourly.parquet (Week 1 reuse)
├── src/
│   ├── utils.py           # Load I/O, legacy metrics, rolling_origin_eval
│   ├── data.py            # Canonical series + pinned backtest config
│   ├── evaluation/        # Shared metrics harness (pinball, CRPS, CV, CSV)
│   ├── features/          # Load feature matrix (calendar, lags, hour_season)
│   └── models/            # LightGBM-quantile, DeepAR, N-HiTS, N-BEATS wrappers
├── notebooks/
│   └── 01_setup_and_splits.ipynb
├── results/               # metrics.csv, comparison_table.*, figures/
├── scripts/
│   ├── check_file_size.py
│   ├── check_python_version.py
│   ├── setup.ps1              # Python 3.11 venv + pip install
│   ├── run_lgbm_baseline.py
│   ├── run_deepar.py
│   ├── run_nhits.py
│   ├── run_nbeats.py
│   ├── build_comparison.py
│   └── print_tradeoff.py
└── tests/
    ├── unit/
    └── integration/
```

---

## Governance

See **[AGENTS.md](AGENTS.md)** for coding standards, documentation rules, testing requirements, and git hooks. Summary:

- No source file > 1,000 lines.
- Update docs before every push.
- Every change ships at least minimal unit tests.
- Pre-commit runs file-size check, `pytest`, and `ruff`.

---

## References

| Resource | Link |
|----------|------|
| Governance config | [AGENTS.md](AGENTS.md) |
| Metrics + rolling-origin | [src/utils.py](src/utils.py) |
| Backtest config | [src/data.py](src/data.py) |
| Week 1 source repo | [energy-ts-fundamentals](https://github.com/mehmetertac/energy-ts-fundamentals) (local sibling) |
| Darts (N-HiTS) | [unit8co.github.io/darts](https://unit8co.github.io/darts/) |
| GluonTS (DeepAR) | [ts.gluon.ai](https://ts.gluon.ai/) |
| PyTorch Forecasting | [pytorch-forecasting.readthedocs.io](https://pytorch-forecasting.readthedocs.io/) |
| LightGBM | [lightgbm.readthedocs.io](https://lightgbm.readthedocs.io/) |
| Remote repo | [github.com/mehmetertac/dl-vs-gbm-energy-](https://github.com/mehmetertac/dl-vs-gbm-energy-.git) |

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
