# Handover — dl-vs-gbm-energy

**Repo:** [github.com/mehmetertac/dl-vs-gbm-energy-](https://github.com/mehmetertac/dl-vs-gbm-energy-.git)  
**Last local commit:** `2223567` — fast-path pipeline (tuning, calibration, inline OOF)  
**Python:** 3.11 (required for DL pins; 3.13 breaks `torch` / `numpy`)

---

## 1. What this project is

An **honest, reproducible head-to-head** of load forecasting on DE_LU hourly electricity load:

| Model | Library | Status |
|-------|---------|--------|
| LightGBM-quantile (P10/P50/P90) | `lightgbm` | **Scored** — wins on all metrics |
| DeepAR (Student-t samples) | `gluonts` | **Scored** — worse than GBM |
| N-HiTS (QuantileRegression) | `darts` | **Scored** — best DL, still far behind GBM |
| N-BEATS (point reference) | `darts` | **Scored** — degenerate bands, point reference |

**Thesis:** Choose the right tool, not the trendiest one. Same test windows for every model; document the one principled training-window deviation (GBM sliding 60 days vs DL expanding history).

**Deliverables:** master comparison table, calibration/reliability plots, forecast-band PNGs, dispatch narrative, tuning honesty record, blog post draft ([`docs/blog_when_dl_beats_gbm.md`](docs/blog_when_dl_beats_gbm.md)).

---

## 2. Current state (July 2026 — full comparison complete)

### Done

- Week 1 data path + pinned rolling-origin backtest (`src/data.py`)
- Shared evaluation harness: pinball, PI coverage, CRPS, MAE/RMSE/MAPE, CSV export (`src/evaluation/`)
- All four model wrappers + run scripts
- **Fast path** (`scripts/run_fast_path.py`): Optuna tuning → 8-fold CV with inline OOF → tables + calibration + plots
- Calibration module + reliability diagram (`src/evaluation/calibration.py`, `results/figures/reliability_diagram.png`)
- Equal-effort DL tuning (`scripts/tune_deepar.py`, `scripts/tune_nhits.py`) with budget manifest
- Master comparison builder + inline OOF (no slow `--export-oof` retrain pass)
- Dispatch trade-off calculator (`src/evaluation/tradeoff.py`)
- Docs updated: `README.md`, `docs/dispatch_narrative.md`, this file
- **59 unit tests** passing; Darts timezone + QuantileRegression import fixes committed

### Scored artifacts (in `results/`)

| Artifact | Path |
|----------|------|
| Per-fold metrics (all 4 models) | `results/metrics.csv` |
| Master table | `results/comparison_table.csv`, `.md` |
| Calibration | `results/calibration_table.csv` |
| OOF predictions | `results/oof_predictions.parquet` |
| Tuning configs | `results/tuning/deepar_best.json`, `nhits_best.json`, `budget_manifest.json` |
| Figures | `results/figures/reliability_diagram.png`, `forecast_fold_{1,4,8}.png` |

### Measured results (8-fold means)

| Model | MAE (MW) | CRPS | PI coverage | Train (8 folds) |
|-------|----------|------|-------------|-----------------|
| **LightGBM-quantile** | **969** | **563** | **70.3%** | **6.8 s** |
| N-HiTS | 3,723 | 2,282 | 52.1% | 2.6 h |
| N-BEATS (point) | 3,931 | 3,145 | 0.0% | 1.8 h |
| DeepAR | 4,238 | 2,759 | 41.1% | 2.4 h |

**Headline:** GBM wins on point error, probabilistic score, calibration (least bad), and speed. DL underperformed on calendar-only features with shallow tuning (1 Optuna trial per model).

### Not done

| Gap | Notes |
|-----|-------|
| External blog post | Draft at [`docs/blog_when_dl_beats_gbm.md`](docs/blog_when_dl_beats_gbm.md); publish externally when ready |
| Deeper DL tuning | 15 min budget yielded 1 trial each (~58 min/trial); need trial-level timeout |
| Weather / holiday features | Most plausible DL uplift path; out of scope for Week 1 parquet |
| GBM calibration fix | Conformal scaling to lift 70% → ~80% PI coverage |

---

## 3. Environment setup

```powershell
cd dl-vs-gbm-energy
winget install Python.Python.3.11   # if needed
.\scripts\setup.ps1
.venv\Scripts\Activate.ps1
pre-commit install
py scripts/check_python_version.py  # must exit 0
```

**Data:** `data/raw/de_lu_load_hourly.parquet` (Week 1 reuse). Override with env var `ENERGY_TS_LOAD_PARQUET`.

**Smoke test:** `pytest -q` (expect 59 passed).

---

## 4. Runbook — recommended fast path

```powershell
# Full pipeline (~4–9 h CPU): tune → CV with inline OOF → tables + calibration + plots
py scripts/run_fast_path.py -v

# Options
py scripts/run_fast_path.py --skip-tuning -v      # reuse results/tuning/*_best.json
py scripts/run_fast_path.py --skip-nbeats -v
py scripts/run_fast_path.py --skip-plots -v       # table + calibration only

# Refresh dispatch bullets
py scripts/print_tradeoff.py --imbalance-eur 80 --annual-ops-eur 50000
```

**Manual / slow path** (retrains for OOF — avoid if possible):

```powershell
py scripts/run_lgbm_baseline.py -v
py scripts/run_deepar.py --config-path results/tuning/deepar_best.json -v
py scripts/run_nhits.py --config-path results/tuning/nhits_best.json -v
py scripts/run_nbeats.py -v
py scripts/build_comparison.py --export-oof --folds 1,4,8 -v   # slow retrain pass
```

---

## 5. Architecture map

```
data/raw/de_lu_load_hourly.parquet
        │
        ├─► features/load_features.py  ──► tabular matrix (GBM)
        └─► features (series frame)    ──► covariates for DL
                    │
        ┌───────────┼───────────┬──────────────┐
        ▼           ▼           ▼              ▼
  quantile_gbm   deepar.py   nhits.py    nbeats.py
        │           │           │              │
        └───────────┴───────────┴──────────────┘
                    │
            evaluation/cv.py  (rolling-origin, 8×24h, --collect-oof)
                    │
            results/metrics.csv + oof_predictions.parquet
                    │
            build_comparison.py ──► comparison_table.* + calibration + figures/
                    │
            print_tradeoff.py ──► dispatch bullets
```

### Key modules (added since initial handover)

| Path | Role |
|------|------|
| `scripts/run_fast_path.py` | Orchestrator: tune → CV → build |
| `scripts/tune_deepar.py`, `tune_nhits.py` | Optuna CRPS search (15 min/model) |
| `src/evaluation/calibration.py` | Per-quantile empirical coverage |
| `src/evaluation/tuning.py` | Tuning budget + manifest helpers |
| `src/models/quantile_order.py` | `enforce_quantile_order`, `quantile_crossing_fraction` |
| `src/models/darts_common.py` | Berlin-tz → UTC naive for Darts TimeSeries |

---

## 6. Backtest geometry (do not change casually)

Pinned from Week 1 `energy-ts-fundamentals` notebook `06_backtesting.ipynb`:

| Parameter | Value |
|-----------|-------|
| Horizon | 24 h |
| Folds | 8 |
| Step | 24 h |
| Train window (GBM) | 1,440 h sliding |
| Train window (DL) | Expanding (default) |
| Target | `load_mw` |
| Time column | `valid_time` (Europe/Berlin) |

---

## 7. Decision framework (dispatch / market)

Full narrative: [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md). Summary:

- **Trader:** GBM at 969 MW MAE / 1.9% MAPE wins. Best DL (N-HiTS) is +2,755 MW worse.
- **Dispatcher:** GBM PI coverage 70.3% (too narrow) but **still best**; N-HiTS 52%, DeepAR 41%. Fix GBM calibration before architecture switch.
- **Platform:** DL train 1,000× slower, no metric wins. Not justified on calendar-only features.

**Recommendation:** Stay on LightGBM. Revisit DL with weather/holidays or deeper tuning only.

---

## 8. Open questions (answered / remaining)

| Question | Answer from this run |
|----------|---------------------|
| Does DeepAR or N-HiTS beat 969 MW MAE? | **No** — N-HiTS 3,723 MW, DeepAR 4,238 MW |
| Can DL lift PI coverage toward 80%? | **No** — best DL 52% (N-HiTS) |
| Can DL beat CRPS 563? | **No** — best DL 2,282 (N-HiTS) |
| Expanding vs sliding train for DL? | Not sensitivity-tested |
| Weather / holidays? | Still the most plausible uplift path; not in parquet |

---

## 9. Governance for the next owner

Read **[AGENTS.md](AGENTS.md)** before committing.

| Rule | Command / note |
|------|----------------|
| Tests before push | `pytest -q` |
| Lint | `ruff check src tests scripts` |
| File size | `py scripts/check_file_size.py` (max 1,000 lines/file) |
| Docs | Update `README.md` + `dispatch_narrative.md` if results change |
| New code | At least one happy-path + one edge-case unit test |

---

## 10. Suggested next-session checklist

- [x] Run full comparison (`run_fast_path.py`)
- [x] Update `docs/dispatch_narrative.md` with measured DL numbers
- [x] Generate calibration + forecast-band figures
- [x] Draft external blog post ([`docs/blog_when_dl_beats_gbm.md`](docs/blog_when_dl_beats_gbm.md))
- [ ] GBM conformal calibration experiment (lift 70% → ~80% PI coverage)
- [ ] Trial-level timeout in Optuna (prevent single trial exceeding wall-clock budget)
- [ ] Weather/holiday feature branch if pursuing DL uplift

---

## 11. Related documents

| Document | Purpose |
|----------|---------|
| [README.md](README.md) | Comparison framing, architecture diagram, results, reproduce guide |
| [docs/blog_when_dl_beats_gbm.md](docs/blog_when_dl_beats_gbm.md) | External blog post draft |
| [WEEK_04_REFLECTION.md](WEEK_04_REFLECTION.md) | Week 4 build summary |
| [docs/dispatch_narrative.md](docs/dispatch_narrative.md) | Trader/dispatcher translation (updated) |
| [AGENTS.md](AGENTS.md) | Contributor rules |

---

## 12. Contact / context

Built as a **blog-post backbone** for engineers evaluating GBM vs DL on energy time series — senior signal is rigorous comparison and honest “when not to use DL,” not a flashy architecture demo.

**15 minutes:** read Section 2, skim `results/comparison_table.md`, open `reliability_diagram.png`, read `dispatch_narrative.md` § Decision.

**One session:** draft blog post; optional GBM calibration fix or deeper DL tuning with trial timeouts.
