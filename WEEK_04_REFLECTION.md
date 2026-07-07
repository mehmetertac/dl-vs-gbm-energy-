# Week 4 reflection — dl-vs-gbm-energy

## What did I build?

This repo is a reproducible **honest comparison** of load forecasting approaches on the same DE_LU hourly series and the same Week 1 rolling-origin backtest geometry:

1. **Data & splits** — Reused Week 1 parquet and pinned 8 × 24 h test windows ([`src/data.py`](src/data.py), [`notebooks/01_setup_and_splits.ipynb`](notebooks/01_setup_and_splits.ipynb)).

2. **LightGBM-quantile baseline** — Three pinball heads (P10/P50/P90), target-encoded `hour_season`, sliding 1,440 h train ([`src/models/quantile_gbm.py`](src/models/quantile_gbm.py)). **Scored:** MAE ~969 MW, CRPS ~563, PI coverage ~70%, train ~18 s for 8 folds.

3. **Deep learning wrappers** — GluonTS **DeepAR** (Student-t, sample quantiles), Darts **N-HiTS** (QuantileRegression pinball head), and **N-BEATS** point reference ([`src/models/deepar.py`](src/models/deepar.py), [`src/models/nhits.py`](src/models/nhits.py), [`src/models/nbeats.py`](src/models/nbeats.py)). Wrappers are wired; **full CV metrics not yet run locally** for DL.

4. **Shared evaluation harness** — Pinball, PI coverage, CRPS, rolling-origin CV, CSV export ([`src/evaluation/`](src/evaluation/)).

5. **Reporting** — Master comparison table, OOF export for forecast-band plots, dispatch trade-off calculator ([`scripts/build_comparison.py`](scripts/build_comparison.py), [`src/evaluation/tradeoff.py`](src/evaluation/tradeoff.py), [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md)).

The thesis matches the README: **choose the right tool**, show your work, and admit when GBMs win.

---

## What’s still fuzzy?

**DeepAR likelihood** — We use GluonTS **Student-t** output and derive P10/P50/P90 from **200 sample paths**. I have not run a head-to-head against Gaussian or negative-binomial on this series, nor tuned `context_length` / epochs systematically. Student-t is a reasonable default for heavy-tailed load shocks, but it is a modeling choice, not a proven optimum here.

**N-HiTS calibration** — N-HiTS uses Darts **QuantileRegression** (direct pinball on three outputs), while DeepAR uses **parametric samples**. They are not guaranteed to be equally calibrated even if MAE is similar. PI coverage and CRPS on the **same test slices** are the fair arbiter—I do not yet have those numbers for N-HiTS in [`results/comparison_table.csv`](results/comparison_table.csv).

**CRPS from three quantiles** — Our CRPS is a trapezoidal pinball integral over P10/P50/P90 knots ([`src/evaluation/metrics.py`](src/evaluation/metrics.py)). That is standard when you only publish three quantiles, but it is an **approximation** of full distributional CRPS. Fine for ranking models on equal footing; not identical to CRPS from a dense grid or from samples.

**Training-window fairness** — GBM uses a **sliding 60-day** window; DL defaults to **expanding** history. Test windows match; train length does not. That favors DL by design (documented in the README), but it also means a DL “win” on MAE is not purely architectural—it may be **more data**, not a better inductive bias.

**Incomplete scoreboard** — At reflection time, only LightGBM rows are populated. Any statement that “DL rarely wins” on *this* run is really “DL **has not been measured yet**; GBM is strong on calendar features.”

---

## How does “DL rarely wins” connect to a real decision?

Dispatch and trading split the forecast into two uses:

- **Trader** — Cares about **P50** (day-ahead schedule, auction bids). GBM at **~969 MW MAE (~1.9% MAPE)** on calendar features is already operationally usable; improvements of a few MW matter less than process reliability and retrain speed (**18 s** vs hours for DL).

- **Dispatcher / risk** — Cares about **P10–P90** (reserves, hedges). GBM’s **70.3% coverage vs 80% nominal** means intervals are **too tight**—a probabilistic model that only wins on P50 but miscalibrates tails is **worse** for this desk. N-BEATS as a point reference makes that visible: good P50 potential, **no** tail signal.

The [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md) quantifies the trade-off:

- **Ops-cost breakeven** on MAE alone is **~0.1 MW** at illustrative EUR 80/MWh and EUR 50k/yr DL ops—economics alone will not protect bad engineering choices.
- **Material trading impact** likely needs **tens of MW** MAE improvement on ~51 GW mean load, plus **CRPS and PI coverage** at least matching GBM.

So “DL rarely wins” is not “neural nets are useless.” It is: **on this problem, with this feature set, GBM is fast, strong on P50, and the bar for DL is simultaneous point, tail, and ops evidence**—not a conference architecture slide.

If DeepAR or N-HiTS eventually beats GBM on MAE **and** lifts PI coverage toward 80% **and** lowers CRPS, the decision flips. Until then, a dispatcher or trader should **not** pay the PyTorch tax for calendar-only DE_LU load.

---

## Next steps

1. Run `run_deepar.py`, `run_nhits.py`, `run_nbeats.py`; rebuild [`results/comparison_table.csv`](results/comparison_table.csv).
2. `py scripts/build_comparison.py --export-oof --folds 1,4,8 -v` for multi-model band plots.
3. Refresh [`docs/dispatch_narrative.md`](docs/dispatch_narrative.md) via `py scripts/print_tradeoff.py`.
4. Optional: weather / holiday covariates (not in Week 1 parquet)—the most plausible path for DL to earn its complexity.
