# AGENTS.md — Contributor and Agent Governance

Rules for human contributors and AI agents working in this repository.

## 1. File size limit

No source file should exceed **1,000 lines**. If a file approaches or exceeds this limit:

- Split it into focused modules (e.g. separate `lightgbm_quantile.py` / `deepar.py` / `nhits.py` under `src/models/`).
- Extract shared logic into `src/utils.py` or a `src/common/` submodule.
- A pre-commit hook (`scripts/check_file_size.py`) enforces this automatically.

## 2. Documentation before push

Update documentation **before every push** to the repository:

- **[README.md](README.md)** — keep setup instructions, methodology, results tables, and deliverables checklist current.
- **Module docstrings** — every public function and class must have a docstring describing purpose, args, and return value.
- **AGENTS.md** — update if governance rules change.
- If you add a CLI flag, config option, or new model wrapper, document it in the README or relevant docstring in the same change.

## 3. Tests for every change

Always create at least **minimal unit tests**, even for small changes:

- New function → at least one unit test covering the happy path and one edge case.
- Bug fix → a regression test that would have caught the bug.
- New module → unit tests in `tests/unit/`.
- End-to-end model comparison → integration tests in `tests/integration/` once wrappers are wired.

Test naming convention: `test_<what>_<condition>` (e.g. `test_pinball_perfect_prediction_zero`).

## 4. Run tests before commit / push

Tests must pass before code is committed or pushed:

- **Pre-commit hook** runs `pytest -q` and `ruff check` on every commit.
- **File-size hook** runs `scripts/check_file_size.py` on every commit.
- If hooks are not yet installed, run `pre-commit install` after cloning.
- If hooks do not exist yet, create them (see [.pre-commit-config.yaml](.pre-commit-config.yaml)).

Manual fallback if hooks are unavailable:

```powershell
pytest -q
ruff check src tests scripts
py scripts/check_file_size.py
```

## Quick reference

| Action | Requirement |
|--------|-------------|
| New file > 1,000 lines | Refactor before committing |
| Any code change | Add/update tests |
| Any code change | Update docs if behavior or API changed |
| Before commit | `pre-commit` hooks pass (pytest + ruff + file-size) |
| Before push | Docs current, all tests green |
| First-time setup | Python 3.11 via `scripts/setup.ps1` (3.13 breaks DL pins) |

## References

Keep reading here when extending the project:

| Document | Purpose |
|----------|---------|
| [README.md](README.md) | Project thesis, methodology, setup, results stubs |
| [src/utils.py](src/utils.py) | Load I/O, metrics (`score`, `pinball`, `coverage`), `rolling_origin_eval` |
| [src/data.py](src/data.py) | Canonical series loader + pinned Week 1 backtest config |
| [src/evaluation/](src/evaluation/) | Shared metrics harness: pinball, CRPS, PI coverage, Week 1 CV, CSV export, comparison table, plots |
| [src/evaluation/comparison.py](src/evaluation/comparison.py) | Master model comparison table from `metrics.csv` |
| [src/evaluation/plots.py](src/evaluation/plots.py) | Multi-model forecast-with-bands figures |
| [src/features/](src/features/) | Load feature matrix for tabular quantile models |
| [src/models/quantile_gbm.py](src/models/quantile_gbm.py) | Week 3 LightGBM-quantile wrapper |
| [src/models/deepar.py](src/models/deepar.py) | GluonTS DeepAR wrapper (Student-t, sample quantiles) |
| [src/models/nhits.py](src/models/nhits.py) | Darts N-HiTS wrapper (QuantileRegression, P10/P50/P90) |
| [src/models/nbeats.py](src/models/nbeats.py) | Darts N-BEATS point reference (MSELoss, degenerate quantiles) |
| [scripts/run_lgbm_baseline.py](scripts/run_lgbm_baseline.py) | Run reference baseline → `results/metrics.csv` |
| [scripts/run_deepar.py](scripts/run_deepar.py) | Run DeepAR CV → append `results/metrics.csv` |
| [scripts/run_nhits.py](scripts/run_nhits.py) | Run N-HiTS CV → append `results/metrics.csv` |
| [scripts/run_nbeats.py](scripts/run_nbeats.py) | Run N-BEATS point reference → append `results/metrics.csv` |
| [src/evaluation/tradeoff.py](src/evaluation/tradeoff.py) | Dispatch/market € proxies from comparison table |
| [docs/dispatch_narrative.md](docs/dispatch_narrative.md) | What metrics mean for traders / dispatchers |
| [WEEK_04_REFLECTION.md](WEEK_04_REFLECTION.md) | Week 4 build summary and open questions |
| [scripts/build_comparison.py](scripts/build_comparison.py) | Build `comparison_table.*` and forecast-band PNGs |
| [scripts/print_tradeoff.py](scripts/print_tradeoff.py) | Print markdown trade-off bullets from comparison CSV |
| [notebooks/01_setup_and_splits.ipynb](notebooks/01_setup_and_splits.ipynb) | Interactive split verification |
| [requirements.txt](requirements.txt) | Runtime dependencies |
| [requirements-dev.txt](requirements-dev.txt) | Dev / test / hook dependencies |
| Week 1 repo (`energy-ts-fundamentals`) | Source dataset + original rolling-origin backtest |
| [Darts docs](https://unit8co.github.io/darts/) | N-HiTS via `NHiTSModel` |
| [GluonTS docs](https://ts.gluon.ai/) | DeepAR via `DeepAREstimator` |
| [PyTorch Forecasting docs](https://pytorch-forecasting.readthedocs.io/) | Alternative DL backend |
| [LightGBM docs](https://lightgbm.readthedocs.io/) | Quantile regression objective |
