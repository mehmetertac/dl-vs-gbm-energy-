"""Canonical load series and rolling-origin backtest configuration.

Reuses the exact Week 1 (energy-ts-fundamentals) dataset and split geometry so
LightGBM-quantile, DeepAR, and N-HiTS are scored on identical test windows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utils import load_hourly_load_series, rolling_origin_eval

# Pinned backtest config from Week 1 notebook 06_backtesting.ipynb
HORIZON_H = 24
N_SPLITS = 8
STEP_H = 24
WINDOW = "sliding"
WINDOW_SIZE_H = 1440  # 60 calendar days × 24 h


@dataclass(frozen=True)
class BacktestConfig:
    """Rolling-origin evaluation settings shared across all models."""

    h: int = HORIZON_H
    n_splits: int = N_SPLITS
    step: int = STEP_H
    window: str = WINDOW
    window_size: int = WINDOW_SIZE_H


DEFAULT_BACKTEST = BacktestConfig()


def load_canonical_series(
    parquet_path: str | None = None,
    **kwargs: Any,
) -> pd.Series:
    """Load the DE_LU hourly load series (`load_mw`) used in Week 1."""
    return load_hourly_load_series(parquet_path, **kwargs)


def rolling_origin_backtest(
    model_fn: Callable[[pd.Series, int], np.ndarray],
    series: pd.Series,
    config: BacktestConfig | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, pd.Series]]:
    """Run rolling-origin evaluation with the Week 1 split geometry."""
    cfg = config or DEFAULT_BACKTEST
    return rolling_origin_eval(
        model_fn,
        series,
        h=cfg.h,
        n_splits=cfg.n_splits,
        step=cfg.step,
        window=cfg.window,
        window_size=cfg.window_size,
        **kwargs,
    )
