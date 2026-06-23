"""Unit tests for shared metrics and rolling-origin evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import DEFAULT_BACKTEST, BacktestConfig, load_canonical_series
from utils import coverage, pinball, rolling_origin_eval, score


def test_score_returns_expected_keys(sample_forecast_arrays: tuple[np.ndarray, np.ndarray]) -> None:
    y_true, y_pred = sample_forecast_arrays
    result = score(y_true, y_pred)
    assert set(result.keys()) == {"MAE", "RMSE", "MAPE_%", "sMAPE_%"}


def test_pinball_perfect_prediction_zero() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert pinball(y, y, q=0.5) == pytest.approx(0.0)


def test_coverage_all_inside_interval() -> None:
    y = np.array([5.0, 10.0, 15.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([20.0, 20.0, 20.0])
    assert coverage(y, lo, hi) == pytest.approx(1.0)


def test_coverage_half_outside() -> None:
    y = np.array([5.0, 25.0])
    lo = np.array([0.0, 0.0])
    hi = np.array([10.0, 10.0])
    assert coverage(y, lo, hi) == pytest.approx(0.5)


def test_rolling_origin_eval_fold_geometry(synthetic_hourly_series: pd.Series) -> None:
    def seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
        return train.iloc[-24:].to_numpy(dtype=float)[:h]

    per_fold, aggregate, forecasts = rolling_origin_eval(
        seasonal_naive,
        synthetic_hourly_series,
        h=24,
        n_splits=2,
        step=24,
        window="sliding",
        window_size=72,
        verbose=False,
    )
    assert len(per_fold) == 2
    assert set(forecasts.keys()) == {0, 1}
    assert aggregate.loc["MAE", "mean"] >= 0.0


def test_default_backtest_config_matches_week1() -> None:
    cfg = DEFAULT_BACKTEST
    assert cfg.h == 24
    assert cfg.n_splits == 8
    assert cfg.step == 24
    assert cfg.window == "sliding"
    assert cfg.window_size == 1440


def test_backtest_config_is_frozen() -> None:
    cfg = BacktestConfig()
    with pytest.raises(Exception):
        cfg.h = 48  # type: ignore[misc]


def test_load_canonical_series_returns_hourly_index() -> None:
    series = load_canonical_series()
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index.freq == pd.Timedelta(hours=1)
    min_len = DEFAULT_BACKTEST.window_size + DEFAULT_BACKTEST.n_splits * DEFAULT_BACKTEST.step
    assert len(series) > min_len
