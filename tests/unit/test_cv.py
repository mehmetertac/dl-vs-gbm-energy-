"""Unit tests for Week 1 rolling-origin CV geometry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import HORIZON_H, N_SPLITS, STEP_H, WINDOW_SIZE_H
from evaluation.cv import week1_rolling_origin_folds, week1_rolling_origin_slices
from utils import rolling_origin_eval


def test_week1_slices_match_rolling_origin_eval() -> None:
    n = WINDOW_SIZE_H + N_SPLITS * STEP_H + HORIZON_H
    series = pd.Series(
        np.arange(n, dtype=float),
        index=pd.date_range("2024-01-01", periods=n, freq="h", tz="Europe/Berlin"),
    )

    def naive(train: pd.Series, h: int) -> np.ndarray:
        return train.iloc[-h:].to_numpy(dtype=float)

    _, _, forecasts = rolling_origin_eval(
        naive,
        series,
        h=HORIZON_H,
        n_splits=N_SPLITS,
        step=STEP_H,
        window="sliding",
        window_size=WINDOW_SIZE_H,
        verbose=False,
    )
    slices = week1_rolling_origin_slices(n)
    assert len(slices) == len(forecasts)
    for k, (_, test_sl) in enumerate(slices):
        expected = series.iloc[test_sl.start : test_sl.stop].index
        assert forecasts[k].index.equals(expected)


def test_week1_folds_train_window_size() -> None:
    n = WINDOW_SIZE_H + N_SPLITS * STEP_H + HORIZON_H
    folds = week1_rolling_origin_folds(n)
    assert len(folds) == N_SPLITS
    for fold in folds:
        assert fold.n_train == WINDOW_SIZE_H
        assert fold.n_test == HORIZON_H
