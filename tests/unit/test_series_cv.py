"""Unit tests for series rolling-origin CV splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import DEEPAR_MIN_TRAIN_H, HORIZON_H, N_SPLITS, STEP_H, WINDOW_SIZE_H
from evaluation.cv import split_series_frame_week1


def test_split_series_frame_expanding_train_starts_at_zero() -> None:
    n = DEEPAR_MIN_TRAIN_H + N_SPLITS * STEP_H + HORIZON_H
    df = pd.DataFrame(
        {
            "valid_time": pd.date_range("2024-01-01", periods=n, freq="h", tz="Europe/Berlin"),
            "load_mw": np.arange(n, dtype=float),
            "hour_sin": 0.0,
        }
    )
    folds = list(split_series_frame_week1(df, expanding_train=True))
    assert len(folds) == N_SPLITS
    train, test, fold = folds[0]
    assert train.index[0] == 0
    assert len(test) == HORIZON_H
    assert len(train) == fold.test_start


def test_split_series_frame_sliding_matches_window() -> None:
    n = WINDOW_SIZE_H + N_SPLITS * STEP_H + HORIZON_H
    df = pd.DataFrame(
        {
            "valid_time": pd.date_range("2024-01-01", periods=n, freq="h", tz="Europe/Berlin"),
            "load_mw": np.arange(n, dtype=float),
            "hour_sin": 0.0,
        }
    )
    folds = list(split_series_frame_week1(df, expanding_train=False))
    assert len(folds) == N_SPLITS
    for train, _test, fold in folds:
        assert len(train) == WINDOW_SIZE_H
        assert fold.n_train == WINDOW_SIZE_H
