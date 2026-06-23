"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_forecast_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Small synthetic y_true / y_pred arrays for metric tests."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([12.0, 18.0, 32.0, 38.0, 52.0])
    return y_true, y_pred


@pytest.fixture
def synthetic_hourly_series() -> pd.Series:
    """Regular hourly series long enough for a 2-fold rolling-origin smoke test."""
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="Europe/Berlin")
    values = np.linspace(1000.0, 1200.0, len(idx)) + np.sin(np.arange(len(idx)) / 24.0) * 50.0
    return pd.Series(values, index=idx, name="load_mw")
