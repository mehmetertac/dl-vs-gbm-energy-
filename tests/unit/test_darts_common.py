"""Unit tests for shared Darts conversion helpers."""

from __future__ import annotations

import numpy as np
import pytest

from models.darts_common import (
    min_train_length,
    point_forecast_to_quantiles,
    quantiles_from_quantile_matrix,
)


def test_point_forecast_to_quantiles_broadcasts() -> None:
    y_hat = np.array([100.0, 110.0, 120.0])
    preds = point_forecast_to_quantiles(y_hat, quantiles=[0.1, 0.5, 0.9])
    assert set(preds) == {0.1, 0.5, 0.9}
    assert np.allclose(preds[0.1], y_hat)
    assert np.allclose(preds[0.5], y_hat)
    assert np.allclose(preds[0.9], y_hat)
    assert preds[0.5] is not preds[0.1]


def test_quantiles_from_quantile_matrix_monotonic() -> None:
    values = np.column_stack(
        [
            np.array([90.0, 95.0, 100.0]),
            np.array([100.0, 105.0, 110.0]),
            np.array([110.0, 115.0, 120.0]),
        ]
    )
    preds = quantiles_from_quantile_matrix(
        values,
        [0.1, 0.5, 0.9],
        quantiles=[0.1, 0.5, 0.9],
    )
    assert preds[0.1].shape == (3,)
    assert np.all(preds[0.1] <= preds[0.5])
    assert np.all(preds[0.5] <= preds[0.9])


def test_quantiles_from_quantile_matrix_enforces_order_when_crossed() -> None:
    values = np.column_stack(
        [
            np.array([110.0, 120.0]),
            np.array([100.0, 110.0]),
            np.array([90.0, 100.0]),
        ]
    )
    preds = quantiles_from_quantile_matrix(
        values,
        [0.1, 0.5, 0.9],
        enforce_monotonic=True,
    )
    assert np.all(preds[0.1] <= preds[0.5])
    assert np.all(preds[0.5] <= preds[0.9])


def test_quantiles_from_quantile_matrix_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="values must be 2D"):
        quantiles_from_quantile_matrix(np.zeros((2, 3, 4)), [0.1, 0.5, 0.9])


def test_quantiles_from_quantile_matrix_missing_level_raises() -> None:
    values = np.zeros((3, 2))
    with pytest.raises(KeyError, match="missing requested levels"):
        quantiles_from_quantile_matrix(values, [0.1, 0.5], quantiles=[0.9])


def test_min_train_length() -> None:
    assert min_train_length(336, 24) == 360
