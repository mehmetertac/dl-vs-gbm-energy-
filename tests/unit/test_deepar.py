"""Unit tests for DeepAR sample-to-quantile helpers."""

from __future__ import annotations

import numpy as np
import pytest

from models.deepar import quantiles_from_samples


def test_quantiles_from_samples_2d_shape() -> None:
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=100.0, scale=10.0, size=(500, 24))
    preds = quantiles_from_samples(samples, quantiles=[0.1, 0.5, 0.9])
    assert set(preds) == {0.1, 0.5, 0.9}
    assert preds[0.5].shape == (24,)
    assert np.all(preds[0.1] <= preds[0.5])
    assert np.all(preds[0.5] <= preds[0.9])


def test_quantiles_from_samples_1d_input() -> None:
    samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    preds = quantiles_from_samples(samples, quantiles=[0.5])
    assert preds[0.5].shape == (1,)
    assert preds[0.5][0] == pytest.approx(3.0)


def test_quantiles_from_samples_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="samples must be 1D or 2D"):
        quantiles_from_samples(np.zeros((2, 3, 4)))
