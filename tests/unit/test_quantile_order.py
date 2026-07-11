"""Unit tests for quantile crossing detection."""

from __future__ import annotations

import numpy as np

from models.quantile_order import enforce_quantile_order, quantile_crossing_fraction


def test_quantile_crossing_fraction_none_when_ordered() -> None:
    preds = {
        0.1: np.array([1.0, 2.0]),
        0.5: np.array([2.0, 3.0]),
        0.9: np.array([3.0, 4.0]),
    }
    assert quantile_crossing_fraction(preds) == 0.0


def test_quantile_crossing_fraction_detects_crossing() -> None:
    preds = {
        0.1: np.array([5.0, 1.0]),
        0.5: np.array([3.0, 3.0]),
        0.9: np.array([1.0, 5.0]),
    }
    assert quantile_crossing_fraction(preds) == 0.5


def test_enforce_quantile_order_fixes_crossing() -> None:
    preds = {
        0.1: np.array([5.0]),
        0.5: np.array([3.0]),
        0.9: np.array([1.0]),
    }
    fixed = enforce_quantile_order(preds)
    assert fixed[0.1][0] <= fixed[0.5][0] <= fixed[0.9][0]
