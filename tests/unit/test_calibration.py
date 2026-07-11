"""Unit tests for calibration metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.calibration import (
    calibration_row_from_predictions,
    calibration_table_from_oof,
    empirical_quantile_coverage,
)


def test_empirical_quantile_coverage_perfect_median() -> None:
    y = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([10.0, 20.0, 30.0, 40.0])
    assert empirical_quantile_coverage(y, pred) == 1.0


def test_calibration_row_from_predictions() -> None:
    y = np.linspace(100.0, 200.0, 24)
    preds = {
        0.1: y - 50,
        0.5: y,
        0.9: y + 50,
    }
    row = calibration_row_from_predictions(y, preds, model_key="test")
    assert row["model"] == "test"
    assert "empirical_q10" in row
    assert row["pi_coverage"] == 1.0


def test_calibration_table_from_oof() -> None:
    oof = pd.DataFrame(
        {
            "model": ["m1"] * 24,
            "fold": [1] * 24,
            "valid_time": pd.date_range("2024-01-01", periods=24, freq="h"),
            "load_mw": np.linspace(100.0, 200.0, 24),
            "pred_q10": np.linspace(90.0, 190.0, 24),
            "pred_q50": np.linspace(100.0, 200.0, 24),
            "pred_q90": np.linspace(110.0, 210.0, 24),
        }
    )
    table = calibration_table_from_oof(oof)
    assert len(table) == 1
    assert table.loc[0, "model"] == "m1"
