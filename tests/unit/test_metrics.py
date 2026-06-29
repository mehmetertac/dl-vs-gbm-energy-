"""Unit tests for quantile evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    crps_from_quantiles,
    evaluate_quantile_forecast,
    pi_coverage,
    pinball_loss,
    save_metrics_table,
)


def test_pinball_loss_perfect_prediction_zero() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(y, y, 0.5) == pytest.approx(0.0)


def test_pi_coverage_all_inside_interval() -> None:
    y = np.array([5.0, 10.0, 15.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([20.0, 20.0, 20.0])
    assert pi_coverage(y, lo, hi) == pytest.approx(1.0)


def test_crps_perfect_prediction_near_zero() -> None:
    y = np.array([10.0, 20.0, 30.0])
    preds = {0.1: y.copy(), 0.5: y.copy(), 0.9: y.copy()}
    assert crps_from_quantiles(y, preds) == pytest.approx(0.0, abs=1e-9)


def test_evaluate_quantile_forecast_includes_crps() -> None:
    y = np.array([10.0, 20.0, 30.0, 40.0])
    preds = {
        0.1: np.array([8.0, 18.0, 28.0, 38.0]),
        0.5: np.array([10.0, 20.0, 30.0, 40.0]),
        0.9: np.array([12.0, 22.0, 32.0, 42.0]),
    }
    metrics = evaluate_quantile_forecast(y, preds)
    assert "crps" in metrics
    assert metrics["crps"] >= 0.0
    assert metrics["pinball_q50"] == pytest.approx(0.0)
    assert metrics["pi_coverage"] == pytest.approx(1.0)


def test_save_metrics_table_writes_mean_row(tmp_path) -> None:
    fold_metrics = pd.DataFrame(
        [
            {
                "model": "lightgbm-quantile",
                "fold": 1,
                "n_train": 100,
                "n_test": 24,
                "mae": 1000.0,
                "crps": 500.0,
            }
        ]
    )
    out = tmp_path / "metrics.csv"
    save_metrics_table(fold_metrics, out, model="lightgbm-quantile")
    saved = pd.read_csv(out)
    assert len(saved) == 2
    assert saved.loc[saved["fold"] == 0, "mae"].iloc[0] == pytest.approx(1000.0)


def test_append_metrics_table_keeps_other_models(tmp_path) -> None:
    from evaluation.metrics import append_metrics_table

    out = tmp_path / "metrics.csv"
    save_metrics_table(
        pd.DataFrame([{"fold": 1, "mae": 100.0}]),
        out,
        model="lightgbm-quantile",
    )
    append_metrics_table(
        pd.DataFrame([{"fold": 1, "mae": 200.0}]),
        out,
        model="deepar",
    )
    saved = pd.read_csv(out)
    models = set(saved["model"].dropna().unique())
    assert models == {"lightgbm-quantile", "deepar"}
