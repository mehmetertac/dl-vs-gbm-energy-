"""Unit tests for multi-model forecast-band plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from config import TARGET_COL, VALID_TIME_COL
from evaluation.plots import plot_multi_model_forecast_bands


def test_plot_multi_model_forecast_bands_returns_figure() -> None:
    idx = pd.date_range("2024-06-01", periods=96, freq="h")
    y = pd.Series(np.linspace(50_000, 51_000, len(idx)), index=idx, name=TARGET_COL)
    test_idx = idx[-24:]
    oof_rows = []
    for model in ("lightgbm-quantile", "deepar"):
        for t, val in zip(test_idx, np.linspace(50_500, 50_700, 24), strict=True):
            oof_rows.append(
                {
                    "model": model,
                    "fold": 1,
                    VALID_TIME_COL: t,
                    TARGET_COL: float(val),
                    "pred_q10": float(val) - 500,
                    "pred_q50": float(val),
                    "pred_q90": float(val) + 500,
                }
            )
    oof = pd.DataFrame(oof_rows)
    fig, ax = plot_multi_model_forecast_bands(y, oof, fold=1, ctx_hours=24)
    assert fig is not None
    assert len(ax.lines) >= 3
