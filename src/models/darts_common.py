"""Shared Darts TimeSeries helpers for N-HiTS and N-BEATS wrappers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from config import QUANTILES, TARGET_COL, VALID_TIME_COL
from models.quantile_order import enforce_quantile_order


def _darts_ready_dataframe(
    df: pd.DataFrame,
    time_col: str,
) -> pd.DataFrame:
    """Return a copy with a timezone-naive UTC datetime column for Darts.

    Darts ``TimeSeries.from_dataframe`` cannot handle ``datetime64[..., tz]``
    numpy dtypes (e.g. ``Europe/Berlin`` from the Week 1 parquet).
    """
    out = df.copy()
    ts = pd.to_datetime(out[time_col])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    out[time_col] = ts
    return out


def frame_to_target_series(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
):
    """Build a Darts ``TimeSeries`` for the load target column.

    Args:
        df: Frame with datetime and target columns.
        target_col: Name of the MW load column.
        time_col: Name of the timestamp column.

    Returns:
        Univariate Darts ``TimeSeries``.
    """
    from darts import TimeSeries

    ready = _darts_ready_dataframe(df, time_col)
    return TimeSeries.from_dataframe(
        ready,
        time_col=time_col,
        value_cols=[target_col],
        freq="h",
    )


def frame_to_past_covariates(
    df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    time_col: str = VALID_TIME_COL,
):
    """Build covariate ``TimeSeries`` for Darts past-covariate models.

    Calendar features are known through the forecast horizon. N-HiTS and N-BEATS
    accept them via ``past_covariates`` (extended through the prediction window).

    Args:
        df: Frame with datetime and covariate columns.
        covariate_cols: Exogenous column names (e.g. calendar features).
        time_col: Name of the timestamp column.

    Returns:
        Multivariate Darts ``TimeSeries`` of covariates.
    """
    from darts import TimeSeries

    cols = list(covariate_cols)
    ready = _darts_ready_dataframe(df, time_col)
    return TimeSeries.from_dataframe(
        ready,
        time_col=time_col,
        value_cols=cols,
        freq="h",
    )


def frame_to_future_covariates(
    df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    time_col: str = VALID_TIME_COL,
):
    """Alias for :func:`frame_to_past_covariates` (same TimeSeries construction)."""
    return frame_to_past_covariates(df, covariate_cols, time_col=time_col)


def point_forecast_to_quantiles(
    y_hat: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
) -> dict[float, np.ndarray]:
    """Broadcast a point forecast to all quantile keys for harness compatibility.

    Used by the vanilla N-BEATS reference so P10/P50/P90 collapse to the same
    point prediction (degenerate interval).

    Args:
        y_hat: Horizon-length point forecast.
        quantiles: Quantile levels to populate.

    Returns:
        Dict mapping each quantile level to a copy of ``y_hat``.
    """
    arr = np.asarray(y_hat, dtype=float).reshape(-1)
    return {float(q): arr.copy() for q in quantiles}


def quantiles_from_quantile_matrix(
    values: np.ndarray,
    quantile_levels: Sequence[float],
    *,
    quantiles: Sequence[float] = QUANTILES,
    enforce_monotonic: bool = True,
) -> dict[float, np.ndarray]:
    """Map a quantile matrix to the project quantile dict.

    Args:
        values: Array shaped ``(horizon, n_quantile_levels)`` with columns aligned
            to ``quantile_levels``.
        quantile_levels: Quantile level per column in ``values``.
        quantiles: Subset of levels to return.
        enforce_monotonic: Sort quantiles per timestep (P10 <= P50 <= P90).

    Returns:
        Dict mapping quantile level to horizon-length array.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        msg = f"values must be 2D (horizon, n_quantiles), got shape {arr.shape}"
        raise ValueError(msg)

    level_to_idx = {float(q): i for i, q in enumerate(quantile_levels)}
    missing = [q for q in quantiles if float(q) not in level_to_idx]
    if missing:
        msg = f"quantile_levels missing requested levels: {missing}"
        raise KeyError(msg)

    preds = {float(q): arr[:, level_to_idx[float(q)]] for q in quantiles}
    if enforce_monotonic:
        return enforce_quantile_order(preds, quantiles)
    return preds


def quantiles_from_likelihood_ts(
    pred_ts,
    quantiles: Sequence[float] = QUANTILES,
    *,
    likelihood_quantiles: Sequence[float] | None = None,
    enforce_monotonic: bool = True,
) -> dict[float, np.ndarray]:
    """Extract quantile forecasts from a Darts ``QuantileRegression`` prediction.

    Expects ``predict_likelihood_parameters=True`` with one component per
    trained quantile level.

    Args:
        pred_ts: Probabilistic or likelihood-parameter Darts ``TimeSeries``.
        quantiles: Quantile levels to extract.
        likelihood_quantiles: Training quantile order; defaults to ``quantiles``.
        enforce_monotonic: Sort quantiles per timestep (P10 <= P50 <= P90).

    Returns:
        Dict mapping quantile level to horizon-length array.
    """
    q_levels = list(likelihood_quantiles or quantiles)
    vals = np.asarray(pred_ts.values(copy=False), dtype=float)
    # Darts: (n_timesteps, n_components, n_series) or (n_timesteps, n_components)
    if vals.ndim == 3:
        vals = vals[:, :, 0]
    elif vals.ndim == 1:
        vals = vals.reshape(-1, 1)

    if vals.shape[1] != len(q_levels):
        msg = (
            f"prediction has {vals.shape[1]} components but "
            f"likelihood defines {len(q_levels)} quantiles"
        )
        raise ValueError(msg)

    return quantiles_from_quantile_matrix(
        vals,
        q_levels,
        quantiles=quantiles,
        enforce_monotonic=enforce_monotonic,
    )


def point_values_from_ts(pred_ts) -> np.ndarray:
    """Extract a 1-D point forecast from a deterministic Darts prediction.

    Args:
        pred_ts: Darts ``TimeSeries`` with a single component.

    Returns:
        Horizon-length numpy array.
    """
    vals = np.asarray(pred_ts.values(copy=False), dtype=float)
    if vals.ndim == 3:
        vals = vals[:, 0, 0]
    elif vals.ndim == 2:
        vals = vals[:, 0]
    return np.asarray(vals, dtype=float).reshape(-1)


def min_train_length(input_chunk_length: int, output_chunk_length: int) -> int:
    """Minimum training rows required for one Darts fit/predict fold."""
    return input_chunk_length + output_chunk_length
