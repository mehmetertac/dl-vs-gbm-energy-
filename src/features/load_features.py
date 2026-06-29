"""Feature engineering for hourly load quantile forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DEFAULT_LAGS,
    DEFAULT_ROLL_WINDOWS,
    HOUR_SEASON_COL,
    TARGET_COL,
    VALID_TIME_COL,
)
from features.target_encoding import add_hour_season_feature
from utils import load_hourly_load_series


def add_calendar_features(df: pd.DataFrame, *, datetime_col: str) -> pd.DataFrame:
    """Add cyclical calendar features derived from ``datetime_col``."""
    out = df.copy()
    dt = pd.to_datetime(out[datetime_col])
    hour = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["month"] = dt.dt.month.astype(int)
    out["is_weekend"] = (dow >= 5).astype(int)
    return out


def add_lag_features(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COL,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    roll_windows: tuple[int, ...] = DEFAULT_ROLL_WINDOWS,
) -> pd.DataFrame:
    """Add lag and rolling-mean features for the load target."""
    out = df.copy()
    y = out[target_col].astype(float)
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = y.shift(lag)
    for window in roll_windows:
        out[f"{target_col}_rollmean_{window}"] = y.shift(1).rolling(window).mean()
    return out


def calendar_feature_columns() -> list[str]:
    """Return calendar feature column names."""
    return ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month", "is_weekend"]


def covariate_feature_columns() -> list[str]:
    """Return exogenous covariate columns for DeepAR (calendar; no weather in dataset)."""
    return calendar_feature_columns()


def lag_feature_columns(
    *,
    target_col: str = TARGET_COL,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    roll_windows: tuple[int, ...] = DEFAULT_ROLL_WINDOWS,
) -> list[str]:
    """Return lag / rolling feature column names."""
    cols = [f"{target_col}_lag_{lag}" for lag in lags]
    cols.extend(f"{target_col}_rollmean_{w}" for w in roll_windows)
    return cols


def resolve_feature_columns(
    *,
    target_col: str = TARGET_COL,
    include_hour_season: bool = True,
) -> list[str]:
    """Ordered feature list matching Week 3 LightGBM-quantile setup."""
    cols = calendar_feature_columns()
    cols.extend(lag_feature_columns(target_col=target_col))
    if include_hour_season:
        cols.append(HOUR_SEASON_COL)
    return cols


def build_load_series_frame(
    series: pd.Series | None = None,
) -> pd.DataFrame:
    """Build a time-indexed frame with target and calendar covariates for DeepAR.

    Weather covariates are not included because the Week 1 load parquet has no
    weather columns; calendar features match the exogenous part of the GBM setup.
    """
    y = series if series is not None else load_hourly_load_series()
    df = y.to_frame(TARGET_COL).reset_index()
    df.columns = [VALID_TIME_COL, TARGET_COL]
    return add_calendar_features(df, datetime_col=VALID_TIME_COL)


def build_load_modeling_table(
    series: pd.Series | None = None,
    *,
    include_hour_season: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build modeling frame from the canonical hourly load series.

    Args:
        series: Optional pre-loaded series; loads canonical parquet when None.
        include_hour_season: Include high-cardinality hour×season categorical.

    Returns:
        ``(model_df, feature_cols)`` ready for rolling-origin quantile CV.
    """
    y = series if series is not None else load_hourly_load_series()
    df = y.to_frame(TARGET_COL).reset_index()
    df.columns = [VALID_TIME_COL, TARGET_COL]
    df = add_calendar_features(df, datetime_col=VALID_TIME_COL)
    df = add_lag_features(df, target_col=TARGET_COL)
    if include_hour_season:
        df = add_hour_season_feature(df, datetime_col=VALID_TIME_COL)
    feature_cols = resolve_feature_columns(
        target_col=TARGET_COL,
        include_hour_season=include_hour_season,
    )
    return df, feature_cols
