"""Target encoding for high-cardinality categorical features."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from config import DEFAULT_TARGET_ENCODING_SMOOTHING, HOUR_SEASON_COL, TARGET_COL

CatEncoding = Literal["target", "native", "none"]


def target_encoding_column(cat_col: str) -> str:
    """Return the numeric column name produced by target encoding."""
    return f"{cat_col}_te"


def season_bucket(month: int) -> int:
    """Meteorological season index (0=winter … 3=autumn) for a calendar month."""
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def add_hour_season_feature(
    df: pd.DataFrame,
    *,
    datetime_col: str,
    out_col: str = HOUR_SEASON_COL,
) -> pd.DataFrame:
    """Add hour-of-day × season categorical feature (96 combinations)."""
    if datetime_col not in df.columns:
        msg = f"datetime column {datetime_col!r} not in dataframe"
        raise KeyError(msg)
    out = df.copy()
    dt = pd.to_datetime(out[datetime_col])
    hours = dt.dt.hour
    seasons = dt.dt.month.map(season_bucket)
    out[out_col] = hours.astype(str) + "_" + seasons.astype(str)
    return out


class TargetEncoder:
    """Smoothed target encoder fit on training data only."""

    def __init__(self, smoothing: float = DEFAULT_TARGET_ENCODING_SMOOTHING) -> None:
        self.smoothing = smoothing
        self.global_mean_: float = 0.0
        self.mapping_: dict[str, float] = {}

    def fit(self, categories: pd.Series, target: pd.Series) -> TargetEncoder:
        """Learn category statistics from training targets."""
        cats = categories.astype(str)
        y = target.astype(float)
        self.global_mean_ = float(y.mean()) if len(y) else 0.0
        self.mapping_.clear()

        frame = pd.DataFrame({"cat": cats, "y": y})
        for cat, grp in frame.groupby("cat", sort=False)["y"]:
            cat_sum = float(grp.sum())
            count = int(len(grp))
            smoothed = (cat_sum + self.smoothing * self.global_mean_) / (
                count + self.smoothing
            )
            self.mapping_[cat] = smoothed
        return self

    def transform(self, categories: pd.Series) -> pd.Series:
        """Map categories to smoothed target means; unseen -> global mean."""
        cats = categories.astype(str)
        return cats.map(self.mapping_).fillna(self.global_mean_).astype(float)


def apply_target_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_col: str,
    target_col: str = TARGET_COL,
    *,
    smoothing: float = DEFAULT_TARGET_ENCODING_SMOOTHING,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Fit target encoder on train and add encoded column to both frames."""
    encoded_col = target_encoding_column(cat_col)
    encoder = TargetEncoder(smoothing=smoothing).fit(train_df[cat_col], train_df[target_col])
    tr = train_df.copy()
    te = test_df.copy()
    tr[encoded_col] = encoder.transform(tr[cat_col])
    te[encoded_col] = encoder.transform(te[cat_col])
    return tr, te, encoded_col
