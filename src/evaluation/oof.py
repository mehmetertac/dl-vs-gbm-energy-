"""Out-of-fold quantile prediction export for forecast plots."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import QUANTILES, TARGET_COL, VALID_TIME_COL
from evaluation.comparison import OOF_PREDICTIONS_PARQUET
from evaluation.cv import PredictFold, SeriesFold

SplitIterator = Callable[..., Iterator[tuple[pd.DataFrame, pd.DataFrame, SeriesFold]]]

OOF_COLUMNS: tuple[str, ...] = (
    "model",
    "fold",
    VALID_TIME_COL,
    TARGET_COL,
    "pred_q10",
    "pred_q50",
    "pred_q90",
)


def _oof_row_from_predictions(
    te: pd.DataFrame,
    preds: dict[float, np.ndarray],
    *,
    model_key: str,
    fold: int,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
) -> pd.DataFrame:
    """Build OOF frame for one fold from quantile predictions."""
    out = te[[time_col, target_col]].copy()
    for q in quantiles:
        out[f"pred_q{int(q * 100):02d}"] = np.asarray(preds[float(q)], dtype=float)
    out["fold"] = fold
    out["model"] = model_key
    return out


def collect_quantile_oof_for_folds(
    *,
    model_key: str,
    predict_fold: PredictFold,
    df: pd.DataFrame,
    folds: Sequence[int],
    split_fn: SplitIterator,
    split_kwargs: dict | None = None,
    feature_cols: Sequence[str] | None = None,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
) -> pd.DataFrame:
    """Collect OOF quantile predictions for a subset of CV folds.

    Args:
        model_key: Metrics CSV model identifier.
        predict_fold: ``(train_df, test_df) -> quantile dict`` callback.
        df: Modeling or series frame passed to ``split_fn``.
        folds: Fold numbers to export (e.g. ``[1, 4, 8]``).
        split_fn: Week 1 split iterator (tabular or series).
        split_kwargs: Extra kwargs forwarded to ``split_fn``.
        feature_cols: Columns required non-null before predict (covariates or features).
        target_col: Target column name.
        time_col: Timestamp column name.
        quantiles: Quantile levels in predictions.

    Returns:
        Long OOF dataframe with columns in :data:`OOF_COLUMNS`.
    """
    wanted = {int(f) for f in folds}
    cols = list(feature_cols or [])
    kwargs = split_kwargs or {}
    parts: list[pd.DataFrame] = []

    for train_df, test_df, fold in split_fn(df, **kwargs):
        if fold.fold not in wanted:
            continue
        subset = [target_col, *cols] if cols else [target_col]
        tr = train_df.dropna(subset=subset)
        te = test_df.dropna(subset=subset)
        if tr.empty or te.empty:
            continue
        preds = predict_fold(tr, te)
        parts.append(
            _oof_row_from_predictions(
                te,
                preds,
                model_key=model_key,
                fold=fold.fold,
                target_col=target_col,
                time_col=time_col,
                quantiles=quantiles,
            )
        )

    if not parts:
        msg = f"no OOF rows collected for model={model_key} folds={sorted(wanted)}"
        raise ValueError(msg)

    out = pd.concat(parts, ignore_index=True)
    out[time_col] = pd.to_datetime(out[time_col])
    return out[list(OOF_COLUMNS)]


def format_cv_oof(
    oof: pd.DataFrame,
    *,
    model_key: str,
    time_col: str = VALID_TIME_COL,
) -> pd.DataFrame:
    """Add model column and standardize OOF frame from CV collection."""
    out = oof.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out["model"] = model_key
    return out[list(OOF_COLUMNS)]


def merge_cv_oof_into_parquet(
    oof: pd.DataFrame,
    *,
    model_key: str,
    path: Path | str | None = None,
) -> Path:
    """Format CV OOF rows and merge into the shared predictions parquet."""
    out_path = Path(path or OOF_PREDICTIONS_PARQUET)
    formatted = format_cv_oof(oof, model_key=model_key)
    existing = load_oof_predictions(out_path) if out_path.exists() else None
    return save_oof_predictions(merge_oof_by_model(existing, formatted), out_path)


def save_oof_predictions(
    oof: pd.DataFrame,
    path: Path | str | None = None,
) -> Path:
    """Persist combined OOF predictions to parquet."""
    out_path = Path(path or OOF_PREDICTIONS_PARQUET)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(out_path, index=False)
    return out_path


def load_oof_predictions(path: Path | str | None = None) -> pd.DataFrame:
    """Load OOF predictions parquet."""
    parquet_path = Path(path or OOF_PREDICTIONS_PARQUET)
    if not parquet_path.exists():
        msg = f"OOF predictions not found: {parquet_path}"
        raise FileNotFoundError(msg)
    return pd.read_parquet(parquet_path)


def merge_oof_by_model(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Replace rows for models present in ``new`` and concatenate."""
    if existing is None or existing.empty:
        return new.copy()
    models = new["model"].unique()
    kept = existing.loc[~existing["model"].isin(models)]
    return pd.concat([kept, new], ignore_index=True)
