"""GluonTS DeepAR wrapper: calendar covariates, Student-t likelihood, sample quantiles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEEPAR_CONTEXT_LENGTH,
    DEEPAR_NUM_SAMPLES,
    DEEPAR_PREDICTION_LENGTH,
    DEEPAR_TRAINER_EPOCHS,
    QUANTILES,
    RANDOM_SEED,
    TARGET_COL,
    VALID_TIME_COL,
)
from evaluation.tuning import load_best_params
from features.load_features import calendar_feature_columns
from models.quantile_order import enforce_quantile_order

DEFAULT_COVARIATE_COLS: tuple[str, ...] = tuple(calendar_feature_columns())


@dataclass(frozen=True)
class DeepARConfig:
    """Hyperparameters for GluonTS DeepAREstimator."""

    prediction_length: int = DEEPAR_PREDICTION_LENGTH
    context_length: int = DEEPAR_CONTEXT_LENGTH
    num_samples: int = DEEPAR_NUM_SAMPLES
    epochs: int = DEEPAR_TRAINER_EPOCHS
    batch_size: int = 32
    num_batches_per_epoch: int = 50
    learning_rate: float = 1e-3
    hidden_size: int = 40
    num_layers: int = 2
    random_seed: int = RANDOM_SEED
    freq: str = "1h"


def deepar_config_from_params(params: dict[str, Any] | None) -> DeepARConfig:
    """Build :class:`DeepARConfig` from tuning ``best_params`` (unknown keys ignored)."""
    if not params:
        return DeepARConfig()
    allowed = {f.name for f in fields(DeepARConfig)}
    filtered = {k: v for k, v in params.items() if k in allowed}
    return DeepARConfig(**filtered)


def load_deepar_config(path: Path | str | None) -> DeepARConfig:
    """Load tuned DeepAR config from JSON; fall back to defaults."""
    return deepar_config_from_params(load_best_params(path))


def quantiles_from_samples(
    samples: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
    *,
    enforce_monotonic: bool = True,
) -> dict[float, np.ndarray]:
    """Derive quantile forecasts from probabilistic sample paths.

    Args:
        samples: Array shaped ``(n_samples, horizon)`` or ``(horizon,)``.
        quantiles: Quantile levels to extract.
        enforce_monotonic: Sort quantiles per timestep (P10 <= P50 <= P90).

    Returns:
        Dict mapping quantile level to horizon-length array.
    """
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        msg = f"samples must be 1D or 2D, got shape {arr.shape}"
        raise ValueError(msg)

    preds = {float(q): np.quantile(arr, q, axis=0) for q in quantiles}
    if enforce_monotonic:
        return enforce_quantile_order(preds, quantiles)
    return preds


def _covariate_matrix(df: pd.DataFrame, covariate_cols: Sequence[str]) -> np.ndarray:
    """Build GluonTS ``feat_dynamic_real`` matrix with shape ``(n_feat, n_timesteps)``."""
    return df[list(covariate_cols)].to_numpy(dtype=float).T


def _gluonts_start(timestamp: pd.Timestamp, freq: str) -> pd.Period:
    """Convert a timezone-aware timestamp to a GluonTS period start."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_period(freq)


def _build_train_entry(
    train_df: pd.DataFrame,
    *,
    target_col: str,
    time_col: str,
    covariate_cols: Sequence[str],
    freq: str,
) -> dict[str, Any]:
    """Build one GluonTS training entry from a training frame."""
    from gluonts.dataset.field_names import FieldName

    target = train_df[target_col].to_numpy(dtype=float)
    return {
        FieldName.TARGET: target,
        FieldName.START: _gluonts_start(train_df[time_col].iloc[0], freq),
        FieldName.FEAT_DYNAMIC_REAL: _covariate_matrix(train_df, covariate_cols),
    }


def _build_predict_entry(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str,
    time_col: str,
    covariate_cols: Sequence[str],
    prediction_length: int,
    freq: str,
) -> dict[str, Any]:
    """Build GluonTS predict entry with covariates through the forecast horizon."""
    from gluonts.dataset.field_names import FieldName

    history = train_df[target_col].to_numpy(dtype=float)
    future_cov = test_df.iloc[:prediction_length]
    combined = pd.concat([train_df, future_cov], ignore_index=True)
    cov = _covariate_matrix(combined, covariate_cols)
    expected_len = len(history) + prediction_length
    if cov.shape[1] != expected_len:
        msg = (
            f"feat_dynamic_real length {cov.shape[1]} != "
            f"len(history)+prediction_length ({expected_len})"
        )
        raise ValueError(msg)

    return {
        FieldName.TARGET: history,
        FieldName.START: _gluonts_start(train_df[time_col].iloc[0], freq),
        FieldName.FEAT_DYNAMIC_REAL: cov,
    }


def fit_predict_deepar_quantiles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: DeepARConfig | None = None,
    enforce_monotonic: bool = True,
) -> dict[float, np.ndarray]:
    """Train GluonTS DeepAR on ``train_df`` and return sample-derived quantiles for ``test_df``.

    Uses Student-t output (GluonTS default) with calendar ``feat_dynamic_real`` covariates.
    Weather covariates are omitted because they are not present in the Week 1 load parquet.
    """
    from gluonts.dataset.common import ListDataset
    from gluonts.torch.distributions import StudentTOutput
    from gluonts.torch.model.deepar import DeepAREstimator

    cfg = config or DeepARConfig()
    cols = list(covariate_cols)
    pred_len = min(cfg.prediction_length, len(test_df))
    if pred_len <= 0:
        msg = "test_df is empty"
        raise ValueError(msg)

    min_train = cfg.context_length + cfg.prediction_length
    if len(train_df) < min_train:
        msg = (
            f"train length {len(train_df)} < context_length + prediction_length "
            f"({min_train})"
        )
        raise ValueError(msg)

    train_entry = _build_train_entry(
        train_df,
        target_col=target_col,
        time_col=time_col,
        covariate_cols=cols,
        freq=cfg.freq,
    )
    train_ds = ListDataset([train_entry], freq=cfg.freq)

    estimator = DeepAREstimator(
        freq=cfg.freq,
        prediction_length=cfg.prediction_length,
        context_length=cfg.context_length,
        num_feat_dynamic_real=len(cols),
        distr_output=StudentTOutput(),
        num_parallel_samples=cfg.num_samples,
        batch_size=cfg.batch_size,
        num_batches_per_epoch=cfg.num_batches_per_epoch,
        lr=cfg.learning_rate,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        scaling=True,
        nonnegative_pred_samples=True,
        trainer_kwargs={
            "max_epochs": cfg.epochs,
            "accelerator": "cpu",
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
    )
    predictor = estimator.train(train_ds)

    pred_entry = _build_predict_entry(
        train_df,
        test_df,
        target_col=target_col,
        time_col=time_col,
        covariate_cols=cols,
        prediction_length=pred_len,
        freq=cfg.freq,
    )
    forecasts = list(predictor.predict(ListDataset([pred_entry], freq=cfg.freq)))
    if not forecasts:
        msg = "DeepAR predictor returned no forecasts"
        raise RuntimeError(msg)

    samples = np.asarray(forecasts[0].samples, dtype=float)
    return quantiles_from_samples(
        samples[:, :pred_len],
        quantiles=quantiles,
        enforce_monotonic=enforce_monotonic,
    )


def make_deepar_predict_fold(
    covariate_cols: Sequence[str] | None = None,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: DeepARConfig | None = None,
    enforce_monotonic: bool = True,
) -> Callable[[pd.DataFrame, pd.DataFrame], dict[float, np.ndarray]]:
    """Build a ``predict_fold`` callback for series rolling-origin quantile CV."""
    cols = list(covariate_cols or DEFAULT_COVARIATE_COLS)
    cfg = config or DeepARConfig()

    def predict_fold(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[float, np.ndarray]:
        return fit_predict_deepar_quantiles(
            train_df,
            test_df,
            cols,
            target_col=target_col,
            time_col=time_col,
            quantiles=quantiles,
            config=cfg,
            enforce_monotonic=enforce_monotonic,
        )

    return predict_fold


def deepar_tuning_note() -> str:
    """Short note on DeepAR tuning friction for results logging."""
    return (
        "DeepAR (GluonTS): Student-t likelihood, calendar covariates only (no weather in "
        "Week 1 data). Tuning is sensitive to context_length and epochs; PyTorch Lightning "
        "startup dominates short runs; expect ~10–100× slower per fold than LightGBM on CPU."
    )
