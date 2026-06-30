"""Darts N-BEATS wrapper: vanilla point forecast (MSELoss) as DL reference."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from config import (
    NBEATS_EPOCHS,
    NBEATS_INPUT_CHUNK_LENGTH,
    NBEATS_NUM_STACKS,
    NBEATS_OUTPUT_CHUNK_LENGTH,
    QUANTILES,
    RANDOM_SEED,
    TARGET_COL,
    VALID_TIME_COL,
)
from features.load_features import calendar_feature_columns
from models.darts_common import (
    frame_to_past_covariates,
    frame_to_target_series,
    min_train_length,
    point_forecast_to_quantiles,
    point_values_from_ts,
)

DEFAULT_COVARIATE_COLS: tuple[str, ...] = tuple(calendar_feature_columns())


@dataclass(frozen=True)
class NBEATSConfig:
    """Hyperparameters for deterministic Darts ``NBEATSModel`` (point reference)."""

    input_chunk_length: int = NBEATS_INPUT_CHUNK_LENGTH
    output_chunk_length: int = NBEATS_OUTPUT_CHUNK_LENGTH
    num_stacks: int = NBEATS_NUM_STACKS
    num_blocks: int = 1
    num_layers: int = 2
    layer_widths: int = 256
    dropout: float = 0.1
    n_epochs: int = NBEATS_EPOCHS
    batch_size: int = 32
    random_seed: int = RANDOM_SEED


def _build_nbeats_model(cfg: NBEATSConfig):
    """Instantiate a vanilla deterministic N-BEATS model."""
    from darts.models import NBEATSModel

    return NBEATSModel(
        input_chunk_length=cfg.input_chunk_length,
        output_chunk_length=cfg.output_chunk_length,
        num_stacks=cfg.num_stacks,
        num_blocks=cfg.num_blocks,
        num_layers=cfg.num_layers,
        layer_widths=cfg.layer_widths,
        dropout=cfg.dropout,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        likelihood=None,
        loss_fn=torch.nn.MSELoss(),
        pl_trainer_kwargs={
            "accelerator": "cpu",
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
        random_state=cfg.random_seed,
    )


def fit_predict_nbeats_quantiles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: NBEATSConfig | None = None,
) -> dict[float, np.ndarray]:
    """Train vanilla N-BEATS and return degenerate quantiles (P10=P50=P90=point).

    Point-only output illustrates the probabilistic gap vs N-HiTS and DeepAR.
    """
    cfg = config or NBEATSConfig()
    cols = list(covariate_cols)
    pred_len = min(cfg.output_chunk_length, len(test_df))
    if pred_len <= 0:
        msg = "test_df is empty"
        raise ValueError(msg)

    min_train = min_train_length(cfg.input_chunk_length, cfg.output_chunk_length)
    if len(train_df) < min_train:
        msg = (
            f"train length {len(train_df)} < input_chunk_length + output_chunk_length "
            f"({min_train})"
        )
        raise ValueError(msg)

    target_ts = frame_to_target_series(
        train_df, target_col=target_col, time_col=time_col
    )
    train_cov = frame_to_past_covariates(train_df, cols, time_col=time_col)

    combined = pd.concat(
        [train_df, test_df.iloc[:pred_len]],
        ignore_index=True,
    )
    predict_cov = frame_to_past_covariates(combined, cols, time_col=time_col)

    model = _build_nbeats_model(cfg)
    model.fit(target_ts, past_covariates=train_cov)

    pred_ts = model.predict(
        n=pred_len,
        series=target_ts,
        past_covariates=predict_cov,
        num_samples=1,
    )
    y_hat = point_values_from_ts(pred_ts)
    return point_forecast_to_quantiles(y_hat[:pred_len], quantiles=quantiles)


def make_nbeats_predict_fold(
    covariate_cols: Sequence[str] | None = None,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: NBEATSConfig | None = None,
) -> Callable[[pd.DataFrame, pd.DataFrame], dict[float, np.ndarray]]:
    """Build a ``predict_fold`` callback for series rolling-origin quantile CV."""
    cols = list(covariate_cols or DEFAULT_COVARIATE_COLS)
    cfg = config or NBEATSConfig()

    def predict_fold(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[float, np.ndarray]:
        return fit_predict_nbeats_quantiles(
            train_df,
            test_df,
            cols,
            target_col=target_col,
            time_col=time_col,
            quantiles=quantiles,
            config=cfg,
        )

    return predict_fold


def nbeats_tuning_note() -> str:
    """Short note on N-BEATS point reference for results logging."""
    return (
        "N-BEATS (Darts): vanilla MSELoss point forecast — P10/P50/P90 are identical "
        "by design to show the probabilistic gap vs quantile-trained models. Lighter "
        "architecture (2 stacks, 256-wide) than N-HiTS."
    )
