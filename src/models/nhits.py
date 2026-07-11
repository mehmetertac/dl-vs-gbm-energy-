"""Darts N-HiTS wrapper: calendar covariates, QuantileRegression head, P10/P50/P90."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    NHITS_EPOCHS,
    NHITS_INPUT_CHUNK_LENGTH,
    NHITS_NUM_STACKS,
    NHITS_OUTPUT_CHUNK_LENGTH,
    QUANTILES,
    RANDOM_SEED,
    TARGET_COL,
    VALID_TIME_COL,
)
from evaluation.tuning import load_best_params
from features.load_features import calendar_feature_columns
from models.darts_common import (
    frame_to_past_covariates,
    frame_to_target_series,
    min_train_length,
    quantiles_from_likelihood_ts,
)

DEFAULT_COVARIATE_COLS: tuple[str, ...] = tuple(calendar_feature_columns())


@dataclass(frozen=True)
class NHiTSConfig:
    """Hyperparameters for Darts ``NHiTSModel`` with quantile regression."""

    input_chunk_length: int = NHITS_INPUT_CHUNK_LENGTH
    output_chunk_length: int = NHITS_OUTPUT_CHUNK_LENGTH
    num_stacks: int = NHITS_NUM_STACKS
    num_blocks: int = 1
    num_layers: int = 2
    layer_widths: int = 512
    pooling_kernel_sizes: tuple[tuple[int, ...], ...] | None = None
    n_freq_downsample: tuple[tuple[int, ...], ...] | None = None
    dropout: float = 0.1
    n_epochs: int = NHITS_EPOCHS
    batch_size: int = 32
    random_seed: int = RANDOM_SEED


def nhits_config_from_params(params: dict[str, Any] | None) -> NHiTSConfig:
    """Build :class:`NHiTSConfig` from tuning ``best_params`` (unknown keys ignored)."""
    if not params:
        return NHiTSConfig()
    allowed = {f.name for f in fields(NHiTSConfig)}
    filtered = {k: v for k, v in params.items() if k in allowed}
    return NHiTSConfig(**filtered)


def load_nhits_config(path: Path | str | None) -> NHiTSConfig:
    """Load tuned N-HiTS config from JSON; fall back to defaults."""
    return nhits_config_from_params(load_best_params(path))


def _build_nhits_model(cfg: NHiTSConfig):
    """Instantiate a probabilistic N-HiTS model with pinball loss."""
    from darts.models import NHiTSModel
    from darts.utils.likelihood_models import QuantileRegression

    kwargs: dict = {
        "input_chunk_length": cfg.input_chunk_length,
        "output_chunk_length": cfg.output_chunk_length,
        "num_stacks": cfg.num_stacks,
        "num_blocks": cfg.num_blocks,
        "num_layers": cfg.num_layers,
        "layer_widths": cfg.layer_widths,
        "dropout": cfg.dropout,
        "batch_size": cfg.batch_size,
        "n_epochs": cfg.n_epochs,
        "likelihood": QuantileRegression(quantiles=list(QUANTILES)),
        "pl_trainer_kwargs": {
            "accelerator": "cpu",
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
        "random_state": cfg.random_seed,
    }
    if cfg.pooling_kernel_sizes is not None:
        kwargs["pooling_kernel_sizes"] = cfg.pooling_kernel_sizes
    if cfg.n_freq_downsample is not None:
        kwargs["n_freq_downsample"] = cfg.n_freq_downsample
    return NHiTSModel(**kwargs)


def fit_predict_nhits_quantiles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: NHiTSConfig | None = None,
    enforce_monotonic: bool = True,
) -> dict[float, np.ndarray]:
    """Train Darts N-HiTS on ``train_df`` and return quantile forecasts for ``test_df``.

    Uses ``QuantileRegression`` (pinball loss) with calendar past covariates
    (extended through the horizon; same information DeepAR uses as dynamic feats).
    ``output_chunk_length`` matches the 24 h horizon for one-shot decoding.
    """
    cfg = config or NHiTSConfig()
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

    model = _build_nhits_model(cfg)
    model.fit(target_ts, past_covariates=train_cov)

    pred_ts = model.predict(
        n=pred_len,
        series=target_ts,
        past_covariates=predict_cov,
        predict_likelihood_parameters=True,
        num_samples=1,
    )
    return quantiles_from_likelihood_ts(
        pred_ts,
        quantiles=quantiles,
        likelihood_quantiles=QUANTILES,
        enforce_monotonic=enforce_monotonic,
    )


def make_nhits_predict_fold(
    covariate_cols: Sequence[str] | None = None,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    config: NHiTSConfig | None = None,
    enforce_monotonic: bool = True,
) -> Callable[[pd.DataFrame, pd.DataFrame], dict[float, np.ndarray]]:
    """Build a ``predict_fold`` callback for series rolling-origin quantile CV."""
    cols = list(covariate_cols or DEFAULT_COVARIATE_COLS)
    cfg = config or NHiTSConfig()

    def predict_fold(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[float, np.ndarray]:
        return fit_predict_nhits_quantiles(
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


def nhits_tuning_note() -> str:
    """Short note on N-HiTS configuration for results logging."""
    return (
        "N-HiTS (Darts): QuantileRegression pinball head (P10/P50/P90), calendar past "
        "covariates extended through the horizon, output_chunk_length=24 one-shot decode. "
        "Multi-rate pooling and interpolation scales use Darts defaults from chunk lengths. "
        "Expect slower per-fold training than LightGBM on CPU."
    )
