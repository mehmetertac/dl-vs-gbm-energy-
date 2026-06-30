"""Unit tests for N-BEATS point-to-degenerate-quantile behavior."""

from __future__ import annotations

import numpy as np

from config import NBEATS_EPOCHS, NBEATS_NUM_STACKS, QUANTILES
from models.darts_common import point_forecast_to_quantiles
from models.nbeats import NBEATSConfig


def test_nbeats_config_lighter_than_nhits_defaults() -> None:
    cfg = NBEATSConfig()
    assert cfg.num_stacks == NBEATS_NUM_STACKS == 2
    assert cfg.layer_widths == 256
    assert cfg.n_epochs == NBEATS_EPOCHS == 15
    assert cfg.output_chunk_length == 24


def test_degenerate_quantiles_identical_arrays() -> None:
    y_hat = np.linspace(50_000.0, 51_000.0, 24)
    preds = point_forecast_to_quantiles(y_hat, quantiles=QUANTILES)
    assert set(preds) == set(QUANTILES)
    assert np.allclose(preds[0.1], preds[0.5])
    assert np.allclose(preds[0.5], preds[0.9])
    assert np.allclose(preds[0.5], y_hat)
