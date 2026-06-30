"""Unit tests for N-HiTS configuration defaults."""

from __future__ import annotations

from config import (
    HORIZON_H,
    NHITS_EPOCHS,
    NHITS_INPUT_CHUNK_LENGTH,
    NHITS_NUM_STACKS,
    NHITS_OUTPUT_CHUNK_LENGTH,
)
from models.nhits import NHiTSConfig


def test_nhits_config_defaults_match_project_config() -> None:
    cfg = NHiTSConfig()
    assert cfg.input_chunk_length == NHITS_INPUT_CHUNK_LENGTH
    assert cfg.output_chunk_length == NHITS_OUTPUT_CHUNK_LENGTH == HORIZON_H
    assert cfg.num_stacks == NHITS_NUM_STACKS
    assert cfg.n_epochs == NHITS_EPOCHS
    assert cfg.pooling_kernel_sizes is None
    assert cfg.n_freq_downsample is None
