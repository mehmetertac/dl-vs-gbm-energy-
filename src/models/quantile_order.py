"""Post-processing to enforce monotonic quantile order (P10 <= P50 <= P90)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from config import QUANTILES


def enforce_quantile_order(
    predictions: dict[float, np.ndarray],
    quantiles: Sequence[float] = QUANTILES,
) -> dict[float, np.ndarray]:
    """Ensure monotonically increasing quantile predictions per row."""
    q_list = sorted(quantiles)
    missing = [q for q in q_list if q not in predictions]
    if missing:
        msg = f"predictions missing quantile levels: {missing}"
        raise KeyError(msg)

    arrays = [np.asarray(predictions[q], dtype=float) for q in q_list]
    n = len(arrays[0])
    for arr in arrays[1:]:
        if len(arr) != n:
            msg = "all quantile prediction arrays must have the same length"
            raise ValueError(msg)

    stacked = np.column_stack(arrays)
    ordered = np.sort(stacked, axis=1)
    return {q: ordered[:, j] for j, q in enumerate(q_list)}


def quantile_crossing_fraction(
    predictions: dict[float, np.ndarray],
    quantiles: Sequence[float] = QUANTILES,
) -> float:
    """Fraction of timesteps where raw quantiles are not monotonic (before sorting)."""
    q_list = sorted(quantiles)
    arrays = [np.asarray(predictions[q], dtype=float) for q in q_list]
    stacked = np.column_stack(arrays)
    sorted_stack = np.sort(stacked, axis=1)
    crossed = ~np.isclose(stacked, sorted_stack, rtol=0.0, atol=0.0).all(axis=1)
    return float(np.mean(crossed))
