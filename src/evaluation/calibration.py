"""Calibration metrics and reliability tables from OOF quantile predictions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import QUANTILES, RESULTS_DIR, TARGET_COL
from evaluation.metrics import pi_coverage

CALIBRATION_TABLE_CSV = RESULTS_DIR / "calibration_table.csv"


def empirical_quantile_coverage(
    y_true: np.ndarray | pd.Series,
    pred_q: np.ndarray | pd.Series,
) -> float:
    """Empirical coverage: fraction of ``y_true`` at or below ``pred_q``.

    For a well-calibrated q-level forecast, this should approximate q.
    """
    yt = np.asarray(y_true, dtype=float)
    pq = np.asarray(pred_q, dtype=float)
    return float(np.mean(yt <= pq))


def calibration_row_from_predictions(
    y_true: np.ndarray | pd.Series,
    preds: dict[float, np.ndarray],
    *,
    model_key: str,
    quantiles: Sequence[float] = QUANTILES,
) -> dict[str, float | str]:
    """Build one calibration summary row for a model."""
    yt = np.asarray(y_true, dtype=float)
    row: dict[str, float | str] = {"model": model_key}
    for q in quantiles:
        qf = float(q)
        label = f"q{int(qf * 100):02d}"
        row[f"nominal_{label}"] = qf
        row[f"empirical_{label}"] = empirical_quantile_coverage(yt, preds[qf])
    if 0.1 in preds and 0.9 in preds:
        row["pi_coverage"] = pi_coverage(yt, preds[0.1], preds[0.9])
        row["pi_coverage_target"] = 0.80
    return row


def calibration_table_from_oof(
    oof: pd.DataFrame,
    *,
    quantiles: Sequence[float] = QUANTILES,
    model_col: str = "model",
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Aggregate per-model calibration from pooled OOF predictions."""
    rows: list[dict[str, float | str]] = []
    for model_key in oof[model_col].unique():
        sub = oof.loc[oof[model_col] == model_key]
        preds = {
            float(q): sub[f"pred_q{int(q * 100):02d}"].astype(float).to_numpy()
            for q in quantiles
        }
        rows.append(
            calibration_row_from_predictions(
                sub[target_col],
                preds,
                model_key=str(model_key),
                quantiles=quantiles,
            )
        )
    return pd.DataFrame(rows)


def save_calibration_table(
    table: pd.DataFrame,
    path: Path | str | None = None,
) -> Path:
    """Write calibration summary CSV under ``results/``."""
    out_path = Path(path or CALIBRATION_TABLE_CSV)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False, float_format="%.6f")
    return out_path
