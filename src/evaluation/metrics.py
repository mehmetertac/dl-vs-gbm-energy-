"""Aggregate evaluation metrics for quantile forecasts."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import METRICS_CSV, QUANTILES
from evaluation.pinball import pinball_loss

logger = logging.getLogger(__name__)

PI_COVERAGE_TARGET = 0.80

METRICS_TABLE_COLUMNS: tuple[str, ...] = (
    "model",
    "fold",
    "n_train",
    "n_test",
    "pinball_q10",
    "pinball_q50",
    "pinball_q90",
    "pi_coverage",
    "crps",
    "mae",
    "rmse",
    "mape",
    "train_time_sec",
)


def pi_coverage(
    y_true: np.ndarray | pd.Series,
    p_lo: np.ndarray | pd.Series,
    p_hi: np.ndarray | pd.Series,
) -> float:
    """Fraction of observations inside the prediction interval [P10, P90]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(p_lo, dtype=float)
    hi = np.asarray(p_hi, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean absolute error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Root mean squared error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean absolute percentage error (percent); excludes zero actuals."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = yt != 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def crps_from_quantiles(
    y_true: np.ndarray | pd.Series,
    predictions: dict[float, np.ndarray | pd.Series],
    quantiles: Sequence[float] = QUANTILES,
) -> float:
    """Approximate CRPS via trapezoidal integration of pinball loss over quantiles.

    CRPS(F, y) = 2 * integral_0^1 pinball(y, F^{-1}(q), q) dq

    With discrete quantile knots this uses the trapezoidal rule on the pinball
    curve. This is the standard quantile-based CRPS approximation used when only
    a few quantile forecasts are available (e.g. P10/P50/P90).

    Args:
        y_true: Observed values.
        predictions: Dict mapping quantile level -> predicted array.
        quantiles: Quantile knots used for integration.

    Returns:
        Mean CRPS approximation across observations.
    """
    qs = np.sort(np.asarray(quantiles, dtype=float))
    if len(qs) == 0:
        return float("nan")
    pinballs = np.array(
        [pinball_loss(y_true, predictions[float(q)], float(q)) for q in qs],
        dtype=float,
    )
    if len(qs) == 1:
        return float(2.0 * pinballs[0])
    _integrate = getattr(np, "trapezoid", np.trapz)
    integral = float(_integrate(pinballs, qs))
    return 2.0 * integral


def evaluate_quantile_forecast(
    y_true: np.ndarray | pd.Series,
    predictions: dict[float, np.ndarray | pd.Series],
    *,
    quantiles: Sequence[float] = QUANTILES,
) -> dict[str, float]:
    """Compute pinball loss, PI coverage, CRPS, and P50 point-forecast errors."""
    yt = np.asarray(y_true, dtype=float)
    q_lo, q_med, q_hi = quantiles
    y_med = np.asarray(predictions[q_med], dtype=float)

    metrics: dict[str, float] = {
        "n_test": float(len(yt)),
        "mae": mae(yt, y_med),
        "rmse": rmse(yt, y_med),
        "mape": mape(yt, y_med),
        "crps": crps_from_quantiles(yt, predictions, quantiles=quantiles),
    }
    for q in quantiles:
        yq = np.asarray(predictions[q], dtype=float)
        metrics[f"pinball_q{int(q * 100):02d}"] = pinball_loss(yt, yq, q)
    if q_lo in predictions and q_hi in predictions:
        lo = np.asarray(predictions[q_lo], dtype=float)
        hi = np.asarray(predictions[q_hi], dtype=float)
        metrics["pi_coverage"] = pi_coverage(yt, lo, hi)
    return metrics


def log_fold_metrics(
    fold: int,
    metrics: dict[str, float],
    *,
    log: logging.Logger | None = None,
    pi_target: float = PI_COVERAGE_TARGET,
) -> None:
    """Log per-fold quantile evaluation metrics at INFO level."""
    sink = log or logger
    n_test = metrics.get("n_test", float("nan"))
    pinball = " ".join(
        f"{k}={metrics[k]:.4f}"
        for k in sorted(metrics)
        if k.startswith("pinball_") and k in metrics
    )
    point = " ".join(
        f"{name}={metrics[name]:.4f}"
        for name in ("mae", "rmse", "mape", "crps")
        if name in metrics and np.isfinite(metrics[name])
    )
    pi_msg = ""
    if "pi_coverage" in metrics:
        pi_msg = f"pi_coverage={metrics['pi_coverage']:.4f} (target {pi_target:.2f})"
    train_msg = ""
    if "train_time_sec" in metrics:
        train_msg = f"train_time_sec={metrics['train_time_sec']:.2f}"
    sink.info(
        "fold=%d n_test=%.0f | %s | %s | %s | %s",
        fold,
        n_test,
        pinball or "pinball=n/a",
        pi_msg or "pi_coverage=n/a",
        point or "point=n/a",
        train_msg or "train_time=n/a",
    )


def format_metrics_table(
    fold_metrics: pd.DataFrame,
    *,
    include_mean: bool = True,
    model: str | None = None,
) -> pd.DataFrame:
    """Order rolling-origin CV metrics for tabular export."""
    table = fold_metrics.copy()
    if model is not None and "model" not in table.columns:
        table.insert(0, "model", model)
    for col in METRICS_TABLE_COLUMNS:
        if col not in table.columns:
            table[col] = np.nan
    present = [c for c in METRICS_TABLE_COLUMNS if c in table.columns]
    table = table[present]

    if include_mean and not table.empty:
        numeric = table.select_dtypes(include="number")
        mean_row = numeric.mean(numeric_only=True).to_dict()
        mean_row["fold"] = 0
        if "n_train" in mean_row:
            mean_row["n_train"] = np.nan
        if model is not None:
            mean_row["model"] = model
        elif "model" in table.columns:
            mean_row["model"] = table["model"].iloc[0]
        table = pd.concat([table, pd.DataFrame([mean_row])], ignore_index=True)
    return table


def save_metrics_table(
    fold_metrics: pd.DataFrame,
    path: Path | str | None = None,
    *,
    include_mean: bool = True,
    model: str | None = None,
) -> Path:
    """Write per-fold CV metrics to ``results/metrics.csv``."""
    out_path = Path(path or METRICS_CSV)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = format_metrics_table(fold_metrics, include_mean=include_mean, model=model)
    table.to_csv(out_path, index=False, float_format="%.6f")
    logger.info("saved metrics table to %s (%d rows)", out_path, len(table))
    return out_path


def append_metrics_table(
    fold_metrics: pd.DataFrame,
    path: Path | str | None = None,
    *,
    include_mean: bool = True,
    model: str | None = None,
    replace_model: bool = True,
) -> Path:
    """Append model rows to an existing metrics CSV (replace same model when requested)."""
    out_path = Path(path or METRICS_CSV)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = format_metrics_table(fold_metrics, include_mean=include_mean, model=model)

    if out_path.exists():
        existing = pd.read_csv(out_path)
        if replace_model and model is not None and "model" in existing.columns:
            existing = existing[existing["model"] != model]
        table = pd.concat([existing, table], ignore_index=True)

    table.to_csv(out_path, index=False, float_format="%.6f")
    logger.info("appended metrics table to %s (%d rows)", out_path, len(table))
    return out_path
