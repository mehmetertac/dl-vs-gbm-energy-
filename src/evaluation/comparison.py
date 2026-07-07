"""Master model comparison table from rolling-origin metrics."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import METRICS_CSV, RESULTS_DIR
from evaluation.model_registry import (
    MODEL_REGISTRY,
    deploy_complexity,
    display_name,
    expected_models,
)

logger = logging.getLogger(__name__)

COMPARISON_TABLE_CSV = RESULTS_DIR / "comparison_table.csv"
COMPARISON_TABLE_MD = RESULTS_DIR / "comparison_table.md"
OOF_PREDICTIONS_PARQUET = RESULTS_DIR / "oof_predictions.parquet"
FIGURES_DIR = RESULTS_DIR / "figures"

MASTER_TABLE_COLUMNS: tuple[str, ...] = (
    "model_key",
    "model",
    "mae",
    "rmse",
    "mape",
    "pinball_q10",
    "pinball_q50",
    "pinball_q90",
    "pi_coverage",
    "crps",
    "train_time_sec_total",
    "train_time_sec_mean",
    "deploy_complexity",
)

METRIC_MEAN_COLUMNS: tuple[str, ...] = (
    "mae",
    "rmse",
    "mape",
    "pinball_q10",
    "pinball_q50",
    "pinball_q90",
    "pi_coverage",
    "crps",
)


def load_fold_metrics(path: Path | str | None = None) -> pd.DataFrame:
    """Load per-fold metrics CSV, excluding precomputed mean rows."""
    csv_path = Path(path or METRICS_CSV)
    if not csv_path.exists():
        msg = f"metrics file not found: {csv_path}"
        raise FileNotFoundError(msg)
    df = pd.read_csv(csv_path)
    if "fold" not in df.columns:
        msg = "metrics CSV missing 'fold' column"
        raise ValueError(msg)
    return df.loc[df["fold"] != 0].copy()


def _aggregate_model_metrics(fold_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate per-fold rows for one model into master-table scalars."""
    out: dict[str, float] = {}
    for col in METRIC_MEAN_COLUMNS:
        if col in fold_df.columns:
            out[col] = float(fold_df[col].mean(numeric_only=True))
    if "train_time_sec" in fold_df.columns:
        times = fold_df["train_time_sec"].astype(float)
        out["train_time_sec_total"] = float(times.sum())
        out["train_time_sec_mean"] = float(times.mean())
    return out


def build_master_comparison_table(
    metrics_df: pd.DataFrame,
    *,
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build model × metrics master table from per-fold CV rows.

    Args:
        metrics_df: Per-fold metrics with ``model`` and ``fold`` columns.
        models: Model keys to include; defaults to :func:`expected_models`.

    Returns:
        One row per model with mean/sum aggregates and deploy complexity.
    """
    model_keys = list(models or expected_models())
    present = set(metrics_df["model"].unique()) if "model" in metrics_df.columns else set()
    missing = [m for m in model_keys if m not in present]
    if missing:
        scripts = [
            MODEL_REGISTRY[m].run_script
            for m in missing
            if m in MODEL_REGISTRY
        ]
        logger.warning(
            "missing metrics for models %s — run: %s",
            missing,
            ", ".join(f"py {s}" for s in scripts) or "model run scripts",
        )

    rows: list[dict[str, float | str]] = []
    for key in model_keys:
        row: dict[str, float | str] = {
            "model_key": key,
            "model": display_name(key),
            "deploy_complexity": deploy_complexity(key),
        }
        if key in present:
            fold_df = metrics_df.loc[metrics_df["model"] == key]
            row.update(_aggregate_model_metrics(fold_df))
        else:
            for col in (*METRIC_MEAN_COLUMNS, "train_time_sec_total", "train_time_sec_mean"):
                row[col] = np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    for col in MASTER_TABLE_COLUMNS:
        if col not in table.columns:
            table[col] = np.nan
    return table[list(MASTER_TABLE_COLUMNS)]


def comparison_table_to_markdown(table: pd.DataFrame) -> str:
    """Render master comparison table as GitHub-flavoured markdown."""
    display = table.copy()
    if "pi_coverage" in display.columns:
        display["pi_coverage"] = display["pi_coverage"].apply(
            lambda x: f"{100.0 * x:.1f}%" if pd.notna(x) else "—"
        )
    for col in display.select_dtypes(include="number").columns:
        display[col] = display[col].apply(lambda x: f"{x:.1f}" if pd.notna(x) else "—")

    cols = [c for c in display.columns if c != "model_key"]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in display[cols].iterrows():
        body.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join([header, sep, *body])


def save_comparison_table(
    table: pd.DataFrame,
    out_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Write comparison table to CSV and markdown under ``results/``."""
    base = Path(out_dir or RESULTS_DIR)
    base.mkdir(parents=True, exist_ok=True)
    csv_path = base / "comparison_table.csv"
    md_path = base / "comparison_table.md"
    table.to_csv(csv_path, index=False, float_format="%.6f")
    md_path.write_text(comparison_table_to_markdown(table) + "\n", encoding="utf-8")
    logger.info("saved comparison table to %s and %s", csv_path, md_path)
    return csv_path, md_path


def select_hard_fold(metrics_df: pd.DataFrame, *, model: str = "lightgbm-quantile") -> int:
    """Return fold number with highest MAE for the reference model."""
    sub = metrics_df.loc[metrics_df["model"] == model]
    if sub.empty or "mae" not in sub.columns:
        return 4
    idx = sub["mae"].astype(float).idxmax()
    return int(sub.loc[idx, "fold"])


def default_plot_folds(
    metrics_df: pd.DataFrame | None = None,
    *,
    auto_hard_fold: bool = False,
) -> tuple[int, ...]:
    """Default representative folds for forecast-band plots."""
    folds = [1, 4, 8]
    if auto_hard_fold and metrics_df is not None:
        hard = select_hard_fold(metrics_df)
        if hard not in folds:
            folds = [1, hard, 8]
    return tuple(sorted(set(folds)))
