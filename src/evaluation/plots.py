"""Forecast visualization for multi-model quantile comparison."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import VALID_TIME_COL
from evaluation.comparison import FIGURES_DIR
from evaluation.model_registry import display_name

DEFAULT_PLOT_MODELS: tuple[str, ...] = (
    "lightgbm-quantile",
    "deepar",
    "nhits",
    "nbeats-point",
)


def plot_multi_model_forecast_bands(
    y: pd.Series,
    oof: pd.DataFrame,
    *,
    fold: int,
    ctx_hours: int = 48,
    models: Sequence[str] | None = None,
    out_path: Path | str | None = None,
    y_label: str = "MW",
    dpi: int = 150,
):
    """Plot actual load with all models' P50 lines and P10–P90 bands for one fold.

    Args:
        y: Full hourly load series indexed by datetime.
        oof: OOF predictions with ``model``, ``fold``, quantile columns.
        fold: Fold number to plot.
        ctx_hours: Hours of history before the forecast origin.
        models: Model keys to overlay; defaults to all registered models in OOF.
        out_path: Optional PNG path; saved under ``results/figures/`` when set.
        y_label: Y-axis label.
        dpi: Figure DPI when saving.

    Returns:
        ``(figure, axes)`` tuple.
    """
    model_keys = list(models or DEFAULT_PLOT_MODELS)
    fold_oof = oof.loc[oof["fold"] == fold].copy()
    if fold_oof.empty:
        msg = f"no OOF rows for fold={fold}"
        raise ValueError(msg)

    fold_oof[VALID_TIME_COL] = pd.to_datetime(fold_oof[VALID_TIME_COL])
    test_start = fold_oof[VALID_TIME_COL].min()
    test_end = fold_oof[VALID_TIME_COL].max()
    ctx_start = test_start - pd.Timedelta(hours=ctx_hours)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        y.loc[ctx_start:test_end],
        color="black",
        alpha=0.85,
        linewidth=1.5,
        label="actual",
    )
    ax.axvline(test_start, color="gray", linestyle=":", alpha=0.7, label="forecast origin")

    colors = plt.cm.tab10.colors
    for i, key in enumerate(model_keys):
        sub = fold_oof.loc[fold_oof["model"] == key].sort_values(VALID_TIME_COL)
        if sub.empty:
            continue
        idx = sub[VALID_TIME_COL]
        color = colors[i % len(colors)]
        p50 = sub["pred_q50"].astype(float)
        p10 = sub["pred_q10"].astype(float)
        p90 = sub["pred_q90"].astype(float)
        label = display_name(key)
        ax.fill_between(idx, p10, p90, color=color, alpha=0.12, label=f"{label} P10–P90")
        ax.plot(idx, p50, "--", color=color, linewidth=1.5, label=f"{label} P50")

    ax.set_title(
        f"Fold {fold}: 24h forecasts ({test_start:%Y-%m-%d %H:%M} – {test_end:%H:%M})"
    )
    ax.set_ylabel(y_label)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")

    return fig, ax


def save_forecast_band_figures(
    y: pd.Series,
    oof: pd.DataFrame,
    folds: Sequence[int],
    *,
    out_dir: Path | str | None = None,
    ctx_hours: int = 48,
    models: Sequence[str] | None = None,
) -> list[Path]:
    """Save one forecast-band PNG per fold."""
    base = Path(out_dir or FIGURES_DIR)
    base.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fold in folds:
        out_path = base / f"forecast_fold_{fold}.png"
        plot_multi_model_forecast_bands(
            y,
            oof,
            fold=int(fold),
            ctx_hours=ctx_hours,
            models=models,
            out_path=out_path,
        )
        plt.close()
        paths.append(out_path)
    return paths
