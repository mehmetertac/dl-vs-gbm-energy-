"""Build master comparison table and forecast-band plots from CV metrics."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_python_version import main as check_python_version  # noqa: E402

if check_python_version() != 0:
    raise SystemExit(1)

from config import METRICS_CSV, N_SPLITS  # noqa: E402
from evaluation.calibration import (  # noqa: E402
    calibration_table_from_oof,
    save_calibration_table,
)
from evaluation.comparison import (  # noqa: E402
    OOF_PREDICTIONS_PARQUET,
    build_master_comparison_table,
    default_plot_folds,
    load_fold_metrics,
    save_comparison_table,
)
from evaluation.cv import split_modeling_frame_week1, split_series_frame_week1  # noqa: E402
from evaluation.model_registry import expected_models  # noqa: E402
from evaluation.oof import (  # noqa: E402
    collect_quantile_oof_for_folds,
    load_oof_predictions,
    merge_oof_by_model,
    save_oof_predictions,
)
from evaluation.plots import save_forecast_band_figures, save_reliability_figure  # noqa: E402
from features import (  # noqa: E402
    build_load_modeling_table,
    build_load_series_frame,
    covariate_feature_columns,
)
from models import (  # noqa: E402
    make_deepar_predict_fold,
    make_nbeats_predict_fold,
    make_nhits_predict_fold,
    make_quantile_predict_fold,
)
from utils import load_hourly_load_series  # noqa: E402


def _parse_folds(raw: str) -> tuple[int, ...]:
    """Parse comma-separated fold numbers."""
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _export_oof_for_models(
    folds: tuple[int, ...],
    *,
    n_splits: int,
    existing: Path | None = None,
) -> Path:
    """Export OOF predictions for all registered models on selected folds."""
    combined = None
    if existing is not None and existing.exists():
        combined = load_oof_predictions(existing)

    model_df, feature_cols = build_load_modeling_table()
    series_df = build_load_series_frame()
    covariate_cols = covariate_feature_columns()

    exporters: list[tuple[str, object, dict]] = [
        (
            "lightgbm-quantile",
            make_quantile_predict_fold(feature_cols),
            {
                "df": model_df,
                "split_fn": split_modeling_frame_week1,
                "split_kwargs": {"n_splits": n_splits},
                "feature_cols": feature_cols,
            },
        ),
        (
            "deepar",
            make_deepar_predict_fold(covariate_cols),
            {
                "df": series_df,
                "split_fn": split_series_frame_week1,
                "split_kwargs": {"n_splits": n_splits, "expanding_train": True},
                "feature_cols": covariate_cols,
            },
        ),
        (
            "nhits",
            make_nhits_predict_fold(covariate_cols),
            {
                "df": series_df,
                "split_fn": split_series_frame_week1,
                "split_kwargs": {"n_splits": n_splits, "expanding_train": True},
                "feature_cols": covariate_cols,
            },
        ),
        (
            "nbeats-point",
            make_nbeats_predict_fold(covariate_cols),
            {
                "df": series_df,
                "split_fn": split_series_frame_week1,
                "split_kwargs": {"n_splits": n_splits, "expanding_train": True},
                "feature_cols": covariate_cols,
            },
        ),
    ]

    for model_key, predict_fold, cfg in exporters:
        logging.info("exporting OOF for %s folds=%s", model_key, folds)
        oof = collect_quantile_oof_for_folds(
            model_key=model_key,
            predict_fold=predict_fold,
            df=cfg["df"],
            folds=folds,
            split_fn=cfg["split_fn"],
            split_kwargs=cfg["split_kwargs"],
            feature_cols=cfg["feature_cols"],
        )
        combined = merge_oof_by_model(combined, oof)

    if combined is None:
        msg = "no OOF predictions exported"
        raise RuntimeError(msg)
    return save_oof_predictions(combined, OOF_PREDICTIONS_PARQUET)


def main(argv: list[str] | None = None) -> int:
    """Build comparison table and optional forecast-band figures."""
    parser = argparse.ArgumentParser(
        description="Aggregate metrics.csv into master comparison table and plots"
    )
    parser.add_argument("--metrics-path", type=str, default=str(METRICS_CSV))
    parser.add_argument(
        "--export-oof",
        action="store_true",
        help="Retrain selected folds and export OOF predictions for plots",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default="1,4,8",
        help="Comma-separated fold numbers for OOF/plots (default: 1,4,8)",
    )
    parser.add_argument(
        "--auto-hard-fold",
        action="store_true",
        help="Replace fold 4 with highest LightGBM MAE fold",
    )
    parser.add_argument(
        "--oof-path",
        type=str,
        default=str(OOF_PREDICTIONS_PARQUET),
        help="Path to OOF parquet for plots",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Build table only; do not generate forecast-band PNGs",
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("build_comparison")

    metrics_df = load_fold_metrics(args.metrics_path)
    table = build_master_comparison_table(metrics_df, models=expected_models())
    csv_path, md_path = save_comparison_table(table)
    log.info("Wrote %s and %s", csv_path, md_path)
    print(f"Comparison table: {csv_path}")
    print(f"Markdown table:   {md_path}")

    folds = default_plot_folds(
        metrics_df,
        auto_hard_fold=args.auto_hard_fold,
    )
    if args.folds != "1,4,8":
        folds = _parse_folds(args.folds)

    oof_path = Path(args.oof_path)
    if args.export_oof:
        oof_path = _export_oof_for_models(
            folds,
            n_splits=args.n_splits,
            existing=oof_path if oof_path.exists() else None,
        )
        print(f"OOF predictions:  {oof_path}")

    if oof_path.exists():
        oof = load_oof_predictions(oof_path)
        cal_table = calibration_table_from_oof(oof)
        cal_path = save_calibration_table(cal_table)
        log.info("Wrote calibration table to %s", cal_path)
        print(f"Calibration table: {cal_path}")
        rel_path = save_reliability_figure(cal_table)
        print(f"Reliability plot:  {rel_path}")

    if args.skip_plots:
        return 0

    if not oof_path.exists():
        log.warning(
            "OOF file missing (%s) — rerun with --export-oof to generate plots",
            oof_path,
        )
        return 0

    oof = load_oof_predictions(oof_path)
    plot_folds = tuple(sorted(set(oof["fold"].astype(int).unique()) & set(folds)))
    if not plot_folds:
        plot_folds = folds

    y = load_hourly_load_series()
    figure_paths = save_forecast_band_figures(y, oof, plot_folds)
    for path in figure_paths:
        print(f"Figure:           {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
