"""Run GluonTS DeepAR rolling-origin CV on DE_LU load."""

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
from evaluation import evaluate_series_quantile_origin_cv  # noqa: E402
from evaluation.comparison import OOF_PREDICTIONS_PARQUET  # noqa: E402
from evaluation.oof import merge_cv_oof_into_parquet  # noqa: E402
from features import build_load_series_frame, covariate_feature_columns  # noqa: E402
from models.deepar import (  # noqa: E402
    DeepARConfig,
    deepar_tuning_note,
    load_deepar_config,
    make_deepar_predict_fold,
)


def main(argv: list[str] | None = None) -> int:
    """Train DeepAR on rolling-origin folds and append results to metrics.csv."""
    parser = argparse.ArgumentParser(
        description="GluonTS DeepAR on DE_LU load → append results/metrics.csv"
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--metrics-path", type=str, default=str(METRICS_CSV))
    parser.add_argument("--context-length", type=int, default=336)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Tuned hyperparameters JSON (overrides CLI defaults when present)",
    )
    parser.add_argument(
        "--collect-oof",
        action="store_true",
        help="Save OOF predictions during CV (no extra training)",
    )
    parser.add_argument(
        "--sliding-train",
        action="store_true",
        help="Use 1440 h sliding train (GBM geometry) instead of expanding history",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("run_deepar")

    covariate_cols = covariate_feature_columns()
    series_df = build_load_series_frame()
    if args.config_path and Path(args.config_path).exists():
        config = load_deepar_config(args.config_path)
        log.info("Using tuned config from %s", args.config_path)
    else:
        config = DeepARConfig(
            context_length=args.context_length,
            epochs=args.epochs,
            num_samples=args.num_samples,
        )
    predict_fold = make_deepar_predict_fold(covariate_cols, config=config)

    log.info("DeepAR covariates: %s", covariate_cols)
    log.info("Tuning note: %s", deepar_tuning_note())

    result = evaluate_series_quantile_origin_cv(
        series_df,
        covariate_cols,
        predict_fold,
        n_splits=args.n_splits,
        metrics_path=args.metrics_path,
        model="deepar",
        expanding_train=not args.sliding_train,
        append=True,
        collect_oof=args.collect_oof,
    )
    if args.collect_oof and result.oof_predictions is not None and not result.oof_predictions.empty:
        merge_cv_oof_into_parquet(result.oof_predictions, model_key="deepar")
        log.info("Appended DeepAR OOF to %s", OOF_PREDICTIONS_PARQUET)
    mean_row = result.fold_metrics.select_dtypes(include="number").mean(numeric_only=True)
    print(f"Wrote {args.metrics_path} ({len(result.fold_metrics)} DeepAR folds)")
    print(
        f"Mean MAE={mean_row.get('mae', float('nan')):.1f} MW | "
        f"CRPS={mean_row.get('crps', float('nan')):.1f} | "
        f"train_time/fold={mean_row.get('train_time_sec', float('nan')):.1f}s"
    )
    print(f"Note: {deepar_tuning_note()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
