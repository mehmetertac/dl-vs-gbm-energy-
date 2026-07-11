"""Run Darts N-BEATS (point reference) rolling-origin CV on DE_LU load."""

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

from config import METRICS_CSV, N_SPLITS, NBEATS_EPOCHS  # noqa: E402
from evaluation import evaluate_series_quantile_origin_cv  # noqa: E402
from evaluation.comparison import OOF_PREDICTIONS_PARQUET  # noqa: E402
from evaluation.oof import merge_cv_oof_into_parquet  # noqa: E402
from features import build_load_series_frame, covariate_feature_columns  # noqa: E402
from models.nbeats import NBEATSConfig, make_nbeats_predict_fold, nbeats_tuning_note  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Train N-BEATS on rolling-origin folds and append results to metrics.csv."""
    parser = argparse.ArgumentParser(
        description="Darts N-BEATS point reference → append results/metrics.csv"
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--metrics-path", type=str, default=str(METRICS_CSV))
    parser.add_argument("--epochs", type=int, default=NBEATS_EPOCHS)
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
    log = logging.getLogger("run_nbeats")

    covariate_cols = covariate_feature_columns()
    series_df = build_load_series_frame()
    config = NBEATSConfig(n_epochs=args.epochs)
    predict_fold = make_nbeats_predict_fold(covariate_cols, config=config)

    log.info("N-BEATS covariates: %s", covariate_cols)
    log.info("Tuning note: %s", nbeats_tuning_note())

    result = evaluate_series_quantile_origin_cv(
        series_df,
        covariate_cols,
        predict_fold,
        n_splits=args.n_splits,
        metrics_path=args.metrics_path,
        model="nbeats-point",
        expanding_train=not args.sliding_train,
        append=True,
        collect_oof=args.collect_oof,
    )
    if args.collect_oof and result.oof_predictions is not None and not result.oof_predictions.empty:
        merge_cv_oof_into_parquet(result.oof_predictions, model_key="nbeats-point")
        log.info("Appended N-BEATS OOF to %s", OOF_PREDICTIONS_PARQUET)

    mean_row = result.fold_metrics.select_dtypes(include="number").mean(numeric_only=True)
    print(f"Wrote {args.metrics_path} ({len(result.fold_metrics)} N-BEATS folds)")
    print(
        f"Mean MAE={mean_row.get('mae', float('nan')):.1f} MW | "
        f"CRPS={mean_row.get('crps', float('nan')):.1f} | "
        f"PI coverage={mean_row.get('pi_coverage', float('nan')):.1%}"
    )
    print(f"Note: {nbeats_tuning_note()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
