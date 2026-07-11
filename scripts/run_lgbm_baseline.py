"""Run LightGBM-quantile rolling-origin CV baseline on DE_LU load."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import METRICS_CSV, N_SPLITS  # noqa: E402
from evaluation import evaluate_quantile_origin_cv  # noqa: E402
from evaluation.oof import merge_cv_oof_into_parquet  # noqa: E402
from features import build_load_modeling_table  # noqa: E402
from models import make_quantile_predict_fold  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run Week 3 LightGBM-quantile baseline and write results/metrics.csv."""
    parser = argparse.ArgumentParser(
        description="LightGBM-quantile baseline on DE_LU load → results/metrics.csv"
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--metrics-path", type=str, default=str(METRICS_CSV))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument(
        "--cat-encoding",
        choices=["none", "target"],
        default="target",
        help="Encoding for hour_season (default: target, Week 3 setup)",
    )
    parser.add_argument(
        "--no-monotonic",
        action="store_true",
        help="Disable P10<=P50<=P90 post-processing",
    )
    parser.add_argument(
        "--collect-oof",
        action="store_true",
        help="Save OOF predictions during CV (no extra training)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    model_df, feature_cols = build_load_modeling_table()
    model_params = {"n_estimators": args.n_estimators, "verbosity": -1}
    predict_fold = make_quantile_predict_fold(
        feature_cols,
        model_params=model_params,
        cat_encoding=args.cat_encoding,
        enforce_monotonic=not args.no_monotonic,
    )
    result = evaluate_quantile_origin_cv(
        model_df,
        feature_cols,
        predict_fold,
        n_splits=args.n_splits,
        metrics_path=args.metrics_path,
        model="lightgbm-quantile",
        collect_oof=args.collect_oof,
    )
    if args.collect_oof and result.oof_predictions is not None and not result.oof_predictions.empty:
        merge_cv_oof_into_parquet(result.oof_predictions, model_key="lightgbm-quantile")
    print(f"Wrote {args.metrics_path} ({len(result.fold_metrics)} folds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
