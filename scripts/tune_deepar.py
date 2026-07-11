"""Optuna tuning for DeepAR (CRPS objective, equal wall-clock budget)."""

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

from config import DEEPAR_BEST_JSON, TUNING_WALL_CLOCK_SEC  # noqa: E402
from evaluation.tuning import (  # noqa: E402
    TuningBudget,
    mean_crps_on_folds,
    run_optuna_study,
    save_best_config,
)
from features import build_load_series_frame, covariate_feature_columns  # noqa: E402
from models.deepar import DeepARConfig, make_deepar_predict_fold  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Tune DeepAR hyperparameters minimizing mean CRPS on folds 1, 4, 8."""
    parser = argparse.ArgumentParser(description="Tune DeepAR → results/tuning/deepar_best.json")
    parser.add_argument("--budget-sec", type=int, default=TUNING_WALL_CLOCK_SEC)
    parser.add_argument("--out-path", type=str, default=str(DEEPAR_BEST_JSON))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("tune_deepar")

    budget = TuningBudget(wall_clock_sec=args.budget_sec)
    covariate_cols = covariate_feature_columns()
    series_df = build_load_series_frame()

    def objective(trial) -> float:
        cfg = DeepARConfig(
            context_length=trial.suggest_int("context_length", 168, 504, step=24),
            epochs=trial.suggest_int("epochs", 5, 20),
            hidden_size=trial.suggest_categorical("hidden_size", [32, 40, 64]),
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
        )
        predict_fold = make_deepar_predict_fold(covariate_cols, config=cfg)
        return mean_crps_on_folds(
            series_df,
            covariate_cols,
            predict_fold,
            budget.tuning_folds,
        )

    log.info(
        "DeepAR tuning: objective=%s folds=%s budget=%ds",
        budget.objective,
        budget.tuning_folds,
        budget.wall_clock_sec,
    )
    best_params, best_value, n_trials, elapsed = run_optuna_study(
        objective,
        budget=budget,
        study_name="deepar_crps",
    )
    out = save_best_config(
        args.out_path,
        model="deepar",
        best_params=best_params,
        best_value=best_value,
        budget=budget,
        n_trials=n_trials,
        elapsed_sec=elapsed,
    )
    print(f"Wrote {out} | best CRPS={best_value:.1f} | trials={n_trials} | {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
