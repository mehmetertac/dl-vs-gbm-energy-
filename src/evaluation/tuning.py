"""Equal-effort hyperparameter search for DL probabilistic models."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    QUANTILES,
    RANDOM_SEED,
    TARGET_COL,
    TUNING_FOLDS,
    TUNING_OBJECTIVE,
    TUNING_WALL_CLOCK_SEC,
    VALID_TIME_COL,
)
from evaluation.cv import PredictFold, split_series_frame_week1
from evaluation.metrics import crps_from_quantiles


@dataclass(frozen=True)
class TuningBudget:
    """Documented fair-fight tuning budget."""

    wall_clock_sec: int = TUNING_WALL_CLOCK_SEC
    tuning_folds: tuple[int, ...] = TUNING_FOLDS
    objective: str = TUNING_OBJECTIVE
    seed: int = RANDOM_SEED
    gbm_tuned: bool = False


def mean_crps_on_folds(
    df: pd.DataFrame,
    covariate_cols: Sequence[str],
    predict_fold: PredictFold,
    folds: Sequence[int],
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    expanding_train: bool = True,
    min_train_h: int | None = None,
) -> float:
    """Evaluate mean CRPS on a subset of rolling-origin folds."""
    from config import DEEPAR_MIN_TRAIN_H

    cols = list(covariate_cols)
    wanted = {int(f) for f in folds}
    scores: list[float] = []
    kwargs: dict[str, Any] = {
        "expanding_train": expanding_train,
        "min_train_h": min_train_h if min_train_h is not None else DEEPAR_MIN_TRAIN_H,
    }

    for train_df, test_df, fold in split_series_frame_week1(df, **kwargs):
        if fold.fold not in wanted:
            continue
        tr = train_df.dropna(subset=[*cols, target_col])
        te = test_df.dropna(subset=[*cols, target_col])
        if tr.empty or te.empty:
            continue
        preds = predict_fold(tr, te)
        scores.append(
            crps_from_quantiles(te[target_col], preds, quantiles=quantiles)
        )

    if not scores:
        msg = f"no CRPS scores for folds={sorted(wanted)}"
        raise ValueError(msg)
    return float(np.mean(scores))


def save_best_config(
    path: Path | str,
    *,
    model: str,
    best_params: dict[str, Any],
    best_value: float,
    budget: TuningBudget,
    n_trials: int,
    elapsed_sec: float,
) -> Path:
    """Persist best hyperparameters and tuning metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "objective": budget.objective,
        "best_value": best_value,
        "best_params": best_params,
        "budget": asdict(budget),
        "n_trials": n_trials,
        "elapsed_sec": elapsed_sec,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def save_tuning_manifest(
    path: Path | str,
    entries: Sequence[dict[str, Any]],
    *,
    budget: TuningBudget,
) -> Path:
    """Write combined tuning honesty record for all DL models."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "budget": asdict(budget),
        "note": (
            "GBM baseline uses published defaults (no tuning budget). "
            "DL models share identical wall-clock caps and CRPS objective."
        ),
        "models": list(entries),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_best_params(path: Path | str | None) -> dict[str, Any] | None:
    """Load ``best_params`` from a tuning JSON artifact."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    params = data.get("best_params")
    return dict(params) if params else None


def run_optuna_study(
    objective_fn: Callable[[Any], float],
    *,
    budget: TuningBudget,
    study_name: str,
) -> tuple[dict[str, Any], float, int, float]:
    """Run an Optuna study with wall-clock timeout.

    Returns:
        ``(best_params, best_value, n_trials, elapsed_sec)``
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=budget.seed)
    study = optuna.create_study(direction="minimize", study_name=study_name, sampler=sampler)
    t0 = time.perf_counter()
    study.optimize(objective_fn, timeout=budget.wall_clock_sec, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    if study.best_trial is None:
        msg = f"no completed trials for study={study_name}"
        raise RuntimeError(msg)
    return (
        dict(study.best_params),
        float(study.best_value),
        len(study.trials),
        elapsed,
    )
