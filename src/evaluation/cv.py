"""Rolling-origin cross-validation aligned with Week 1 backtest geometry."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEEPAR_MIN_TRAIN_H,
    HORIZON_H,
    METRICS_CSV,
    N_SPLITS,
    QUANTILES,
    STEP_H,
    TARGET_COL,
    VALID_TIME_COL,
    WINDOW_SIZE_H,
)
from evaluation.metrics import (
    append_metrics_table,
    evaluate_quantile_forecast,
    log_fold_metrics,
    save_metrics_table,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeriesFold:
    """One rolling-origin fold using integer positions (Week 1 geometry)."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    @property
    def n_train(self) -> int:
        return self.train_end - self.train_start

    @property
    def n_test(self) -> int:
        return self.test_end - self.test_start


@dataclass
class RollingOriginCVResult:
    """Aggregated rolling-origin CV outputs."""

    fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame | None = None


def week1_rolling_origin_slices(
    n: int,
    *,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
) -> list[tuple[slice, slice]]:
    """Return train/test iloc slices matching ``utils.rolling_origin_eval``."""
    slices: list[tuple[slice, slice]] = []
    for _k in range(n_splits):
        test_end = n - _k * step
        test_start = test_end - h
        train_end = test_start
        train_start = train_end - window_size
        if train_start < 0 or train_end <= 0:
            msg = (
                f"not enough history for fold: train_start={train_start}, "
                f"train_end={train_end}, n={n}"
            )
            raise ValueError(msg)
        slices.append((slice(train_start, train_end), slice(test_start, test_end)))
    return slices


def week1_rolling_origin_folds(
    n: int,
    *,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
) -> list[SeriesFold]:
    """Build :class:`SeriesFold` objects for Week 1 rolling-origin geometry."""
    folds: list[SeriesFold] = []
    for k, (train_sl, test_sl) in enumerate(
        week1_rolling_origin_slices(
            n, h=h, n_splits=n_splits, step=step, window_size=window_size
        )
    ):
        folds.append(
            SeriesFold(
                fold=k + 1,
                train_start=train_sl.start or 0,
                train_end=train_sl.stop,
                test_start=test_sl.start or 0,
                test_end=test_sl.stop,
            )
        )
    return folds


def split_modeling_frame_week1(
    df: pd.DataFrame,
    *,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
    time_col: str = VALID_TIME_COL,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, SeriesFold]]:
    """Yield ``(train_df, test_df, fold)`` using Week 1 index geometry."""
    work = df.sort_values(time_col).reset_index(drop=True)
    for fold in week1_rolling_origin_folds(
        len(work), h=h, n_splits=n_splits, step=step, window_size=window_size
    ):
        train = work.iloc[fold.train_start : fold.train_end]
        test = work.iloc[fold.test_start : fold.test_end]
        if train.empty or test.empty:
            continue
        yield train, test, fold


def split_series_frame_week1(
    df: pd.DataFrame,
    *,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
    time_col: str = VALID_TIME_COL,
    expanding_train: bool = True,
    min_train_h: int = DEEPAR_MIN_TRAIN_H,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, SeriesFold]]:
    """Yield ``(train_df, test_df, fold)`` for series models (optional expanding train).

    When ``expanding_train`` is True, each fold trains on all history before the test
    cut (principled DL deviation documented in README). Test windows match Week 1 geometry.
    """
    work = df.sort_values(time_col).reset_index(drop=True)
    for fold in week1_rolling_origin_folds(
        len(work), h=h, n_splits=n_splits, step=step, window_size=window_size
    ):
        test = work.iloc[fold.test_start : fold.test_end]
        if expanding_train:
            train_end = fold.test_start
            train_start = 0
            if train_end - train_start < min_train_h:
                continue
        else:
            train_start = fold.train_start
            train_end = fold.train_end
        train = work.iloc[train_start:train_end]
        if train.empty or test.empty:
            continue
        yield train, test, fold


FoldEvaluator = Callable[[pd.DataFrame, pd.DataFrame, SeriesFold], dict[str, float]]
PredictFold = Callable[[pd.DataFrame, pd.DataFrame], dict[float, np.ndarray]]


def run_week1_rolling_origin_cv(
    df: pd.DataFrame,
    evaluate_fold: FoldEvaluator,
    *,
    time_col: str = VALID_TIME_COL,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
    collect_oof: Callable[[pd.DataFrame, pd.DataFrame, SeriesFold], pd.DataFrame] | None = None,
    log_folds: bool = True,
) -> RollingOriginCVResult:
    """Run rolling-origin CV with Week 1 split geometry."""
    fold_rows: list[dict[str, float | int | str]] = []
    oof_parts: list[pd.DataFrame] = []

    for train_df, test_df, fold in split_modeling_frame_week1(
        df,
        h=h,
        n_splits=n_splits,
        step=step,
        window_size=window_size,
        time_col=time_col,
    ):
        metrics = evaluate_fold(train_df, test_df, fold)
        row: dict[str, float | int | str] = {
            "fold": fold.fold,
            "n_train": fold.n_train,
            "n_test": fold.n_test,
        }
        row.update({k: float(v) for k, v in metrics.items()})
        fold_rows.append(row)
        if log_folds:
            log_fold_metrics(fold.fold, metrics, log=logger)
        if collect_oof is not None:
            oof_parts.append(collect_oof(train_df, test_df, fold))

    if not fold_rows:
        msg = "no fold metrics produced — check dataframe length and split config"
        raise ValueError(msg)

    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else None
    return RollingOriginCVResult(fold_metrics=pd.DataFrame(fold_rows), oof_predictions=oof)


def evaluate_quantile_origin_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    predict_fold: PredictFold,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
    metrics_path: Path | str | None = METRICS_CSV,
    model: str = "lightgbm-quantile",
    timed: bool = True,
    collect_oof: bool = False,
) -> RollingOriginCVResult:
    """Rolling-origin quantile CV with Week 1 geometry and shared metrics harness."""
    cols = list(feature_cols)

    def evaluate_fold(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        fold: SeriesFold,
    ) -> dict[str, float]:
        tr = train_df.dropna(subset=[*cols, target_col])
        te = test_df.dropna(subset=[*cols, target_col])
        if tr.empty or te.empty:
            return {"n_test": 0.0}
        t0 = time.perf_counter()
        preds = predict_fold(tr, te)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_quantile_forecast(te[target_col], preds, quantiles=quantiles)
        if timed:
            metrics["train_time_sec"] = elapsed
        return metrics

    oof_collector = None
    if collect_oof:

        def oof_collector(
            train_df: pd.DataFrame,
            test_df: pd.DataFrame,
            fold: SeriesFold,
        ) -> pd.DataFrame:
            tr = train_df.dropna(subset=[*cols, target_col])
            te = test_df.dropna(subset=[*cols, target_col])
            if tr.empty or te.empty:
                return pd.DataFrame()
            preds = predict_fold(tr, te)
            out = te[[time_col, target_col]].copy()
            for q, arr in preds.items():
                out[f"pred_q{int(q * 100):02d}"] = np.asarray(arr, dtype=float)
            out["fold"] = fold.fold
            return out

    result = run_week1_rolling_origin_cv(
        df,
        evaluate_fold,
        time_col=time_col,
        h=h,
        n_splits=n_splits,
        step=step,
        window_size=window_size,
        collect_oof=oof_collector,
        log_folds=True,
    )
    if metrics_path is not None:
        out = result.fold_metrics.copy()
        out.insert(0, "model", model)
        save_metrics_table(out, metrics_path, model=model)
    return result


def evaluate_series_quantile_origin_cv(
    df: pd.DataFrame,
    covariate_cols: Sequence[str],
    predict_fold: PredictFold,
    *,
    target_col: str = TARGET_COL,
    time_col: str = VALID_TIME_COL,
    quantiles: Sequence[float] = QUANTILES,
    h: int = HORIZON_H,
    n_splits: int = N_SPLITS,
    step: int = STEP_H,
    window_size: int = WINDOW_SIZE_H,
    expanding_train: bool = True,
    min_train_h: int = DEEPAR_MIN_TRAIN_H,
    metrics_path: Path | str | None = METRICS_CSV,
    model: str = "deepar",
    timed: bool = True,
    append: bool = True,
    collect_oof: bool = False,
) -> RollingOriginCVResult:
    """Rolling-origin quantile CV for series models with expanding train windows."""
    cols = list(covariate_cols)
    fold_rows: list[dict[str, float | int | str]] = []
    oof_parts: list[pd.DataFrame] = []

    for train_df, test_df, fold in split_series_frame_week1(
        df,
        h=h,
        n_splits=n_splits,
        step=step,
        window_size=window_size,
        time_col=time_col,
        expanding_train=expanding_train,
        min_train_h=min_train_h,
    ):
        tr = train_df.dropna(subset=[*cols, target_col])
        te = test_df.dropna(subset=[*cols, target_col])
        if tr.empty or te.empty:
            continue
        t0 = time.perf_counter()
        preds = predict_fold(tr, te)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_quantile_forecast(te[target_col], preds, quantiles=quantiles)
        if timed:
            metrics["train_time_sec"] = elapsed
        row: dict[str, float | int | str] = {
            "fold": fold.fold,
            "n_train": len(tr),
            "n_test": fold.n_test,
        }
        row.update({k: float(v) for k, v in metrics.items()})
        fold_rows.append(row)
        log_fold_metrics(fold.fold, metrics, log=logger)
        if collect_oof:
            out = te[[time_col, target_col]].copy()
            for q, arr in preds.items():
                out[f"pred_q{int(q * 100):02d}"] = np.asarray(arr, dtype=float)
            out["fold"] = fold.fold
            oof_parts.append(out)

    if not fold_rows:
        msg = "no fold metrics produced — check series length and min_train_h"
        raise ValueError(msg)

    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else None
    result = RollingOriginCVResult(
        fold_metrics=pd.DataFrame(fold_rows),
        oof_predictions=oof,
    )
    if metrics_path is not None:
        out = result.fold_metrics.copy()
        out.insert(0, "model", model)
        if append:
            append_metrics_table(out, metrics_path, model=model)
        else:
            save_metrics_table(out, metrics_path, model=model)
    return result
