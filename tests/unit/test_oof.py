"""Unit tests for OOF quantile export helpers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

from config import TARGET_COL, VALID_TIME_COL
from evaluation.cv import SeriesFold
from evaluation.oof import (
    OOF_COLUMNS,
    collect_quantile_oof_for_folds,
    merge_oof_by_model,
)


def _mock_split(
    df: pd.DataFrame,
    **kwargs,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, SeriesFold]]:
    del kwargs
    for fold_num in (1, 2, 3):
        train = df.iloc[:10].copy()
        test = df.iloc[10 + fold_num : 10 + fold_num + 2].copy()
        fold = SeriesFold(
            fold=fold_num,
            train_start=0,
            train_end=10,
            test_start=10 + fold_num,
            test_end=10 + fold_num + 2,
        )
        yield train, test, fold


def test_collect_quantile_oof_for_folds_filters_folds() -> None:
    n = 20
    df = pd.DataFrame(
        {
            VALID_TIME_COL: pd.date_range("2024-01-01", periods=n, freq="h"),
            TARGET_COL: np.linspace(1000.0, 1020.0, n),
        }
    )

    def predict_fold(train_df, test_df):
        del train_df
        h = len(test_df)
        base = np.full(h, 1005.0)
        return {0.1: base - 10, 0.5: base, 0.9: base + 10}

    oof = collect_quantile_oof_for_folds(
        model_key="lightgbm-quantile",
        predict_fold=predict_fold,
        df=df,
        folds=[1, 3],
        split_fn=_mock_split,
    )
    assert set(oof["fold"].unique()) == {1, 3}
    assert list(oof.columns) == list(OOF_COLUMNS)
    assert len(oof) == 4


def test_collect_quantile_oof_for_folds_empty_raises() -> None:
    df = pd.DataFrame({VALID_TIME_COL: [pd.Timestamp("2024-01-01")], TARGET_COL: [1.0]})

    def predict_fold(train_df, test_df):
        del train_df, test_df
        return {0.1: np.array([1.0]), 0.5: np.array([1.0]), 0.9: np.array([1.0])}

    with pytest.raises(ValueError, match="no OOF rows collected"):
        collect_quantile_oof_for_folds(
            model_key="deepar",
            predict_fold=predict_fold,
            df=df,
            folds=[9],
            split_fn=_mock_split,
        )


def test_merge_oof_by_model_replaces_same_model() -> None:
    existing = pd.DataFrame({"model": ["a", "b"], "fold": [1, 1], "x": [1, 2]})
    new = pd.DataFrame({"model": ["a"], "fold": [2], "x": [3]})
    merged = merge_oof_by_model(existing, new)
    assert set(merged["model"]) == {"a", "b"}
    assert merged.loc[merged["model"] == "a", "fold"].iloc[0] == 2
