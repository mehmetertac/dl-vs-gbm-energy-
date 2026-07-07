"""Unit tests for master comparison table aggregation."""

from __future__ import annotations

import pandas as pd
import pytest

from evaluation.comparison import (
    build_master_comparison_table,
    comparison_table_to_markdown,
    default_plot_folds,
    save_comparison_table,
    select_hard_fold,
)


def _sample_metrics() -> pd.DataFrame:
    rows = []
    for model in ("lightgbm-quantile", "deepar"):
        for fold in range(1, 3):
            rows.append(
                {
                    "model": model,
                    "fold": fold,
                    "mae": 100.0 * fold,
                    "rmse": 200.0,
                    "mape": 1.5,
                    "pinball_q10": 50.0,
                    "pinball_q50": 80.0,
                    "pinball_q90": 60.0,
                    "pi_coverage": 0.75,
                    "crps": 90.0,
                    "train_time_sec": 2.0,
                }
            )
    return pd.DataFrame(rows)


def test_build_master_comparison_table_aggregates_means_and_train_time() -> None:
    table = build_master_comparison_table(_sample_metrics(), models=["lightgbm-quantile", "deepar"])
    assert len(table) == 2
    lgbm = table.loc[table["model_key"] == "lightgbm-quantile"].iloc[0]
    assert lgbm["mae"] == pytest.approx(150.0)
    assert lgbm["pinball_q50"] == pytest.approx(80.0)
    assert lgbm["train_time_sec_total"] == pytest.approx(4.0)
    assert lgbm["train_time_sec_mean"] == pytest.approx(2.0)
    assert "Low" in str(lgbm["deploy_complexity"])


def test_build_master_comparison_table_missing_model_gets_nan() -> None:
    table = build_master_comparison_table(
        _sample_metrics(),
        models=["lightgbm-quantile", "nhits"],
    )
    nhits = table.loc[table["model_key"] == "nhits"].iloc[0]
    assert pd.isna(nhits["mae"])
    assert "Darts" in str(nhits["deploy_complexity"])


def test_select_hard_fold_uses_max_mae() -> None:
    df = _sample_metrics()
    assert select_hard_fold(df, model="lightgbm-quantile") == 2


def test_default_plot_folds_auto_hard_replaces_mid_fold() -> None:
    df = _sample_metrics()
    folds = default_plot_folds(df, auto_hard_fold=True)
    assert 1 in folds
    assert 8 in folds
    assert 2 in folds


def test_save_comparison_table_writes_csv_and_md(tmp_path) -> None:
    table = build_master_comparison_table(_sample_metrics(), models=["deepar"])
    csv_path, md_path = save_comparison_table(table, tmp_path)
    assert csv_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "DeepAR" in md_text
    assert comparison_table_to_markdown(table)
