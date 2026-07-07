"""Unit tests for dispatch trade-off calculations."""

from __future__ import annotations

import pandas as pd
import pytest

from evaluation.tradeoff import (
    breakeven_mae_delta_mw,
    build_tradeoff_summary,
    daily_eur_benefit,
    implied_mean_load_mw,
)


def test_implied_mean_load_from_gbm_metrics() -> None:
    load = implied_mean_load_mw(968.718257, 1.884383)
    assert load == pytest.approx(51_406, rel=0.01)


def test_breakeven_mae_delta_decreases_with_higher_price() -> None:
    low = breakeven_mae_delta_mw(50_000, imbalance_eur_per_mwh=40)
    high = breakeven_mae_delta_mw(50_000, imbalance_eur_per_mwh=120)
    assert high < low


def test_daily_eur_benefit_scales_linearly() -> None:
    assert daily_eur_benefit(10.0, 80.0) == pytest.approx(10.0 * 24 * 80)


def test_build_tradeoff_summary_includes_breakeven() -> None:
    table = pd.read_csv("results/comparison_table.csv")
    summary = build_tradeoff_summary(table)
    assert summary["baseline_scored"] is True
    assert summary["breakeven_mae_delta_mw"] > 0
    assert "markdown_bullets" in summary
    assert "Breakeven MAE uplift" in summary["markdown_bullets"]


def test_build_tradeoff_summary_missing_baseline() -> None:
    table = pd.DataFrame({"model_key": ["deepar"], "mae": [900.0]})
    summary = build_tradeoff_summary(table)
    assert summary["baseline_scored"] is False
