"""Unit tests for tuning helpers."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.tuning import (
    TuningBudget,
    load_best_params,
    save_best_config,
    save_tuning_manifest,
)
from models.deepar import deepar_config_from_params
from models.nhits import nhits_config_from_params


def test_save_and_load_best_config(tmp_path: Path) -> None:
    path = tmp_path / "deepar_best.json"
    budget = TuningBudget(wall_clock_sec=900)
    save_best_config(
        path,
        model="deepar",
        best_params={"epochs": 10, "context_length": 336},
        best_value=123.4,
        budget=budget,
        n_trials=5,
        elapsed_sec=800.0,
    )
    loaded = load_best_params(path)
    assert loaded == {"epochs": 10, "context_length": 336}


def test_tuning_manifest_records_gbm_untuned(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    budget = TuningBudget()
    save_tuning_manifest(path, [{"model": "deepar"}], budget=budget)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["budget"]["gbm_tuned"] is False
    assert "GBM baseline" in data["note"]


def test_config_from_params_ignores_unknown_keys() -> None:
    cfg = deepar_config_from_params({"epochs": 12, "bogus": 99})
    assert cfg.epochs == 12
    nh = nhits_config_from_params({"n_epochs": 8, "extra": 1})
    assert nh.n_epochs == 8
