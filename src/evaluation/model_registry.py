"""Model metadata for comparison tables and reporting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelMeta:
    """Display and operational metadata for a scored model."""

    key: str
    display_name: str
    deploy_complexity: str
    run_script: str


MODEL_REGISTRY: dict[str, ModelMeta] = {
    "lightgbm-quantile": ModelMeta(
        key="lightgbm-quantile",
        display_name="LightGBM-quantile",
        deploy_complexity="Low (CPU, single binary)",
        run_script="scripts/run_lgbm_baseline.py",
    ),
    "deepar": ModelMeta(
        key="deepar",
        display_name="DeepAR",
        deploy_complexity="Medium (PyTorch + GluonTS)",
        run_script="scripts/run_deepar.py",
    ),
    "nhits": ModelMeta(
        key="nhits",
        display_name="N-HiTS",
        deploy_complexity="Medium (PyTorch + Darts)",
        run_script="scripts/run_nhits.py",
    ),
    "nbeats-point": ModelMeta(
        key="nbeats-point",
        display_name="N-BEATS (point)",
        deploy_complexity="Medium (PyTorch + Darts; reference only)",
        run_script="scripts/run_nbeats.py",
    ),
}


def expected_models() -> tuple[str, ...]:
    """Return canonical model keys in comparison order."""
    return tuple(MODEL_REGISTRY.keys())


def display_name(model_key: str) -> str:
    """Return human-readable model name for a metrics CSV key."""
    meta = MODEL_REGISTRY.get(model_key)
    if meta is None:
        return model_key
    return meta.display_name


def deploy_complexity(model_key: str) -> str:
    """Return qualitative deployment complexity label."""
    meta = MODEL_REGISTRY.get(model_key)
    if meta is None:
        return "Unknown"
    return meta.deploy_complexity
