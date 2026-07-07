"""Quantified dispatch/market trade-offs from comparison-table metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import HORIZON_H
from evaluation.comparison import COMPARISON_TABLE_CSV

DEFAULT_IMBALANCE_EUR_PER_MWH = 80.0
DEFAULT_ANNUAL_DL_OPS_EUR = 50_000.0
BASELINE_MODEL_KEY = "lightgbm-quantile"


def implied_mean_load_mw(mae: float, mape_pct: float) -> float:
    """Back-solve typical load level from MAE and MAPE (percent).

    Args:
        mae: Mean absolute error in MW.
        mape_pct: Mean absolute percentage error in percent.

    Returns:
        Implied mean load in MW, or NaN if MAPE is zero.
    """
    if mape_pct == 0:
        return float("nan")
    return float(mae / (mape_pct / 100.0))


def hourly_imbalance_mwh_per_mw_mae_delta(delta_mw: float) -> float:
    """Conservative proxy: 1 MW lower MAE ≈ 1 MWh/h less imbalance exposure."""
    return float(delta_mw)


def daily_eur_benefit(
    delta_mw: float,
    imbalance_eur_per_mwh: float,
    *,
    horizon_h: int = HORIZON_H,
) -> float:
    """Estimate daily € benefit from a day-ahead horizon MAE improvement.

    Uses ``delta_mw × horizon_h × price`` as a simple imbalance-cost proxy.
    """
    return float(delta_mw * horizon_h * imbalance_eur_per_mwh)


def breakeven_mae_delta_mw(
    annual_ops_eur: float,
    imbalance_eur_per_mwh: float,
    *,
    days: int = 365,
    horizon_h: int = HORIZON_H,
) -> float:
    """MAE improvement (MW) required to offset fixed annual DL ops cost.

    Inverts ``daily_eur_benefit`` over ``days`` forecast days per year.
    """
    daily_ops = annual_ops_eur / days
    denom = horizon_h * imbalance_eur_per_mwh
    if denom <= 0:
        return float("nan")
    return float(daily_ops / denom)


def _baseline_row(table_df: pd.DataFrame, baseline_key: str) -> pd.Series | None:
    """Return the baseline model row if present and scored."""
    if "model_key" not in table_df.columns:
        return None
    rows = table_df.loc[table_df["model_key"] == baseline_key]
    if rows.empty:
        return None
    row = rows.iloc[0]
    if pd.isna(row.get("mae")):
        return None
    return row


def build_tradeoff_summary(
    table_df: pd.DataFrame,
    *,
    imbalance_eur_per_mwh: float = DEFAULT_IMBALANCE_EUR_PER_MWH,
    annual_dl_ops_eur: float = DEFAULT_ANNUAL_DL_OPS_EUR,
    baseline_key: str = BASELINE_MODEL_KEY,
    horizon_h: int = HORIZON_H,
) -> dict[str, Any]:
    """Build quantified trade-off facts from a master comparison table.

    Args:
        table_df: Output of ``build_master_comparison_table``.
        imbalance_eur_per_mwh: Illustrative imbalance/regulation €/MWh.
        annual_dl_ops_eur: Illustrative incremental DL MLOps €/year.
        baseline_key: Reference model key for breakeven comparisons.
        horizon_h: Day-ahead forecast horizon in hours.

    Returns:
        Dict of numeric values and markdown-ready strings.
    """
    baseline = _baseline_row(table_df, baseline_key)
    if baseline is None:
        return {
            "baseline_scored": False,
            "message": "Baseline model metrics missing — run run_lgbm_baseline.py first.",
        }

    mae = float(baseline["mae"])
    mape = float(baseline["mape"])
    crps = float(baseline["crps"]) if pd.notna(baseline.get("crps")) else float("nan")
    pi_cov = (
        float(baseline["pi_coverage"])
        if pd.notna(baseline.get("pi_coverage"))
        else float("nan")
    )
    train_total = float(baseline["train_time_sec_total"])
    mean_load = implied_mean_load_mw(mae, mape)
    breakeven = breakeven_mae_delta_mw(
        annual_dl_ops_eur,
        imbalance_eur_per_mwh,
        horizon_h=horizon_h,
    )
    breakeven_daily = daily_eur_benefit(
        breakeven,
        imbalance_eur_per_mwh,
        horizon_h=horizon_h,
    )
    mae_eur_per_day = daily_eur_benefit(
        mae,
        imbalance_eur_per_mwh,
        horizon_h=horizon_h,
    )

    challengers: list[dict[str, Any]] = []
    for _, row in table_df.iterrows():
        key = str(row.get("model_key", ""))
        if key == baseline_key or pd.isna(row.get("mae")):
            continue
        chall_mae = float(row["mae"])
        delta = mae - chall_mae
        challengers.append(
            {
                "model_key": key,
                "model": str(row.get("model", key)),
                "mae": chall_mae,
                "mae_delta_vs_baseline_mw": delta,
                "beats_breakeven": delta >= breakeven,
                "daily_eur_benefit_vs_baseline": daily_eur_benefit(
                    max(delta, 0.0),
                    imbalance_eur_per_mwh,
                    horizon_h=horizon_h,
                ),
            }
        )

    return {
        "baseline_scored": True,
        "baseline_model": str(baseline.get("model", baseline_key)),
        "mae_mw": mae,
        "mape_pct": mape,
        "crps": crps,
        "pi_coverage": pi_cov,
        "pi_coverage_pct": pi_cov * 100.0 if np.isfinite(pi_cov) else float("nan"),
        "implied_mean_load_mw": mean_load,
        "train_time_sec_total": train_total,
        "imbalance_eur_per_mwh": imbalance_eur_per_mwh,
        "annual_dl_ops_eur": annual_dl_ops_eur,
        "horizon_h": horizon_h,
        "breakeven_mae_delta_mw": breakeven,
        "breakeven_daily_eur": breakeven_daily,
        "baseline_mae_cost_proxy_eur_per_day": mae_eur_per_day,
        "challengers": challengers,
        "markdown_bullets": format_tradeoff_markdown(
            {
                "baseline_scored": True,
                "baseline_model": str(baseline.get("model", baseline_key)),
                "mae_mw": mae,
                "mape_pct": mape,
                "crps": crps,
                "pi_coverage_pct": pi_cov * 100.0,
                "implied_mean_load_mw": mean_load,
                "train_time_sec_total": train_total,
                "imbalance_eur_per_mwh": imbalance_eur_per_mwh,
                "annual_dl_ops_eur": annual_dl_ops_eur,
                "horizon_h": horizon_h,
                "breakeven_mae_delta_mw": breakeven,
                "breakeven_daily_eur": breakeven_daily,
                "baseline_mae_cost_proxy_eur_per_day": mae_eur_per_day,
                "challengers": challengers,
            }
        ),
    }


def format_tradeoff_markdown(summary: dict[str, Any]) -> str:
    """Format trade-off summary as markdown bullet list."""
    if not summary.get("baseline_scored"):
        return f"- {summary.get('message', 'No baseline metrics available.')}"

    mape_line = (
        f"({summary['mape_pct']:.1f}% MAPE -> implied mean load "
        f"**{summary['implied_mean_load_mw']:.0f} MW**)"
    )
    breakeven_line = (
        f"**>= {summary['breakeven_mae_delta_mw']:.1f} MW** (~**EUR "
        f"{summary['breakeven_daily_eur']:,.0f}/day** at {summary['horizon_h']} h horizon)"
    )
    proxy_line = (
        f"**EUR {summary['baseline_mae_cost_proxy_eur_per_day']:,.0f}/day** "
        "exposure at stated price"
    )
    lines = [
        f"- **Baseline ({summary['baseline_model']})**: MAE **{summary['mae_mw']:.0f} MW** "
        f"{mape_line}",
        f"- **CRPS**: {summary['crps']:.0f} | **PI coverage (P10-P90)**: "
        f"{summary['pi_coverage_pct']:.1f}% (nominal target 80%)",
        f"- **Training (8 folds)**: {summary['train_time_sec_total']:.1f} s CPU",
        f"- **Assumptions**: EUR {summary['imbalance_eur_per_mwh']:.0f}/MWh imbalance proxy; "
        f"EUR {summary['annual_dl_ops_eur']:,.0f}/yr incremental DL ops",
        f"- **Breakeven MAE uplift**: DL must beat baseline by {breakeven_line} "
        "to cover ops cost",
        f"- **Baseline error cost proxy**: MAE {summary['mae_mw']:.0f} MW ~ "
        f"{proxy_line} (not net market charge)",
    ]
    for ch in summary.get("challengers", []):
        if ch["mae_delta_vs_baseline_mw"] > 0:
            status = "beats breakeven" if ch["beats_breakeven"] else "below breakeven"
            lines.append(
                f"- **{ch['model']}**: MAE {ch['mae']:.0f} MW "
                f"(**-{ch['mae_delta_vs_baseline_mw']:.0f} MW** vs baseline, "
                f"~EUR {ch['daily_eur_benefit_vs_baseline']:,.0f}/day benefit) -- {status}"
            )
        else:
            lines.append(
                f"- **{ch['model']}**: MAE {ch['mae']:.0f} MW "
                f"(**+{abs(ch['mae_delta_vs_baseline_mw']):.0f} MW** vs baseline -- worse)"
            )
    if not summary.get("challengers"):
        lines.append(
            "- **DL challengers**: not yet scored — run `run_deepar.py`, `run_nhits.py`, "
            "`run_nbeats.py`, then `build_comparison.py`"
        )
    return "\n".join(lines)


def load_comparison_table(path: Path | str | None = None) -> pd.DataFrame:
    """Load master comparison table CSV."""
    csv_path = Path(path or COMPARISON_TABLE_CSV)
    if not csv_path.exists():
        msg = f"comparison table not found: {csv_path}"
        raise FileNotFoundError(msg)
    return pd.read_csv(csv_path)
