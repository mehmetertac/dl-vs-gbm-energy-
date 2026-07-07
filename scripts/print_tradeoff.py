"""Print markdown trade-off bullets from comparison_table.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.tradeoff import (  # noqa: E402
    DEFAULT_ANNUAL_DL_OPS_EUR,
    DEFAULT_IMBALANCE_EUR_PER_MWH,
    build_tradeoff_summary,
    load_comparison_table,
)


def main(argv: list[str] | None = None) -> int:
    """Load comparison table and print markdown-ready trade-off bullets."""
    parser = argparse.ArgumentParser(description="Print dispatch trade-off markdown bullets")
    parser.add_argument(
        "--comparison-path",
        type=str,
        default=str(ROOT / "results" / "comparison_table.csv"),
    )
    parser.add_argument(
        "--imbalance-eur",
        type=float,
        default=DEFAULT_IMBALANCE_EUR_PER_MWH,
        help="Illustrative imbalance €/MWh proxy",
    )
    parser.add_argument(
        "--annual-ops-eur",
        type=float,
        default=DEFAULT_ANNUAL_DL_OPS_EUR,
        help="Illustrative incremental DL MLOps €/year",
    )
    args = parser.parse_args(argv)

    table = load_comparison_table(args.comparison_path)
    summary = build_tradeoff_summary(
        table,
        imbalance_eur_per_mwh=args.imbalance_eur,
        annual_dl_ops_eur=args.annual_ops_eur,
    )
    print(summary["markdown_bullets"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
