"""Fast comparison pipeline: tune DL models, CV with inline OOF, build tables/figures.

Skips the slow ``build_comparison --export-oof`` retrain pass by collecting OOF
predictions during the 8-fold CV runs (zero extra training).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_python_version import main as check_python_version  # noqa: E402

if check_python_version() != 0:
    raise SystemExit(1)

from config import (  # noqa: E402
    DEEPAR_BEST_JSON,
    METRICS_CSV,
    N_SPLITS,
    NHITS_BEST_JSON,
    TUNING_MANIFEST_JSON,
    TUNING_WALL_CLOCK_SEC,
)
from evaluation.comparison import OOF_PREDICTIONS_PARQUET  # noqa: E402
from evaluation.tuning import TuningBudget, save_tuning_manifest  # noqa: E402


def _run(cmd: list[str], *, verbose: bool) -> None:
    """Run a subprocess and stream output when verbose."""
    if verbose:
        print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    """Orchestrate tune → scored CV (with OOF) → comparison artifacts."""
    parser = argparse.ArgumentParser(
        description="Fast path: tune DL, score all models, build table + calibration plots"
    )
    parser.add_argument("--skip-tuning", action="store_true", help="Use existing tuning JSON")
    parser.add_argument("--skip-nbeats", action="store_true", help="Omit N-BEATS point reference")
    parser.add_argument("--skip-plots", action="store_true", help="Table + calibration only")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--budget-sec", type=int, default=TUNING_WALL_CLOCK_SEC)
    parser.add_argument("--metrics-path", type=str, default=str(METRICS_CSV))
    parser.add_argument(
        "--plot-folds",
        type=str,
        default="1,4,8",
        help="Folds for forecast-band PNGs (OOF collected on all folds during CV)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    py = sys.executable
    vflag = ["-v"] if args.verbose else []
    budget = TuningBudget(wall_clock_sec=args.budget_sec)
    manifest_entries: list[dict] = []

    # Fresh metrics + OOF for this run
    metrics_path = Path(args.metrics_path)
    if metrics_path.exists():
        metrics_path.unlink()
    oof_path = Path(OOF_PREDICTIONS_PARQUET)
    if oof_path.exists():
        oof_path.unlink()

    if not args.skip_tuning:
        _run(
            [py, "scripts/tune_deepar.py", "--budget-sec", str(args.budget_sec), *vflag],
            verbose=args.verbose,
        )
        _run(
            [py, "scripts/tune_nhits.py", "--budget-sec", str(args.budget_sec), *vflag],
            verbose=args.verbose,
        )
        manifest_entries.extend(
            [
                {"model": "deepar", "config": str(DEEPAR_BEST_JSON)},
                {"model": "nhits", "config": str(NHITS_BEST_JSON)},
            ]
        )
        save_tuning_manifest(TUNING_MANIFEST_JSON, manifest_entries, budget=budget)

    common = [
        "--n-splits",
        str(args.n_splits),
        "--metrics-path",
        str(metrics_path),
        "--collect-oof",
        *vflag,
    ]

    _run([py, "scripts/run_lgbm_baseline.py", *common], verbose=args.verbose)

    deepar_cfg = ["--config-path", str(DEEPAR_BEST_JSON)] if DEEPAR_BEST_JSON.exists() else []
    _run([py, "scripts/run_deepar.py", *common, *deepar_cfg], verbose=args.verbose)

    nhits_cfg = ["--config-path", str(NHITS_BEST_JSON)] if NHITS_BEST_JSON.exists() else []
    _run([py, "scripts/run_nhits.py", *common, *nhits_cfg], verbose=args.verbose)

    if not args.skip_nbeats:
        _run([py, "scripts/run_nbeats.py", *common], verbose=args.verbose)

    build_cmd = [
        py,
        "scripts/build_comparison.py",
        "--metrics-path",
        str(metrics_path),
        "--folds",
        args.plot_folds,
        *vflag,
    ]
    if args.skip_plots:
        build_cmd.append("--skip-plots")
    _run(build_cmd, verbose=args.verbose)

    _run([py, "scripts/print_tradeoff.py"], verbose=args.verbose)

    print("Fast path complete.")
    print(f"  metrics:     {metrics_path}")
    print(f"  OOF:         {oof_path}")
    print("  comparison:  results/comparison_table.csv")
    print("  calibration: results/calibration_table.csv")
    if not args.skip_plots:
        print("  figures:     results/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
