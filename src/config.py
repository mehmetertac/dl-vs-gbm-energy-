"""Project configuration: paths, quantiles, and backtest geometry."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_CSV = RESULTS_DIR / "metrics.csv"
TUNING_DIR = RESULTS_DIR / "tuning"
DEEPAR_BEST_JSON = TUNING_DIR / "deepar_best.json"
NHITS_BEST_JSON = TUNING_DIR / "nhits_best.json"
TUNING_MANIFEST_JSON = TUNING_DIR / "budget_manifest.json"

# Fair-fight DL tuning defaults (equal wall-clock per model)
TUNING_WALL_CLOCK_SEC = 900  # 15 minutes
TUNING_FOLDS: tuple[int, ...] = (1, 4, 8)
TUNING_OBJECTIVE = "crps"

HOUR_SEASON_COL = "hour_season"
DEFAULT_TARGET_ENCODING_SMOOTHING = 10.0

QUANTILES = [0.1, 0.5, 0.9]
QUANTILE_LABELS = {0.1: "P10", 0.5: "P50", 0.9: "P90"}

RANDOM_SEED = 42

TARGET_COL = "load_mw"
VALID_TIME_COL = "valid_time"

# Autoregressive features (same defaults as wind-quantile-forecast Week 3)
DEFAULT_LAGS: tuple[int, ...] = (1, 6, 12, 24, 48)
DEFAULT_ROLL_WINDOWS: tuple[int, ...] = (24, 168)

# Week 1 rolling-origin geometry (energy-ts-fundamentals notebook 06)
HORIZON_H = 24
N_SPLITS = 8
STEP_H = 24
WINDOW = "sliding"
WINDOW_SIZE_H = 1440

# DeepAR (GluonTS) defaults — longer train context via expanding window in series CV
DEEPAR_PREDICTION_LENGTH = HORIZON_H
DEEPAR_CONTEXT_LENGTH = 336  # 14 days of hourly context
DEEPAR_NUM_SAMPLES = 200
DEEPAR_TRAINER_EPOCHS = 20
DEEPAR_MIN_TRAIN_H = WINDOW_SIZE_H  # at least Week 1 sliding window before each test cut

# N-HiTS (Darts) defaults — one-shot horizon decode, 14-day input context
NHITS_INPUT_CHUNK_LENGTH = 336
NHITS_OUTPUT_CHUNK_LENGTH = HORIZON_H
NHITS_NUM_STACKS = 3
NHITS_EPOCHS = 20
NHITS_MIN_TRAIN_H = DEEPAR_MIN_TRAIN_H

# N-BEATS (Darts) point reference — lighter than N-HiTS
NBEATS_INPUT_CHUNK_LENGTH = NHITS_INPUT_CHUNK_LENGTH
NBEATS_OUTPUT_CHUNK_LENGTH = HORIZON_H
NBEATS_NUM_STACKS = 2
NBEATS_EPOCHS = 15
NBEATS_MIN_TRAIN_H = DEEPAR_MIN_TRAIN_H
