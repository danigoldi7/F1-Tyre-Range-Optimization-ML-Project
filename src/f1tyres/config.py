"""Paths, seed and constants shared by all modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_TABLE = PROCESSED_DIR / "model_laps.parquet"

SEED = 42

# --- Cleaning -----------------------------------------------------------------
SLICKS = ["SOFT", "MEDIUM", "HARD"]

# Seconds a lap gets faster as fuel burns off. Assumption: ~1.7 kg of fuel per lap
# x ~0.03 s per kg. Adding it back makes laps comparable across the race.
FUEL_S_PER_LAP = 0.055

# A lap slower than this multiple of the session's median lap is not a racing lap
# (traffic, a spin, a local yellow).
SLOW_LAP_FACTOR = 1.07

# The stint's reference pace is the median of its first REF_LAPS clean laps.
REF_LAPS = 3
# Stints with fewer clean laps than this can't separate wear from noise.
MIN_STINT_LAPS = 6
# |loss| above this (s) is a measurement glitch, not tyre wear.
MAX_ABS_LOSS = 5.0

# Laps dropped after a neutralisation ends (cars restart, tyres re-heat).
RESTART_LAPS = 1

# --- Split (locked in the proposal, 26.11) -------------------------------------
# Train: 2023-2024. Validation: 2025 rounds 1-12. Test: 2025 rounds 13-24.
# 2026 is a separate stress test (new cars, Pirelli recalibrated the C-range).
TRAIN_YEARS = (2023, 2024)
VAL_YEAR = 2025
VAL_LAST_ROUND = 12
STRESS_YEAR = 2026

# --- Features -----------------------------------------------------------------
TARGET = "loss_s"
CATEGORICAL = ["compound", "circuit", "team"]
NUMERIC = ["c_grade", "tyre_age", "tyre_age_at_start", "lap_frac"]
FEATURES = CATEGORICAL + NUMERIC
