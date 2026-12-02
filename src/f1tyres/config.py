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
# A red flag has no end message: drop the stopped lap and the restart.
RED_FLAG_LAPS = 3
# A SC/VSC that is never logged as ending: drop this many laps from its start.
UNCLOSED_NEUTRAL_LAPS = 5

# --- Split (locked in the proposal, 26.11) -------------------------------------
# Train: 2023-2024. Validation: 2025 rounds 1-12. Test: 2025 rounds 13-24.
# 2026 is a separate stress test (new cars, Pirelli recalibrated the C-range).
TRAIN_YEARS = (2023, 2024)
VAL_YEAR = 2025
VAL_LAST_ROUND = 12
STRESS_YEAR = 2026

# --- Features -----------------------------------------------------------------
TARGET = "loss_s"

# Street or semi-street layouts: smooth, low-grip public-road asphalt (EDA section 3.9).
STREET_CIRCUITS = {
    "Monte Carlo", "Baku", "Singapore", "Jeddah", "Las Vegas", "Miami", "Melbourne",
    "Montreal", "Madring",
}

# Model features: all known before the race starts.
#   compound          SOFT / MEDIUM / HARD label
#   circuit           circuit name (one-hot; left out of the best baseline, it overfits)
#   team              car / constructor
#   circuit_type      street or permanent
#   c_grade           Pirelli grade behind the label (C1 hardest ... C6 softest)
#   tyre_age          laps on this set of tyres
#   tyre_age_at_start laps the set already had when fitted (used tyres > 0)
#   stint_number      1st, 2nd, 3rd ... stint of the race
#   lap_frac          how far into the race (lap / race distance)
#   race_laps         race distance in laps
#   circuit_prev_wear       wear rate at this circuit in earlier races only (NaN at a first visit)
#   circuit_prev_track_temp typical track temperature at this circuit in earlier races
#   circuit_prev_lap_time   typical lap time at this circuit in earlier races (length / speed)
#   team_prev_wear          how hard this team's car was on its tyres in its last races
#   softest_grade           softest C-grade Pirelli brought to this race
#   grade_spread            softest minus hardest C-grade brought (how wide the choice is)
#   forecast_air_temp       air temperature over the race window, as FORECAST the day
#                           before (Open-Meteo, GFS model); see forecast.py
#   driver                  driver (3-letter code)
#   season                  the year
#   team_compound_prev_wear this team's wear on this compound in its last races
#   practice_driver_wear    wear rate from this driver's practice long runs on this
#                           compound, this weekend (FP1-FP3, before the race)
#   practice_team_wear      the same, pooled over the team's two cars
#   driver_prev_wear        this driver's wear in their last races
#   circuit_compound_prev_wear  wear on this compound at this circuit, earlier visits
CATEGORICAL = ["compound", "circuit", "team", "circuit_type", "driver"]
NUMERIC = [
    "c_grade", "tyre_age", "tyre_age_at_start", "stint_number", "lap_frac", "race_laps",
    "circuit_prev_wear", "circuit_prev_track_temp", "circuit_prev_lap_time", "team_prev_wear",
    "softest_grade", "grade_spread", "forecast_air_temp", "season", "team_compound_prev_wear",
    "practice_driver_wear", "practice_team_wear", "driver_prev_wear", "circuit_compound_prev_wear",
]
FEATURES = CATEGORICAL + NUMERIC

# circuit_prev_wear: per-age median loss needs this many laps at an age, and this many ages.
HISTORY_MIN_LAPS = 8
HISTORY_MIN_AGES = 5
# team_prev_wear: how many of the team's most recent earlier races to pool.
TEAM_HISTORY_RACES = 6
