"""Day-before weather forecast for each race, from Open-Meteo (third data source).

The strategist plans the night before, so the honest weather input is the forecast
that existed then, not what was measured during the race. Open-Meteo's Previous Runs
API returns, for every hour, the value a weather model predicted 24 hours earlier
(``*_previous_day1``).

We use one model, NOAA GFS, for every season: it is the only one archived back to
2023. Only its 2 m air temperature is archived that far, so that is the feature.

    uv run python -m f1tyres.forecast     # fetches only races not cached yet

Data: Open-Meteo.com, CC BY 4.0 (https://open-meteo.com/en/licence), non-commercial.
"""

from __future__ import annotations

import json
import time

import pandas as pd
import requests

from f1tyres import config as C

API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODEL = "gfs_seamless"
VARIABLE = "temperature_2m_previous_day1"  # forecast issued 24 h before each hour
CACHE_DIR = C.RAW_DIR / "openmeteo"
TABLE = C.RAW_DIR / "openmeteo_forecast.parquet"

# Circuit coordinates (latitude, longitude), rounded to 0.01°: well inside one cell of
# the ~25 km weather-model grid. Keys are OpenF1's circuit_short_name.
CIRCUITS = {
    "Austin": (30.13, -97.64),
    "Baku": (40.37, 49.85),
    "Catalunya": (41.57, 2.26),
    "Hungaroring": (47.58, 19.25),
    "Imola": (44.34, 11.72),
    "Interlagos": (-23.70, -46.70),
    "Jeddah": (21.63, 39.10),
    "Kuala Lumpur": (2.76, 101.74),       # Sepang International Circuit
    "Las Vegas": (36.11, -115.17),
    "Lusail": (25.49, 51.45),
    "Madring": (40.46, -3.62),            # Madrid, IFEMA street circuit
    "Melbourne": (-37.85, 144.97),
    "Mexico City": (19.40, -99.09),
    "Miami": (25.96, -80.24),
    "Monte Carlo": (43.73, 7.42),
    "Montreal": (45.50, -73.53),
    "Monza": (45.62, 9.28),
    "Sakhir": (26.03, 50.51),
    "Shanghai": (31.34, 121.22),
    "Silverstone": (52.07, -1.02),
    "Singapore": (1.29, 103.86),
    "Spa-Francorchamps": (50.44, 5.97),
    "Spielberg": (47.22, 14.76),
    "Suzuka": (34.84, 136.54),
    "Yas Marina Circuit": (24.47, 54.60),
    "Zandvoort": (52.39, 4.54),
}


def race_window_mean(hourly: dict, start: pd.Timestamp, hours: int = 2) -> float:
    """Mean forecast value over the race window: the start hour and the next ``hours - 1``."""
    times = pd.to_datetime(hourly["time"], utc=True)
    values = pd.Series(hourly[VARIABLE], index=times, dtype="float64")
    first = start.floor("h")
    window = values[(values.index >= first) & (values.index < first + pd.Timedelta(hours=hours))]
    return float(window.mean()) if window.notna().any() else float("nan")


def _fetch(lat: float, lon: float, day: str) -> dict:
    params = {"latitude": lat, "longitude": lon, "start_date": day, "end_date": day,
              "hourly": VARIABLE, "models": MODEL, "timezone": "GMT"}
    for attempt in range(4):
        r = requests.get(API_URL, params=params, timeout=60,
                         headers={"User-Agent": "f1tyres-course-project"})
        if r.status_code == 429:                 # rate limited: wait and retry
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Open-Meteo kept rate-limiting {day} {lat},{lon}")


def build(sessions: pd.DataFrame | None = None, verbose: bool = True) -> pd.DataFrame:
    """One row per race: forecast air temperature over the race window (day-before run).

    Raw API answers are cached in data/raw/openmeteo/, so a rerun makes no requests.
    """
    if sessions is None:
        sessions = pd.read_parquet(C.RAW_DIR / "openf1_sessions.parquet")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows, fetched = [], 0
    for s in sessions.sort_values("date_start").itertuples():
        start = pd.Timestamp(s.date_start).tz_convert("UTC")
        lat, lon = CIRCUITS[s.circuit_short_name]
        path = CACHE_DIR / f"{s.session_key}.json"
        if path.exists():
            answer = json.loads(path.read_text())
        else:
            # The race window can cross midnight UTC (e.g. Las Vegas): ask for that day
            # and the next, by fetching each UTC day the window touches.
            days = sorted({start.strftime("%Y-%m-%d"),
                           (start + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")})
            parts = [_fetch(lat, lon, d) for d in days]
            answer = {"hourly": {"time": [t for p in parts for t in p["hourly"]["time"]],
                                 VARIABLE: [v for p in parts for v in p["hourly"][VARIABLE]]},
                      "model": MODEL, "latitude": lat, "longitude": lon}
            path.write_text(json.dumps(answer))
            fetched += 1
            time.sleep(0.5)                       # far below the free-tier limits
        rows.append({"session_key": s.session_key,
                     "forecast_air_temp": race_window_mean(answer["hourly"], start)})
    table = pd.DataFrame(rows)
    table.to_parquet(TABLE, index=False)
    if verbose:
        print(f"{len(table)} races, {fetched} fetched from Open-Meteo, "
              f"{table.forecast_air_temp.isna().sum()} without a forecast -> {TABLE.name}")
    return table


if __name__ == "__main__":
    build()
