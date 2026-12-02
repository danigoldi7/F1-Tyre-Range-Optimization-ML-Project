"""Practice-session tyre wear (FP1-FP3), as a PRE-RACE input for each race.

The rows we predict stay race laps only. Practice runs happen before the race, so how
a driver's car wore each compound on Friday/Saturday is known when the strategist plans
Sunday: a legitimate pre-race feature.

    uv run python -m f1tyres.practice      # download (cached, ~20 min first time) + build

Two steps:
1. ``download``: practice laps and stints from OpenF1, one cached file per session,
   throttled to the free-tier limit (30 requests/min).
2. ``build``: a wear rate (s lost per lap of tyre age) per race, driver and compound,
   from practice long runs, plus the same per team. Saved as
   data/raw/practice_wear.parquet.
"""

from __future__ import annotations

import gzip
import json
import time

import numpy as np
import pandas as pd
import requests

from f1tyres import config as C

BASE_URL = "https://api.openf1.org/v1"
MIN_INTERVAL = 2.1                     # s between requests: under 30 requests/min
CACHE_DIR = C.RAW_DIR / "openf1_practice"
TABLE = C.RAW_DIR / "practice_wear.parquet"

# Long-run filter: a practice stint mixes push laps, cool-down laps and race-pace laps.
LONG_RUN_MIN_LAPS = 5        # race-pace laps needed in one stint to fit a wear slope
LONG_RUN_BAND = 0.03         # keep laps within 3% of the stint's median lap time
SLOPE_CLIP = (-0.3, 0.5)     # s/lap; outside this a slope is noise, not wear

_last = 0.0


def _get(endpoint: str, **params) -> list:
    global _last
    for attempt in range(5):
        wait = MIN_INTERVAL - (time.monotonic() - _last)
        if wait > 0:
            time.sleep(wait)
        _last = time.monotonic()
        try:
            r = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60,
                             headers={"User-Agent": "openf1-course-project/1.0"})
        except requests.RequestException:
            time.sleep(5 * 2**attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:              # OpenF1's "No results found."
            return []
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 60)))
            continue
        if r.status_code >= 500:
            time.sleep(5 * 2**attempt)
            continue
        r.raise_for_status()
    raise RuntimeError(f"OpenF1 kept failing for {endpoint} {params}")


def _cached(endpoint: str, key, **params) -> list:
    path = CACHE_DIR / endpoint / f"{key}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    records = _get(endpoint, **params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(records, f)
    tmp.replace(path)                          # never leave half a file
    return records


def practice_sessions(races: pd.DataFrame) -> pd.DataFrame:
    """FP1-FP3 sessions of the meetings we have races for, held before the race."""
    rows = []
    for year in sorted(races.year.unique()):
        rows += _cached("sessions", f"{year}_Practice", year=int(year), session_type="Practice")
    fp = pd.DataFrame(rows)
    fp["date_start"] = pd.to_datetime(fp.date_start, utc=True, format="ISO8601")
    race_start = races.set_index("meeting_key").date_start
    fp = fp[fp.meeting_key.isin(race_start.index)]
    fp = fp[fp.date_start < fp.meeting_key.map(race_start)]
    return fp.sort_values("date_start").reset_index(drop=True)


def download(verbose: bool = True) -> pd.DataFrame:
    races = pd.read_parquet(C.RAW_DIR / "openf1_sessions.parquet")
    fp = practice_sessions(races)
    todo = sum(not (CACHE_DIR / ep / f"{k}.json.gz").exists()
               for k in fp.session_key for ep in ["laps", "stints"])
    if verbose:
        print(f"{len(fp)} practice sessions, {todo} requests to make (~{todo * MIN_INTERVAL / 60:.0f} min)")
    laps, stints = [], []
    for i, s in enumerate(fp.itertuples(), 1):
        laps += _cached("laps", s.session_key, session_key=s.session_key)
        stints += _cached("stints", s.session_key, session_key=s.session_key)
        if verbose and i % 25 == 0:
            print(f"  {i}/{len(fp)} sessions")
    pd.DataFrame(laps).drop(columns=["segments_sector_1", "segments_sector_2",
                                     "segments_sector_3"], errors="ignore") \
        .to_parquet(C.RAW_DIR / "openf1_practice_laps.parquet", index=False)
    pd.DataFrame(stints).to_parquet(C.RAW_DIR / "openf1_practice_stints.parquet", index=False)
    fp.to_parquet(C.RAW_DIR / "openf1_practice_sessions.parquet", index=False)
    return fp


def stint_slopes(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Wear slope of every practice long run: (session, driver, stint, compound, slope)."""
    st = stints[(stints.lap_end >= stints.lap_start) & stints.compound.isin(C.SLICKS)]
    m = laps.merge(st, on=["meeting_key", "session_key", "driver_number"])
    m = m[(m.lap_number >= m.lap_start) & (m.lap_number <= m.lap_end)
          & (m.lap_number < m.lap_end)                       # last lap is often an in-lap
          & ~m.is_pit_out_lap.fillna(False).astype(bool) & m.lap_duration.notna()].copy()
    m["tyre_age"] = m.tyre_age_at_start + (m.lap_number - m.lap_start) + 1
    key = ["meeting_key", "session_key", "driver_number", "stint_number", "compound"]
    med = m.groupby(key).lap_duration.transform("median")
    m = m[(m.lap_duration - med).abs() <= LONG_RUN_BAND * med]   # race-pace laps only
    # Fuel burns during a run: add back the same 0.055 s/lap used for race laps.
    m["lap_fc"] = m.lap_duration + C.FUEL_S_PER_LAP * (m.lap_number - m.lap_start)
    out = []
    for k, g in m.groupby(key):
        if len(g) >= LONG_RUN_MIN_LAPS and g.tyre_age.nunique() >= LONG_RUN_MIN_LAPS:
            slope = np.polyfit(g.tyre_age, g.lap_fc, 1)[0]
            out.append((*k, len(g), float(np.clip(slope, *SLOPE_CLIP))))
    return pd.DataFrame(out, columns=key + ["laps", "slope"])


def build(verbose: bool = True) -> pd.DataFrame:
    """Practice wear per (race, driver, compound) and per (race, team, compound)."""
    laps = pd.read_parquet(C.RAW_DIR / "openf1_practice_laps.parquet")
    stints = pd.read_parquet(C.RAW_DIR / "openf1_practice_stints.parquet")
    races = pd.read_parquet(C.RAW_DIR / "openf1_sessions.parquet")[["meeting_key", "session_key"]]
    drivers = pd.read_parquet(C.RAW_DIR / "openf1_drivers.parquet")
    teams = drivers.drop_duplicates(["meeting_key", "driver_number"])[
        ["meeting_key", "driver_number", "team_name"]]
    runs = stint_slopes(laps, stints).merge(teams, on=["meeting_key", "driver_number"], how="left")

    def wmean(g):                                   # longer runs count more
        return np.average(g.slope, weights=g.laps)

    drv = (runs.groupby(["meeting_key", "driver_number", "compound"])
           .apply(wmean, include_groups=False).rename("practice_driver_wear").reset_index())
    team = (runs.groupby(["meeting_key", "team_name", "compound"])
            .apply(wmean, include_groups=False).rename("practice_team_wear").reset_index())
    out = (drv.merge(teams, on=["meeting_key", "driver_number"], how="left")
           .merge(team, on=["meeting_key", "team_name", "compound"], how="outer")
           .merge(races, on="meeting_key"))
    out.to_parquet(TABLE, index=False)
    if verbose:
        print(f"{len(runs):,} practice long runs -> {len(out):,} (race, driver/team, compound) "
              f"rows -> {TABLE.name}")
    return out


if __name__ == "__main__":
    download()
    build()
