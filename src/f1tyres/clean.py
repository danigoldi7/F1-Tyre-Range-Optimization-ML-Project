"""Clean race laps into the modelling table (filters, fuel correction, target).

One row = one clean racing lap of one driver. The target, ``loss_s``, is how many
seconds that lap is slower than the same stint's first clean laps, after taking out
the fuel effect. It is known only after the lap is driven.

Run as a script to rebuild ``data/processed/model_laps.parquet``:

    uv run python -m f1tyres.clean
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from f1tyres import config as C

# Team names change with sponsors; map each to one name per car lineage.
TEAM_LINEAGE = {
    "AlphaTauri": "Racing Bulls",
    "RB": "Racing Bulls",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Audi": "Sauber",
}


# --- Loading ------------------------------------------------------------------


def load_raw(raw_dir=C.RAW_DIR) -> dict[str, pd.DataFrame]:
    """Read the parquet tables written by F1_api.ipynb, plus the Pirelli grades."""
    names = ["laps", "stints", "sessions", "race_control", "weather", "drivers"]
    raw = {n: pd.read_parquet(raw_dir / f"openf1_{n}.parquet") for n in names}
    with open(raw_dir / "pirelli_nominations.json", encoding="utf-8") as f:
        raw["pirelli"] = pd.DataFrame(json.load(f)["nominations"])
    return raw


def races_table(sessions: pd.DataFrame, pirelli: pd.DataFrame) -> pd.DataFrame:
    """One row per race: year, round, circuit and the C-grade behind each compound."""
    races = (
        sessions.loc[~sessions.is_cancelled]
        .sort_values("date_start")
        .assign(round=lambda d: d.groupby("year").cumcount() + 1)
        [["session_key", "year", "round", "date_start", "circuit_short_name", "country_name"]]
        .rename(columns={"circuit_short_name": "circuit", "date_start": "race_date"})
    )
    grades = pirelli[["year", "round", "hard", "medium", "soft"]]
    races = races.merge(grades, on=["year", "round"], how="left")
    return races


# --- Lap-level flags ----------------------------------------------------------


def neutralised_laps(race_control: pd.DataFrame) -> pd.DataFrame:
    """(session_key, lap_number) pairs under SC, VSC or red flag, plus restart laps.

    Race control logs the lap a neutralisation starts and the lap it ends, so every
    lap in between is filled in. Lap numbers are the leader's, close enough for
    dropping laps.
    """
    rc = race_control.dropna(subset=["lap_number"]).copy()
    rc["lap_number"] = rc.lap_number.astype(int)
    msg = rc.message.str.upper()
    start = msg.str.contains(r"(?:SAFETY CAR|VSC) DEPLOYED|RED FLAG", regex=True)
    end = msg.str.contains(r"IN THIS LAP|ENDING|THROUGH THE PIT LANE", regex=True)
    events = rc.loc[start | end, ["session_key", "lap_number"]].assign(is_start=start[start | end])

    rows = []
    for sk, g in events.sort_values(["session_key", "lap_number"]).groupby("session_key"):
        open_lap = None
        for lap, is_start in zip(g.lap_number, g.is_start):
            if is_start and open_lap is None:
                open_lap = lap
            elif not is_start and open_lap is not None:
                rows += [(sk, n) for n in range(open_lap, lap + C.RESTART_LAPS + 1)]
                open_lap = None
        if open_lap is not None:  # started but never logged as ending: drop a few laps
            rows += [(sk, n) for n in range(open_lap, open_lap + 3)]
    return pd.DataFrame(rows, columns=["session_key", "lap_number"]).drop_duplicates()


def attach_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Nearest weather reading (within 3 min) to the start of each lap."""
    w = weather.assign(date=pd.to_datetime(weather.date, utc=True, format="ISO8601"))
    w = w.sort_values("date")[["session_key", "date", "rainfall", "track_temperature",
                                "air_temperature"]]
    laps = laps.assign(date=pd.to_datetime(laps.date_start, utc=True, format="ISO8601"))
    has_date = laps.date.notna()
    out = pd.merge_asof(
        laps[has_date].sort_values("date"), w, on="date", by="session_key",
        direction="nearest", tolerance=pd.Timedelta("3min"),
    )
    return pd.concat([out, laps[~has_date]], ignore_index=True)


# --- Main cleaning ------------------------------------------------------------


def build_model_table(raw: dict[str, pd.DataFrame], verbose: bool = True) -> pd.DataFrame:
    """Raw OpenF1 tables -> one clean lap per row, with features and the target.

    Each filter is logged so the notebook can show how many laps it removed.
    """
    log: list[tuple[str, int]] = []

    def step(name: str, df: pd.DataFrame) -> pd.DataFrame:
        log.append((name, len(df)))
        return df

    races = races_table(raw["sessions"], raw["pirelli"])
    laps = step("all race laps", raw["laps"])

    # Which stint (compound, tyre age) each lap belongs to.
    st = raw["stints"]
    m = laps.merge(st, on=["meeting_key", "session_key", "driver_number"])
    m = m[(m.lap_number >= m.lap_start) & (m.lap_number <= m.lap_end)]
    m = step("matched to a stint", m.drop_duplicates(["session_key", "driver_number", "lap_number"]))
    m["tyre_age"] = m.tyre_age_at_start + (m.lap_number - m.lap_start) + 1

    # Racing laps only.
    last_lap = m.groupby(["session_key", "driver_number"]).lap_number.transform("max")
    in_lap = (m.lap_number == m.lap_end) & (m.lap_end < last_lap)
    m = step("timed laps", m[m.lap_duration.notna()])
    m = step("not lap 1", m[m.lap_number > 1])
    m = step("not pit-out laps", m[~m.is_pit_out_lap.fillna(False).astype(bool)])
    m = step("not in-laps", m[~in_lap.reindex(m.index)])

    neutral = neutralised_laps(raw["race_control"]).assign(_neutral=True)
    m = m.merge(neutral, on=["session_key", "lap_number"], how="left")
    m = step("not under SC / VSC / red flag", m[m._neutral.isna()].drop(columns="_neutral"))

    # Wet races: if anyone ran intermediates or wets, the track was drying for part of
    # the race, and laps get *faster* with tyre age. That is not wear, so drop the race.
    wet = set(st.loc[~st.compound.isin(C.SLICKS + ["UNKNOWN"]), "session_key"])
    m = step("not a wet race (no inters / wets used)", m[~m.session_key.isin(wet)])
    m = step("slick compounds", m[m.compound.isin(C.SLICKS)])
    m = attach_weather(m, raw["weather"])
    m = step("no rain on that lap", m[m.rainfall.fillna(0) == 0])

    med = m.groupby("session_key").lap_duration.transform("median")
    m = step(f"within {C.SLOW_LAP_FACTOR:.0%} of race median", m[m.lap_duration < med * C.SLOW_LAP_FACTOR])

    # Target: fuel-corrected loss vs the stint's first clean laps.
    m["lap_fc"] = m.lap_duration + C.FUEL_S_PER_LAP * m.lap_number
    key = ["session_key", "driver_number", "stint_number"]
    m = m.sort_values(key + ["tyre_age"])
    m["stint_clean_laps"] = m.groupby(key).lap_number.transform("size")
    m = step(f"stints with >= {C.MIN_STINT_LAPS} clean laps", m[m.stint_clean_laps >= C.MIN_STINT_LAPS])
    ref = m.groupby(key).lap_fc.transform(lambda s: s.iloc[: C.REF_LAPS].median())
    m[C.TARGET] = m.lap_fc - ref
    m = step(f"|loss| < {C.MAX_ABS_LOSS:.0f} s", m[m[C.TARGET].abs() < C.MAX_ABS_LOSS])

    # Pre-race features.
    m = m.merge(races, on="session_key", how="left")
    m["c_grade"] = [
        _grade(row.compound, row.hard, row.medium, row.soft)
        for row in m[["compound", "hard", "medium", "soft"]].itertuples(index=False)
    ]
    teams = raw["drivers"][["session_key", "driver_number", "team_name"]].drop_duplicates(
        ["session_key", "driver_number"])
    m = m.merge(teams, on=["session_key", "driver_number"], how="left")
    m["team"] = m.team_name.replace(TEAM_LINEAGE)
    race_laps = m.groupby("session_key").lap_number.transform("max")
    m["lap_frac"] = m.lap_number / race_laps
    m["race_id"] = m.year.astype(str) + "-" + m["round"].astype(str).str.zfill(2) + " " + m.circuit

    cols = [
        "race_id", "session_key", "year", "round", "race_date", "circuit", "driver_number",
        "team", "stint_number", "lap_number", "lap_frac", "compound", "c_grade", "tyre_age",
        "tyre_age_at_start", "lap_duration", "lap_fc", "track_temperature", "air_temperature",
        C.TARGET,
    ]
    out = m[cols].sort_values(["race_date", "driver_number", "lap_number"]).reset_index(drop=True)
    out.attrs["clean_log"] = log
    if verbose:
        for name, n in log:
            print(f"{name:<36s} {n:>8,d}")
    return out


def _grade(compound: str, hard, medium, soft) -> float:
    """'C3' -> 3.0 for the compound actually used; NaN where Pirelli data is missing."""
    code = {"HARD": hard, "MEDIUM": medium, "SOFT": soft}.get(compound)
    if not isinstance(code, str) or not code.startswith("C"):
        return np.nan
    return float(code[1:])


def main() -> None:
    table = build_model_table(load_raw())
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(C.MODEL_TABLE, index=False)
    print(f"\nwrote {len(table):,d} rows -> {C.MODEL_TABLE.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
