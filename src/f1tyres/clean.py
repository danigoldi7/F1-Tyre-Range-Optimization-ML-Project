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
    names = ["laps", "stints", "sessions", "race_control", "weather", "drivers", "session_result"]
    raw = {n: pd.read_parquet(raw_dir / f"openf1_{n}.parquet") for n in names}
    with open(raw_dir / "pirelli_nominations.json", encoding="utf-8") as f:
        raw["pirelli"] = pd.DataFrame(json.load(f)["nominations"])
    # Day-before weather forecast per race (Open-Meteo), built by f1tyres.forecast.
    raw["forecast"] = pd.read_parquet(raw_dir / "openmeteo_forecast.parquet")
    # Practice long-run wear per race/driver/compound, built by f1tyres.practice.
    raw["practice"] = pd.read_parquet(raw_dir / "practice_wear.parquet")
    raw["practice_sessions"] = pd.read_parquet(raw_dir / "openf1_practice_sessions.parquet")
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

    Safety car and VSC are tracked separately: each runs from its "deployed" message
    to its own end message ("SAFETY CAR IN THIS LAP" / "VSC ENDING"), and every lap in
    between is filled in. A red flag has no end message in the log, so it gets a fixed
    short window (the stopped lap plus the restart). Lap numbers are the leader's,
    close enough for dropping laps.
    """
    rc = race_control.dropna(subset=["lap_number"]).copy()
    rc["lap_number"] = rc.lap_number.astype(int)
    msg = rc.message.str.upper()
    is_vsc = msg.str.contains(r"VSC|VIRTUAL SAFETY CAR", regex=True)
    kinds = {
        "vsc": (is_vsc & msg.str.contains("DEPLOYED"), is_vsc & msg.str.contains("ENDING")),
        "sc": (~is_vsc & msg.str.contains("SAFETY CAR DEPLOYED"),
               ~is_vsc & msg.str.contains("SAFETY CAR IN THIS LAP")),
    }

    rows = []
    for start, end in kinds.values():
        events = rc.loc[start | end, ["session_key", "lap_number", "date"]].assign(
            is_start=start[start | end])
        # Chronological order (timestamp), so a period that starts and ends on the same
        # lap, or ends and restarts on one lap, is paired correctly.
        events = events.sort_values(["session_key", "date"])
        for sk, g in events.groupby("session_key"):
            open_lap = None
            for lap, is_start in zip(g.lap_number, g.is_start):
                if is_start and open_lap is None:
                    open_lap = lap
                elif not is_start and open_lap is not None:
                    rows += [(sk, n) for n in range(open_lap, lap + C.RESTART_LAPS + 1)]
                    open_lap = None
            if open_lap is not None:  # deployed but never logged as ending: drop a few laps
                rows += [(sk, n) for n in range(open_lap, open_lap + C.UNCLOSED_NEUTRAL_LAPS)]

    red = rc[msg.str.contains("RED FLAG")]
    for sk, lap in zip(red.session_key, red.lap_number):
        rows += [(sk, n) for n in range(lap, lap + C.RED_FLAG_LAPS)]
    return pd.DataFrame(rows, columns=["session_key", "lap_number"]).drop_duplicates()


def attach_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Nearest weather reading (within 3 min) to the start of each lap."""
    w = weather.assign(date=pd.to_datetime(weather.date, utc=True, format="ISO8601"))
    # A reading of 0 °C or below is a sensor glitch (12 of ~15k readings), not weather.
    for col in ["track_temperature", "air_temperature"]:
        w[col] = w[col].where(w[col] > 0)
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


def build_model_table(raw: dict[str, pd.DataFrame], verbose: bool = True, pool_only: bool = False) -> pd.DataFrame:
    """Raw OpenF1 tables -> one clean lap per row, with features and the target.

    Each filter is logged so the notebook can show how many laps it removed.
    """
    log: list[tuple[str, int]] = []

    def step(name: str, df: pd.DataFrame) -> pd.DataFrame:
        log.append((name, len(df)))
        return df

    # Grand Prix races only: never qualifying, practice or sprint sessions. Tyres are used
    # differently there (one-lap runs, different fuel loads), so they'd corrupt the wear signal.
    sessions = raw["sessions"]
    is_race = (sessions.session_type == "Race") & (sessions.session_name == "Race")
    race_keys = set(sessions.loc[is_race, "session_key"])
    races = races_table(sessions[is_race], raw["pirelli"])
    laps = step("all race laps", raw["laps"][raw["laps"].session_key.isin(race_keys)])

    # Which stint (compound, tyre age) each lap belongs to. A few stints end before they
    # start (43 source records, length 0 or -1); they hold no laps, so drop them.
    st = raw["stints"][raw["stints"].lap_end >= raw["stints"].lap_start]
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

    if pool_only:
        # The racing laps before the two filters that look at the WHOLE race (the race-median
        # cut and the stint-length rule): the in-race question (Q2) re-applies them using only
        # the laps up to its decision point (inrace.causal_before).
        m["lap_fc"] = m.lap_duration + C.FUEL_S_PER_LAP * m.lap_number
        m = m.merge(races[["session_key", "year", "round", "circuit"]], on="session_key", how="left")
        m["race_id"] = m.year.astype(str) + "-" + m["round"].astype(str).str.zfill(2) + " " + m.circuit
        drv = raw["drivers"][["session_key", "driver_number", "name_acronym"]].drop_duplicates(
            ["session_key", "driver_number"])
        m = m.merge(drv, on=["session_key", "driver_number"], how="left").rename(columns={"name_acronym": "driver"})
        return m[["race_id", "session_key", "driver", "driver_number", "stint_number", "lap_number", "compound",
                  "tyre_age", "lap_duration", "lap_fc", "track_temperature"]].reset_index(drop=True)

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
    teams = raw["drivers"][["session_key", "driver_number", "team_name", "name_acronym"]] \
        .drop_duplicates(["session_key", "driver_number"])
    m = m.merge(teams, on=["session_key", "driver_number"], how="left")
    m["team"] = m.team_name.replace(TEAM_LINEAGE)
    m["driver"] = m.name_acronym
    m["season"] = m.year
    # Practice wear this weekend (before the race): driver's own long runs, and the team's.
    pr = raw["practice"]
    m = m.merge(pr.dropna(subset=["driver_number"])
                .drop_duplicates(["session_key", "driver_number", "compound"])
                [["session_key", "driver_number", "compound", "practice_driver_wear"]],
                on=["session_key", "driver_number", "compound"], how="left")
    m = m.merge(pr.dropna(subset=["practice_team_wear"])
                .drop_duplicates(["session_key", "team_name", "compound"])
                [["session_key", "team_name", "compound", "practice_team_wear"]],
                on=["session_key", "team_name", "compound"], how="left")
    # Race distance = laps completed by the winner (official result). The lap data has a
    # placeholder lap after the flag in some races, so its max lap would be one too many.
    res = raw["session_result"]
    distance = res[res.position == 1].groupby("session_key").number_of_laps.max().rename("race_laps")
    m = m.merge(distance, on="session_key", how="left")
    # The distance a strategist knows the night before: the circuit's scheduled race distance
    # (published by the FIA ahead of the season). Derived here as the circuit's usual winner lap
    # count. It differs from race_laps only where a race was shortened; in the dry races that
    # happened only after an aborted start (Monza 2023, Spielberg 2025), i.e. before lap 1, so
    # race_laps is a fair IN-race input but scheduled_laps is the PRE-race one (Q1).
    m["scheduled_laps"] = m.session_key.map(scheduled_distance(raw["sessions"], res))
    m["lap_frac"] = m.lap_number / m.race_laps
    m["circuit_type"] = np.where(m.circuit.isin(C.STREET_CIRCUITS), "street", "permanent")
    m = m.merge(raw["forecast"][["session_key", "forecast_air_temp"]], on="session_key", how="left")
    # Pirelli's choice for the weekend, announced weeks before the race.
    grades = m[["hard", "soft"]].apply(lambda col: col.str.lstrip("C").astype(float))
    m["softest_grade"] = grades.soft
    m["grade_spread"] = grades.soft - grades.hard
    m["race_id"] = m.year.astype(str) + "-" + m["round"].astype(str).str.zfill(2) + " " + m.circuit

    cols = [
        "race_id", "session_key", "year", "round", "race_date", "circuit", "driver_number",
        "team", "driver", "season", "circuit_type", "practice_driver_wear", "practice_team_wear",
        "stint_number", "lap_number", "lap_frac", "race_laps", "scheduled_laps", "compound",
        "c_grade", "softest_grade", "grade_spread", "forecast_air_temp", "tyre_age",
        "tyre_age_at_start", "lap_duration", "lap_fc", "track_temperature", "air_temperature",
        C.TARGET,
    ]
    out = m[cols].sort_values(["race_date", "driver_number", "lap_number"]).reset_index(drop=True)
    out = add_history_features(out)
    out.attrs["clean_log"] = log
    if verbose:
        for name, n in log:
            print(f"{name:<36s} {n:>8,d}")
    return out


def scheduled_distance(sessions: pd.DataFrame, results: pd.DataFrame) -> pd.Series:
    """Scheduled laps per race session: the most common winner lap count at its circuit."""
    races = sessions[(sessions.session_type == "Race") & (sessions.session_name == "Race")]
    win = results[results.position == 1].groupby("session_key").number_of_laps.max()
    r = races[["session_key", "circuit_short_name"]].assign(win=races.session_key.map(win))
    usual = r.groupby("circuit_short_name").win.agg(lambda x: x.mode().max())
    return r.set_index("session_key").circuit_short_name.map(usual)


def shortened_after_start(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Races whose final distance differs from the scheduled one WITHOUT an aborted start logged
    before the race began. For those the final distance was not known at the start, so race_laps
    (and laps_left, lap_frac) would leak the future into in-race inputs."""
    s = raw["sessions"]
    races = s[(s.session_type == "Race") & (s.session_name == "Race")]
    res = raw["session_result"]
    win = res[res.position == 1].groupby("session_key").number_of_laps.max()
    sched = scheduled_distance(s, res)
    rc = raw["race_control"]
    started = rc[rc.message.str.upper().str.contains("SESSION STARTED", na=False)].groupby("session_key").date.min()
    aborted = rc[rc.message.str.upper().str.contains("ABORTED START", na=False)]
    aborted = aborted[aborted.date < aborted.session_key.map(started)].session_key
    out = races[["session_key", "year", "circuit_short_name"]].assign(
        final=races.session_key.map(win), scheduled=races.session_key.map(sched))
    out = out[out.final.notna() & (out.final != out.scheduled)]
    return out.assign(aborted_start=out.session_key.isin(set(aborted)))


def wear_rate(laps: pd.DataFrame) -> float:
    """Seconds lost per lap of tyre age: a line through the per-age median loss.

    Medians, because single laps are noisy; ages with few laps are skipped.
    """
    m = laps.groupby("tyre_age")[C.TARGET].agg(["median", "size"])
    m = m[m["size"] >= C.HISTORY_MIN_LAPS]
    if len(m) < C.HISTORY_MIN_AGES:
        return np.nan
    return float(np.polyfit(m.index, m["median"], 1)[0])


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """History features, each computed from EARLIER races only (known before the race).

    circuit_prev_wear        wear rate at this circuit, all earlier visits pooled
    circuit_prev_track_temp  median track temperature at this circuit, earlier visits
    circuit_prev_lap_time    median lap time at this circuit, earlier visits
    team_prev_wear           wear rate of this team's laps in its last few races

    A first visit (or a team's first races) gets NaN, filled by the Pipeline's imputer.
    """
    races = df[["race_id", "circuit", "race_date"]].drop_duplicates().sort_values("race_date")
    by_race = dict(tuple(df.groupby("race_id")))

    circ = {}
    for _, g in races.groupby("circuit"):
        for i, race in enumerate(g.race_id):
            past = pd.concat([by_race[r] for r in g.race_id.iloc[:i]]) if i else None
            circ[race] = (
                (wear_rate(past), past.track_temperature.median(), past.lap_duration.median())
                if past is not None else (np.nan, np.nan, np.nan)
            )
    out = df.assign(
        circuit_prev_wear=df.race_id.map(lambda r: circ[r][0]),
        circuit_prev_track_temp=df.race_id.map(lambda r: circ[r][1]),
        circuit_prev_lap_time=df.race_id.map(lambda r: circ[r][2]),
    )

    order = races.race_id.tolist()
    team = {}
    for t, g in df.groupby("team"):
        team_races = [r for r in order if r in set(g.race_id)]
        by_team_race = dict(tuple(g.groupby("race_id")))
        for i, race in enumerate(team_races):
            recent = team_races[max(0, i - C.TEAM_HISTORY_RACES):i]
            team[(t, race)] = (wear_rate(pd.concat([by_team_race[r] for r in recent]))
                               if recent else np.nan)
    out["team_prev_wear"] = [team[k] for k in zip(out.team, out.race_id)]

    # Per team AND compound (a car can be kind to hards but hard on softs), and per driver.
    out["team_compound_prev_wear"] = _recent_wear(df, ["team", "compound"], order, out)
    out["driver_prev_wear"] = _recent_wear(df, ["driver"], order, out)
    # Per circuit AND compound, all earlier visits: compounds react differently to a track.
    out["circuit_compound_prev_wear"] = _recent_wear(df, ["circuit", "compound"], order, out,
                                                     last_n=None)
    return out


def _recent_wear(df: pd.DataFrame, keys: list[str], order: list[str], out: pd.DataFrame,
                 last_n: int | None = C.TEAM_HISTORY_RACES) -> list[float]:
    """Wear rate of each group in its last ``last_n`` EARLIER races (all if None)."""
    hist = {}
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        group_races = [r for r in order if r in set(g.race_id)]
        by_race = dict(tuple(g.groupby("race_id")))
        for i, race in enumerate(group_races):
            recent = group_races[:i] if last_n is None else group_races[max(0, i - last_n):i]
            hist[(*k, race)] = (wear_rate(pd.concat([by_race[r] for r in recent]))
                                if recent else np.nan)
    return [hist.get(k, np.nan) for k in zip(*(out[c] for c in keys), out.race_id)]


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
