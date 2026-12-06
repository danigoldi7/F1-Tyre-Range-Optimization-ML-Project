"""Data checks on the raw OpenF1 tables and the cleaned modelling table.

Each check returns a row: what was checked, the result, and whether it passes. A
"warn" is a known limitation of the source data that the cleaning handles; a
"FAIL" means something is wrong and must be fixed before modelling.

    uv run python -m f1tyres.validate
"""

from __future__ import annotations

import pandas as pd

from f1tyres import config as C
from f1tyres.clean import load_raw


def check_raw(raw: dict[str, pd.DataFrame]) -> list[dict]:
    s, laps, st = raw["sessions"], raw["laps"], raw["stints"]
    res, drivers, w = raw["session_result"], raw["drivers"], raw["weather"]
    rows = []

    def add(check, result, ok, level="FAIL"):
        rows.append({"check": check, "result": result, "status": "ok" if ok else level})

    add("only Grand Prix races (no qualifying/practice/sprint)",
        ", ".join(s.session_name.unique()), set(s.session_name) == {"Race"})
    add("no cancelled races", f"{int(s.is_cancelled.sum())} cancelled", not s.is_cancelled.any())
    add("races per year", str(s.groupby("year").size().to_dict()), True)
    add("no duplicate races", f"{s.session_key.duplicated().sum()} duplicates",
        not s.session_key.duplicated().any())
    for name in ["laps", "stints", "drivers", "race_control", "weather", "session_result"]:
        missing = set(s.session_key) - set(raw[name].session_key)
        add(f"every race has {name}", f"{len(missing)} races missing", not missing)
    dup = laps.duplicated(["session_key", "driver_number", "lap_number"]).sum()
    add("no duplicate laps", f"{dup} duplicates", dup == 0)
    multi = drivers.groupby(["session_key", "driver_number"]).team_name.nunique().gt(1).sum()
    add("one team per driver per race", f"{multi} conflicts", multi == 0)
    per_race = drivers.groupby("session_key").driver_number.nunique()
    add("drivers per race", f"{per_race.min()}-{per_race.max()}", per_race.between(18, 22).all())

    # Lap completeness: laps in the data vs laps each finisher officially completed.
    fin = res[~res.dnf & ~res.dns & ~res.dsq][["session_key", "driver_number", "number_of_laps"]]
    have = laps.groupby(["session_key", "driver_number"]).size().rename("have").reset_index()
    x = fin.merge(have, how="left").fillna({"have": 0})
    pct = (100 * (x.number_of_laps - x.have).clip(lower=0).groupby(x.session_key).sum()
           / x.groupby("session_key").number_of_laps.sum())
    incomplete = pct[pct > 2]
    names = s.set_index("session_key").loc[incomplete.index]
    detail = ", ".join(f"{y} {c} ({p:.0f}% missing)"
                       for (y, c), p in zip(names[["year", "circuit_short_name"]].values, incomplete))
    add("lap data complete (<2% missing per race)", detail or "all complete",
        incomplete.empty, level="warn")

    broken = (st.lap_end < st.lap_start).sum()
    add("stints with end before start (dropped in cleaning)", f"{broken} records", broken == 0, "warn")
    x = st.sort_values(["session_key", "driver_number", "stint_number"])
    overlap = (x.lap_start <= x.groupby(["session_key", "driver_number"]).lap_end.shift()).sum()
    add("no overlapping stints", f"{overlap} overlaps", overlap == 0)
    fc = raw["forecast"]
    missing = set(s.session_key) - set(fc.dropna(subset=["forecast_air_temp"]).session_key)
    add("every race has a day-before forecast (Open-Meteo)", f"{len(missing)} missing", not missing)
    measured = w[w.air_temperature > 0].groupby("session_key").air_temperature.median()
    both = fc.set_index("session_key").forecast_air_temp.to_frame().join(measured, how="inner")
    r = both.corr().iloc[0, 1]
    mae = (both.forecast_air_temp - both.air_temperature).abs().mean()
    add("forecast air temp tracks measured air temp", f"r = {r:.2f}, MAE = {mae:.1f} °C", r > 0.8)
    zeros = (w.track_temperature <= 0).sum()
    add("track temperature > 0 °C (glitches set to missing)", f"{zeros} zero readings", zeros == 0, "warn")
    return rows


def check_table(df: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> list[dict]:
    rows = []

    def add(check, result, ok, level="FAIL"):
        rows.append({"check": check, "result": result, "status": "ok" if ok else level})

    add("clean laps >= 5,000 (course rule)", f"{len(df):,}", len(df) >= 5000)
    add("model features >= 10 (course rule)", str(len(C.FEATURES)), len(C.FEATURES) >= 10)
    have_practice = df.practice_driver_wear.notna().mean()
    add("laps with the driver's own practice wear on that compound",
        f"{have_practice:.0%} (team fallback: {df.practice_team_wear.notna().mean():.0%})",
        have_practice > 0.5, level="warn")
    fp = raw.get("practice_sessions")
    if fp is not None:
        races = raw["sessions"].set_index("meeting_key").date_start
        late = (pd.to_datetime(fp.date_start, utc=True) >= fp.meeting_key.map(races)).sum()
        add("practice sessions all end before their race (no leakage)", f"{late} after the race",
            late == 0)
    dup = df.duplicated(["session_key", "driver_number", "lap_number"]).sum()
    add("no duplicate laps", f"{dup}", dup == 0)
    add("target finite", f"{(~df[C.TARGET].notna()).sum()} missing", df[C.TARGET].notna().all())
    add("only slick compounds", ", ".join(sorted(df.compound.unique())),
        set(df.compound) <= set(C.SLICKS))
    add("tyre age >= 1", f"min {df.tyre_age.min()}", (df.tyre_age >= 1).all())
    res = raw["session_result"]
    win = res[res.position == 1].set_index("session_key").number_of_laps
    dist = df.groupby("session_key").race_laps.first()
    add("race_laps = laps completed by the winner",
        f"{(dist != win.reindex(dist.index)).sum()} mismatches",
        (dist == win.reindex(dist.index)).all())
    from f1tyres.clean import shortened_after_start
    sh = shortened_after_start(raw)
    sh = sh[sh.session_key.isin(set(df.session_key))]          # dry races in the table
    bad = sh[~sh.aborted_start]
    add("race distance known at the start (shortened only by an aborted start, no leak in race_laps)",
        ", ".join(f"{y} {c} {int(f)}/{int(n)}" for y, c, f, n in
                  sh[["year", "circuit_short_name", "final", "scheduled"]].values) or "none shortened",
        bad.empty)
    beyond = (df.lap_number > df.race_laps).sum()
    add("no lap beyond race distance", f"{beyond}", beyond == 0)
    r = (df.groupby("race_id").agg(circuit=("circuit", "first"), date=("race_date", "first"),
                                    prev=("circuit_prev_wear", "first")).sort_values("date"))
    r["earlier"] = r.groupby("circuit").cumcount()
    wrong = (r.prev.isna() & (r.earlier > 0)).sum() + (r.prev.notna() & (r.earlier == 0)).sum()
    add("circuit history missing exactly at a circuit's first race",
        f"{int((r.earlier == 0).sum())} first visits, {wrong} wrong", wrong == 0)
    grade = df.c_grade.isna().groupby(df.year).mean().mul(100).round(1)
    add("Pirelli grade complete for train/val/test years",
        str(grade.to_dict()), grade.reindex([2023, 2024, 2025]).fillna(0).eq(0).all())
    return rows


def run(df: pd.DataFrame | None = None) -> pd.DataFrame:
    raw = load_raw()
    if df is None:
        if not C.MODEL_TABLE.exists():      # fresh clone: build the clean table first
            from f1tyres.clean import main as build
            build()
        df = pd.read_parquet(C.MODEL_TABLE)
    out = pd.DataFrame(check_raw(raw) + check_table(df, raw))
    out.insert(0, "table", ["raw"] * len(check_raw(raw)) + ["clean"] * (len(out) - len(check_raw(raw))))
    return out


def main() -> None:
    out = run()
    with pd.option_context("display.max_colwidth", 70, "display.width", 160):
        print(out.to_string(index=False))
    fails = (out.status == "FAIL").sum()
    print(f"\n{fails} failed, {(out.status == 'warn').sum()} warnings (known source limitations)")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
