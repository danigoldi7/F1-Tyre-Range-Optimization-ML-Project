"""The pit table must build inputs from laps <= L only, and the target from laps L+1..L+3."""

from types import SimpleNamespace

import pandas as pd

from f1tyres.pitpredict import NUMERIC, TARGET, TyreLifeRule, race_rows


def _race():
    t0 = pd.Timestamp("2024-03-01 15:00", tz="UTC")
    laps, stints = [], []
    for d, pit in [(1, 20), (2, 22), (3, 25), (4, 30)]:
        t = t0 + pd.Timedelta(seconds=d)
        for lap in range(1, 51):
            dur = 90.0 + 0.05 * (lap - (0 if lap <= pit else pit)) + (20 if lap in (pit, pit + 1) else 0)
            laps.append({"driver_number": d, "lap_number": lap, "date_start": t.isoformat(), "lap_duration": dur})
            t += pd.Timedelta(seconds=dur)
        stints += [{"driver_number": d, "stint_number": 1, "lap_start": 1, "lap_end": pit, "compound": "MEDIUM",
                    "tyre_age_at_start": 0},
                   {"driver_number": d, "stint_number": 2, "lap_start": pit + 1, "lap_end": 50, "compound": "HARD",
                    "tyre_age_at_start": 0}]
    meta = SimpleNamespace(race_id="r", year=2024, round=1, race_date=t0, circuit="X", circuit_type="permanent",
                           race_laps=50)
    return meta, pd.DataFrame(laps), pd.DataFrame(stints)


def test_target_marks_the_three_laps_before_each_stop():
    meta, laps, stints = _race()
    rows = race_rows(meta, laps, stints, set(), 22.0)
    car1 = rows[rows.driver_number == 1].set_index("lap")[TARGET]
    assert car1.loc[[17, 18, 19]].tolist() == [1, 1, 1]       # pits on lap 20
    assert car1.loc[16] == 0 and car1.loc[20] == 0


def test_inputs_ignore_everything_after_lap_L():
    meta, laps, stints = _race()
    base = race_rows(meta, laps, stints, set(), 22.0).set_index(["driver_number", "lap"])
    later = laps.copy()
    later.loc[later.lap_number > 24, "lap_duration"] += 5.0
    stints2 = stints.copy()
    stints2.loc[(stints2.driver_number == 4) & (stints2.stint_number == 1), "lap_end"] = 35   # car 4 pits later
    stints2.loc[(stints2.driver_number == 4) & (stints2.stint_number == 2), "lap_start"] = 36
    changed = race_rows(meta, later, stints2, set(), 22.0).set_index(["driver_number", "lap"])
    common = [k for k in base.index if k[1] <= 24 and k in changed.index]
    cols = [c for c in NUMERIC if c not in ("gap_ahead", "gap_behind", "position")]
    pd.testing.assert_frame_equal(base.loc[common, cols], changed.loc[common, cols])


def test_tyre_life_rule_learns_higher_risk_on_old_tyres():
    X = pd.DataFrame({"compound": ["SOFT"] * 200, "tyre_age": list(range(1, 21)) * 10})
    y = (X.tyre_age >= 15).astype(int)
    p = TyreLifeRule(m=1).fit(X, y).predict_proba(pd.DataFrame({"compound": ["SOFT", "SOFT"], "tyre_age": [3, 18]}))[:, 1]
    assert p[1] > 0.8 and p[0] < 0.2


def test_isotonic_calibration_fixes_overconfidence_and_keeps_the_order():
    import numpy as np

    from f1tyres.pitpredict import fit_calibrator

    rng = np.random.default_rng(0)
    true = rng.uniform(0, 0.4, 5000)
    y = (rng.uniform(size=5000) < true).astype(int)
    raw = np.clip(true * 1.6, 0, 1)                          # over-confident
    cal = fit_calibrator(raw, y, "isotonic")(raw)
    assert abs(cal.mean() - y.mean()) < 0.01
    assert np.all(np.diff(cal[np.argsort(raw)]) >= -1e-12)   # monotone: the ranking is kept


# --- Chronological counterfactuals (the leak the lap-number test above could not see) ----------

def _two_cars(b_pit: int, b_extra_lap: int | None = None):
    """Car 1 leads; car 2 runs 1.5 s behind and pits on lap ``b_pit``. Car 2 crosses every lap AFTER
    car 1, so at the end of car 1's lap L nothing car 2 does on its own lap L is known yet."""
    t0 = pd.Timestamp("2024-03-01 15:00", tz="UTC")
    laps, stints = [], []
    for d, start, pit in [(1, 0.0, 30), (2, 1.5, b_pit)]:
        t = t0 + pd.Timedelta(seconds=start)
        for lap in range(1, 51):
            dur = 90.0 + (20.0 if lap in (pit, pit + 1) else 0.0) + (3.0 if (d == 2 and lap == b_extra_lap) else 0.0)
            laps.append({"driver_number": d, "lap_number": lap, "date_start": t.isoformat(), "lap_duration": dur})
            t += pd.Timedelta(seconds=dur)
        stints += [{"driver_number": d, "stint_number": 1, "lap_start": 1, "lap_end": pit, "compound": "MEDIUM",
                    "tyre_age_at_start": 0},
                   {"driver_number": d, "stint_number": 2, "lap_start": pit + 1, "lap_end": 50, "compound": "HARD",
                    "tyre_age_at_start": 0}]
    meta = SimpleNamespace(race_id="r", year=2024, round=1, race_date=t0, circuit="X", circuit_type="permanent",
                           race_laps=50)
    return meta, pd.DataFrame(laps), pd.DataFrame(stints)


def _car1(rows_fn, *args, upto: int):
    rows = rows_fn(*args, set(), 22.0)
    return rows[(rows.driver_number == 1) & (rows.lap <= upto)].set_index("lap")[NUMERIC + [TARGET]].sort_index()


def test_rival_stop_after_prediction_time_changes_no_input():
    """Car 2 pits on lap 10 or on lap 11. Both happen after car 1 ends lap 10, so none of car 1's
    inputs up to lap 10 may change (gaps, position and field shares included)."""
    from f1tyres.pitpredict import race_rows_causal

    a = _car1(race_rows_causal, *_two_cars(10), upto=10)
    b = _car1(race_rows_causal, *_two_cars(11), upto=10)
    pd.testing.assert_frame_equal(a, b)


def test_rival_lap_time_after_prediction_time_changes_no_input():
    from f1tyres.pitpredict import race_rows_causal

    a = _car1(race_rows_causal, *_two_cars(40), upto=10)
    b = _car1(race_rows_causal, *_two_cars(40, b_extra_lap=10), upto=10)   # car 2's lap 10: 3 s slower
    pd.testing.assert_frame_equal(a, b)


def test_the_original_table_did_leak_a_rivals_future_stop():
    """Guards the guard: the counterfactual above does catch the original race_rows."""
    a = _car1(race_rows, *_two_cars(10), upto=10)
    b = _car1(race_rows, *_two_cars(11), upto=10)
    assert not a.equals(b)


def test_causal_table_matches_the_original_on_own_car_inputs():
    from f1tyres.pitpredict import race_rows_causal

    meta, laps, stints = _race()
    old = race_rows(meta, laps, stints, set(), 22.0).set_index(["driver_number", "lap"]).sort_index()
    new = race_rows_causal(meta, laps, stints, set(), 22.0).set_index(["driver_number", "lap"]).sort_index()
    own = ["tyre_age", "stint_lap", "stops_so_far", "two_compounds_used", "laps_left", "lap_frac",
           "pace_trend", "last_lap_delta", "neutral_now", "neutral_prev", "pit_loss", "race_laps", TARGET]
    pd.testing.assert_frame_equal(old[own], new.loc[old.index, own])
