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
