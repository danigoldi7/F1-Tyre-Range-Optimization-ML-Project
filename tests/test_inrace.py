"""The in-race table must keep inputs (laps <= decision lap) and target (laps after) apart."""

import numpy as np
import pandas as pd

from f1tyres.inrace import LIVE, TARGET, ShrunkObserved, rows_for_race


def _race(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(8):
        for stint, (start, end, comp) in enumerate([(2, 25, "MEDIUM"), (27, 60, "HARD")], start=1):
            for lap in range(start, end + 1):
                age = lap - start + 1
                rows.append({"race_id": "r", "year": 2024, "round": 1, "race_date": pd.Timestamp("2024-03-01"),
                             "circuit": "X", "circuit_type": "permanent", "driver": f"D{d}", "stint_number": stint,
                             "lap_number": lap, "tyre_age": age, "compound": comp, "race_laps": 60.0,
                             "loss_s": (0.07 if comp == "MEDIUM" else 0.04) * age + rng.normal(0, 0.05),
                             "track_temperature": 40.0, "c_grade": 3.0, "softest_grade": 4.0,
                             "forecast_air_temp": 25.0, "circuit_compound_prev_wear": np.nan})
    return pd.DataFrame(rows)


def _by_key(rows):
    return {(r["compound"], r["frac"]): r for r in rows}


def test_inputs_ignore_laps_after_the_decision_lap():
    race = _race()
    base = _by_key(rows_for_race(race))
    later = race.copy()
    later.loc[later.lap_number > 40, "loss_s"] += 3.0          # change only laps after 40% of 60 laps
    changed = _by_key(rows_for_race(later))
    for key in base:
        if key[1] <= 40 / 60 + 1e-9 and key in changed:
            for col in LIVE:
                a, b = base[key][col], changed[key][col]
                assert (np.isnan(a) and np.isnan(b)) or a == b, (key, col)


def test_target_ignores_laps_up_to_the_decision_lap():
    race = _race()
    base = _by_key(rows_for_race(race, fracs=(0.5,)))
    early = race.copy()
    early.loc[early.lap_number <= 30, "loss_s"] += 3.0         # change only laps up to the 50% cut
    changed = _by_key(rows_for_race(early, fracs=(0.5,)))
    for key in base:
        assert base[key][TARGET] == changed[key][TARGET]
    assert any(abs(base[k][TARGET] - 0.04) < 0.01 for k in base if k[0] == "HARD")   # recovers the true rate


def test_shrunk_observed_moves_toward_what_was_seen():
    X = pd.DataFrame({"compound": ["HARD"] * 4, "obs_slope": [0.10, 0.10, np.nan, 0.10],
                      "obs_laps": [10, 100, 50, 0]})
    m = ShrunkObserved(k=50).fit(X.assign(), pd.Series([0.04] * 4))
    p = m.predict(X)
    assert p[2] == 0.04 and p[3] == 0.04                        # nothing seen: the rule
    assert 0.04 < p[0] < p[1] < 0.10                            # more laps seen: closer to them


def test_gated_model_ignores_zero_or_negative_early_readings():
    from f1tyres.inrace import ShrunkObservedGated

    X = pd.DataFrame({"compound": ["HARD"] * 3, "obs_slope": [-0.03, 0.0, 0.10], "obs_laps": [100, 100, 100]})
    p = ShrunkObservedGated(k=25).fit(X, pd.Series([0.04] * 3)).predict(X)
    assert p[0] == 0.04 and p[1] == 0.04 and p[2] > 0.04


def test_observed_inputs_use_no_lap_after_the_decision_point():
    """causal_before: the cleaning of the laps seen so far (race median, stint reference) must not
    move when laps AFTER the decision lap change, e.g. a slow end of race or a stint cut short."""
    import numpy as np
    import pandas as pd

    from f1tyres.inrace import causal_before

    rng = np.random.default_rng(0)
    rows = []
    for d in range(1, 11):
        for lap in range(2, 51):
            rows.append({"race_id": "r", "driver": f"D{d}", "stint_number": 1, "lap_number": lap,
                         "compound": "MEDIUM", "tyre_age": lap, "lap_duration": 90 + 0.05 * lap + rng.normal(0, 0.2),
                         "track_temperature": 40.0})
    pool = pd.DataFrame(rows)
    pool["lap_fc"] = pool.lap_duration + 0.055 * pool.lap_number
    later = pool.copy()
    later.loc[later.lap_number > 20, "lap_duration"] += 8.0           # a very slow second half
    later = later[~((later.driver == "D3") & (later.lap_number > 21))]  # D3's stint ends early
    later["lap_fc"] = later.lap_duration + 0.055 * later.lap_number
    pd.testing.assert_frame_equal(causal_before(pool, 20).reset_index(drop=True),
                                  causal_before(later, 20).reset_index(drop=True))
