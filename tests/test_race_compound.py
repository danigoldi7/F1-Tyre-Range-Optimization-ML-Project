"""Checks on the race x compound target and its models."""

import numpy as np
import pandas as pd

from f1tyres import config as C
from f1tyres.race_compound import CompoundMedian, ShrunkPractice, field_slope, practice_field


def _stints(slope, offsets, laps=12, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, off in enumerate(offsets):
        age = np.arange(1, laps + 1) + 3 * i          # stints start at different tyre ages
        loss = off + slope * age + rng.normal(0, noise, laps)
        rows += [{"race_id": "r", "driver": f"D{i}", "stint_number": 1, "tyre_age": a, C.TARGET: v}
                 for a, v in zip(age, loss)]
    return pd.DataFrame(rows)


def test_field_slope_ignores_stint_offsets():
    # Reference-lap noise shifts whole stints up or down; the shared slope must not move.
    laps = _stints(0.06, offsets=[-2.0, 0.0, 1.5, 3.0])
    assert abs(field_slope(laps) - 0.06) < 1e-6


def test_field_slope_is_robust_to_a_wild_lap():
    laps = _stints(0.05, offsets=[0, 1, -1], noise=0.05, seed=1)
    laps.loc[laps.index[-1], C.TARGET] += 4.0          # one traffic lap, +4 s
    assert abs(field_slope(laps) - 0.05) < 0.01


def test_practice_field_counts_each_team_once():
    raw = pd.DataFrame({"session_key": [1, 1, 1, 1], "compound": "SOFT",
                        "team_name": ["A", "A", "B", "C"], "practice_team_wear": [0.1, 0.1, 0.2, 0.9]})
    out = practice_field(raw).iloc[0]
    assert out.practice_field_teams == 3 and out.practice_field_wear == 0.2


def _table(n=30, seed=0):
    rng = np.random.default_rng(seed)
    comp = np.array(["SOFT", "MEDIUM", "HARD"])[np.arange(n) % 3]
    base = pd.Series(comp).map({"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04}).to_numpy()
    dev = rng.normal(0, 0.03, n)
    return pd.DataFrame({"compound": comp, "practice_field_wear": base + dev + 0.06,
                         "practice_field_teams": 10.0, "field_slope": base + 0.5 * dev})


def test_shrunk_practice_falls_back_to_the_rule_without_practice():
    t = _table()
    m = ShrunkPractice(k=1).fit(t, t.field_slope)
    no_practice = t.assign(practice_field_wear=np.nan, practice_field_teams=0.0)
    rule = CompoundMedian().fit(t, t.field_slope).predict(t)
    np.testing.assert_allclose(m.predict(no_practice), rule)


def test_shrunk_practice_uses_practice_when_it_carries_signal():
    t = _table()
    rule_err = np.abs(CompoundMedian().fit(t, t.field_slope).predict(t) - t.field_slope).mean()
    sp_err = np.abs(ShrunkPractice(k=1).fit(t, t.field_slope).predict(t) - t.field_slope).mean()
    assert sp_err < 0.5 * rule_err


def test_range_cap_holds_even_for_extreme_practice():
    from f1tyres.stints import tyre_range

    t = _table(seed=2)
    m = ShrunkPractice(k=1, fit_on="range", cap_q=0.9).fit(t, t.field_slope)
    wild = t.assign(practice_field_wear=-1.0, practice_field_teams=1.0)   # "no wear at all"
    pred = pd.Series(tyre_range(m.predict(wild)), index=t.index)
    cap = pd.Series(tyre_range(t.field_slope)).groupby(t.compound).quantile(0.9)
    assert (pred <= t.compound.map(cap) + 1e-6).all()


def test_practice_reference_uses_only_earlier_races():
    from f1tyres.race_compound import add_practice_reference

    t = pd.DataFrame({"race_date": pd.date_range("2025-03-01", periods=8, freq="14D"), "year": 2025,
                      "compound": "MEDIUM", "practice_field_wear": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]})
    ref = add_practice_reference(t)
    later_changed = add_practice_reference(t.assign(practice_field_wear=t.practice_field_wear.where(t.index < 5, 9.0)))
    cols = ["practice_ref_w3", "practice_ref_w6", "practice_ref_w12", "practice_ref_season"]
    pd.testing.assert_frame_equal(ref.loc[:5, cols], later_changed.loc[:5, cols])   # row 5 sees rows 0-4 only
    assert np.isnan(ref.loc[0, "practice_ref_w3"])                                   # first race: no history
    assert ref.loc[4, "practice_ref_w3"] == 0.3                                      # median of 0.2, 0.3, 0.4


def test_choose_skips_models_that_fail_the_guardrail():
    from f1tyres.race_compound import choose

    summary = pd.DataFrame({"model": ["compound_median", "grade_median", "fast_but_bad_on_soft", "safe"],
                            "cv_range_mae_laps": [11.0, 10.9, 8.6, 9.1]})
    guard = pd.DataFrame({"passes_guardrail": [False, False, True]},
                         index=["grade_median", "fast_but_bad_on_soft", "safe"])
    assert choose(summary, guard) == "safe"


def test_team_adjustment_equals_baseline_without_team_practice():
    from f1tyres.race_team import RaceBaseline, TeamAdjusted

    rng = np.random.default_rng(3)
    rows = []
    for r in range(30):
        for comp, base in [("SOFT", 0.08), ("MEDIUM", 0.06), ("HARD", 0.04)]:
            field = base + rng.normal(0, 0.02)
            for team in ["A", "B", "C"]:
                rows.append({"race_id": f"r{r}", "compound": comp, "team": team, "field_slope": field,
                             "practice_field_wear": field + 0.05, "practice_field_teams": 3.0,
                             "practice_ref_w6": base + 0.05, "practice_team_wear": np.nan,
                             "practice_team_laps": 0.0, "team_slope": field + rng.normal(0, 0.01)})
    t = pd.DataFrame(rows)
    base = ShrunkPractice(k=1, reference="practice_ref_w6")
    adj = TeamAdjusted(base, m=10).fit(t, t.team_slope)
    np.testing.assert_allclose(adj.predict(t), RaceBaseline(base).fit(t).predict(t))
    assert adj.coef_ == 0.0
