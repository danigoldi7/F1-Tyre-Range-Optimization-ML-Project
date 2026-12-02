"""Small, fast checks on the pieces that could silently break the methodology."""

import numpy as np
import pandas as pd
import pytest

from f1tyres import config as C
from f1tyres.clean import _grade, neutralised_laps
from f1tyres.split import assign_split, race_ordered_folds
from f1tyres.train import CompoundWearLine, CompoundWearLineL1, model_ladder


def test_grade_reads_the_compound_actually_used():
    assert _grade("SOFT", "C1", "C2", "C3") == 3.0
    assert _grade("HARD", "C1", "C2", "C3") == 1.0
    assert np.isnan(_grade("SOFT", None, None, None))


def _rc(rows):
    return pd.DataFrame(
        [{"session_key": 1, "lap_number": float(lap), "message": msg,
          "date": f"2025-01-01T10:{i:02d}:00+00:00"} for i, (lap, msg) in enumerate(rows)])


def test_neutralised_laps_fill_the_whole_period_plus_restart():
    rc = _rc([(10, "SAFETY CAR DEPLOYED"), (13, "SAFETY CAR IN THIS LAP"),
              (30, "VSC DEPLOYED"), (31, "VSC ENDING")])
    laps = set(neutralised_laps(rc).lap_number)
    assert laps == set(range(10, 13 + C.RESTART_LAPS + 1)) | set(range(30, 31 + C.RESTART_LAPS + 1))


def test_red_flag_does_not_stay_open_until_a_later_vsc():
    # Zandvoort 2026: red flag on lap 2, VSC on laps 55-57. Laps 3+RED..54 are racing laps.
    rc = _rc([(2, "RED FLAG - RACE SUSPENDED"), (55, "VSC DEPLOYED"), (57, "VSC ENDING")])
    laps = set(neutralised_laps(rc).lap_number)
    assert laps == set(range(2, 2 + C.RED_FLAG_LAPS)) | set(range(55, 57 + C.RESTART_LAPS + 1))
    assert 30 not in laps


def test_vsc_end_does_not_close_a_safety_car():
    rc = _rc([(10, "SAFETY CAR DEPLOYED"), (11, "VSC ENDING"), (14, "SAFETY CAR IN THIS LAP")])
    assert set(range(10, 15)) <= set(neutralised_laps(rc).lap_number)


def test_vsc_starting_and_ending_on_one_lap():
    rc = _rc([(70, "VSC DEPLOYED"), (70, "VSC ENDING")])
    assert set(neutralised_laps(rc).lap_number) == set(range(70, 70 + C.RESTART_LAPS + 1))


def _races(n_per_year=24, years=(2023, 2024, 2025, 2026)):
    rows = []
    for y in years:
        for r in range(1, n_per_year + 1):
            rows.append({"year": y, "round": r, "race_id": f"{y}-{r:02d}",
                         "race_date": pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=7 * r)})
    return pd.DataFrame(rows)


def test_split_is_by_whole_race_and_in_time_order():
    df = _races()
    s = assign_split(df)
    assert set(s) == {"train", "val", "test", "stress"}
    assert df[s == "train"].year.max() < 2025
    assert df[s == "val"]["round"].max() < df[s == "test"]["round"].min()
    assert not set(df[s == "val"].race_id) & set(df[s == "test"].race_id)


def test_cv_folds_never_train_on_the_future():
    df = _races(years=(2023, 2024))
    dates = df.race_date.to_numpy()
    for tr, va in race_ordered_folds(df, n_folds=4, min_train_races=20):
        assert dates[tr].max() < dates[va].min()


def _toy(n=400, seed=C.SEED):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "compound": rng.choice(C.SLICKS, n),
        "circuit": rng.choice(["A", "B", "C"], n),
        "team": rng.choice(["X", "Y"], n),
        "c_grade": rng.integers(1, 6, n).astype(float),
        "tyre_age": rng.integers(1, 40, n),
        "tyre_age_at_start": rng.integers(0, 5, n),
        "lap_frac": rng.uniform(0, 1, n),
        "circuit_type": rng.choice(["street", "permanent"], n),
        "stint_number": rng.integers(1, 4, n),
        "race_laps": rng.integers(44, 78, n),
        "circuit_prev_wear": rng.uniform(0, 0.1, n),
        "circuit_prev_track_temp": rng.uniform(20, 50, n),
        "circuit_prev_lap_time": rng.uniform(70, 110, n),
        "team_prev_wear": rng.uniform(0, 0.1, n),
        "softest_grade": rng.integers(3, 6, n).astype(float),
        "grade_spread": 2.0,
        "forecast_air_temp": rng.uniform(10, 35, n),
        "driver": rng.choice(["VER", "HAM", "LEC"], n),
        "season": rng.choice([2023, 2024], n),
        "team_compound_prev_wear": rng.uniform(0, 0.1, n),
        "practice_driver_wear": rng.uniform(0, 0.1, n),
        "practice_team_wear": rng.uniform(0, 0.1, n),
        "driver_prev_wear": rng.uniform(0, 0.1, n),
        "circuit_compound_prev_wear": rng.uniform(0, 0.1, n),
    })
    rate = df.compound.map({"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03})
    df[C.TARGET] = rate * df.tyre_age + rng.normal(0, 0.1, n)
    return df


def test_wear_line_recovers_known_slopes():
    df = _toy()
    m = CompoundWearLine().fit(df[C.FEATURES], df[C.TARGET])
    assert m.lines_["SOFT"][0] == pytest.approx(0.10, abs=0.01)
    assert m.lines_["HARD"][0] == pytest.approx(0.03, abs=0.01)


def test_l1_wear_line_resists_outliers():
    df = _toy()
    old = (df.tyre_age > df.tyre_age.quantile(0.9)).to_numpy()
    df.loc[old & (np.arange(len(df)) % 4 == 0), C.TARGET] -= 4.0  # a few big negative glitches
    m = CompoundWearLineL1().fit(df[C.FEATURES], df[C.TARGET])
    assert m.lines_["SOFT"][0] == pytest.approx(0.10, abs=0.01)
    assert m.lines_["HARD"][0] == pytest.approx(0.03, abs=0.01)


def test_every_ladder_model_fits_and_predicts():
    df = _toy()
    df.loc[::7, "c_grade"] = np.nan  # imputer must cope
    df.loc[::5, ["circuit_prev_wear", "circuit_prev_track_temp", "circuit_prev_lap_time"]] = np.nan
    df.loc[::3, ["practice_driver_wear", "team_compound_prev_wear"]] = np.nan
    for name, model in model_ladder().items():
        pred = model.fit(df[C.FEATURES], df[C.TARGET]).predict(df[C.FEATURES])
        assert len(pred) == len(df) and np.isfinite(pred).all(), name


def test_history_uses_only_earlier_races():
    from f1tyres.clean import add_history_features
    rows = []
    dates = ["2023-03-01", "2024-03-01", "2025-03-01"]
    for k, date in enumerate(dates):            # 3 visits to circuit A, wear 0.01/0.02/0.03
        for driver in range(10):                # enough laps per tyre age for wear_rate
            for age in range(1, 21):
                rows.append({"race_id": f"r{k}", "circuit": "A", "race_date": pd.Timestamp(date),
                             "team": "X", "driver": f"D{driver}", "compound": "HARD",
                             "tyre_age": age, "track_temperature": 30.0 + k,
                             "lap_duration": 90.0, C.TARGET: (k + 1) * 0.01 * age})
    df = pd.DataFrame(rows)
    out = add_history_features(df).groupby("race_id").first()
    assert np.isnan(out.loc["r0", "circuit_prev_wear"])              # first visit: no history
    assert out.loc["r1", "circuit_prev_wear"] == pytest.approx(0.01)  # only race 0
    assert out.loc["r2", "circuit_prev_wear"] == pytest.approx(0.015, abs=1e-3)  # races 0+1
    assert out.loc["r1", "circuit_prev_track_temp"] == 30.0           # never its own race


def test_fill_history_is_fitted_on_training_rows_only():
    from f1tyres.features import HISTORY_COLS, FillHistory
    train = pd.DataFrame({c: [1.0, 3.0, np.nan] for c in HISTORY_COLS})
    other = pd.DataFrame({c: [np.nan, 100.0] for c in HISTORY_COLS})
    out = FillHistory().fit(train).transform(other)
    assert out.loc[0, "circuit_prev_wear"] == 2.0     # training median, not 100
    assert list(out.first_visit) == [1.0, 0.0]


def test_forecast_uses_the_race_window_only():
    from f1tyres.forecast import VARIABLE, race_window_mean
    hourly = {"time": [f"2025-03-16T{h:02d}:00" for h in range(24)],
              VARIABLE: [float(h) for h in range(24)]}
    start = pd.Timestamp("2025-03-16T04:00:00+00:00")
    assert race_window_mean(hourly, start) == 4.5        # mean of 04:00 and 05:00


def test_walk_forward_trains_on_every_earlier_race_and_never_the_future():
    from f1tyres.walkforward import walk_forward_folds
    df = _races()
    s = assign_split(df)
    folds = list(walk_forward_folds(df, split="val"))
    val_races = df[s == "val"].race_id
    assert [df.race_id.iloc[va].unique().item() for _, va in folds] == sorted(val_races)
    dates = df.race_date.to_numpy()
    for tr, va in folds:
        assert dates[tr].max() < dates[va].min()                 # never the future
        assert set(s.iloc[tr]) <= {"train", "val"}               # never test or stress
        assert len(tr) == (dates < dates[va].min()).sum()        # every earlier race
    last_tr, _ = folds[-1]
    assert (s.iloc[last_tr] == "val").sum() == len(val_races) - 1  # learns the new season


def test_recency_weights_halve_every_halflife_races():
    from f1tyres.walkforward import recency_weights
    dates = pd.Series(pd.to_datetime(["2024-03-01", "2024-03-08", "2024-03-15", "2024-03-15"]))
    assert list(recency_weights(dates, halflife=1)) == [0.25, 0.5, 1.0, 1.0]  # latest race = 1
    assert list(recency_weights(dates, halflife=None)) == [1.0] * 4


@pytest.mark.parametrize("rule", [CompoundWearLine, CompoundWearLineL1])
def test_wear_lines_follow_the_heavily_weighted_laps(rule):
    old, new = _toy(seed=1), _toy(seed=2)
    new[C.TARGET] *= 2                                   # the new season wears twice as fast
    df = pd.concat([old, new], ignore_index=True)
    w = np.r_[np.full(len(old), 1e-3), np.ones(len(new))]
    m = rule().fit(df[C.FEATURES], df[C.TARGET], sample_weight=w)
    assert m.lines_["SOFT"][0] == pytest.approx(0.20, abs=0.02)


def test_every_candidate_accepts_sample_weights():
    from f1tyres.walkforward import candidates, fit_weighted
    df = _toy()
    w = np.linspace(0.1, 1, len(df))
    for name, model in candidates().items():
        pred = fit_weighted(model, df[C.FEATURES], df[C.TARGET], w).predict(df[C.FEATURES])
        assert np.isfinite(pred).all(), name


def test_recency_study_reports_the_cv_chosen_halflife():
    from f1tyres.walkforward import recency_study
    races = _races(n_per_year=12, years=(2023, 2024, 2025))  # 24 train races, val = 2025 1-12
    df = _toy(n=len(races) * 30).assign(**races.loc[np.repeat(races.index, 30)].reset_index(drop=True))
    out = recency_study(df, {"rule": CompoundWearLine()}, halflives=(None, 6))
    row = out.iloc[0]
    assert row.cv_weighted == min(row["cv_hl_None"], row["cv_hl_6"])
    assert row.halflife in ("none", "6")                        # a label, never NaN or 6.0
    assert row.walk_weighted == row[f"walk_hl_{'None' if row.halflife == 'none' else 6}"]


def _stint_laps(slopes=(0.10, 0.05, 0.02, 0.05), n_laps=20, seed=C.SEED):
    """One stint per slope: loss = slope x age + small noise, two stints per circuit."""
    rng = np.random.default_rng(seed)
    base = _toy(n=1).iloc[0].to_dict()
    rows = []
    for k, slope in enumerate(slopes):
        for age in range(1, n_laps + 1):
            rows.append({**base, "race_id": f"r{k}", "driver": "VER", "stint_number": 1,
                         "year": 2024, "round": k + 1, "race_date": pd.Timestamp("2024-03-01") + pd.Timedelta(days=7 * k),
                         "circuit": f"C{k // 2}", "compound": "MEDIUM", "tyre_age": age,
                         "lap_frac": age / 60, C.TARGET: slope * age + rng.normal(0, 0.02)})
    return pd.DataFrame(rows)


def test_stint_table_has_one_row_per_stint_with_its_wear_slope():
    from f1tyres.stints import build_stints
    laps = _stint_laps()
    short = laps[laps.race_id == "r0"].head(4).assign(race_id="r9")   # too few laps: dropped
    st = build_stints(pd.concat([laps, short], ignore_index=True))
    assert list(st.race_id) == ["r0", "r1", "r2", "r3"]
    assert st.wear_slope.to_numpy() == pytest.approx([0.10, 0.05, 0.02, 0.05], abs=0.005)
    assert "tyre_age" not in st and st.n_laps.eq(20).all()


def test_wear_slope_ignores_a_few_wild_laps():
    from f1tyres.stints import wear_slope
    age = np.arange(1, 21)
    loss = 0.05 * age
    loss[[16, 18]] -= 4.0                                              # traffic / tyre saving
    assert wear_slope(age, loss) == pytest.approx(0.05, abs=0.005)


def test_tyre_range_in_laps():
    from f1tyres.stints import tyre_range
    out = tyre_range(np.array([0.08, 0.02, 0.0, -0.01]), pit_loss=20, cap=60)
    assert out == pytest.approx([np.sqrt(500), np.sqrt(2000), 60, 60])


def test_circuit_adjustment_shrinks_toward_the_compound_median():
    from f1tyres.stints import CircuitShrunkSlope, build_stints
    st = build_stints(_stint_laps())
    X, y = st, st.wear_slope
    far = CircuitShrunkSlope(shrink=1e9).fit(X, y).predict(X)          # no circuit effect
    near = CircuitShrunkSlope(shrink=0).fit(X, y).predict(X)           # circuit mean
    assert far == pytest.approx([np.median(y)] * 4, abs=1e-6)
    assert near[:2] == pytest.approx([0.075] * 2, abs=0.005)          # first circuit: (0.10 + 0.05) / 2
    assert near[2:] == pytest.approx([0.035] * 2, abs=0.005)


def test_every_stint_model_fits_and_predicts():
    from f1tyres.stints import build_stints, stint_ladder
    rng = np.random.default_rng(C.SEED)
    st = build_stints(_stint_laps(slopes=tuple(rng.uniform(0.01, 0.12, 30))))
    for name, model in stint_ladder(shrink=10).items():
        pred = model.fit(st, st.wear_slope).predict(st)
        assert len(pred) == len(st) and np.isfinite(pred).all(), name


def test_split_half_agrees_on_clean_stints():
    from f1tyres.stints import split_half
    h = split_half(_stint_laps(slopes=(0.12, 0.08, 0.04, 0.02)))
    assert h["slope_corr"] > 0.95 and h["slope_mae"] < 0.01


def test_stint_metrics_scores_rate_and_total_per_stint():
    from f1tyres.errors import stint_metrics
    laps = _stint_laps(slopes=(0.10, 0.05, 0.02, 0.05))
    short = laps[laps.race_id == "r0"].head(4).assign(race_id="r9")     # no measurable rate
    laps = pd.concat([laps, short], ignore_index=True)
    perfect = laps[C.TARGET].to_numpy()
    flat = 0.05 * laps.tyre_age.to_numpy()                             # one rate for every stint
    out = stint_metrics(laps, {"perfect": perfect, "flat": flat})
    assert out.loc["perfect", ["lap_mae", "rate_mae", "stint_total_mae_s"]].tolist() == [0, 0, 0]
    assert out.loc["flat", "stints"] == 5 and out.loc["flat", "stints_with_rate"] == 4
    assert out.loc["flat", "rate_mae"] == pytest.approx((0.05 + 0 + 0.03 + 0) / 4, abs=0.005)
    # first stint: actual 0.10 x (1+...+20) = 21 s, predicted 10.5 s
    assert out.loc["flat", "stint_total_mae_s"] > out.loc["flat", "stint_lap_mae_s"]
