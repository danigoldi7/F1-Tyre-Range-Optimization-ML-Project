"""Small, fast checks on the pieces that could silently break the methodology."""

import numpy as np
import pandas as pd
import pytest

from f1tyres import config as C
from f1tyres.clean import _grade, neutralised_laps
from f1tyres.split import assign_split, race_ordered_folds
from f1tyres.train import CompoundWearLine, model_ladder


def test_grade_reads_the_compound_actually_used():
    assert _grade("SOFT", "C1", "C2", "C3") == 3.0
    assert _grade("HARD", "C1", "C2", "C3") == 1.0
    assert np.isnan(_grade("SOFT", None, None, None))


def test_neutralised_laps_fill_the_whole_period_plus_restart():
    rc = pd.DataFrame({
        "session_key": [1, 1, 1, 1],
        "lap_number": [10.0, 13.0, 30.0, 31.0],
        "message": ["SAFETY CAR DEPLOYED", "SAFETY CAR IN THIS LAP",
                    "VSC DEPLOYED", "VSC ENDING"],
    })
    laps = set(neutralised_laps(rc).lap_number)
    assert laps == set(range(10, 13 + C.RESTART_LAPS + 1)) | set(range(30, 31 + C.RESTART_LAPS + 1))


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
    })
    rate = df.compound.map({"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03})
    df[C.TARGET] = rate * df.tyre_age + rng.normal(0, 0.1, n)
    return df


def test_wear_line_recovers_known_slopes():
    df = _toy()
    m = CompoundWearLine().fit(df[C.FEATURES], df[C.TARGET])
    assert m.lines_["SOFT"][0] == pytest.approx(0.10, abs=0.01)
    assert m.lines_["HARD"][0] == pytest.approx(0.03, abs=0.01)


def test_every_ladder_model_fits_and_predicts():
    df = _toy()
    df.loc[::7, "c_grade"] = np.nan  # imputer must cope
    for name, model in model_ladder().items():
        pred = model.fit(df[C.FEATURES], df[C.TARGET]).predict(df[C.FEATURES])
        assert len(pred) == len(df) and np.isfinite(pred).all(), name
