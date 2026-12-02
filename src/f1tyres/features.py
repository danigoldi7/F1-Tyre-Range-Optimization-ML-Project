"""Pre-race features: compound, C-grade, tyre age, circuit, team, race progress.

Every feature here is known before the race starts: the strategist knows the
compounds Pirelli brought (and their C-grades), the circuit, the car, and plans
stints by lap and tyre age. Race-day measurements (track temperature, lap times,
gaps) are deliberately left out of the model, so it can be used the night before.

Everything that learns from data (imputation, scaling, encoding) sits inside the
sklearn Pipeline returned by ``preprocessor``, so it is fitted on training folds only.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from f1tyres import config as C

HISTORY_COLS = ["circuit_prev_wear", "circuit_prev_track_temp", "circuit_prev_lap_time",
                "team_prev_wear", "team_compound_prev_wear", "practice_driver_wear",
                "practice_team_wear", "driver_prev_wear", "circuit_compound_prev_wear"]


class FillHistory(BaseEstimator, TransformerMixin):
    """Fill missing history features with their TRAINING median, and flag the row.

    History is missing at a circuit's first visit (all of 2023, for example). It must be
    filled *before* the wear terms multiply it by tyre age; otherwise age x NaN is filled
    with one constant and the age effect is lost. Medians are learned in ``fit`` only.
    """

    def fit(self, X: pd.DataFrame, y=None):
        # If a training fold has no history at all (e.g. 2023 only), fill with 0; the
        # first_visit flag then carries the information.
        self.medians_ = X[HISTORY_COLS].median().fillna(0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["first_visit"] = X["circuit_prev_wear"].isna().astype(float)
        X["no_practice_run"] = X["practice_driver_wear"].isna().astype(float)
        X[HISTORY_COLS] = X[HISTORY_COLS].fillna(self.medians_)
        return X


def add_wear_terms(X: pd.DataFrame) -> pd.DataFrame:
    """Shape terms a linear model needs to bend: age^2 and age x compound/grade.

    Row-wise only (no statistics from the data), so it cannot leak.
    """
    X = X.copy()
    age = X["tyre_age"]
    X["age_sq"] = age**2
    X["age_x_grade"] = age * X["c_grade"]
    for comp in C.SLICKS:
        X[f"age_x_{comp.lower()}"] = age * (X["compound"] == comp)
    # Rate features only matter multiplied by tyre age (a rate x laps = seconds lost).
    for rate in RATE_COLS:
        X[f"age_x_{rate}"] = age * X[rate]
    X["age_x_street"] = age * (X["circuit_type"] == "street")
    # Heat changes how FAST tyres wear: forecast temperature x tyre age.
    X["age_x_forecast_temp"] = age * X["forecast_air_temp"]
    return X


# Wear-rate features (s lost per lap of age): they matter multiplied by tyre age.
RATE_COLS = ["circuit_prev_wear", "team_prev_wear", "team_compound_prev_wear",
             "practice_driver_wear", "practice_team_wear", "driver_prev_wear",
             "circuit_compound_prev_wear"]


WEAR_TERMS = (["age_sq", "age_x_grade"] + [f"age_x_{c.lower()}" for c in C.SLICKS]
              + [f"age_x_{r}" for r in RATE_COLS] + ["age_x_street", "age_x_forecast_temp"])

# Which feature each wear term is built from, so dropping a feature drops its terms too.
WEAR_TERM_SOURCE = {
    "age_x_grade": "c_grade",
    **{f"age_x_{c.lower()}": "compound" for c in C.SLICKS},
    **{f"age_x_{r}": r for r in RATE_COLS},
    "age_x_street": "circuit_type",
    "age_x_forecast_temp": "forecast_air_temp",
}


def preprocessor(scale: bool = True, wear_terms: bool = True, drop: tuple[str, ...] = ()) -> Pipeline:
    """Impute + one-hot + (optionally) scale. Unknown circuits/teams map to all zeros.

    ``drop`` leaves features out of the model (e.g. ``("circuit",)``), together with the
    wear terms built from them. Used for the ridge variants and the feature ablation.
    """
    categorical = [c for c in C.CATEGORICAL if c not in drop]
    terms = [t for t in WEAR_TERMS if WEAR_TERM_SOURCE.get(t) not in drop] if wear_terms else []
    numeric = [c for c in C.NUMERIC if c not in drop] + ["first_visit", "no_practice_run"] + terms
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cols = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
            ("num", make_pipeline(*num_steps), numeric),
        ],
        verbose_feature_names_out=False,
    )
    steps = [("fill_history", FillHistory())]
    if wear_terms:
        steps.append(("wear_terms", FunctionTransformer(add_wear_terms)))
    return Pipeline(steps + [("columns", cols)])
