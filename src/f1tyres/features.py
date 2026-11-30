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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from f1tyres import config as C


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
    return X


WEAR_TERMS = ["age_sq", "age_x_grade"] + [f"age_x_{c.lower()}" for c in C.SLICKS]


def preprocessor(
    scale: bool = True, wear_terms: bool = True, categorical: list[str] | None = None
) -> Pipeline:
    """Impute + one-hot + (optionally) scale. Unknown circuits/teams map to all zeros.

    ``categorical`` defaults to ``config.CATEGORICAL``; pass a shorter list to leave
    an identity column (e.g. circuit) out of the model.
    """
    categorical = C.CATEGORICAL if categorical is None else categorical
    numeric = C.NUMERIC + (WEAR_TERMS if wear_terms else [])
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cols = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
            ("num", make_pipeline(*num_steps), numeric),
        ],
        verbose_feature_names_out=False,
    )
    steps = [("wear_terms", FunctionTransformer(add_wear_terms))] if wear_terms else []
    return Pipeline(steps + [("columns", cols)])
