"""Quick attempts to beat the rule, scored two ways: CV inside train and on validation.

Shows the season shift: models that win inside 2023-24 lose on 2025.
Not logged to MLflow (exploratory); the ladder in train.py is the logged record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres.features import preprocessor
from f1tyres.split import split_frames
from f1tyres.train import NOT_IN_MODELS, CompoundWearLine, CompoundWearLineL1, cv_mae

DROP = ("circuit", *NOT_IN_MODELS)

# Robust, regularised LightGBM settings for noisy laps (MAE objective, small leaves).
REGULARISED = {"objective": "l1", "n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15,
               "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1,
               "colsample_bytree": 0.8}


def _lgbm(**params) -> Pipeline:
    from lightgbm import LGBMRegressor

    return Pipeline([
        ("prep", preprocessor(scale=False, wear_terms=False, drop=DROP)),
        ("model", LGBMRegressor(random_state=C.SEED, verbose=-1, **params)),
    ])


class MonotoneLGBM(BaseEstimator, RegressorMixin):
    """LightGBM where predicted loss can only rise with tyre age (physics prior).

    LightGBM forbids monotone constraints with the L1 objective, so this uses Huber,
    which is also robust to noisy laps.
    """

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X, y, sample_weight=None):
        from lightgbm import LGBMRegressor

        self.prep_ = preprocessor(scale=False, wear_terms=False, drop=DROP).fit(X, y)
        names = list(self.prep_[-1].get_feature_names_out())
        mono = [1 if n == "tyre_age" else 0 for n in names]
        self.model_ = LGBMRegressor(random_state=C.SEED, verbose=-1, monotone_constraints=mono,
                                    **(self.params or {})).fit(self.prep_.transform(X), y,
                                                              sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model_.predict(self.prep_.transform(X))


class RulePlusCorrection(BaseEstimator, RegressorMixin):
    """The rule's prediction plus a model trained on what the rule gets wrong."""

    def __init__(self, inner=None):
        self.inner = inner

    def fit(self, X, y, sample_weight=None):
        from f1tyres.walkforward import fit_weighted

        self.rule_ = CompoundWearLine().fit(X, y, sample_weight=sample_weight)
        self.inner_ = fit_weighted(clone(self.inner), X, np.asarray(y) - self.rule_.predict(X),
                                   sample_weight)
        return self

    def predict(self, X):
        return self.rule_.predict(X) + self.inner_.predict(X)


def candidates() -> dict:
    huber = {**REGULARISED, "objective": "huber", "alpha": 1.0}
    return {
        "rule (the bar)": CompoundWearLine(),
        "rule, median fit (L1)": CompoundWearLineL1(),
        "LightGBM, defaults": _lgbm(),
        "1. LightGBM, MAE objective + regularised": _lgbm(**REGULARISED),
        "2. + loss only rises with tyre age": MonotoneLGBM(huber),
        "3. rule + LightGBM correction": RulePlusCorrection(_lgbm(**REGULARISED)),
    }


def season_shift_table(df: pd.DataFrame) -> pd.DataFrame:
    """Each candidate: MAE by CV inside 2023-24, MAE on 2025 validation, old-tyre bias."""
    parts = split_frames(df)
    train, val = parts["train"], parts["val"]
    old = (val.tyre_age > 20).to_numpy()
    rows = []
    for name, model in candidates().items():
        cv = cv_mae(model, train)
        model.fit(train[C.FEATURES], train[C.TARGET])
        pred = model.predict(val[C.FEATURES])
        rows.append({
            "model": name,
            "CV inside 2023-24": cv,
            "validation 2025": mean_absolute_error(val[C.TARGET], pred),
            "bias, tyres > 20 laps": float((pred[old] - val[C.TARGET].to_numpy()[old]).mean()),
        })
    return pd.DataFrame(rows)
