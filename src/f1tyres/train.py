"""Baseline ladder and models, logged as MLflow runs.

Checkpoint scope: every model is fitted on train (2023-24) and scored on
validation (2025 rounds 1-12). The test races stay closed.

    uv run python -m f1tyres.train
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres.features import preprocessor
from f1tyres.split import race_ordered_folds, split_frames


class CompoundWearLine(BaseEstimator, RegressorMixin):
    """Rule of thumb: each compound loses a fixed number of seconds per lap of age.

    Fits ``loss = a_c + b_c * tyre_age`` separately for SOFT / MEDIUM / HARD. This is
    the "each compound's mean wear" baseline from the proposal.
    """

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        self.lines_ = {}
        for comp in X["compound"].unique():
            m = (X["compound"] == comp).to_numpy()
            self.lines_[comp] = np.polyfit(X.loc[m, "tyre_age"], y[m], 1)
        self.fallback_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame):
        out = np.full(len(X), self.fallback_)
        for comp, (slope, icpt) in self.lines_.items():
            m = (X["compound"] == comp).to_numpy()
            out[m] = icpt + slope * X.loc[m, "tyre_age"].to_numpy()
        return out


def model_ladder() -> dict[str, Pipeline | BaseEstimator]:
    """Naive -> rule of thumb -> regularised linear. Every later model must beat these."""
    return {
        "mean": DummyRegressor(strategy="mean"),
        "compound_wear_line": CompoundWearLine(),
        # All 16 pre-race features, circuit identity included (one-hot).
        "ridge_all": ridge(),
        # Same, without circuit identity: with 1-2 past races per circuit, a circuit's
        # one-hot learns that race's noise (see EDA_Pipeline.ipynb, section 5).
        "ridge_no_circuit": ridge(drop=("circuit",)),
    }


def ridge(drop: tuple[str, ...] = ()) -> Pipeline:
    """Ridge regression on the pre-race features minus ``drop``; alpha picked by RidgeCV."""
    return Pipeline([
        ("prep", preprocessor(scale=True, wear_terms=True, drop=drop)),
        ("model", RidgeCV(alphas=np.logspace(-2, 3, 11))),
    ])


def cv_mae(model, train: pd.DataFrame, n_folds: int = 4) -> float:
    """Mean MAE over the race-ordered folds inside train (never touches val or test)."""
    scores = []
    for tr, va in race_ordered_folds(train, n_folds=n_folds):
        fold_train, fold_val = train.iloc[tr], train.iloc[va]
        model.fit(fold_train[C.FEATURES], fold_train[C.TARGET])
        scores.append(mean_absolute_error(fold_val[C.TARGET], model.predict(fold_val[C.FEATURES])))
    return float(np.mean(scores))


def feature_ablation(train: pd.DataFrame, base_drop: tuple[str, ...] = ("circuit",)) -> pd.DataFrame:
    """Drop one feature at a time from ridge and measure the change in train-CV MAE.

    Positive ``change`` = MAE got worse without the feature (the feature helps).
    Uses only the train races, so choosing features this way doesn't peek at validation.
    """
    base = cv_mae(ridge(drop=base_drop), train)
    candidates = [f for f in C.FEATURES if f not in base_drop and f != "tyre_age"]
    rows = [{"feature": f, "cv_mae_without": cv_mae(ridge(drop=base_drop + (f,)), train)}
            for f in candidates]
    out = pd.DataFrame(rows).assign(change=lambda d: d.cv_mae_without - base)
    out.attrs["base_cv_mae"] = base
    return out.sort_values("change", ascending=False).reset_index(drop=True)


def evaluate(name, model, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Fit on train, score on val. MAE is in seconds per lap."""
    model.fit(train[C.FEATURES], train[C.TARGET])
    pred = model.predict(val[C.FEATURES])
    return {
        "model": name,
        "val_mae": mean_absolute_error(val[C.TARGET], pred),
        "val_r2": r2_score(val[C.TARGET], pred),
        "train_mae": mean_absolute_error(train[C.TARGET], model.predict(train[C.FEATURES])),
    }


def run_baselines(df: pd.DataFrame, log_mlflow: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit the ladder, return a results table (sorted by val MAE) and the fitted models."""
    parts = split_frames(df)
    train, val = parts["train"], parts["val"]
    models = model_ladder()
    rows = [evaluate(name, m, train, val) for name, m in models.items()]
    results = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    if log_mlflow:
        _log(results, n_train=len(train), n_val=len(val))
    return results, models


def _log(results: pd.DataFrame, **params) -> None:
    import os

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{C.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("checkpoint-baselines")
    for row in results.itertuples(index=False):
        with mlflow.start_run(run_name=row.model):
            mlflow.log_params({"model": row.model, "seed": C.SEED, **params})
            mlflow.log_metrics({"val_mae": row.val_mae, "val_r2": row.val_r2,
                                "train_mae": row.train_mae})


def main() -> None:
    df = pd.read_parquet(C.MODEL_TABLE)
    results, _ = run_baselines(df)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
