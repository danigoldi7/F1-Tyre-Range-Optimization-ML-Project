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
from sklearn.linear_model import QuantileRegressor, RidgeCV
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

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        y = np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.lines_ = {}
        for comp in X["compound"].unique():
            m = (X["compound"] == comp).to_numpy()
            # polyfit weights the residuals, not their squares: sqrt gives weighted least squares
            self.lines_[comp] = np.polyfit(X.loc[m, "tyre_age"], y[m], 1, w=np.sqrt(w[m]))
        self.fallback_ = float(np.average(y, weights=w))
        return self

    def predict(self, X: pd.DataFrame):
        out = np.full(len(X), self.fallback_)
        for comp, (slope, icpt) in self.lines_.items():
            m = (X["compound"] == comp).to_numpy()
            out[m] = icpt + slope * X.loc[m, "tyre_age"].to_numpy()
        return out


class CompoundWearLineL1(CompoundWearLine):
    """The same rule, fitted to the median (L1) instead of the mean (least squares).

    We score with MAE, and the MAE-optimal prediction is the median, not the mean. Lap
    losses have heavy tails (traffic, tyre saving: -4.6 to +5 s), and the outliers flatten
    the least-squares line: for MEDIUM and HARD the median slope is 3-4x steeper. That flat
    line is what made the least-squares rule too optimistic about old tyres.
    """

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        y = np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.lines_ = {}
        for comp in X["compound"].unique():
            m = (X["compound"] == comp).to_numpy()
            q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs")
            q.fit(X.loc[m, ["tyre_age"]].to_numpy(), y[m], sample_weight=w[m])
            self.lines_[comp] = np.array([q.coef_[0], q.intercept_])  # polyfit order
        self.fallback_ = float(np.median(y))
        return self


# Columns kept in the data but left out of every model. ``season``: the model trains on
# 2023-24 and predicts 2025, a season it has never seen, so a number for the year can only
# extrapolate. In ridge it shifted every 2025 prediction by +1.3 s/lap (MAE 0.85 -> 1.89).
NOT_IN_MODELS = ("season",)

# The rungs in the order of the course's ladder: prior, rule, linear, GBDT with defaults.
LADDER_ORDER = ["mean", "compound_wear_line", "compound_wear_line_l1", "ridge_no_circuit", "ridge_all", "lightgbm_default"]


def model_ladder() -> dict[str, Pipeline | BaseEstimator]:
    """Prior -> rule of thumb -> regularised linear -> GBDT with defaults.

    Every later model must beat these. ``ridge_all`` is a diagnostic rung (the
    circuit one-hot), kept to show why circuit identity is left out.
    """
    return {
        "mean": DummyRegressor(strategy="mean"),
        "compound_wear_line": CompoundWearLine(),
        # Same rule fitted to the median: MAE is our metric, and lap losses are heavy-tailed.
        "compound_wear_line_l1": CompoundWearLineL1(),
        # All 16 pre-race features, circuit identity included (one-hot).
        "ridge_all": ridge(drop=NOT_IN_MODELS),
        # Same, without circuit identity: with 1-2 past races per circuit, a circuit's
        # one-hot learns that race's noise (see EDA_Pipeline.ipynb, section 5).
        "ridge_no_circuit": ridge(drop=("circuit", *NOT_IN_MODELS)),
        # GBDT with library defaults (no tuning yet), same features as ridge_no_circuit.
        "lightgbm_default": lightgbm_default(drop=("circuit", *NOT_IN_MODELS)),
    }


def lightgbm_default(drop: tuple[str, ...] = ()) -> Pipeline:
    """LightGBM with default hyper-parameters; one-hot inputs, no scaling needed."""
    from lightgbm import LGBMRegressor

    return Pipeline([
        ("prep", preprocessor(scale=False, wear_terms=False, drop=drop)),
        ("model", LGBMRegressor(random_state=C.SEED, verbose=-1)),
    ])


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


def feature_ablation(train: pd.DataFrame,
                     base_drop: tuple[str, ...] = ("circuit", *NOT_IN_MODELS)) -> pd.DataFrame:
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
        results.attrs["mlflow_batch"] = _log(results, n_train=len(train), n_val=len(val))
    return results, models


MLFLOW_URI = f"sqlite:///{C.ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "checkpoint-baselines"


def _log(results: pd.DataFrame, **params) -> str:
    """Log one MLflow run per rung. All runs of one call share a ``batch`` tag."""
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for row in results.itertuples(index=False):
        with mlflow.start_run(run_name=row.model):
            mlflow.set_tag("batch", batch)
            mlflow.log_params({"model": row.model, "seed": C.SEED,
                               "n_features": len(C.FEATURES), **params})
            mlflow.log_metrics({"val_mae": row.val_mae, "val_r2": row.val_r2,
                                "train_mae": row.train_mae})
    return batch


def logged_runs(batch: str) -> pd.DataFrame:
    """Read back the MLflow runs of one ladder batch (what `mlflow ui` shows)."""
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT],
                              filter_string=f"tags.batch = '{batch}'")
    cols = {"tags.mlflow.runName": "run", "metrics.val_mae": "val_mae",
            "metrics.train_mae": "train_mae", "params.n_train": "train_laps",
            "params.n_val": "val_laps", "run_id": "run_id"}
    return runs[list(cols)].rename(columns=cols).sort_values("val_mae").reset_index(drop=True)


def main() -> None:
    df = pd.read_parquet(C.MODEL_TABLE)
    results, _ = run_baselines(df)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
