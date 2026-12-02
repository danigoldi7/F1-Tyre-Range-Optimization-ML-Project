"""Walk-forward evaluation: refit before every race on all races before it.

The static split trains once on 2023-24 and predicts all of 2025 blind. A strategist
planning race 8 of 2025 already has races 1-7, so here every validation race is
predicted by a model refitted on every earlier race (2023-24 plus earlier 2025 races).
It is still a split by time with no leakage: no fold ever sees its own race or a later one,
and the test and stress races are never used.

Refitting alone changed almost nothing (by round 11, 41 old races still outvote 9 new
ones), so the refit can also weight races by recency: a race ``k`` races back gets weight
``0.5 ** (k / halflife)``. The half-life is chosen per model by CV inside 2023-24 only.

    uv run python -m f1tyres.walkforward      # all rungs, logged to MLflow
    uv run python -m f1tyres.walkforward recency   # half-life study on the main rungs
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres.split import assign_split, race_ordered_folds

OLD_TYRE_LAPS = 20  # the pit decision is made past this tyre age (checkpoint section 3)

# Half-lives tried, in races (about 24 races a season). None = every race weighs the same.
HALFLIVES = (None, 48, 24, 12, 6)

# The rungs the half-life study runs on (the whole candidate list takes too long per grid).
RECENCY_MODELS = ("compound_wear_line", "compound_wear_line_l1", "ridge_no_circuit",
                  "lightgbm_default", "lightgbm_mae_regularised")


def recency_weights(race_dates: pd.Series, halflife: float | None) -> np.ndarray:
    """Weight of each training row: ``0.5 ** (races back / halflife)``.

    Races are counted back from the latest race in ``race_dates`` (weight 1), so pass
    only the rows the model is about to train on.
    """
    if halflife is None:
        return np.ones(len(race_dates))
    rank = pd.Series(race_dates).rank(method="dense").to_numpy()
    return 0.5 ** ((rank.max() - rank) / halflife)


def fit_weighted(model, X, y, sample_weight=None):
    """``model.fit`` with sample weights, routed to the last step of a Pipeline."""
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def _fit_on(model, rows: pd.DataFrame, halflife: float | None):
    w = None if halflife is None else recency_weights(rows.race_date, halflife)
    return fit_weighted(clone(model), rows[C.FEATURES], rows[C.TARGET], w)


def walk_forward_folds(df: pd.DataFrame, split: str = "val") -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """One fold per race of ``split``, in date order: train on every earlier race, predict it.

    Training rows come from the train and validation races only, so the test and stress
    races stay closed. Yields positional indices, like sklearn.
    """
    s = assign_split(df)
    usable = s.isin(["train", "val"]).to_numpy()
    races = df[s == split].groupby("race_id").race_date.first().sort_values()
    race_ids = df.race_id.to_numpy()
    for race, date in races.items():
        earlier = (df.race_date < date).to_numpy()
        yield np.flatnonzero(earlier & usable), np.flatnonzero(race_ids == race)


def walk_forward_predict(model, df: pd.DataFrame, split: str = "val",
                         halflife: float | None = None) -> pd.Series:
    """Predictions for every lap of ``split``, each race from a model refitted before it."""
    parts = []
    for tr, va in walk_forward_folds(df, split):
        fitted = _fit_on(model, df.iloc[tr], halflife)
        parts.append(pd.Series(fitted.predict(df[C.FEATURES].iloc[va]), index=df.index[va]))
    return pd.concat(parts)


def static_predict(model, df: pd.DataFrame, split: str = "val") -> pd.Series:
    """The checkpoint setup, for comparison: fit once on 2023-24, predict all of ``split``."""
    s = assign_split(df)
    train, target = df[s == "train"], df[s == split]
    fitted = clone(model).fit(train[C.FEATURES], train[C.TARGET])
    return pd.Series(fitted.predict(target[C.FEATURES]), index=target.index)


def candidates() -> dict:
    """The ladder plus the three ideas from experiments.py, under their ladder-style names."""
    from f1tyres.experiments import REGULARISED, MonotoneLGBM, RulePlusCorrection, _lgbm
    from f1tyres.train import model_ladder

    return {
        **model_ladder(),
        "lightgbm_mae_regularised": _lgbm(**REGULARISED),
        "lightgbm_monotone_age": MonotoneLGBM({**REGULARISED, "objective": "huber", "alpha": 1.0}),
        "rule_plus_lightgbm": RulePlusCorrection(_lgbm(**REGULARISED)),
    }


def compare(df: pd.DataFrame, models: dict | None = None,
            split: str = "val") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Static vs walk-forward for each model.

    Returns a summary (one row per model: MAE and old-tyre bias, both setups) and the
    per-lap predictions (columns ``<model>|static`` and ``<model>|walk``, plus the target),
    for slicing by race or tyre age.
    """
    models = models if models is not None else candidates()
    target = df[assign_split(df) == split]
    y = target[C.TARGET]
    old = (target.tyre_age > OLD_TYRE_LAPS).to_numpy()
    preds = target[["race_id", "race_date", "compound", "tyre_age", C.TARGET]].copy()
    rows = []
    for name, model in models.items():
        static = static_predict(model, df, split).loc[y.index]
        walk = walk_forward_predict(model, df, split).loc[y.index]
        preds[f"{name}|static"], preds[f"{name}|walk"] = static, walk
        rows.append({
            "model": name,
            "static_mae": mean_absolute_error(y, static),
            "walk_mae": mean_absolute_error(y, walk),
            "static_bias_old": float((static - y)[old].mean()),
            "walk_bias_old": float((walk - y)[old].mean()),
        })
    summary = (pd.DataFrame(rows).assign(change=lambda d: d.walk_mae - d.static_mae)
               .sort_values("walk_mae").reset_index(drop=True))
    summary.attrs.update(split=split, laps=len(target), races=target.race_id.nunique())
    return summary, preds


def recency_cv_mae(model, train: pd.DataFrame, halflife: float | None, n_folds: int = 4) -> float:
    """Train-CV MAE (race-ordered folds inside 2023-24) with recency weights in each fold."""
    scores = []
    for tr, va in race_ordered_folds(train, n_folds=n_folds):
        fitted = _fit_on(model, train.iloc[tr], halflife)
        fold = train.iloc[va]
        scores.append(mean_absolute_error(fold[C.TARGET], fitted.predict(fold[C.FEATURES])))
    return float(np.mean(scores))


def recency_study(df: pd.DataFrame, models: dict | None = None,
                  halflives=HALFLIVES, split: str = "val") -> pd.DataFrame:
    """For each model: train-CV MAE per half-life, the half-life CV picks, and its walk-forward
    validation MAE against the unweighted walk-forward.

    The pick uses the 2023-24 folds only. The validation MAE of every half-life is also
    returned (``walk_hl_<h>``) so the curve can be read, but it is not used to choose.
    """
    if models is None:
        models = {k: v for k, v in candidates().items() if k in RECENCY_MODELS}
    s = assign_split(df)
    train, target = df[s == "train"], df[s == split]
    y = target[C.TARGET]
    old = (target.tyre_age > OLD_TYRE_LAPS).to_numpy()
    rows = []
    for name, model in models.items():
        row = {"model": name}
        for h in halflives:
            row[f"cv_hl_{h}"] = recency_cv_mae(model, train, h)
            pred = walk_forward_predict(model, df, split, h).loc[y.index]
            row[f"walk_hl_{h}"] = mean_absolute_error(y, pred)
            row[f"bias_old_hl_{h}"] = float((pred - y)[old].mean())
        best = min(halflives, key=lambda h: row[f"cv_hl_{h}"])
        # Store the chosen values themselves, and the half-life as a label: a None/int column
        # would turn into floats (NaN, 48.0) and no longer name its cv_hl_ / walk_hl_ columns.
        row.update(halflife="none" if best is None else str(best),
                   cv_weighted=row[f"cv_hl_{best}"], walk_unweighted=row["walk_hl_None"],
                   walk_weighted=row[f"walk_hl_{best}"], bias_old_weighted=row[f"bias_old_hl_{best}"])
        rows.append(row)
    out = (pd.DataFrame(rows).assign(change=lambda d: d.walk_weighted - d.walk_unweighted)
           .sort_values("walk_weighted").reset_index(drop=True))
    out.attrs.update(split=split, laps=len(target), races=target.race_id.nunique(),
                     halflives=halflives)
    return out


def per_race_mae(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """MAE per race, in date order, static vs walk-forward: does the gain grow over the season?"""
    out = {}
    for name in models:
        for mode in ("static", "walk"):
            err = (preds[f"{name}|{mode}"] - preds[C.TARGET]).abs()
            out[f"{name}|{mode}"] = err.groupby(preds.race_id).mean()
    order = preds.groupby("race_id").race_date.first().sort_values().index
    return pd.DataFrame(out).loc[order]


def log_mlflow(summary: pd.DataFrame) -> str:
    """One MLflow run per model, tagged ``evaluation=walk_forward``, sharing a ``batch`` tag."""
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_EXPERIMENT, MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for row in summary.itertuples(index=False):
        with mlflow.start_run(run_name=f"{row.model} (walk-forward)"):
            mlflow.set_tags({"batch": batch, "evaluation": "walk_forward"})
            mlflow.log_params({"model": row.model, "seed": C.SEED, "split": summary.attrs["split"],
                               "refits": summary.attrs["races"], "n_val": summary.attrs["laps"]})
            mlflow.log_metrics({"val_mae": row.walk_mae, "static_val_mae": row.static_mae,
                                "bias_old_tyres": row.walk_bias_old,
                                "static_bias_old_tyres": row.static_bias_old})
    return batch


def log_recency_mlflow(study: pd.DataFrame) -> str:
    """One MLflow run per model at its CV-chosen half-life, tagged ``evaluation=walk_forward_recency``."""
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_EXPERIMENT, MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for row in study.itertuples(index=False):
        with mlflow.start_run(run_name=f"{row.model} (walk-forward, recency)"):
            mlflow.set_tags({"batch": batch, "evaluation": "walk_forward_recency"})
            mlflow.log_params({"model": row.model, "seed": C.SEED, "halflife_races": row.halflife,
                               "halflife_grid": str(study.attrs["halflives"]),
                               "split": study.attrs["split"], "refits": study.attrs["races"],
                               "n_val": study.attrs["laps"]})
            mlflow.log_metrics({"val_mae": row.walk_weighted,
                                "unweighted_val_mae": row.walk_unweighted,
                                "bias_old_tyres": row.bias_old_weighted,
                                "cv_mae": row.cv_weighted})
    return batch


def main() -> None:
    import sys

    df = pd.read_parquet(C.MODEL_TABLE)
    if sys.argv[1:] == ["recency"]:
        study = recency_study(df)
        batch = log_recency_mlflow(study)
        hl = study.attrs["halflives"]
        print("Train-CV MAE by half-life (races), 2023-24 folds:")
        print(study.set_index("model")[[f"cv_hl_{h}" for h in hl]].round(3).to_string())
        print("\nWalk-forward validation MAE by half-life (for reading only, not for choosing):")
        print(study.set_index("model")[[f"walk_hl_{h}" for h in hl]].round(3).to_string())
        print("\nAt the half-life chosen by train-CV:")
        print(study[["model", "halflife", "walk_unweighted", "walk_weighted", "change",
                     "bias_old_weighted"]].round(3).to_string(index=False))
        print(f"\nMLflow batch {batch}")
        return
    summary, _ = compare(df)
    summary.attrs["mlflow_batch"] = log_mlflow(summary)
    print(summary.round(3).to_string(index=False))
    print(f"\nMLflow batch {summary.attrs['mlflow_batch']}: {summary.attrs['races']} refits, "
          f"{summary.attrs['laps']} validation laps")


if __name__ == "__main__":
    main()
