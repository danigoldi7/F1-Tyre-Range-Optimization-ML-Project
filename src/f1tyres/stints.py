"""Stint-level target: predict each stint's wear rate, score it in laps of tyre range.

Per-lap MAE mostly measures lap noise (traffic, tyre saving), not whether the wear rate is
right. The pit decision needs the wear rate, so here:

    unit     one stint: a driver's laps on one set of tyres (race_id, driver, stint_number)
    target   wear_slope: seconds lost per lap of tyre age, a Theil-Sen (median of pairwise
             slopes) fit of the stint's loss_s on tyre_age, robust to a few wild laps
    metric   error in tyre range, in laps: the laps until the time lost to wear adds up to
             one pit stop, sqrt(2 * PIT_LOSS_S / slope), capped at MAX_RANGE_LAPS

The features are the lap table's pre-race features, which are the same on every lap of a
stint; tyre_age and lap_frac change lap to lap and are replaced by the stint's start.

    uv run python -m f1tyres.stints       # the stint-level ladder, logged to MLflow
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres.split import race_ordered_folds, split_frames

STINT_KEY = ["race_id", "driver", "stint_number"]
TARGET = "wear_slope"

# A slope needs enough laps over enough tyre age to be measured, not guessed.
MIN_LAPS = C.MIN_STINT_LAPS
MIN_AGE_SPAN = 5

PIT_LOSS_S = 20.0       # time a pit stop costs (proposal: "an extra stop costs ≈20 s")
MAX_RANGE_LAPS = 60     # longer than any race stint; flat or negative wear maps here

# Lap-varying features, replaced at stint level by the stint's start.
LAP_ONLY = ("tyre_age", "lap_frac")
STINT_FEATURES = [f for f in C.FEATURES if f not in LAP_ONLY] + ["start_lap_frac"]
ID_COLS = ["year", "round", "race_date", "circuit"]

# Left out of every model, as in the lap ladder (train.NOT_IN_MODELS) plus the stint start,
# which a pre-race plan only knows roughly.
NOT_IN_MODELS = ("season", "start_lap_frac")


def wear_slope(age, loss) -> float:
    """Seconds lost per lap of tyre age: the median of all pairwise slopes (Theil-Sen)."""
    return float(theilslopes(np.asarray(loss, float), np.asarray(age, float))[0])


def build_stints(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per stint with a measurable wear slope, its pre-race features and the target."""
    g = laps.groupby(STINT_KEY, sort=False)
    size = g.tyre_age.transform("size")
    span = g.tyre_age.transform("max") - g.tyre_age.transform("min")
    laps = laps[(size >= MIN_LAPS) & (span >= MIN_AGE_SPAN)]
    g = laps.groupby(STINT_KEY, sort=False)
    keep = [c for c in dict.fromkeys(ID_COLS + C.FEATURES) if c not in LAP_ONLY and c not in STINT_KEY]
    out = g[keep].first()
    out["start_lap_frac"] = g.lap_frac.min()
    out["n_laps"] = g.size()
    out["age_span"] = g.tyre_age.max() - g.tyre_age.min()
    out[TARGET] = g.apply(lambda s: wear_slope(s.tyre_age, s[C.TARGET]), include_groups=False)
    return out.reset_index()


def tyre_range(slope, pit_loss: float = PIT_LOSS_S, cap: float = MAX_RANGE_LAPS) -> np.ndarray:
    """Laps until wear has cost one pit stop: slope * n^2 / 2 = pit_loss, capped at ``cap``."""
    slope = np.asarray(slope, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        laps = np.sqrt(2 * pit_loss / slope)
    return np.where(slope > 0, np.minimum(laps, cap), cap)


def range_mae(y_slope, pred_slope) -> float:
    """MAE in laps of tyre range."""
    return mean_absolute_error(tyre_range(y_slope), tyre_range(pred_slope))


# --- Models -----------------------------------------------------------------------------

class CompoundMedianSlope(BaseEstimator, RegressorMixin):
    """The rule at stint level: every stint of a compound wears at that compound's median rate."""

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        self.slopes_ = y.groupby(X["compound"]).median().to_dict()
        self.fallback_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame):
        return X["compound"].map(self.slopes_).fillna(self.fallback_).to_numpy(float)


class CircuitShrunkSlope(BaseEstimator, RegressorMixin):
    """The rule plus a per-circuit offset, shrunk toward zero when the circuit has few stints.

    offset_c = sum of residuals at c / (stints at c + shrink). ``shrink`` is in stints:
    0 trusts each circuit's mean, a large value falls back to the compound rule.
    Residuals are clipped to their 5-95% range first, so a few wild stints can't set a circuit.
    """

    def __init__(self, shrink: float = 20.0):
        self.shrink = shrink

    def fit(self, X: pd.DataFrame, y):
        self.rule_ = CompoundMedianSlope().fit(X, y)
        resid = pd.Series(np.asarray(y, float) - self.rule_.predict(X), index=X.index)
        if len(resid) >= 20:
            resid = resid.clip(*resid.quantile([0.05, 0.95]))
        by = resid.groupby(X["circuit"])
        self.offsets_ = (by.sum() / (by.size() + self.shrink)).to_dict()
        return self

    def predict(self, X: pd.DataFrame):
        return self.rule_.predict(X) + X["circuit"].map(self.offsets_).fillna(0.0).to_numpy(float)


def _prep():
    from f1tyres.features import preprocessor

    # The lap preprocessor without the lap-only columns (their wear terms need tyre_age).
    return preprocessor(scale=True, wear_terms=False, drop=("circuit", *LAP_ONLY, *NOT_IN_MODELS))


class StintFrame(BaseEstimator):
    """Adds the lap-only columns back as NaN so the lap preprocessor's column list resolves."""

    def __init__(self, model=None):
        self.model = model

    def _frame(self, X):
        return X.assign(**{c: np.nan for c in LAP_ONLY if c not in X})

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(self._frame(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(self._frame(X))


def ridge() -> StintFrame:
    from sklearn.linear_model import RidgeCV

    return StintFrame(Pipeline([("prep", _prep()), ("model", RidgeCV(alphas=np.logspace(-2, 3, 11)))]))


def lightgbm() -> StintFrame:
    """LightGBM sized for ~1,800 stints: MAE objective, few leaves, strong regularisation."""
    from lightgbm import LGBMRegressor

    return StintFrame(Pipeline([("prep", _prep()), ("model", LGBMRegressor(
        objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED, verbose=-1))]))


SHRINK_GRID = (0, 5, 10, 20, 40, 80, 1e9)


def cv_range_mae(model, train: pd.DataFrame, n_folds: int = 4) -> float:
    """Range MAE (laps) over the race-ordered folds inside 2023-24."""
    scores = []
    for tr, va in race_ordered_folds(train, n_folds=n_folds):
        fitted = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr])
        scores.append(range_mae(train[TARGET].iloc[va], fitted.predict(train.iloc[va])))
    return float(np.mean(scores))


def pick_shrink(train: pd.DataFrame, grid=SHRINK_GRID) -> tuple[float, dict]:
    """The circuit shrinkage with the lowest train-CV range MAE (never looks at validation)."""
    scores = {k: cv_range_mae(CircuitShrunkSlope(k), train) for k in grid}
    return min(scores, key=scores.get), scores


def stint_ladder(shrink: float) -> dict:
    return {
        "compound_median_slope": CompoundMedianSlope(),
        "circuit_shrunk_slope": CircuitShrunkSlope(shrink),
        "ridge_stint": ridge(),
        "lightgbm_stint": lightgbm(),
    }


def evaluate(models: dict, train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on train stints, score val stints. Returns the summary and per-stint predictions."""
    y, true_range = val[TARGET], tyre_range(val[TARGET])
    preds = val[["race_id", "circuit", "driver", "compound", "n_laps", TARGET]].assign(true_range=true_range)
    rows = []
    for name, model in models.items():
        p = model.fit(train, train[TARGET]).predict(val)
        preds[f"{name}|slope"], preds[f"{name}|range"] = p, tyre_range(p)
        rows.append({
            "model": name,
            "range_mae_laps": range_mae(y, p),
            "range_bias_laps": float(np.mean(tyre_range(p) - true_range)),
            "slope_mae": mean_absolute_error(y, p),
            "cv_range_mae_laps": cv_range_mae(model, train),
            "train_range_mae_laps": range_mae(train[TARGET], model.predict(train)),
        })
    return pd.DataFrame(rows).sort_values("range_mae_laps").reset_index(drop=True), preds


def per_lap_floor(laps: pd.DataFrame) -> dict:
    """How much per-lap error no pre-race model can remove: each stint's own fitted line.

    An oracle (it fits each stint on its own laps), so its per-lap MAE is a floor for any
    model that predicts one wear line per stint.
    """
    g = laps.groupby(STINT_KEY)
    own_line = g.apply(lambda s: (s[C.TARGET] - np.polyval(np.polyfit(s.tyre_age, s[C.TARGET], 1),
                                                           s.tyre_age)).abs().sum()
                       if s.tyre_age.nunique() > 1 else (s[C.TARGET] - s[C.TARGET].mean()).abs().sum(),
                       include_groups=False)
    return {"laps": len(laps), "stints": g.ngroups,
            "own_line_mae": float(own_line.sum() / len(laps))}


def split_half(laps: pd.DataFrame) -> dict:
    """How reliable the target is: each stint's slope from its odd laps vs its even laps.

    Each half has half the laps, so their disagreement overstates the noise in the full-stint
    slope (roughly twice it).
    """
    keep = build_stints(laps).set_index(STINT_KEY).index

    def halves(s):
        s = s.sort_values("tyre_age")
        a, b = s.iloc[::2], s.iloc[1::2]
        return pd.Series({"a": wear_slope(a.tyre_age, a[C.TARGET]),
                          "b": wear_slope(b.tyre_age, b[C.TARGET])})

    h = laps.groupby(STINT_KEY).apply(halves, include_groups=False).loc[keep]
    return {"slope_corr": float(np.corrcoef(h.a, h.b)[0, 1]),
            "slope_mae": float((h.a - h.b).abs().mean()),
            "range_mae_laps": float(np.abs(tyre_range(h.a) - tyre_range(h.b)).mean())}


def run(laps: pd.DataFrame, log_mlflow: bool = True) -> dict:
    """The stint-level ladder on the static split (train 2023-24, validation 2025 rounds 1-12)."""
    stints = build_stints(laps)
    parts = split_frames(stints)
    train, val = parts["train"], parts["val"]
    shrink, shrink_cv = pick_shrink(train)
    summary, preds = evaluate(stint_ladder(shrink), train, val)
    summary.attrs.update(shrink=shrink, n_train=len(train), n_val=len(val))
    out = {"summary": summary, "preds": preds, "stints": stints, "shrink": shrink,
           "shrink_cv": shrink_cv, "floor": per_lap_floor(split_frames(laps)["val"]),
           "split_half": split_half(split_frames(laps)["val"])}
    if log_mlflow:
        out["mlflow_batch"] = _log(summary)
    return out


MLFLOW_EXPERIMENT = "stint-level"


def _log(summary: pd.DataFrame) -> str:
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for row in summary.itertuples(index=False):
        with mlflow.start_run(run_name=row.model):
            mlflow.set_tag("batch", batch)
            mlflow.log_params({"model": row.model, "seed": C.SEED, "pit_loss_s": PIT_LOSS_S,
                               "max_range_laps": MAX_RANGE_LAPS, "circuit_shrink": summary.attrs["shrink"],
                               "n_train": summary.attrs["n_train"], "n_val": summary.attrs["n_val"]})
            mlflow.log_metrics({"val_range_mae_laps": row.range_mae_laps,
                                "val_range_bias_laps": row.range_bias_laps,
                                "val_slope_mae": row.slope_mae,
                                "cv_range_mae_laps": row.cv_range_mae_laps,
                                "train_range_mae_laps": row.train_range_mae_laps})
    return batch


def main() -> None:
    laps = pd.read_parquet(C.MODEL_TABLE)
    out = run(laps)
    s, f = out["summary"], out["floor"]
    print(f"Stints: {len(out['stints'])} measurable ({s.attrs['n_train']} train, {s.attrs['n_val']} val).")
    print(f"Circuit shrinkage chosen by train-CV: {out['shrink']:g} stints "
          f"(CV range MAE: {', '.join(f'{k:g}: {v:.2f}' for k, v in out['shrink_cv'].items())})")
    print(s.round(3).to_string(index=False))
    print(f"\nPer-lap floor on validation: each stint's own line leaves MAE {f['own_line_mae']:.3f} s "
          f"({f['stints']} stints, {f['laps']} laps)")
    h = out["split_half"]
    print(f"Split-half (odd vs even laps of each val stint): slope corr {h['slope_corr']:.2f}, "
          f"range disagreement {h['range_mae_laps']:.1f} laps")
    print(f"MLflow experiment '{MLFLOW_EXPERIMENT}', batch {out['mlflow_batch']}")


if __name__ == "__main__":
    main()
