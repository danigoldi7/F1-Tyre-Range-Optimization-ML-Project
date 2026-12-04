"""The next hypothesis: a per-team adjustment on top of the race x compound model.

Hypothesis (fixed in Checkpoint_2Dec.ipynb, section 10, before any result): cars wear the same
compound at different rates, and each team's own practice runs show it.

    unit       one race x compound x team with >= MIN_TEAM_STINTS measurable stints (the
               race x compound row must exist too)
    target     team_slope: that team's pooled within-stint wear rate (race_compound.field_slope
               on its own stints)
    baseline   the race x compound model's prediction, the same for every team
    adjusted   baseline + c * (team practice wear - field practice wear) * laps / (laps + m),
               laps = the team's practice long-run laps on the compound; c by least squares
               on train, m chosen by CV inside 2023-24
    decision   keep only if >= 3% better than the baseline in BOTH CV and the walk-forward,
               and no compound worse (CV and 2023 -> 2024); validation is read only

    uv run python -m f1tyres.race_team
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres.split import race_ordered_folds, split_frames
from f1tyres.stints import STINT_KEY, range_mae, tyre_range

KEY = ["race_id", "compound", "team"]
TARGET = "team_slope"
MIN_TEAM_STINTS = 2          # the median; one stint can't separate the car from its driver
M_GRID = (0, 10, 20, 40, 80)  # shrinkage in practice laps
KEEP_GAIN = 0.03             # >= 3% better than the baseline, as for every model so far


# --- Data -------------------------------------------------------------------------------

def team_practice_laps() -> pd.DataFrame:
    """Long-run laps per race session, team and compound in practice (the shrinkage weight)."""
    from f1tyres.practice import stint_slopes

    laps = pd.read_parquet(C.RAW_DIR / "openf1_practice_laps.parquet")
    stints = pd.read_parquet(C.RAW_DIR / "openf1_practice_stints.parquet")
    races = pd.read_parquet(C.RAW_DIR / "openf1_sessions.parquet")[["meeting_key", "session_key"]]
    drivers = pd.read_parquet(C.RAW_DIR / "openf1_drivers.parquet")
    teams = drivers.drop_duplicates(["meeting_key", "driver_number"])[["meeting_key", "driver_number", "team_name"]]
    runs = stint_slopes(laps, stints).merge(teams, on=["meeting_key", "driver_number"], how="left")
    out = (runs.groupby(["meeting_key", "team_name", "compound"]).laps.sum()
           .rename("practice_team_laps").reset_index().merge(races, on="meeting_key"))
    return out[["session_key", "team_name", "compound", "practice_team_laps"]]


def build_team_table(laps: pd.DataFrame, rc_table: pd.DataFrame,
                     practice_laps: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per race x compound x team: the team target, the team's practice, and every
    race x compound column (features and field_slope) of its parent row."""
    if practice_laps is None:
        practice_laps = team_practice_laps()
    laps = R.measurable_laps(laps)
    laps = laps[laps.set_index(["race_id", "compound"]).index.isin(rc_table.set_index(["race_id", "compound"]).index)]
    g = laps.groupby(KEY, sort=False)
    out = g[["session_key", "practice_team_wear"]].first()
    out["n_team_stints"] = laps.drop_duplicates(STINT_KEY).groupby(KEY).size()
    out = out[out.n_team_stints >= MIN_TEAM_STINTS]
    out[TARGET] = [R.field_slope(g.get_group(k)) for k in out.index]
    out = out.reset_index()
    out = out.merge(practice_laps.rename(columns={"team_name": "team"}), on=["session_key", "team", "compound"],
                    how="left")
    out["practice_team_laps"] = out.practice_team_laps.where(out.practice_team_wear.notna(), 0).fillna(0)
    parent = rc_table.drop(columns=["session_key"], errors="ignore")
    out = out.merge(parent, on=["race_id", "compound"], how="inner")
    return out.sort_values(["race_date", "compound", "team"]).reset_index(drop=True)


# --- Models -----------------------------------------------------------------------------

class RaceBaseline(BaseEstimator, RegressorMixin):
    """The race x compound model, fitted on the training races' race x compound rows, and its
    prediction given to every team of that race and compound."""

    def __init__(self, base=None):
        self.base = base

    def fit(self, X: pd.DataFrame, y=None):
        races = X.drop_duplicates(["race_id", "compound"])
        self.base_ = clone(self.base).fit(races, races[R.TARGET])
        return self

    def predict(self, X: pd.DataFrame):
        return self.base_.predict(X)


class TeamAdjusted(RaceBaseline):
    """The baseline + c * (team practice - field practice) * laps / (laps + m)."""

    def __init__(self, base=None, m: float = 20.0):
        super().__init__(base)
        self.m = m

    def _signal(self, X: pd.DataFrame) -> pd.Series:
        d = (X.practice_team_wear - X.practice_field_wear).clip(*self.limits_).fillna(0.0)
        laps = X.practice_team_laps.fillna(0)
        return d * laps / (laps + self.m) if self.m > 0 else d * (laps > 0)

    def fit(self, X: pd.DataFrame, y):
        super().fit(X)
        y = np.asarray(y, float)
        raw = (X.practice_team_wear - X.practice_field_wear).dropna()
        self.limits_ = tuple(raw.quantile([0.05, 0.95])) if len(raw) else (0.0, 0.0)
        d, resid = self._signal(X).to_numpy(), y - super().predict(X)
        self.coef_ = float((d * resid).sum() / (d * d).sum()) if (d != 0).any() else 0.0
        return self

    def predict(self, X: pd.DataFrame):
        return super().predict(X) + self.coef_ * self._signal(X).to_numpy()


# --- Evaluation -------------------------------------------------------------------------

def cv_mae(model, train: pd.DataFrame) -> float:
    scores = []
    for tr, va in race_ordered_folds(train):
        fitted = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr])
        scores.append(range_mae(train[TARGET].iloc[va], fitted.predict(train.iloc[va])))
    return float(np.mean(scores))


def pick_m(train: pd.DataFrame, base) -> tuple[float, dict]:
    scores = {m: cv_mae(TeamAdjusted(base, m), train) for m in M_GRID}
    return min(scores, key=scores.get), scores


def per_compound(model, train: pd.DataFrame) -> pd.DataFrame:
    """Range MAE per compound in CV inside 2023-24 and from 2023 to 2024."""
    first, second = (train[train.year == y] for y in C.TRAIN_YEARS)
    out = {}
    for setup, pairs in [("cv", [(train.iloc[a], train.iloc[b]) for a, b in race_ordered_folds(train)]),
                         ("season_cross", [(first, second)])]:
        parts = []
        for fit_on, score_on in pairs:
            p = clone(model).fit(fit_on, fit_on[TARGET]).predict(score_on)
            parts.append(pd.DataFrame({"compound": score_on.compound.to_numpy(),
                                       "err": np.abs(tyre_range(p) - tyre_range(score_on[TARGET]))}))
        out[setup] = pd.concat(parts).groupby("compound").err.mean()
    return pd.DataFrame(out)


def walk_forward(table: pd.DataFrame, models: dict, start_year: int = 2024) -> pd.DataFrame:
    """Refit before every race of 2024 and 2025 r1-12 on all earlier races, then predict it."""
    parts = split_frames(table)
    seen = pd.concat([parts["train"], parts["val"]]).sort_values("race_date")
    order = seen.groupby("race_id").race_date.first().sort_values()
    out = []
    for race in [r for r in order.index if seen.loc[seen.race_id == r, "year"].iloc[0] >= start_year]:
        before, now = seen[seen.race_date < order[race]], seen[seen.race_id == race]
        row = now[["race_id", "year", "compound", "team", TARGET]].assign(true_range=tyre_range(now[TARGET]))
        for name, model in models.items():
            p = clone(model).fit(before, before[TARGET]).predict(now)
            row[f"{name}|range"] = tyre_range(p)
        out.append(row)
    return pd.concat(out, ignore_index=True)


def reliability(laps: pd.DataFrame, team_table: pd.DataFrame) -> dict:
    """How repeatable the team target is: for teams with 2 drivers' stints, one driver's
    stints vs the other's (the team's two cars on the same compound and race)."""
    laps = R.measurable_laps(laps)
    idx = team_table.set_index(KEY).index
    laps = laps[laps.set_index(KEY).index.isin(idx)]
    rows = []
    for _, s in laps.groupby(KEY):
        drivers = s.driver.unique()
        if len(drivers) == 2:
            a, b = (s[s.driver == d] for d in drivers)
            if a.stint_number.nunique() >= 1 and b.stint_number.nunique() >= 1:
                rows.append((R.field_slope(a), R.field_slope(b)))
    a, b = np.array(rows).T
    return {"pairs": len(rows), "slope_corr": float(np.corrcoef(a, b)[0, 1]),
            "range_mae_laps": float(np.abs(tyre_range(a) - tyre_range(b)).mean())}


def team_persistence(team_table: pd.DataFrame, window: int = 12) -> dict:
    """Is a team's wear relative to the field persistent? Train rows only.

    resid = team_slope - field_slope; each row's resid against the team's mean resid over its
    previous ``window`` rows (earlier races only, any compound, >= 4 of them), and the share of
    resid variance that team identity explains in-sample (an upper bound).
    """
    tr = split_frames(team_table)["train"].sort_values("race_date").copy()
    tr["resid"] = tr[TARGET] - tr[R.TARGET]
    tr["prev"] = tr.groupby("team").resid.transform(lambda s: s.shift(1).rolling(window, min_periods=4).mean())
    d = tr.dropna(subset=["prev"])
    explained = 1 - ((tr.resid - tr.groupby("team").resid.transform("mean")) ** 2).mean() / tr.resid.var()
    return {"rows": len(d), "corr_with_earlier_races": float(d.resid.corr(d.prev)),
            "team_share_in_sample": float(explained)}


def run(laps: pd.DataFrame, rc_table: pd.DataFrame, practice_params: dict, log_mlflow: bool = True) -> dict:
    """Test the hypothesis end to end, and apply the decision rule fixed in advance."""
    team = build_team_table(laps, rc_table)
    parts = split_frames(team)
    train, val = parts["train"], parts["val"]
    base = R.ShrunkPractice(**practice_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, m_cv = pick_m(train, base)
        models = {"baseline": RaceBaseline(base), "team_adjusted": TeamAdjusted(base, m)}
        first, second = (train[train.year == y] for y in C.TRAIN_YEARS)
        rows = []
        for name, model in models.items():
            fitted = clone(model).fit(train, train[TARGET])
            rows.append({"model": name, "cv": cv_mae(model, train),
                         "2023 -> 2024": range_mae(second[TARGET],
                                                   clone(model).fit(first, first[TARGET]).predict(second)),
                         "validation 2025": range_mae(val[TARGET], fitted.predict(val)),
                         "train": range_mae(train[TARGET], fitted.predict(train)),
                         "coef_c": getattr(fitted, "coef_", np.nan)})
        summary = pd.DataFrame(rows).set_index("model")
        wf = walk_forward(team, models)
        for name in models:
            summary.loc[name, "walk-forward"] = float((wf[f"{name}|range"] - wf.true_range).abs().mean())
        comp = {name: per_compound(model, train) for name, model in models.items()}
    worse = [f"{c} ({s})" for s in comp["baseline"] for c in comp["baseline"].index
             if comp["team_adjusted"].loc[c, s] > comp["baseline"].loc[c, s]]
    gain = {k: 1 - summary.loc["team_adjusted", k] / summary.loc["baseline", k] for k in ["cv", "walk-forward"]}
    keep = gain["cv"] >= KEEP_GAIN and gain["walk-forward"] >= KEEP_GAIN and not worse
    wf_ci = R.paired_bootstrap(wf, "team_adjusted", "baseline")
    out = {"table": team, "summary": summary, "m": m, "m_cv": m_cv, "per_compound": comp, "worse": worse,
           "gain": gain, "keep": keep, "wf": wf, "wf_ci": wf_ci, "reliability": reliability(laps, team),
           "persistence": team_persistence(team)}
    if log_mlflow:
        out["mlflow_batch"] = _log(out, practice_params)
    return out


def _log(out: dict, practice_params: dict) -> str:
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(R.MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for name, row in out["summary"].iterrows():
        with mlflow.start_run(run_name=f"team_{name}"):
            mlflow.set_tags({"batch": batch, "hypothesis": "per-team adjustment",
                             "decision": "keep" if out["keep"] else "drop"})
            mlflow.log_params({"model": name, "unit": "race x compound x team", "min_team_stints": MIN_TEAM_STINTS,
                               "m_laps": out["m"], "practice_reference": practice_params["reference"],
                               "n_rows": len(out["table"])})
            mlflow.log_metrics({"cv_range_mae_laps": row["cv"], "season_cross_range_mae_laps": row["2023 -> 2024"],
                                "val_range_mae_laps": row["validation 2025"],
                                "wf_range_mae_laps": row["walk-forward"], "train_range_mae_laps": row["train"]})
    return batch


def main() -> None:
    laps = pd.read_parquet(C.MODEL_TABLE)
    rc = R.build_table(laps)
    practice_params, _ = R.pick_reference(split_frames(rc)["train"])
    out = run(laps, rc, practice_params)
    t = out["table"]
    print(f"Team rows: {len(t)}; team practice for {(t.practice_team_laps > 0).mean():.0%}.")
    print(f"Reliability: {out['reliability']}")
    print(f"m chosen by CV: {out['m']:g} laps ({out['m_cv']})")
    print(out["summary"].round(3).to_string())
    print(f"Gain vs baseline: {out['gain']}; compounds worse: {out['worse'] or 'none'}")
    print(f"Walk-forward CI: {out['wf_ci']}")
    print("DECISION:", "KEEP" if out["keep"] else "DROP")


if __name__ == "__main__":
    main()
