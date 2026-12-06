"""Race x compound target: one wear rate per race and compound, pooled over the whole field.

Why: on single stints the compound explains 2% of the wear-rate variance and the race 30-40%,
and 57% of per-lap ``loss_s`` variance is the stint's reference offset (its first laps), not
wear. The strategist plans per race and compound, before the race, so this is the unit:

    unit     one race x compound with >= MIN_STINTS measurable stints
    target   field_slope: seconds lost per lap of tyre age, fitted on all the field's laps on
             that compound with a free offset per stint (laps and tyre age are centred within
             each stint), robust Huber fit. The stint offset absorbs the reference-lap noise,
             and pooling ~10-20 stints averages out driver-to-driver noise.
    metric   MAE in laps of tyre range (stints.tyre_range), and skill vs the compound median

Features are race x compound constants known before the race; the new one is
``practice_field_wear``: this weekend's practice long-run wear on the compound, the median
over teams (the per-driver version exists for only 34% of laps; the field version for most).

    uv run python -m f1tyres.race_compound    # the race x compound ladder, logged to MLflow
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1tyres import config as C
from f1tyres.split import race_ordered_folds, split_frames
from f1tyres.stints import MIN_AGE_SPAN, PIT_LOSS_S, STINT_KEY, range_mae, tyre_range

KEY = ["race_id", "compound"]
TARGET = "field_slope"
MIN_STINTS = 3          # fewer stints can't separate the compound from one car
HUBER_EPSILON = 1.35    # sklearn default: 95% efficiency on clean data, robust to wild laps

ID_COLS = ["year", "round", "race_date", "circuit", "session_key", "race_laps"]   # race_laps: scoring only
# scheduled_laps, not race_laps: Q1 predicts the night before, when only the scheduled distance
# is known (race_laps is the distance after any aborted-start reduction).
NUMERIC = ["c_grade", "softest_grade", "grade_spread", "scheduled_laps", "forecast_air_temp",
           "circuit_prev_track_temp", "circuit_prev_lap_time", "circuit_prev_wear",
           "circuit_compound_prev_wear", "practice_field_wear", "practice_field_teams",
           "practice_vs_ref"]
# practice_vs_ref = practice_field_wear - practice_ref_w6: this weekend's practice against the
# last 6 races, the practice model's input, given to every model so all see the same signal.
# The small models' features: the four strongest by SHAP, with practice in its referenced form.
TOP_NUMERIC = ["practice_vs_ref", "circuit_compound_prev_wear", "c_grade"]
CATEGORICAL = ["compound", "circuit_type"]
FEATURES = CATEGORICAL + NUMERIC


# --- Target -----------------------------------------------------------------------------

def measurable_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Laps of stints with enough laps over enough tyre age (the stint-level rule)."""
    g = laps.groupby(STINT_KEY, sort=False).tyre_age
    ok = (g.transform("size") >= C.MIN_STINT_LAPS) & (g.transform("max") - g.transform("min") >= MIN_AGE_SPAN)
    return laps[ok]


def field_slope(laps: pd.DataFrame) -> float:
    """Pooled within-stint wear slope: each stint gets its own offset, all share one slope."""
    g = laps.groupby(STINT_KEY, sort=False)
    x = (laps.tyre_age - g.tyre_age.transform("mean")).to_numpy(float)
    y = (laps[C.TARGET] - g[C.TARGET].transform("mean")).to_numpy(float)
    fit = HuberRegressor(epsilon=HUBER_EPSILON, fit_intercept=False, alpha=0.0, max_iter=500)
    return float(fit.fit(x[:, None], y).coef_[0])


def practice_field(raw_practice: pd.DataFrame) -> pd.DataFrame:
    """Practice long-run wear per race session and compound: median over teams."""
    team = raw_practice.dropna(subset=["practice_team_wear"]).drop_duplicates(
        ["session_key", "team_name", "compound"])
    return (team.groupby(["session_key", "compound"]).practice_team_wear
            .agg(practice_field_wear="median", practice_field_teams="size").reset_index())


def build_table(laps: pd.DataFrame, practice: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per race x compound: its pre-race features and the pooled target."""
    if practice is None:
        practice = pd.read_parquet(C.RAW_DIR / "practice_wear.parquet")
    laps = measurable_laps(laps)
    g = laps.groupby(KEY, sort=False)
    base = [c for c in ID_COLS + FEATURES if c in laps and c not in KEY]
    out = g[base].first()
    out["n_stints"] = laps.drop_duplicates(STINT_KEY).groupby(KEY).size()
    out["n_laps"] = g.size()
    out = out[out.n_stints >= MIN_STINTS]
    out[TARGET] = [field_slope(g.get_group(k)) for k in out.index]
    out = out.reset_index().merge(practice_field(practice), on=["session_key", "compound"], how="left")
    out["practice_field_teams"] = out.practice_field_teams.fillna(0)
    return add_practice_reference(out).sort_values(["race_date", "compound"]).reset_index(drop=True)


REF_WINDOWS = (3, 6, 12)
SEASON_MIN_RACES = 3     # same-season races needed before the season reference is used


def add_practice_reference(table: pd.DataFrame) -> pd.DataFrame:
    """Practice references per compound from EARLIER races only (practice is pre-race data).

    practice_ref_w{n}    median practice wear on this compound over the last n earlier races
                         that ran it, across seasons
    practice_ref_season  the same over the earlier races of this season once there are
                         SEASON_MIN_RACES of them; before that, the last 6 races

    A season-wide shift in practice readings (2025: MEDIUM 0.139 -> 0.060) cancels against
    these, where it doesn't against one fixed 2023-24 median. Never uses any race wear.
    """
    out = table.sort_values(["race_date", "compound"]).copy()
    for _, g in out.groupby("compound"):
        hist = g[["race_date", "year", "practice_field_wear"]].dropna()
        for idx, row in g.iterrows():
            before = hist[hist.race_date < row.race_date]
            for n in REF_WINDOWS:
                out.loc[idx, f"practice_ref_w{n}"] = before.practice_field_wear.tail(n).median()
            season = before[before.year == row.year]
            out.loc[idx, "practice_ref_season"] = (season.practice_field_wear.median()
                                                   if len(season) >= SEASON_MIN_RACES
                                                   else before.practice_field_wear.tail(6).median())
    out["practice_vs_ref"] = out.practice_field_wear - out.practice_ref_w6
    return out


def split_half(laps: pd.DataFrame, table: pd.DataFrame) -> dict:
    """How reliable the target is: the slope from half the stints vs the other half.

    Stints are split alternately within each race x compound. Each half has half the stints,
    so the disagreement overstates the noise in the full target (roughly by sqrt 2 for the
    slope).
    """
    laps = measurable_laps(laps)
    laps = laps[laps.set_index(KEY).index.isin(table.set_index(KEY).index)]
    rows = []
    for k, s in laps.groupby(KEY):
        ids = s[STINT_KEY].drop_duplicates()
        if len(ids) < 2 * 2:
            continue
        half = ids.iloc[::2].merge(s, on=STINT_KEY), ids.iloc[1::2].merge(s, on=STINT_KEY)
        rows.append((field_slope(half[0]), field_slope(half[1])))
    a, b = np.array(rows).T
    return {"pairs": len(rows), "slope_corr": float(np.corrcoef(a, b)[0, 1]),
            "slope_mae": float(np.abs(a - b).mean()),
            "range_mae_laps": float(np.abs(tyre_range(a) - tyre_range(b)).mean())}


# --- The first check: does practice say anything about the race? ------------------------

def practice_signal(table: pd.DataFrame) -> pd.DataFrame:
    """Correlation of practice field wear with the race target, within each compound.

    Both are centred on their compound's median first, so the compound itself (which the
    rule already knows) can't make the correlation.
    """
    t = table.dropna(subset=["practice_field_wear"])
    rows = []
    for name, part in [("all (within compound)", t), *[(c, t[t.compound == c]) for c in C.SLICKS]]:
        dx = part.practice_field_wear - part.groupby("compound").practice_field_wear.transform("median")
        dy = part[TARGET] - part.groupby("compound")[TARGET].transform("median")
        rows.append({"compound": name, "rows": len(part),
                     "pearson": dx.corr(dy), "spearman": dx.corr(dy, method="spearman")})
    return pd.DataFrame(rows).set_index("compound")


# --- Models -----------------------------------------------------------------------------

class CompoundMedian(BaseEstimator, RegressorMixin):
    """The rule: every race wears a compound at that compound's median rate."""

    def __init__(self, by: str = "compound"):
        self.by = by

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        self.values_ = y.groupby(X[self.by]).median().to_dict()
        self.by_compound_ = y.groupby(X["compound"]).median().to_dict()
        self.fallback_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame):
        p = X[self.by].map(self.values_)
        p = p.fillna(X["compound"].map(self.by_compound_)).fillna(self.fallback_)
        return p.to_numpy(float)


def _prep(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    # keep_empty_features: early CV folds have no circuit history at all (2023 = first visits)
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                        StandardScaler())
    return ColumnTransformer([("num", num, numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])


class ShrunkPractice(BaseEstimator, RegressorMixin):
    """The rule plus this weekend's practice, trusted by how many teams ran the compound.

    deviation = practice_field_wear - the compound's median practice wear (train), clipped to
    its 5-95% range so one wild run can't set a race, then weighted by teams / (teams + k).
    The race prediction is the compound median + b * weighted deviation, b fitted by least
    squares on train, clipped to the compound's 5-95% train range.

    b is refitted for every k, so k sets how much LESS a practice value run by few teams counts
    than one run by many: k = 0 counts them all the same, a large k makes the weight
    proportional to the number of teams. (The no-practice fallback is the rule itself.)
    ``k`` is chosen by train-CV (``pick_k``).

    Two options, both off by default (the checkpoint's first version):

    fit_on="range" (C) b minimises range MAE on train, the metric, instead of least squares on
                  the slope. Range = sqrt(40 / slope) blows up near zero, so a least-squares b
                  can push a low-wear race to the 60-lap cap at almost no cost in slope units.
    cap_q         (B) the predicted range may not exceed the compound's cap_q quantile of true
                  train ranges (a floor on the predicted slope). Guards the costly side: a
                  range predicted too long means pitting too late.
    reference     None: practice is compared with the compound's fixed train median.
                  A column name (e.g. "practice_ref_season"): with that row's reference from
                  earlier races, so a season-wide shift in practice readings cancels.
    """

    B_GRID = np.linspace(0.0, 1.0, 201)   # search for b when fit_on="range" (s/lap per s/lap)

    def __init__(self, k: float = 1.0, fit_on: str = "ls", cap_q: float | None = None,
                 reference: str | None = None):
        self.k = k
        self.fit_on = fit_on
        self.cap_q = cap_q
        self.reference = reference

    def _raw_deviation(self, X: pd.DataFrame) -> pd.Series:
        ref = X.compound.map(self.practice_median_)
        if self.reference is not None:
            ref = X[self.reference].fillna(ref)        # no earlier race yet: the train median
        return X.practice_field_wear - ref

    def _deviation(self, X: pd.DataFrame) -> pd.Series:
        d = self._raw_deviation(X).clip(*self.dev_limits_)
        teams = X.practice_field_teams.fillna(0)
        return d.fillna(0.0) * teams / (teams + self.k)

    def _predict(self, X: pd.DataFrame, coef: float) -> pd.Series:
        p = X.compound.map(self.median_) + coef * self._deviation(X)
        lo = X.compound.map({c: v[0] for c, v in self.limits_.items()})
        hi = X.compound.map({c: v[1] for c, v in self.limits_.items()})
        return p.clip(lo, hi)

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        self.median_ = y.groupby(X.compound).median().to_dict()
        self.practice_median_ = X.groupby("compound").practice_field_wear.median().to_dict()
        self.dev_limits_ = tuple(self._raw_deviation(X).dropna().quantile([0.05, 0.95]))
        # Slope limits per compound: 5-95% of train; with cap_q, the slope floor is raised to
        # the slope whose range is the compound's cap_q quantile of true ranges.
        limits = {}
        for c, g in y.groupby(X.compound):
            lo, hi = g.quantile([0.05, 0.95])
            if self.cap_q is not None:
                cap = np.quantile(tyre_range(g), self.cap_q)
                lo = max(lo, 2 * PIT_LOSS_S / cap**2)
            limits[c] = (lo, hi)
        self.limits_ = limits
        d, resid = self._deviation(X), y - X.compound.map(self.median_)
        if not (d != 0).any():
            self.coef_ = 0.0
        elif self.fit_on == "range":
            scores = [range_mae(y, self._predict(X, b)) for b in self.B_GRID]
            self.coef_ = float(self.B_GRID[int(np.argmin(scores))])
        else:
            self.coef_ = float((d * resid).sum() / (d * d).sum())
        return self

    def predict(self, X: pd.DataFrame):
        return self._predict(X, self.coef_).to_numpy(float)


K_GRID = (0, 1, 3, 6, 12, 1e9)


def pick_k(train: pd.DataFrame, grid=K_GRID) -> tuple[float, dict]:
    """The practice shrinkage with the lowest train-CV range MAE (never looks at validation)."""
    scores = {k: cv_range_mae(ShrunkPractice(k), train) for k in grid}
    return min(scores, key=scores.get), scores


FIX_GRID = {"fit_on": ("ls", "range"), "cap_q": (None, 0.75, 0.9)}


def pick_fix(train: pd.DataFrame, k_grid=K_GRID) -> tuple[dict, pd.DataFrame]:
    """k, fit_on and cap_q of the practice model with the lowest train-CV range MAE."""
    rows = [{"k": k, "fit_on": f, "cap_q": q, "cv_range_mae_laps": cv_range_mae(ShrunkPractice(k, f, q), train)}
            for k in k_grid for f in FIX_GRID["fit_on"] for q in FIX_GRID["cap_q"]]
    grid = pd.DataFrame(rows).sort_values("cv_range_mae_laps").reset_index(drop=True)
    best = grid.iloc[0]
    return {"k": float(best.k), "fit_on": best.fit_on, "cap_q": None if pd.isna(best.cap_q) else float(best.cap_q)}, grid


REFERENCES = (None, *(f"practice_ref_w{n}" for n in REF_WINDOWS), "practice_ref_season")


def pick_reference(train: pd.DataFrame, k_grid=K_GRID) -> tuple[dict, pd.DataFrame]:
    """The practice reference (and k) with the lowest train-CV range MAE; least-squares b, no cap."""
    rows = [{"reference": ref or "fixed train median", "k": k,
             "cv_range_mae_laps": cv_range_mae(ShrunkPractice(k, reference=ref), train),
             "season_cross_range_mae_laps": season_cross_range_mae(ShrunkPractice(k, reference=ref), train)}
            for ref in REFERENCES for k in k_grid]
    grid = pd.DataFrame(rows).sort_values("cv_range_mae_laps").reset_index(drop=True)
    best = grid.iloc[0]
    ref = None if best.reference == "fixed train median" else best.reference
    return {"k": float(best.k), "reference": ref}, grid


def walk_forward(table: pd.DataFrame, models: dict, start_year: int = 2024) -> pd.DataFrame:
    """Refit before every race from ``start_year`` to validation's end, on all earlier races.

    As the strategist would: the night before race r, every earlier race is known. The test
    races (2025 rounds 13-24) and 2026 are never used, as fit or as score.
    """
    split = split_frames(table)
    seen = pd.concat([split["train"], split["val"]]).sort_values("race_date")
    order = seen.groupby("race_id").race_date.first().sort_values()
    targets = [r for r in order.index if seen.loc[seen.race_id == r, "year"].iloc[0] >= start_year]
    out = []
    for race in targets:
        before = seen[seen.race_date < order[race]]
        now = seen[seen.race_id == race]
        row = now[["race_id", "year", "compound", "n_stints", TARGET]].assign(true_range=tyre_range(now[TARGET]))
        for name, model in models.items():
            p = clone(model).fit(before, before[TARGET]).predict(now)
            row[f"{name}|slope"], row[f"{name}|range"] = p, tyre_range(p)
        out.append(row)
    return pd.concat(out, ignore_index=True)


def walk_forward_summary(wf: pd.DataFrame, models: list[str], base: str = "compound_median") -> pd.DataFrame:
    """Range MAE, bias and skill vs ``base`` per model: overall, per season and per compound."""
    rows = []
    groups = [("all", wf)] + [(f"{y}", g) for y, g in wf.groupby("year")] + \
             [(c, wf[wf.compound == c]) for c in C.SLICKS]
    for label, g in groups:
        base_mae = (g[f"{base}|range"] - g.true_range).abs().mean()
        for m in models:
            e = g[f"{m}|range"] - g.true_range
            rows.append({"slice": label, "model": m, "rows": len(g), "range_mae_laps": e.abs().mean(),
                         "range_bias_laps": e.mean(), "skill": 1 - e.abs().mean() / base_mae})
    return pd.DataFrame(rows)


def ridge_all() -> Pipeline:
    return Pipeline([("prep", _prep(NUMERIC, CATEGORICAL)),
                     ("model", RidgeCV(alphas=np.logspace(-2, 3, 11)))])


def ridge_top() -> Pipeline:
    """Ridge on the strongest features only: practice vs its reference, circuit type, history, grade."""
    return Pipeline([("prep", _prep(TOP_NUMERIC, CATEGORICAL)),
                     ("model", RidgeCV(alphas=np.logspace(-2, 3, 11)))])


def huber_all() -> Pipeline:
    """Linear on all features, robust to the right-skewed target (section 4.4)."""
    return Pipeline([("prep", _prep(NUMERIC, CATEGORICAL)), ("model", HuberRegressor(alpha=1.0, max_iter=2000))])


def random_forest() -> Pipeline:
    from sklearn.ensemble import RandomForestRegressor

    return Pipeline([("prep", _prep(NUMERIC, CATEGORICAL)), ("model", RandomForestRegressor(
        n_estimators=300, max_depth=3, min_samples_leaf=5, max_features=0.5, random_state=C.SEED, n_jobs=-1))])


def lightgbm() -> Pipeline:
    from lightgbm import LGBMRegressor

    return Pipeline([("prep", _prep(NUMERIC, CATEGORICAL)), ("model", LGBMRegressor(
        objective="l1", n_estimators=200, learning_rate=0.05, num_leaves=3, min_child_samples=10,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED, verbose=-1))])


def knn() -> Pipeline:
    """The k most similar past races (on the strongest features, scaled), averaged."""
    from sklearn.neighbors import KNeighborsRegressor

    return Pipeline([("prep", _prep(TOP_NUMERIC, CATEGORICAL)), ("model", KNeighborsRegressor(n_neighbors=10))])


# Light tuning, by CV inside 2023-24 only. Small grids: 93 rows can't support more.
TUNING = {
    "huber_all": (huber_all, {"model__alpha": [0.01, 1.0, 10.0, 100.0]}),
    "random_forest": (random_forest, {"model__max_depth": [2, 3, 5], "model__min_samples_leaf": [5, 10]}),
    "lightgbm": (lightgbm, {"model__num_leaves": [3, 7], "model__min_child_samples": [10, 20],
                            "model__n_estimators": [100, 300]}),
    "knn": (knn, {"model__n_neighbors": [3, 5, 10, 20]}),
}


def tune(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Each tunable model's settings with the lowest train-CV range MAE (never looks at validation)."""
    from itertools import product

    rows, best = [], {}
    for name, (factory, grid) in TUNING.items():
        for values in product(*grid.values()):
            params = dict(zip(grid, values))
            score = cv_range_mae(factory().set_params(**params), train)
            rows.append({"model": name, "params": params, "cv_range_mae_laps": score})
            if name not in best or score < best[name][1]:
                best[name] = (params, score)
    grid = pd.DataFrame(rows).sort_values(["model", "cv_range_mae_laps"]).reset_index(drop=True)
    return {name: params for name, (params, _) in best.items()}, grid


def ladder(practice: dict, tuned: dict | None = None) -> dict:
    """The rungs. ``practice``: the practice model's k and reference (pick_reference);
    ``tuned``: each tunable model's settings (tune). Without ``tuned``, the defaults."""
    tuned = tuned or {}
    models = {
        "compound_median": CompoundMedian("compound"),
        "grade_median": CompoundMedian("c_grade"),
        "shrunk_practice": ShrunkPractice(**practice),
        "ridge_top": ridge_top(),
        "ridge_all": ridge_all(),
    }
    for name, (factory, _) in TUNING.items():
        models[name] = factory().set_params(**tuned.get(name, {}))
    return models


def compound_errors(model, train: pd.DataFrame) -> pd.DataFrame:
    """Range MAE per compound in CV inside 2023-24 and from 2023 to 2024 (train rows only)."""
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


def guardrail_check(models: dict, train: pd.DataFrame, base: str = "compound_median") -> pd.DataFrame:
    """The project card's guardrail, on train data only: which compounds each model does worse
    than the rule on, in CV inside 2023-24 or from 2023 to 2024."""
    rule = compound_errors(models[base], train)
    rows = []
    for name, model in models.items():
        if name == base:
            continue
        e = compound_errors(model, train)
        worse = [f"{c} ({s.replace('_', ' ')})" for s in e for c in e.index if e.loc[c, s] > rule.loc[c, s]]
        rows.append({"model": name, "worse_than_rule_on": ", ".join(worse) or "none",
                     "passes_guardrail": not worse})
    return pd.DataFrame(rows).set_index("model")


def choose(summary: pd.DataFrame, guard: pd.DataFrame, base: str = "compound_median") -> str:
    """The selection rule, fixed before the results: among the models that pass the guardrail
    (no compound worse than the rule, in CV and from 2023 to 2024), the lowest CV range MAE.
    The baselines can't be chosen. Validation is read, never used to choose; the walk-forward
    then confirms or rejects the choice."""
    ok = guard.index[guard.passes_guardrail]
    s = summary[summary.model.isin(ok) & (summary.model != "grade_median")]
    return str(s.sort_values("cv_range_mae_laps").model.iloc[0])


# --- Evaluation -------------------------------------------------------------------------

def cv_range_mae(model, train: pd.DataFrame, n_folds: int = 4) -> float:
    """Range MAE (laps) over the race-ordered folds inside 2023-24."""
    scores = []
    for tr, va in race_ordered_folds(train, n_folds=n_folds):
        fitted = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr])
        scores.append(range_mae(train[TARGET].iloc[va], fitted.predict(train.iloc[va])))
    return float(np.mean(scores))


def season_cross_range_mae(model, train: pd.DataFrame) -> float:
    """Fit on 2023, score 2024: does the model carry into a season it has never seen?"""
    first, second = (train[train.year == y] for y in C.TRAIN_YEARS)
    return range_mae(second[TARGET], clone(model).fit(first, first[TARGET]).predict(second))


def evaluate(models: dict, train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on train rows, score val rows. Returns the summary and per-row predictions."""
    y, true_range = val[TARGET], tyre_range(val[TARGET])
    preds = val[["race_id", "circuit", "compound", "n_stints", TARGET]].assign(true_range=true_range)
    rows = []
    for name, model in models.items():
        fitted = clone(model).fit(train, train[TARGET])
        p = fitted.predict(val)
        preds[f"{name}|slope"], preds[f"{name}|range"] = p, tyre_range(p)
        rows.append({
            "model": name,
            "range_mae_laps": range_mae(y, p),
            "range_bias_laps": float(np.mean(tyre_range(p) - true_range)),
            "slope_mae": mean_absolute_error(y, p),
            "cv_range_mae_laps": cv_range_mae(model, train),
            "season_cross_range_mae_laps": season_cross_range_mae(model, train),
            "train_range_mae_laps": range_mae(train[TARGET], fitted.predict(train)),
        })
    out = pd.DataFrame(rows)
    rule = out.set_index("model").loc["compound_median"]
    out["val_skill"] = 1 - out.range_mae_laps / rule.range_mae_laps
    out["cv_skill"] = 1 - out.cv_range_mae_laps / rule.cv_range_mae_laps
    out["season_cross_skill"] = 1 - out.season_cross_range_mae_laps / rule.season_cross_range_mae_laps
    return out.sort_values("range_mae_laps").reset_index(drop=True), preds


def paired_bootstrap(preds: pd.DataFrame, model: str, base: str, n: int = 5000,
                     level: float = 0.90) -> dict:
    """Range-MAE difference (model - base) on validation, with a CI from resampling races."""
    err = lambda m: (preds[f"{m}|range"] - preds.true_range).abs()
    by_race = (err(model) - err(base)).groupby(preds.race_id).agg(["sum", "size"])
    rng = np.random.default_rng(C.SEED)
    draws = rng.integers(0, len(by_race), (n, len(by_race)))
    s, c = by_race["sum"].to_numpy()[draws].sum(1), by_race["size"].to_numpy()[draws].sum(1)
    lo, hi = np.quantile(s / c, [(1 - level) / 2, (1 + level) / 2])
    return {"diff_laps": float(by_race["sum"].sum() / by_race["size"].sum()), "lo": float(lo), "hi": float(hi),
            "level": level, "races": len(by_race)}


def run(laps: pd.DataFrame, practice: pd.DataFrame | None = None, log_mlflow: bool = True) -> dict:
    """The race x compound ladder on the static split (train 2023-24, validation 2025 r1-12)."""
    table = build_table(laps, practice)
    parts = split_frames(table)
    train, val = parts["train"], parts["val"]
    practice_params, practice_cv = pick_reference(train)
    tuned, tuning = tune(train)
    models = ladder(practice_params, tuned)
    summary, preds = evaluate(models, train, val)
    summary.attrs.update(n_train=len(train), n_val=len(val), k=practice_params["k"],
                         reference=practice_params["reference"] or "fixed train median", tuned=tuned)
    seen = pd.concat([train, val])
    guard = guardrail_check(models, train)
    summary = summary.merge(guard, left_on="model", right_index=True, how="left")
    summary.attrs.update(n_train=len(train), n_val=len(val), k=practice_params["k"],
                         reference=practice_params["reference"] or "fixed train median", tuned=tuned)
    out = {"table": table, "summary": summary, "preds": preds, "practice": practice_params,
           "practice_cv": practice_cv, "tuned": tuned, "tuning": tuning, "models": models,
           "guardrail": guard, "chosen": choose(summary, guard),
           "val_diff_ci": paired_bootstrap(preds, "shrunk_practice", "compound_median"),
           "split_half": split_half(laps, seen), "practice_signal": practice_signal(seen),
           "practice_signal_train": practice_signal(train), "practice_signal_val": practice_signal(val)}
    if log_mlflow:
        out["mlflow_batch"] = _log(summary)
    return out


MLFLOW_EXPERIMENT = "race-compound"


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
            mlflow.set_tags({"batch": batch,
                             "passes_guardrail": str(getattr(row, "passes_guardrail", "baseline"))})
            mlflow.log_params({"model": row.model, "seed": C.SEED, "min_stints": MIN_STINTS,
                               "practice_k": summary.attrs["k"],
                               "practice_reference": summary.attrs["reference"],
                               "n_train": summary.attrs["n_train"], "n_val": summary.attrs["n_val"],
                               **{f"hp_{k.split('__')[-1]}": v
                                  for k, v in summary.attrs.get("tuned", {}).get(row.model, {}).items()}})
            mlflow.log_metrics({"val_range_mae_laps": row.range_mae_laps,
                                "val_range_bias_laps": row.range_bias_laps,
                                "val_slope_mae": row.slope_mae,
                                "val_skill": row.val_skill,
                                "cv_range_mae_laps": row.cv_range_mae_laps,
                                "cv_skill": row.cv_skill,
                                "season_cross_range_mae_laps": row.season_cross_range_mae_laps,
                                "season_cross_skill": row.season_cross_skill,
                                "train_range_mae_laps": row.train_range_mae_laps})
    return batch


def log_walk_forward(wf: pd.DataFrame, models: list[str], practice: dict,
                     base: str = "compound_median") -> str:
    """Log the walk-forward as one MLflow run per model, in the ``race-compound`` experiment.

    Metrics: range MAE and bias overall, per season and per compound, and for every model but
    ``base`` the difference against it with its 90% CI (paired bootstrap over races).
    """
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    summary = walk_forward_summary(wf, models, base)
    batch = uuid.uuid4().hex[:8]
    for m in models:
        rows = summary[summary.model == m].set_index("slice")
        with mlflow.start_run(run_name=f"walkforward_{m}"):
            mlflow.set_tags({"batch": batch, "evaluation": "walk-forward"})
            mlflow.log_params({"model": m, "seed": C.SEED, "rows": int(rows.loc["all", "rows"]),
                               "races": int(wf.race_id.nunique()), "practice_k": practice["k"],
                               "practice_reference": practice["reference"] or "fixed train median"})
            metrics = {}
            for sl, r in rows.iterrows():
                metrics[f"wf_range_mae_{sl}"] = r.range_mae_laps
                metrics[f"wf_range_bias_{sl}"] = r.range_bias_laps
            if m != base:
                b = paired_bootstrap(wf, m, base)
                metrics.update({"wf_diff_vs_rule": b["diff_laps"], "wf_diff_ci_lo": b["lo"],
                                "wf_diff_ci_hi": b["hi"]})
            mlflow.log_metrics(metrics)
    return batch


def logged_runs(batch: str) -> pd.DataFrame:
    """Read back the MLflow runs of one batch (what ``mlflow ui`` shows), one row per run."""
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT], filter_string=f"tags.batch = '{batch}'")
    keep = ["tags.mlflow.runName"] + sorted(c for c in runs if c.startswith("metrics.")) + ["run_id"]
    out = runs[keep].rename(columns=lambda c: c.split(".", 1)[-1] if c != "tags.mlflow.runName" else "run")
    return out.dropna(axis=1, how="all").set_index("run").sort_index()


def main() -> None:
    laps = pd.read_parquet(C.MODEL_TABLE)
    out = run(laps)
    s, h = out["summary"], out["split_half"]
    t = out["table"]
    print(f"Race x compound rows: {len(t)} ({s.attrs['n_train']} train, {s.attrs['n_val']} val); "
          f"median {t.n_stints.median():.0f} stints each; practice field wear for "
          f"{t.practice_field_wear.notna().mean():.0%}.")
    print(f"Split-half ({h['pairs']} rows): slope corr {h['slope_corr']:.2f}, "
          f"range disagreement {h['range_mae_laps']:.1f} laps")
    for name in ["practice_signal_train", "practice_signal_val"]:
        print(f"\nPractice vs race wear, {name.rsplit('_', 1)[1]}:")
        print(out[name].round(2).to_string())
    print(f"\nPractice model chosen by train-CV: {out['practice']}")
    print(out["practice_cv"].head(5).round(2).to_string(index=False))
    print(s.round(3).to_string(index=False))
    b = out["val_diff_ci"]
    print(f"\nValidation, shrunk_practice - compound_median: {b['diff_laps']:+.2f} laps "
          f"({b['level']:.0%} CI {b['lo']:+.2f} .. {b['hi']:+.2f}, {b['races']} races)")
    print(f"\nMLflow experiment '{MLFLOW_EXPERIMENT}', batch {out['mlflow_batch']}")


if __name__ == "__main__":
    main()
