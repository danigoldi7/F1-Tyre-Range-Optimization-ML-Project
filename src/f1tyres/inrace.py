"""In-race question: at a decision point, how fast will each compound wear for the rest of the race?

Project card: docs/inrace_plan.md (committed before any result). Notebook: InRace_Strategy.ipynb.

    unit      one race x compound x decision point (25 / 33 / 40 / 50% of the race distance)
    target    rest_slope: the field's pooled wear rate on that compound on laps AFTER the
              decision lap only (free offset per stint segment)
    inputs    laps up to the decision lap of this race, and pre-race information
    split     train 2023-24, validation 2025, test 2026 (locked)

    uv run python -m f1tyres.inrace
"""

from __future__ import annotations

import warnings
from itertools import combinations_with_replacement, product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres.split import race_ordered_folds
from f1tyres.stints import PIT_LOSS_S, STINT_KEY, range_mae, tyre_range

FRACS = (0.25, 0.33, 0.40, 0.50)
MAIN_FRAC = 0.33
TARGET = "rest_slope"
TRAIN_YEARS, VAL_YEAR, TEST_YEAR = (2023, 2024), 2025, 2026

# Measurable pieces of a stint. After the decision lap: the target's rule (as for race x
# compound). Before it, a looser rule: early in a race segments are short.
REST_MIN_LAPS, REST_MIN_SPAN, REST_MIN_SEGMENTS = C.MIN_STINT_LAPS, 5, 3
OBS_MIN_LAPS, OBS_MIN_SPAN, OBS_MIN_SEGMENTS, OBS_MIN_TOTAL = 4, 3, 2, 10
SLOPE_CLIP = (-0.1, 0.4)        # an observed slope outside this is noise, not wear

PRE_RACE = ["c_grade", "softest_grade", "race_laps", "forecast_air_temp", "circuit_compound_prev_wear",
            "practice_vs_ref", "practice_field_wear", "practice_field_teams"]
LIVE = ["obs_slope", "obs_laps", "obs_stints", "obs_other_slope", "track_temp_so_far", "frac"]
NUMERIC = LIVE + PRE_RACE
CATEGORICAL = ["compound", "circuit_type"]
ID_COLS = ["race_id", "year", "round", "race_date", "circuit", "compound", "frac", "decision_lap"]


# --- The table --------------------------------------------------------------------------

def _segments(laps: pd.DataFrame, min_laps: int, min_span: int) -> pd.DataFrame:
    """Laps of stint segments with enough laps over enough tyre age."""
    if laps.empty:
        return laps
    g = laps.groupby(STINT_KEY, sort=False).tyre_age
    ok = (g.transform("size") >= min_laps) & (g.transform("max") - g.transform("min") >= min_span)
    return laps[ok]


def _n_segments(laps: pd.DataFrame) -> int:
    return 0 if laps.empty else laps.drop_duplicates(STINT_KEY).shape[0]


def observed_slope(laps: pd.DataFrame) -> tuple[float, int]:
    """The field's pooled wear rate on these laps, if there is enough of it to measure."""
    seg = _segments(laps, OBS_MIN_LAPS, OBS_MIN_SPAN)
    n = _n_segments(seg)
    if n < OBS_MIN_SEGMENTS or len(seg) < OBS_MIN_TOTAL:
        return np.nan, n
    return float(np.clip(R.field_slope(seg), *SLOPE_CLIP)), n


def causal_before(pool: pd.DataFrame, cut: int) -> pd.DataFrame:
    """The race's laps up to the decision lap, cleaned with those laps ONLY.

    The modelling table (clean.build_model_table) drops laps slower than 107% of the WHOLE race's
    median and stints with fewer than 6 clean laps over the WHOLE stint, and measures each lap
    against its stint's first clean laps. All three look past the decision lap. Here the median,
    the reference and the loss use laps <= cut; the stint-length rule is the observation rule
    (OBS_MIN_LAPS on the laps seen so far)."""
    b = pool[pool.lap_number <= cut]
    if b.empty:
        return b.assign(**{C.TARGET: []})
    b = b[b.lap_duration < b.lap_duration.median() * C.SLOW_LAP_FACTOR].sort_values(STINT_KEY + ["tyre_age"])
    ref = b.groupby(STINT_KEY).lap_fc.transform(lambda x: x.iloc[: C.REF_LAPS].median())
    b = b.assign(**{C.TARGET: b.lap_fc - ref})
    return b[b[C.TARGET].abs() < C.MAX_ABS_LOSS]


def rows_for_race(race: pd.DataFrame, pre: pd.DataFrame | None = None, fracs=FRACS,
                  pool: pd.DataFrame | None = None) -> list[dict]:
    """The in-race rows of one race: inputs from laps <= decision lap, target from laps after.
    ``pool``: the race's racing laps before the whole-race filters (clean.build_model_table with
    pool_only=True). Given, the inputs are cleaned with laps <= decision lap only (leak-free);
    None, the original inputs from the fully cleaned table."""
    first = race.iloc[0]
    out = []
    for frac in fracs:
        cut = round(frac * first.race_laps)
        before, after = race[race.lap_number <= cut], race[race.lap_number > cut]
        if pool is not None:
            before = causal_before(pool, cut)
        temp = before.track_temperature.mean() if len(before) else np.nan
        for comp in sorted(race.compound.unique()):
            rest = _segments(after[after.compound == comp], REST_MIN_LAPS, REST_MIN_SPAN)
            if _n_segments(rest) < REST_MIN_SEGMENTS:
                continue
            obs, n_obs = observed_slope(before[before.compound == comp])
            other, _ = observed_slope(before[before.compound != comp])
            c_laps = race[race.compound == comp].iloc[0]
            row = {"race_id": first.race_id, "year": first.year, "round": first["round"],
                   "race_date": first.race_date, "circuit": first.circuit, "compound": comp, "frac": frac,
                   "decision_lap": cut, "remaining_laps": first.race_laps - cut,
                   TARGET: R.field_slope(rest), "rest_segments": _n_segments(rest),
                   "obs_slope": obs, "obs_stints": n_obs, "obs_laps": int((before.compound == comp).sum()),
                   "obs_other_slope": other, "track_temp_so_far": temp, "circuit_type": first.circuit_type}
            for col in ["c_grade", "softest_grade", "race_laps", "forecast_air_temp", "circuit_compound_prev_wear"]:
                row[col] = c_laps[col]
            out.append(row)
    rows = pd.DataFrame(out)
    if pre is not None and not rows.empty:
        rows = rows.merge(pre, on=["race_id", "compound"], how="left")
    return rows.to_dict("records")


def practice_features(laps_all: pd.DataFrame) -> pd.DataFrame:
    """Pre-race practice features per race x compound (practice data only; no race wear is kept)."""
    rc = R.build_table(laps_all)
    return rc[["race_id", "compound", "practice_vs_ref", "practice_field_wear", "practice_field_teams"]]


_POOL = None


def racing_pool() -> pd.DataFrame:
    """Racing laps before the whole-race filters (built once per session)."""
    global _POOL
    if _POOL is None:
        from f1tyres.clean import build_model_table, load_raw
        _POOL = build_model_table(load_raw(), verbose=False, pool_only=True)
    return _POOL


def build_table(laps: pd.DataFrame, years=(2023, 2024, 2025), pre: pd.DataFrame | None = None,
                causal: bool = True) -> pd.DataFrame:
    """One row per race x compound x decision point, for races of ``years`` only.
    2026 stays out unless asked for explicitly (the locked test).
    ``causal=False`` rebuilds the original inputs (cleaned with whole-race filters)."""
    if pre is None:
        pre = practice_features(laps)
    pools = dict(tuple(racing_pool().groupby("race_id"))) if causal else {}
    rows = []
    for rid, race in laps[laps.year.isin(years)].groupby("race_id", sort=False):
        rows += rows_for_race(race, pre, pool=pools.get(rid) if causal else None)
    t = pd.DataFrame(rows)
    for col in PRE_RACE:
        if col not in t:
            t[col] = np.nan
    return t.sort_values(["race_date", "frac", "compound"]).reset_index(drop=True)


def split(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"train": table[table.year.isin(TRAIN_YEARS)], "val": table[table.year == VAL_YEAR],
            "test": table[table.year == TEST_YEAR]}


# --- Models -----------------------------------------------------------------------------

class Observed(BaseEstimator, RegressorMixin):
    """The field's wear so far on this compound; the rule where it can't be measured yet."""

    def fit(self, X, y):
        self.rule_ = R.CompoundMedian().fit(X, y)
        return self

    def predict(self, X):
        return X.obs_slope.fillna(pd.Series(self.rule_.predict(X), index=X.index)).to_numpy(float)


class ShrunkObserved(BaseEstimator, RegressorMixin):
    """The rule, moved toward the field's wear so far by laps observed: w = n / (n + k)."""

    def __init__(self, k: float = 50.0):
        self.k = k

    def fit(self, X, y):
        self.rule_ = R.CompoundMedian().fit(X, y)
        return self

    def predict(self, X):
        rule = self.rule_.predict(X)
        n = X.obs_laps.where(X.obs_slope.notna(), 0).to_numpy(float)
        w = n / (n + self.k) if self.k > 0 else (n > 0).astype(float)
        return rule + w * (X.obs_slope.fillna(0).to_numpy(float) - rule) * (n > 0)


class ShrunkObservedGated(ShrunkObserved):
    """The secondary model named in docs/inrace_test_plan.md before 2026 was opened: an early
    reading of the field's wear <= 0 is treated as not measured yet (tyre saving or a track
    getting faster, not durable tyres), so the prediction falls back to the rule."""

    def predict(self, X):
        gated = X.assign(obs_slope=X.obs_slope.where(X.obs_slope > 0))
        return super().predict(gated)


def _pipe(model) -> Pipeline:
    return Pipeline([("prep", R._prep(NUMERIC, CATEGORICAL)), ("model", model)])


def ridge():
    return _pipe(RidgeCV(alphas=np.logspace(-2, 3, 11)))


def huber():
    return _pipe(HuberRegressor(alpha=1.0, max_iter=2000))


def random_forest():
    from sklearn.ensemble import RandomForestRegressor

    return _pipe(RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=5, max_features=0.5,
                                       random_state=C.SEED, n_jobs=-1))


def lightgbm():
    from lightgbm import LGBMRegressor

    return _pipe(LGBMRegressor(objective="l1", n_estimators=200, learning_rate=0.05, num_leaves=3,
                               min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               random_state=C.SEED, verbose=-1))


TUNING = {
    "shrunk_observed": (ShrunkObserved, {"k": [0, 10, 25, 50, 100, 200]}),
    "huber": (huber, {"model__alpha": [0.01, 1.0, 10.0, 100.0]}),
    "random_forest": (random_forest, {"model__max_depth": [2, 3, 5], "model__min_samples_leaf": [5, 10]}),
    "lightgbm": (lightgbm, {"model__num_leaves": [3, 7], "model__min_child_samples": [10, 20],
                            "model__n_estimators": [100, 300]}),
}


def cv_range_mae(model, train: pd.DataFrame) -> float:
    scores = []
    for tr, va in race_ordered_folds(train):
        fitted = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr])
        scores.append(range_mae(train[TARGET].iloc[va], fitted.predict(train.iloc[va])))
    return float(np.mean(scores))


def tune(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows, best = [], {}
    for name, (factory, grid) in TUNING.items():
        for values in product(*grid.values()):
            params = dict(zip(grid, values))
            score = cv_range_mae(factory().set_params(**params), train)
            rows.append({"model": name, "params": params, "cv_range_mae_laps": score})
            if name not in best or score < best[name][1]:
                best[name] = (params, score)
    return {n: p for n, (p, _) in best.items()}, pd.DataFrame(rows)


def ladder(tuned: dict) -> dict:
    models = {"rule": R.CompoundMedian(), "observed": Observed(), "ridge": ridge()}
    for name, (factory, _) in TUNING.items():
        models[name] = factory().set_params(**tuned.get(name, {}))
    return models


# --- Evaluation -------------------------------------------------------------------------

def _oof(model, train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold predictions in CV inside 2023-24, and 2023 -> 2024."""
    parts = []
    for tr, va in race_ordered_folds(train):
        p = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr]).predict(train.iloc[va])
        parts.append(train.iloc[va][["race_id", "compound", "frac", TARGET]].assign(pred=p, setup="cv"))
    first, second = (train[train.year == y] for y in TRAIN_YEARS)
    p = clone(model).fit(first, first[TARGET]).predict(second)
    parts.append(second[["race_id", "compound", "frac", TARGET]].assign(pred=p, setup="season_cross"))
    return pd.concat(parts)


def evaluate(models: dict, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Range MAE overall and per decision point, three ways; guardrail per compound; selection."""
    rows, per_frac, per_comp = [], [], []
    for name, model in models.items():
        oof = _oof(model, train)
        fitted = clone(model).fit(train, train[TARGET])
        v = val[["race_id", "compound", "frac", TARGET]].assign(pred=fitted.predict(val), setup="val")
        allp = pd.concat([oof, v])
        allp["err"] = np.abs(tyre_range(allp.pred) - tyre_range(allp[TARGET]))
        allp["bias"] = tyre_range(allp.pred) - tyre_range(allp[TARGET])
        cv = allp[allp.setup == "cv"]
        rows.append({"model": name, "cv_range_mae_laps": float(np.mean([
            range_mae(train[TARGET].iloc[va], clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr]).predict(train.iloc[va]))
            for tr, va in race_ordered_folds(train)])),
            "cv_pooled_mae_laps": cv.err.mean(),
            "season_cross_range_mae_laps": allp[allp.setup == "season_cross"].err.mean(),
            "val_range_mae_laps": allp[allp.setup == "val"].err.mean(),
            "val_bias_laps": allp[allp.setup == "val"].bias.mean(),
            "train_range_mae_laps": range_mae(train[TARGET], fitted.predict(train))})
        per_frac.append(allp.groupby(["setup", "frac"]).err.mean().rename(name))
        per_comp.append(allp[allp.setup != "val"].groupby(["setup", "compound"]).err.mean().rename(name))
    summary = pd.DataFrame(rows).set_index("model")
    frac_t = pd.concat(per_frac, axis=1)
    comp_t = pd.concat(per_comp, axis=1)
    worse = {m: [f"{c} ({s})" for (s, c) in comp_t.index if comp_t.loc[(s, c), m] > comp_t.loc[(s, c), "rule"]]
             for m in models if m != "rule"}
    summary["worse_than_rule_on"] = pd.Series({m: ", ".join(w) or "none" for m, w in worse.items()})
    summary["passes_guardrail"] = pd.Series({m: not w for m, w in worse.items()})
    for col in ["cv_range_mae_laps", "season_cross_range_mae_laps", "val_range_mae_laps"]:
        summary[col.replace("range_mae_laps", "skill")] = 1 - summary[col] / summary.loc["rule", col]
    ok = summary[(summary.index != "rule") & summary.passes_guardrail.fillna(False).astype(bool)]
    chosen = ok.cv_range_mae_laps.idxmin() if len(ok) else "rule"
    return {"summary": summary, "per_frac": frac_t, "per_compound": comp_t, "chosen": chosen}


def walk_forward(table: pd.DataFrame, models: dict, years=(2024, 2025)) -> pd.DataFrame:
    """Before each race of ``years``, refit on every earlier race, then predict all its rows."""
    seen = table.sort_values("race_date")
    order = seen.groupby("race_id").race_date.first().sort_values()
    out = []
    for race, date in order.items():
        now = seen[seen.race_id == race]
        if now.year.iloc[0] not in years:
            continue
        before = seen[seen.race_date < date]
        row = now[["race_id", "year", "compound", "frac", "remaining_laps", TARGET]].copy()
        row["true_range"] = tyre_range(now[TARGET])
        for name, model in models.items():
            p = clone(model).fit(before, before[TARGET]).predict(now)
            row[f"{name}|slope"], row[f"{name}|range"] = p, tyre_range(p)
        out.append(row)
    return pd.concat(out, ignore_index=True)


# --- The decision: re-plan the rest of the race -------------------------------------------

MIN_SLOPE = 0.001


def _cost(plan, laps, slopes) -> float:
    s = np.array([max(slopes[c], MIN_SLOPE) for c in plan])
    return float((s * laps**2 / 2).sum() + PIT_LOSS_S * (len(plan) - 1))


def _best(slopes: dict, remaining: float):
    best = None
    for n in range(1, 4):                       # pit now, then 0, 1 or 2 more stops
        for plan in combinations_with_replacement(sorted(slopes), n):
            inv = np.array([1 / max(slopes[c], MIN_SLOPE) for c in plan])
            laps = remaining * inv / inv.sum()
            cost = _cost(plan, laps, slopes)
            if best is None or cost < best[2]:
                best = (plan, laps, cost)
    return best


def replan_regret(wf: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Per race and decision point: seconds lost by re-planning the rest of the race on each
    model's predicted wear instead of the true wear (pit at the decision lap, then 0-2 more stops)."""
    out = []
    for (race, frac), g in wf.groupby(["race_id", "frac"]):
        true = dict(zip(g.compound, g[TARGET]))
        remaining = float(g.remaining_laps.iloc[0])
        t_plan, _, t_cost = _best(true, remaining)
        for m in models:
            p_plan, p_laps, _ = _best(dict(zip(g.compound, g[f"{m}|slope"])), remaining)
            out.append({"race_id": race, "year": int(g.year.iloc[0]), "frac": frac, "model": m,
                        "regret_s": _cost(p_plan, p_laps, true) - t_cost,
                        "stops": len(p_plan) - 1, "best_stops": len(t_plan) - 1})
    return pd.DataFrame(out)


def run(laps: pd.DataFrame, log_mlflow: bool = True, causal: bool = True) -> dict:
    table = build_table(laps, causal=causal)
    parts = split(table)
    train, val = parts["train"], parts["val"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned, tuning = tune(train)
        models = ladder(tuned)
        ev = evaluate(models, train, val)
        wf = walk_forward(table, models)
    out = {"table": table, "tuned": tuned, "tuning": tuning, "models": models, **ev, "wf": wf,
           "regret": replan_regret(wf, list(models))}
    if log_mlflow:
        out["mlflow_batch"] = _log(out)
    return out


# --- The 2026 test (docs/inrace_test_plan.md) -------------------------------------------

FROZEN_K = 25           # shrunk_observed's k, chosen by CV inside 2023-24 (InRace_Strategy.ipynb)


def test_models(k: float = FROZEN_K) -> dict:
    return {"rule": R.CompoundMedian(), "shrunk_observed": ShrunkObserved(k),
            "shrunk_observed_gated": ShrunkObservedGated(k)}


def open_test(laps: pd.DataFrame, n_boot: int = 5000, causal: bool = True, k: float = FROZEN_K) -> dict:
    """Open 2026 once: walk-forward over every 2026 race, the frozen models vs the rule.
    ``k``: shrunk_observed's k from CV inside 2023-24 (FROZEN_K was chosen on the original inputs;
    pass the leak-free run's tuned k when ``causal``)."""
    table = build_table(laps, years=(2023, 2024, 2025, TEST_YEAR), causal=causal)
    models = test_models(k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = walk_forward(table, models, years=(TEST_YEAR,))
    reg = replan_regret(wf, list(models))
    rng = np.random.default_rng(C.SEED)
    rows = []
    for frac, g in wf.groupby("frac"):
        races = g.race_id.unique()
        draws = rng.integers(0, len(races), (n_boot, len(races)))
        for m in models:
            err = (g[f"{m}|range"] - g.true_range).abs()
            row = {"frac": frac, "model": m, "rows": len(g), "races": len(races),
                   "range_mae_laps": err.mean(), "range_bias_laps": (g[f"{m}|range"] - g.true_range).mean()}
            r = reg[(reg.frac == frac) & (reg.model == m)].set_index("race_id").regret_s
            row["regret_s"] = r.mean()
            if m != "rule":
                d = (err - (g["rule|range"] - g.true_range).abs()).groupby(g.race_id).agg(["sum", "size"]).loc[races]
                boot = d["sum"].to_numpy()[draws].sum(1) / d["size"].to_numpy()[draws].sum(1)
                row.update({"vs_rule_laps": d["sum"].sum() / d["size"].sum(),
                            "ci_lo": np.quantile(boot, 0.05), "ci_hi": np.quantile(boot, 0.95)})
                rr = reg[(reg.frac == frac)].pivot(index="race_id", columns="model", values="regret_s").loc[races]
                dd = (rr[m] - rr["rule"]).to_numpy()
                bb = dd[draws].mean(1)
                row.update({"vs_rule_s": dd.mean(), "s_ci_lo": np.quantile(bb, 0.05), "s_ci_hi": np.quantile(bb, 0.95)})
            rows.append(row)
    per_comp = pd.DataFrame({m: (wf[f"{m}|range"] - wf.true_range).abs().groupby(wf.compound).mean()
                             for m in models})
    return {"table": table[table.year == TEST_YEAR], "wf": wf, "regret": reg,
            "summary": pd.DataFrame(rows).set_index(["frac", "model"]), "per_compound": per_comp}


MLFLOW_EXPERIMENT = "in-race"


def _log(out: dict) -> str:
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    wf = out["wf"]
    for name, row in out["summary"].iterrows():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"batch": batch, "chosen": str(name == out["chosen"]),
                             "passes_guardrail": str(row.get("passes_guardrail", "baseline"))})
            mlflow.log_params({"model": name, "seed": C.SEED,
                               **{f"hp_{k.split('__')[-1]}": v for k, v in out["tuned"].get(name, {}).items()}})
            metrics = {k: float(row[k]) for k in ["cv_range_mae_laps", "season_cross_range_mae_laps",
                                                  "val_range_mae_laps", "val_bias_laps", "train_range_mae_laps"]}
            for frac in FRACS:
                g = wf[wf.frac == frac]
                metrics[f"wf_range_mae_f{int(frac * 100)}"] = float((g[f"{name}|range"] - g.true_range).abs().mean())
            metrics["wf_range_mae_all"] = float((wf[f"{name}|range"] - wf.true_range).abs().mean())
            mlflow.log_metrics(metrics)
    return batch


def logged_runs(batch: str) -> pd.DataFrame:
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT], filter_string=f"tags.batch = '{batch}'")
    keep = ["tags.mlflow.runName"] + sorted(c for c in runs if c.startswith("metrics.")) + ["run_id"]
    out = runs[keep].rename(columns=lambda c: c.split(".", 1)[-1] if c != "tags.mlflow.runName" else "run")
    return out.set_index("run").sort_index()


def main() -> None:
    out = run(pd.read_parquet(C.MODEL_TABLE), log_mlflow=False)
    print(out["summary"].round(3).to_string())
    print("chosen:", out["chosen"])


if __name__ == "__main__":
    main()
