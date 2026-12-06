"""Pit-stop prediction: at the end of lap L, will this car pit on lap L+1, L+2 or L+3?

Project card: docs/pit_plan.md (committed before any result). Notebook: PitPrediction.ipynb.

    unit      one car x lap (every car running at the end of lap L, laps 2 .. distance - 4)
    target    pit_next3: the car's stint ends (in-lap) on lap L+1, L+2 or L+3
    inputs    only what is known at the end of lap L
    split     train 2023-24, validation 2025 (seen in the feasibility check), test 2026 (locked)

    uv run python -m f1tyres.pitpredict
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres.clean import neutralised_laps
from f1tyres.split import race_ordered_folds

TARGET = "pit_next3"
HORIZON = 3
TRAIN_YEARS, VAL_YEAR, TEST_YEAR = (2023, 2024), 2025, 2026
AGE_BAND = 3
ALERT_PRECISION = 0.5
GAIN = 0.15                 # success: PR-AUC >= 15% above the baseline

NUMERIC = ["tyre_age", "stint_lap", "stops_so_far", "two_compounds_used", "laps_left", "lap_frac", "position",
           "gap_ahead", "gap_behind", "pace_trend", "last_lap_delta", "field_stopped_share", "field_pits_last3",
           "neighbour_pitted_recent", "neutral_now", "neutral_prev", "pit_loss", "race_laps"]
CATEGORICAL = ["compound", "circuit_type"]


# --- The table --------------------------------------------------------------------------

def load_inputs() -> dict:
    raw = {n: pd.read_parquet(C.RAW_DIR / f"openf1_{n}.parquet") for n in ["laps", "stints", "pit", "race_control"]}
    lap_tab = pd.read_parquet(C.MODEL_TABLE)
    races = lap_tab.groupby("session_key").agg(
        race_id=("race_id", "first"), year=("year", "first"), round=("round", "first"),
        race_date=("race_date", "first"), circuit=("circuit", "first"), circuit_type=("circuit_type", "first"),
        race_laps=("race_laps", "first")).reset_index()
    raw["races"] = races
    raw["neutral"] = neutralised_laps(raw["race_control"])
    pit = raw["pit"].merge(races[["session_key", "circuit", "race_date"]], on="session_key")
    raw["pit_hist"] = pit[(pit.pit_duration > 15) & (pit.pit_duration < 40)]
    return raw


def pit_loss_before(pit_hist: pd.DataFrame, circuit: str, date) -> float:
    """The circuit's median pit-lane time in EARLIER races (all earlier races if fewer than 5)."""
    earlier = pit_hist[pit_hist.race_date < date]
    here = earlier[earlier.circuit == circuit].pit_duration
    return float(here.median() if len(here) >= 5 else earlier.pit_duration.median()) if len(earlier) else np.nan


def race_rows(meta, laps: pd.DataFrame, stints: pd.DataFrame, neutral: set, pit_loss: float) -> pd.DataFrame:
    """Every car x lap row of one race: inputs from laps <= L, target from laps L+1 .. L+3."""
    laps = laps.copy()
    laps["t0"] = pd.to_datetime(laps.date_start, utc=True, format="ISO8601")
    laps = laps.sort_values(["driver_number", "lap_number"])
    laps["t_end"] = laps.groupby("driver_number").t0.shift(-1)
    laps["t_end"] = laps.t_end.fillna(laps.t0 + pd.to_timedelta(laps.lap_duration, unit="s"))
    T = laps.pivot_table(index="lap_number", columns="driver_number", values="t_end", aggfunc="first")
    D = laps.pivot_table(index="lap_number", columns="driver_number", values="lap_duration", aggfunc="first")
    stints = stints.dropna(subset=["lap_start", "lap_end"]).sort_values(["driver_number", "stint_number"])
    last = stints.groupby("driver_number").stint_number.transform("max")
    pit_laps = {d: set(g.lap_end.astype(int)) for d, g in stints[stints.stint_number < last].groupby("driver_number")}
    cover = {}                                                  # (driver, lap) -> stint row
    for s in stints.itertuples():
        for lap in range(int(s.lap_start), int(s.lap_end) + 1):
            cover[(s.driver_number, lap)] = s
    n_laps = int(meta.race_laps)
    rows = []
    for L in range(2, n_laps - HORIZON):
        if L not in T.index:
            continue
        at = T.loc[L].dropna().sort_values()
        if at.empty:
            continue
        order = list(at.index)
        secs = (at - at.iloc[0]).dt.total_seconds().to_numpy()
        prev_order = list(T.loc[L - 2].dropna().sort_values().index) if L - 2 in T.index else order
        stopped = {d: sum(p <= L for p in pit_laps.get(d, ())) for d in order}
        field_stopped = np.mean([stopped[d] > 0 for d in order])
        field_recent = np.mean([any(L - 2 <= p <= L for p in pit_laps.get(d, ())) for d in order])
        for i, d in enumerate(order):
            s = cover.get((d, L))
            if s is None or s.compound not in C.SLICKS:
                continue
            past_stints = stints[(stints.driver_number == d) & (stints.lap_start <= L)]
            j = prev_order.index(d) if d in prev_order else None
            neighbours = [] if j is None else [prev_order[k] for k in (j - 1, j + 1) if 0 <= k < len(prev_order)]
            first_lap = int(s.lap_start) + (1 if s.stint_number > 1 else 0)          # skip the out-lap
            recent = D.loc[max(first_lap, L - 4):L, d].dropna() if d in D else pd.Series(dtype=float)
            stint_laps = D.loc[first_lap:L, d].dropna() if d in D else pd.Series(dtype=float)
            rows.append({
                "race_id": meta.race_id, "year": meta.year, "round": meta.round, "race_date": meta.race_date,
                "circuit": meta.circuit, "circuit_type": meta.circuit_type, "race_laps": n_laps,
                "driver_number": d, "lap": L, "compound": s.compound,
                "tyre_age": s.tyre_age_at_start + L - s.lap_start + 1, "stint_lap": L - s.lap_start + 1,
                "stops_so_far": stopped[d], "two_compounds_used": int(past_stints.compound.nunique() >= 2),
                "laps_left": n_laps - L, "lap_frac": L / n_laps, "position": i + 1,
                "gap_ahead": secs[i] - secs[i - 1] if i > 0 else np.nan,
                "gap_behind": secs[i + 1] - secs[i] if i + 1 < len(secs) else np.nan,
                "pace_trend": np.polyfit(np.arange(len(recent)), recent.to_numpy(), 1)[0] if len(recent) >= 3 else np.nan,
                "last_lap_delta": (recent.iloc[-1] - stint_laps.median()) if len(stint_laps) >= 2 and len(recent) else np.nan,
                "field_stopped_share": field_stopped, "field_pits_last3": field_recent,
                "neighbour_pitted_recent": int(any(p in (L - 1, L) for n in neighbours for p in pit_laps.get(n, ()))),
                "neutral_now": int(L in neutral), "neutral_prev": int(L - 1 in neutral), "pit_loss": pit_loss,
                TARGET: int(any(L + 1 <= p <= L + HORIZON for p in pit_laps.get(d, ()))),
            })
    return pd.DataFrame(rows)


# --- The leak-free table (Final_6Dec.ipynb) -------------------------------------------------
#
# race_rows() above builds the "end of lap L" snapshot from T.loc[L]: every car's OWN lap-L
# crossing. A car behind crosses lap L after car d does, so d's rival inputs (gap_behind,
# position, field_stopped_share, field_pits_last3, neighbour_pitted_recent) could see a rival's
# stop or lap that happens AFTER d's prediction time. race_rows_causal() fixes the prediction
# time to one clock instant, t* = the moment car d crosses the line at the end of lap L, and
# reads every rival only as it stood at t*.

def _crossings(laps: pd.DataFrame) -> pd.DataFrame:
    """Lap-end (line-crossing) time of every car x lap, as a lap x driver table."""
    laps = laps.copy()
    laps["t0"] = pd.to_datetime(laps.date_start, utc=True, format="ISO8601")
    laps = laps.sort_values(["driver_number", "lap_number"])
    laps["t_end"] = laps.groupby("driver_number").t0.shift(-1)
    laps["t_end"] = laps.t_end.fillna(laps.t0 + pd.to_timedelta(laps.lap_duration, unit="s"))
    return laps.pivot_table(index="lap_number", columns="driver_number", values="t_end", aggfunc="first")


class _Clock:
    """Line crossings of one race as seconds (lap x car array), to read the field at any instant."""

    def __init__(self, E: pd.DataFrame):
        self.cars = np.asarray(E.columns)
        self.laps = {lap: k for k, lap in enumerate(E.index)}
        t0 = E.stack().min()
        sec = E.apply(lambda c: (c - t0).dt.total_seconds())
        self.v = sec.to_numpy(float)                       # NaN where a car has no crossing
        self.col = {c: k for k, c in enumerate(self.cars)}
        filled = np.where(np.isnan(self.v), np.inf, self.v)
        self.filled = filled
        self.end = np.nanmax(self.v, axis=0)               # the car's last crossing (retirement / flag)

    def at(self, lap, car) -> float:
        k = self.laps.get(lap)
        return np.nan if k is None else self.v[k, self.col[car]]

    def order(self, t: float) -> list:
        """Cars running at clock time ``t``, as the timing screen shows them: more laps completed
        first, then the earlier last crossing. A car that retired before ``t`` is not listed."""
        seen = self.filled <= t
        done = seen.sum(0)
        last = np.where(seen, self.filled, -np.inf).max(0)
        ok = (done > 0) & (self.end >= t)
        idx = np.flatnonzero(ok)
        idx = idx[np.lexsort((last[idx], -done[idx]))]
        return list(self.cars[idx])


def race_rows_causal(meta, laps: pd.DataFrame, stints: pd.DataFrame, neutral: set, pit_loss: float) -> pd.DataFrame:
    """Every car x lap row of one race, with every input as known at ONE instant: t*, the moment
    this car ends lap L. Own-car inputs are as in race_rows (they were already causal); rival
    inputs use only rival laps and stops completed by t*. Target unchanged (stop on L+1..L+3)."""
    E = _crossings(laps)
    K = _Clock(E)
    D = laps.pivot_table(index="lap_number", columns="driver_number", values="lap_duration", aggfunc="first")
    stints = stints.dropna(subset=["lap_start", "lap_end"]).sort_values(["driver_number", "stint_number"])
    last_stint = stints.groupby("driver_number").stint_number.transform("max")
    pit_laps = {d: sorted(set(g.lap_end.astype(int))) for d, g in stints[stints.stint_number < last_stint].groupby("driver_number")}
    # when each stop became visible: the end of the in-lap (the car is in the pit lane)
    pit_times = {d: [x for x in (K.at(p, d) for p in ps if d in K.col) if not np.isnan(x)] for d, ps in pit_laps.items()}
    cover = {}
    for s in stints.itertuples():
        for lap in range(int(s.lap_start), int(s.lap_end) + 1):
            cover[(s.driver_number, lap)] = s
    n_laps = int(meta.race_laps)
    rows = []
    for d in K.cars:
        for L in range(2, n_laps - HORIZON):
            t = K.at(L, d)
            if np.isnan(t):
                continue
            s = cover.get((d, L))
            if s is None or s.compound not in C.SLICKS:
                continue
            order = K.order(t)
            if d not in order:
                continue
            i = order.index(d)
            # gaps: the car ahead crossed lap L before t*; the car behind is measured at lap L-1,
            # where both cars had crossed by t* (a car more than a lap behind: no gap)
            a = order[i - 1] if i > 0 else None
            b = order[i + 1] if i + 1 < len(order) else None
            gap_ahead = t - K.at(L, a) if a is not None else np.nan
            gap_behind = np.nan
            if b is not None and K.at(L - 1, b) <= t:
                gap_behind = K.at(L - 1, b) - K.at(L - 1, d)
            # neighbours: the cars around d as the field stood at the end of d's lap L-2
            t_prev = K.at(L - 2, d)
            prev = K.order(t_prev) if not np.isnan(t_prev) else order
            j = prev.index(d) if d in prev else None
            neighbours = [] if j is None else [prev[k] for k in (j - 1, j + 1) if 0 <= k < len(prev)]
            t_lm3 = K.at(L - 3, d)
            lo3 = -np.inf if np.isnan(t_lm3) else t_lm3
            lo2 = -np.inf if np.isnan(t_prev) else t_prev
            stopped = [any(pt <= t for pt in pit_times.get(c, ())) for c in order]
            recent = [any(lo3 < pt <= t for pt in pit_times.get(c, ())) for c in order]
            first_lap = int(s.lap_start) + (1 if s.stint_number > 1 else 0)
            rec = D.loc[max(first_lap, L - 4):L, d].dropna() if d in D else pd.Series(dtype=float)
            stint_laps = D.loc[first_lap:L, d].dropna() if d in D else pd.Series(dtype=float)
            past_stints = stints[(stints.driver_number == d) & (stints.lap_start <= L)]
            rows.append({
                "race_id": meta.race_id, "year": meta.year, "round": meta.round, "race_date": meta.race_date,
                "circuit": meta.circuit, "circuit_type": meta.circuit_type, "race_laps": n_laps,
                "driver_number": d, "lap": L, "compound": s.compound,
                "tyre_age": s.tyre_age_at_start + L - s.lap_start + 1, "stint_lap": L - s.lap_start + 1,
                "stops_so_far": sum(p <= L for p in pit_laps.get(d, ())),
                "two_compounds_used": int(past_stints.compound.nunique() >= 2),
                "laps_left": n_laps - L, "lap_frac": L / n_laps, "position": i + 1,
                "gap_ahead": gap_ahead, "gap_behind": gap_behind,
                "pace_trend": np.polyfit(np.arange(len(rec)), rec.to_numpy(), 1)[0] if len(rec) >= 3 else np.nan,
                "last_lap_delta": (rec.iloc[-1] - stint_laps.median()) if len(stint_laps) >= 2 and len(rec) else np.nan,
                "field_stopped_share": float(np.mean(stopped)), "field_pits_last3": float(np.mean(recent)),
                "neighbour_pitted_recent": int(any(lo2 < pt <= t for n in neighbours for pt in pit_times.get(n, ()))),
                "neutral_now": int(L in neutral), "neutral_prev": int(L - 1 in neutral), "pit_loss": pit_loss,
                TARGET: int(any(L + 1 <= p <= L + HORIZON for p in pit_laps.get(d, ()))),
            })
    return pd.DataFrame(rows).sort_values(["lap", "position"]).reset_index(drop=True) if rows else pd.DataFrame()


def build_table(raw: dict, years=(2023, 2024, 2025), causal: bool = True) -> pd.DataFrame:
    """The car x lap table for races of ``years``. 2026 only when asked for (the locked test).
    ``causal=False`` rebuilds the original (leaky) table, for the before/after comparison."""
    rows_fn = race_rows_causal if causal else race_rows
    parts = []
    for meta in raw["races"][raw["races"].year.isin(years)].sort_values("race_date").itertuples():
        sk = meta.session_key
        neutral = set(raw["neutral"][raw["neutral"].session_key == sk].lap_number.astype(int))
        laps = raw["laps"][raw["laps"].session_key == sk]
        stints = raw["stints"][raw["stints"].session_key == sk]
        if laps.empty or stints.empty:
            continue
        parts.append(rows_fn(meta, laps, stints, neutral, pit_loss_before(raw["pit_hist"], meta.circuit, meta.race_date)))
    return pd.concat(parts, ignore_index=True)


def split(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"train": table[table.year.isin(TRAIN_YEARS)], "val": table[table.year == VAL_YEAR],
            "test": table[table.year == TEST_YEAR]}


# --- Models -----------------------------------------------------------------------------

class TyreLifeRule(BaseEstimator, ClassifierMixin):
    """The baseline: P(pit in 3 laps | compound, tyre age in 3-lap bands), from the training races,
    each band pulled toward its compound's rate by ``m`` pseudo-rows."""

    def __init__(self, m: float = 20.0):
        self.m = m

    def _band(self, X):
        return X.tyre_age.clip(upper=45) // AGE_BAND

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        comp = y.groupby(X.compound).mean()
        g = y.groupby([X.compound, self._band(X)]).agg(["sum", "size"])
        prior = comp.reindex(g.index.get_level_values(0)).to_numpy()
        self.rates_ = ((g["sum"] + self.m * prior) / (g["size"] + self.m)).to_dict()
        self.comp_, self.all_ = comp.to_dict(), float(y.mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        keys = zip(X.compound, self._band(X))
        p = np.array([self.rates_.get(k, self.comp_.get(k[0], self.all_)) for k in keys], float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _pipe(model) -> Pipeline:
    return Pipeline([("prep", R._prep(NUMERIC, CATEGORICAL)), ("model", model)])


def logistic():
    return _pipe(LogisticRegression(C=1.0, max_iter=3000))


def random_forest():
    from sklearn.ensemble import RandomForestClassifier

    return _pipe(RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=50, max_features=0.5,
                                        random_state=C.SEED, n_jobs=-1))


def lightgbm():
    from lightgbm import LGBMClassifier

    return _pipe(LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED, verbose=-1))


TUNING = {
    "logistic": (logistic, {"model__C": [0.01, 0.1, 1.0]}),
    "random_forest": (random_forest, {"model__max_depth": [6, 10], "model__min_samples_leaf": [20, 100]}),
    "lightgbm": (lightgbm, {"model__num_leaves": [7, 15, 31], "model__n_estimators": [200, 500]}),
}


def proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def oof(model, train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold probabilities in CV inside 2023-24 (race-ordered folds), and 2023 -> 2024."""
    parts = []
    for tr, va in race_ordered_folds(train):
        m = clone(model).fit(train.iloc[tr], train[TARGET].iloc[tr])
        parts.append(train.iloc[va][["race_id", "compound", TARGET]].assign(p=proba(m, train.iloc[va]), setup="cv"))
    first, second = (train[train.year == y] for y in TRAIN_YEARS)
    m = clone(model).fit(first, first[TARGET])
    parts.append(second[["race_id", "compound", TARGET]].assign(p=proba(m, second), setup="season_cross"))
    return pd.concat(parts, ignore_index=True)


def scores(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p)}


def alert_threshold(y, p, precision: float = ALERT_PRECISION) -> float:
    """The lowest threshold whose alerts are right at least ``precision`` of the time."""
    order = np.argsort(-np.asarray(p))
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= precision)
    return float(p[ok[-1]]) if len(ok) else 1.0


def alerts(y, p, threshold: float) -> dict:
    y, hit = np.asarray(y), np.asarray(p) >= threshold
    return {"alert_recall": float(hit[y == 1].mean()) if (y == 1).any() else np.nan,
            "alert_precision": float(y[hit].mean()) if hit.any() else np.nan}


def tune(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows, best = [], {}
    for name, (factory, grid) in TUNING.items():
        for values in product(*grid.values()):
            params = dict(zip(grid, values))
            o = oof(factory().set_params(**params), train)
            s = average_precision_score(o[o.setup == "cv"][TARGET], o[o.setup == "cv"].p)
            rows.append({"model": name, "params": params, "cv_pr_auc": s})
            if name not in best or s > best[name][1]:
                best[name] = (params, s)
    return {n: p for n, (p, _) in best.items()}, pd.DataFrame(rows)


def ladder(tuned: dict) -> dict:
    models = {"tyre_life_rule": TyreLifeRule()}
    for name, (factory, _) in TUNING.items():
        models[name] = factory().set_params(**tuned.get(name, {}))
    return models


def evaluate(models: dict, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    rows, per_comp, oofs = [], [], {}
    for name, model in models.items():
        o = oof(model, train)
        oofs[name] = o
        fitted = clone(model).fit(train, train[TARGET])
        pv = proba(fitted, val)
        cv, sc = o[o.setup == "cv"], o[o.setup == "season_cross"]
        thr = alert_threshold(cv[TARGET], cv.p)
        row = {"model": name, **{f"cv_{k}": v for k, v in scores(cv[TARGET], cv.p).items()},
               **{f"season_cross_{k}": v for k, v in scores(sc[TARGET], sc.p).items()},
               **{f"val_{k}": v for k, v in scores(val[TARGET], pv).items()},
               "alert_threshold": thr, **{f"val_{k}": v for k, v in alerts(val[TARGET], pv, thr).items()}}
        rows.append(row)
        for setup, g in [("cv", cv), ("season_cross", sc)]:
            for comp, h in g.groupby("compound"):
                per_comp.append({"setup": setup, "compound": comp, "model": name,
                                 "pr_auc": average_precision_score(h[TARGET], h.p) if h[TARGET].any() else np.nan})
    summary = pd.DataFrame(rows).set_index("model")
    pc = pd.DataFrame(per_comp).pivot_table(index=["setup", "compound"], columns="model", values="pr_auc")
    base = "tyre_life_rule"
    worse = {m: [f"{c} ({s})" for (s, c) in pc.index if pc.loc[(s, c), m] < pc.loc[(s, c), base]]
             for m in models if m != base}
    summary["worse_than_baseline_on"] = pd.Series({m: ", ".join(w) or "none" for m, w in worse.items()})
    summary["passes_guardrail"] = pd.Series({m: not w for m, w in worse.items()})
    for k in ["cv_pr_auc", "season_cross_pr_auc", "val_pr_auc"]:
        summary[k.replace("pr_auc", "gain")] = summary[k] / summary.loc[base, k] - 1
    ok = summary[(summary.index != base) & summary.passes_guardrail.fillna(False).astype(bool)]
    chosen = ok.cv_pr_auc.idxmax() if len(ok) else base
    return {"summary": summary, "per_compound": pc, "chosen": chosen, "oof": oofs}


def bootstrap_gain(df: pd.DataFrame, a: str, b: str, n: int = 1000) -> dict:
    """PR-AUC of column ``a`` minus column ``b`` (probabilities), 90% CI resampling races."""
    rng = np.random.default_rng(C.SEED)
    races = df.race_id.unique()
    idx = {r: np.flatnonzero(df.race_id.to_numpy() == r) for r in races}
    y = df[TARGET].to_numpy()
    diffs = []
    for _ in range(n):
        rows = np.concatenate([idx[r] for r in rng.choice(races, len(races))])
        if y[rows].any():
            diffs.append(average_precision_score(y[rows], df[a].to_numpy()[rows])
                         - average_precision_score(y[rows], df[b].to_numpy()[rows]))
    point = average_precision_score(y, df[a]) - average_precision_score(y, df[b])
    return {"diff": point, "lo": float(np.quantile(diffs, 0.05)), "hi": float(np.quantile(diffs, 0.95)),
            "races": len(races)}


# The inputs that describe RIVALS: the ones the original table could read from the future.
RIVAL_INPUTS = ("position", "gap_ahead", "gap_behind", "field_stopped_share", "field_pits_last3",
                "neighbour_pitted_recent")


@contextmanager
def without(features):
    """Leave ``features`` out of every model built inside the block (a sensitivity run)."""
    global NUMERIC
    keep = NUMERIC
    NUMERIC = [c for c in NUMERIC if c not in set(features)]
    try:
        yield
    finally:
        NUMERIC = keep


def run(raw: dict, log_mlflow: bool = True, causal: bool = True) -> dict:
    """The Q3 ladder. ``causal=False``: the original (leaky) table, for the before/after comparison."""
    return _run(raw, log_mlflow, causal)


def _run(raw: dict, log_mlflow: bool, causal: bool) -> dict:
    table = build_table(raw, causal=causal)
    parts = split(table)
    train, val = parts["train"], parts["val"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned, tuning = tune(train)
        models = ladder(tuned)
        ev = evaluate(models, train, val)
        fitted = {n: clone(m).fit(train, train[TARGET]) for n, m in models.items()}
    vp = val[["race_id", "compound", "lap", "driver_number", TARGET]].copy()
    for n, m in fitted.items():
        vp[n] = proba(m, val)
    out = {"table": table, "tuned": tuned, "tuning": tuning, "models": models, **ev, "val_pred": vp,
           "val_ci": bootstrap_gain(vp, ev["chosen"], "tyre_life_rule")}
    if log_mlflow:
        out["mlflow_batch"] = _log(out)
    return out


# --- The 2026 test ------------------------------------------------------------------------

def open_test(raw: dict, chosen: str, tuned: dict, thresholds: dict, causal: bool = True) -> dict:
    """Open 2026 once: the chosen model and the baseline, fitted on 2023-2025, scored on 2026.
    ``thresholds``: each model's alert threshold, fixed on the training races (section 4)."""
    fit_on = build_table(raw, years=(2023, 2024, 2025), causal=causal)
    test = build_table(raw, years=(TEST_YEAR,), causal=causal)
    models = ladder(tuned)
    names = ["tyre_life_rule", chosen]
    pred = test[["race_id", "compound", "lap", "driver_number", TARGET]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in names:
            pred[n] = proba(clone(models[n]).fit(fit_on, fit_on[TARGET]), test)
    s = pd.DataFrame({n: {**scores(pred[TARGET], pred[n]), **alerts(pred[TARGET], pred[n], thresholds[n])}
                      for n in names}).T
    return {"table": test, "pred": pred, "summary": s, "ci": bootstrap_gain(pred, chosen, "tyre_life_rule"),
            "gain": s.loc[chosen, "pr_auc"] / s.loc["tyre_life_rule", "pr_auc"] - 1}


MLFLOW_EXPERIMENT = "pit-prediction"


def _log(out: dict) -> str:
    import os
    import uuid

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    from f1tyres.train import MLFLOW_URI

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    batch = uuid.uuid4().hex[:8]
    for name, row in out["summary"].iterrows():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"batch": batch, "chosen": str(name == out["chosen"]),
                             "passes_guardrail": str(row.get("passes_guardrail", "baseline"))})
            mlflow.log_params({"model": name, "seed": C.SEED, "horizon_laps": HORIZON,
                               **{f"hp_{k.split('__')[-1]}": v for k, v in out["tuned"].get(name, {}).items()}})
            mlflow.log_metrics({k: float(v) for k, v in row.items()
                                if isinstance(v, (int, float, np.floating)) and not pd.isna(v)})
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
    out = run(load_inputs(), log_mlflow=False)
    print(out["summary"].round(3).to_string())
    print("chosen:", out["chosen"])


if __name__ == "__main__":
    main()


# --- Recalibration (after the 2026 test; checked on 2023-25 only) ------------------------

CALIBRATIONS = ("none", "sigmoid", "isotonic")


def fit_calibrator(p, y, method: str):
    """A map from raw to calibrated probabilities, fitted on (p, y)."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    if method == "none":
        return lambda q: np.asarray(q, float)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return lambda q: iso.predict(np.asarray(q, float))
    if method == "sigmoid":
        logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
        return lambda q: lr.predict_proba(logit(np.asarray(q, float))[:, None])[:, 1]
    raise ValueError(method)


def calibration_study(cv_oof: pd.DataFrame, folds: list[np.ndarray]) -> pd.DataFrame:
    """Cross-calibration inside 2023-24: for each CV fold, fit the map on the other folds'
    out-of-fold predictions and score it on this fold. Brier and log loss per method."""
    rows = []
    for method in CALIBRATIONS:
        cal = np.empty(len(cv_oof))
        for k, idx in enumerate(folds):
            rest = np.concatenate([f for j, f in enumerate(folds) if j != k])
            f = fit_calibrator(cv_oof.p.to_numpy()[rest], cv_oof[TARGET].to_numpy()[rest], method)
            cal[idx] = f(cv_oof.p.to_numpy()[idx])
        y = cv_oof[TARGET].to_numpy()
        rows.append({"method": method, **scores(y, cal)})
    return pd.DataFrame(rows).set_index("method")


def recalibrate(out: dict) -> dict:
    """Choose the calibration by cross-calibration on the chosen model's CV predictions, fit it
    on all of them, and read the result on validation 2025."""
    chosen = out["chosen"]
    o = out["oof"][chosen]
    cv = o[o.setup == "cv"].reset_index(drop=True)
    # the out-of-fold rows come fold by fold, in race order: rebuild the fold blocks by race
    race_fold = {}
    train = split(out["table"])["train"]
    for k, (_, va) in enumerate(race_ordered_folds(train)):
        for r in train.iloc[va].race_id.unique():
            race_fold[r] = k
    folds = [np.flatnonzero(cv.race_id.map(race_fold).to_numpy() == k) for k in sorted(set(race_fold.values()))]
    study = calibration_study(cv, folds)
    method = study.brier.idxmin()
    f = fit_calibrator(cv.p, cv[TARGET], method)
    vp = out["val_pred"]
    raw_p, cal_p = vp[chosen].to_numpy(), f(vp[chosen].to_numpy())
    val = pd.DataFrame({"raw": scores(vp[TARGET], raw_p), method: scores(vp[TARGET], cal_p)}).T
    thr = alert_threshold(cv[TARGET], f(cv.p.to_numpy()))
    val.loc[method, ["alert_recall", "alert_precision"]] = list(alerts(vp[TARGET], cal_p, thr).values())
    val.loc["raw", ["alert_recall", "alert_precision"]] = list(
        alerts(vp[TARGET], raw_p, out["summary"].loc[chosen, "alert_threshold"]).values())
    return {"study": study, "method": method, "calibrator": f, "val": val, "val_raw": raw_p, "val_cal": cal_p,
            "threshold": thr}
