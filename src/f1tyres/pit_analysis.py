"""Pit-stop model: circuit clusters (the unsupervised layer), error analysis and local SHAP cases.

Plan committed before any result: docs/pit_analysis_plan.md. The chosen model and the 2026 test
are frozen; this module explains them and tests one pre-registered extra input.

    uv run python -m f1tyres.pit_analysis
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1tyres import config as C
from f1tyres import pitpredict as P
from f1tyres import race_compound as R

PROFILE = ["pit_loss", "stops_per_car", "one_stop_share", "first_stint_share", "neutral_share", "hard_share"]
KS = range(2, 6)
NEW = "new circuit"
FEATURE_GAIN = 0.005        # the cluster input is kept only if CV PR-AUC rises by this much


# --- 1. Circuit strategy profiles and clusters ---------------------------------------------

def race_profiles(rows: pd.DataFrame) -> pd.DataFrame:
    """One strategy profile per race, from its car x lap rows (training races only)."""
    out = []
    for race_id, g in rows.groupby("race_id"):
        cars = g.groupby("driver_number")
        stops = cars.stops_so_far.max()
        first_stop = g[g.stops_so_far >= 1].groupby("driver_number").lap.min() - 1
        out.append({"race_id": race_id, "circuit": g.circuit.iat[0],
                    "pit_loss": g.pit_loss.median(),
                    "stops_per_car": stops.mean(), "one_stop_share": (stops == 1).mean(),
                    "first_stint_share": (first_stop / g.race_laps.iat[0]).median(),
                    "neutral_share": g.groupby("lap").neutral_now.first().mean(),
                    "hard_share": (g.compound == "HARD").mean()})
    return pd.DataFrame(out)


def circuit_profiles(rows: pd.DataFrame) -> pd.DataFrame:
    prof = race_profiles(rows).groupby("circuit")[PROFILE].mean()
    return prof.fillna(prof.median())


class CircuitClusterer(BaseEstimator, TransformerMixin):
    """Learns circuit strategy clusters from the training rows it is fitted on, and adds each row's
    cluster as ``circuit_cluster``. A circuit not in the training rows gets ``new circuit``.
    k is chosen by the silhouette score; scaler and k-means see training circuits only."""

    def __init__(self, ks=KS, random_state: int = C.SEED):
        self.ks = ks
        self.random_state = random_state

    def fit(self, X, y=None):
        prof = circuit_profiles(X)
        self.scaler_ = StandardScaler().fit(prof)
        Z = self.scaler_.transform(prof)
        fits = {k: KMeans(k, n_init=20, random_state=self.random_state).fit(Z) for k in self.ks if k < len(prof)}
        self.silhouette_ = pd.Series({k: silhouette_score(Z, m.labels_) for k, m in fits.items()}, name="silhouette")
        self.k_ = int(self.silhouette_.idxmax())
        self.kmeans_ = fits[self.k_]
        self.profiles_ = prof.assign(cluster=self.kmeans_.labels_)
        self.map_ = {c: f"cluster {k}" for c, k in self.profiles_.cluster.items()}
        return self

    def transform(self, X):
        return X.assign(circuit_cluster=X.circuit.map(self.map_).fillna(NEW))

    def centres(self) -> pd.DataFrame:
        """Each cluster's mean profile in real units, with its circuits."""
        p = self.profiles_
        out = p.groupby("cluster")[PROFILE].mean()
        out["circuits"] = p.groupby("cluster").apply(lambda g: ", ".join(sorted(g.index)), include_groups=False)
        out.index = [f"cluster {k}" for k in out.index]
        return out

    def pca(self) -> pd.DataFrame:
        Z = self.scaler_.transform(self.profiles_[PROFILE])
        pc = PCA(2, random_state=self.random_state).fit(Z)
        xy = pc.transform(Z)
        return pd.DataFrame({"pc1": xy[:, 0], "pc2": xy[:, 1], "cluster": self.profiles_.cluster.to_numpy()},
                            index=self.profiles_.index).assign(explained=pc.explained_variance_ratio_.sum())


def with_clusters(model: Pipeline) -> Pipeline:
    """The same model with the circuit cluster as one more categorical input (clustering inside the Pipeline)."""
    return Pipeline([("cluster", CircuitClusterer()),
                     ("prep", R._prep(P.NUMERIC, P.CATEGORICAL + ["circuit_cluster"])),
                     ("model", clone(model[-1]))])


def cluster_feature_test(train: pd.DataFrame, model: Pipeline) -> dict:
    """The pre-registered decision, on CV inside 2023-24 only: does the cluster input help?"""
    res, per_comp = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, m in [("without", model), ("with clusters", with_clusters(model))]:
            o = P.oof(m, train)
            cv = o[o.setup == "cv"]
            res[name] = {"cv_pr_auc": average_precision_score(cv[P.TARGET], cv.p),
                         "season_cross_pr_auc": average_precision_score(o[o.setup == "season_cross"][P.TARGET],
                                                                        o[o.setup == "season_cross"].p)}
            per_comp[name] = cv.groupby("compound").apply(lambda h: average_precision_score(h[P.TARGET], h.p),
                                                          include_groups=False)
    s, pc = pd.DataFrame(res).T, pd.DataFrame(per_comp).T
    gain = s.loc["with clusters", "cv_pr_auc"] - s.loc["without", "cv_pr_auc"]
    worse = [c for c in pc.columns if pc.loc["with clusters", c] < pc.loc["without", c]]
    return {"summary": s, "per_compound": pc, "gain": gain, "worse_on": worse,
            "keep": bool(gain >= FEATURE_GAIN and not worse)}


# --- 2. Error analysis ---------------------------------------------------------------------

def sc_ahead(table: pd.DataFrame, raw: dict) -> pd.Series:
    """1 if a lap in L+1 .. L+3 was under SC / VSC / red flag (unknowable at the end of lap L)."""
    sk = raw["races"].set_index("race_id").session_key
    neutral = raw["neutral"].groupby("session_key").lap_number.apply(lambda s: set(s.astype(int)))
    sets = table.race_id.map(sk).map(neutral)
    return pd.Series([int(isinstance(n, set) and any(lap + h in n for h in (1, 2, 3)))
                      for lap, n in zip(table.lap, sets)], index=table.index)


def phantom_stops(raw: dict) -> pd.DataFrame:
    """Stint changes with no tyre change: the next stint is on the same compound and its tyre age
    carries on (OpenF1 records a new stint for a pit-lane pass, a red flag or a data glitch).
    Returns the in-lap of each such 'stop' (the end of the stint before it)."""
    st = raw["stints"].merge(raw["races"][["session_key", "race_id"]], on="session_key")
    st = st.dropna(subset=["lap_start", "lap_end"]).sort_values(["race_id", "driver_number", "stint_number"])
    g = st.groupby(["race_id", "driver_number"])
    age_end = st.tyre_age_at_start + st.lap_end - st.lap_start + 1
    prev_comp, prev_end, prev_age = g.compound.shift(), g.lap_end.shift(), age_end.groupby(
        [st.race_id, st.driver_number]).shift()
    ph = st[(st.compound == prev_comp) & (st.tyre_age_at_start > 0) & (st.tyre_age_at_start >= prev_age - 1)]
    return pd.DataFrame({"race_id": ph.race_id, "driver_number": ph.driver_number,
                         "pit_lap": prev_end[ph.index].astype(int)}).reset_index(drop=True)


def phantom_label(table: pd.DataFrame, raw: dict) -> pd.Series:
    """1 if the row's positive label comes only from phantom stops (no real stop on L+1 .. L+3)."""
    ph = phantom_stops(raw)
    st = raw["stints"].merge(raw["races"][["session_key", "race_id"]], on="session_key").dropna(subset=["lap_end"])
    last = st.groupby(["race_id", "driver_number"]).stint_number.transform("max")
    real = st[st.stint_number < last][["race_id", "driver_number", "lap_end"]].rename(columns={"lap_end": "pit_lap"})
    real["pit_lap"] = real.pit_lap.astype(int)
    real = real.merge(ph.assign(ph=1), how="left", on=["race_id", "driver_number", "pit_lap"])
    real = real[real.ph.isna()]
    keys = {(r, d, p) for r, d, p in zip(real.race_id, real.driver_number, real.pit_lap)}
    has_real = [any((r, d, lap + h) in keys for h in (1, 2, 3))
                for r, d, lap in zip(table.race_id, table.driver_number, table.lap)]
    return pd.Series(((table[P.TARGET] == 1) & ~np.array(has_real)).astype(int).to_numpy(), index=table.index)


def slice_scores(df: pd.DataFrame, by, model: str, base: str = "tyre_life_rule", min_stops: int = 20) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, observed=True):
        if g[P.TARGET].sum() < min_stops:
            continue
        m, b = average_precision_score(g[P.TARGET], g[model]), average_precision_score(g[P.TARGET], g[base])
        rows.append({by if isinstance(by, str) else "slice": key, "rows": len(g), "stop_rate": g[P.TARGET].mean(),
                     "model_pr_auc": m, "rule_pr_auc": b, "lift": m / b - 1,
                     "model_over_rate": m / g[P.TARGET].mean()})
    return pd.DataFrame(rows).set_index(by if isinstance(by, str) else "slice")


def error_analysis(val: pd.DataFrame, pred: pd.DataFrame, model: str, raw: dict, clusterer: CircuitClusterer) -> dict:
    """PR-AUC of the model and the rule per slice of validation 2025 (both fitted on 2023-24)."""
    df = val.copy()
    df[model], df["tyre_life_rule"] = pred[model].to_numpy(), pred["tyre_life_rule"].to_numpy()
    df["circuit_cluster"] = clusterer.transform(df).circuit_cluster
    df["race_phase"] = pd.cut(df.lap_frac, [0, 1 / 3, 2 / 3, 1], labels=["first third", "middle third", "last third"])
    df["stops_made"] = df.stops_so_far.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    df["neutral_lap"] = np.where((df.neutral_now + df.neutral_prev) > 0, "SC/VSC now", "green")
    df["sc_in_window"] = np.where(sc_ahead(df, raw) > 0, "SC/VSC in next 3 laps", "no SC/VSC ahead")
    slices = {c: slice_scores(df, c, model) for c in
              ["compound", "stops_made", "race_phase", "neutral_lap", "sc_in_window", "circuit_cluster"]}
    circ = slice_scores(df, "circuit", model, min_stops=10).sort_values("model_pr_auc")
    # label noise: positives that come only from phantom stops (no tyre change); a sensitivity check
    df["phantom"] = phantom_label(df, raw)
    clean = df.assign(**{P.TARGET: df[P.TARGET] - df.phantom})
    ph = df[df[P.TARGET] == 1].groupby("circuit").phantom.agg(["sum", "mean"]).rename(
        columns={"sum": "phantom_positives", "mean": "share_of_positives"})
    sens = pd.DataFrame({name: {"model_pr_auc": average_precision_score(d[P.TARGET], d[model]),
                                "rule_pr_auc": average_precision_score(d[P.TARGET], d["tyre_life_rule"])}
                         for name, d in [("labels as recorded", df), ("phantom stops removed", clean)]}).T
    sens["lift"] = sens.model_pr_auc / sens.rule_pr_auc - 1
    circ = circ.join(ph)
    return {"frame": df, "slices": slices, "worst_circuits": circ.head(5), "best_circuits": circ.tail(5),
            "phantom": {"positives": int(df.phantom.sum()), "share": float(df.phantom.sum() / df[P.TARGET].sum()),
                        "by_circuit": ph[ph.phantom_positives > 0].sort_values("phantom_positives", ascending=False),
                        "sensitivity": sens,
                        "all_seasons": phantom_stops(raw).race_id.value_counts()}}


# --- 3. Local SHAP cases -------------------------------------------------------------------

def pick_cases(df: pd.DataFrame, model: str) -> dict[str, int]:
    pos, neg = df[df[P.TARGET] == 1], df[df[P.TARGET] == 0]
    return {"hit": pos[model].idxmax(), "false alarm": neg[model].idxmax(), "miss": pos[model].idxmin()}


def local_shap(fitted: Pipeline, df: pd.DataFrame, cases: dict[str, int], top: int = 6) -> dict:
    """SHAP contributions (log-odds) of the fitted LightGBM for each case row."""
    import shap

    prep, m = fitted[:-1], fitted[-1]
    rows = df.loc[list(cases.values())]
    X = pd.DataFrame(prep.transform(rows), columns=[n.split("__", 1)[1] for n in prep.get_feature_names_out()])
    ex = shap.TreeExplainer(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = ex.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    base = float(np.atleast_1d(ex.expected_value)[-1])
    out = {}
    for i, (name, idx) in enumerate(cases.items()):
        r = df.loc[idx]
        contrib = pd.Series(sv[i], index=X.columns)
        contrib = contrib[contrib.abs().sort_values(ascending=False).index[:top]]

        def value(f, r=r):
            cat = next((c for c in P.CATEGORICAL if f.startswith(c + "_")), None)
            if cat:                                     # one-hot input: is the row in this level?
                level = f[len(cat) + 1:]
                return f"{'yes' if r[cat] == level else 'no'} ({r[cat]})"
            return r.get(f.replace("missingindicator_", ""), np.nan)

        out[name] = {"row": r, "base_logodds": base, "p": float(1 / (1 + np.exp(-(base + sv[i].sum())))),
                     "contrib": pd.DataFrame({"value": [value(f) for f in contrib.index], "shap": contrib.values},
                                             index=contrib.index)}
    return out


def describe(r: pd.Series, model: str) -> str:
    return (f"{r.race_id}, car {int(r.driver_number)}, lap {int(r.lap)}/{int(r.race_laps)}: {r.compound} "
            f"{int(r.tyre_age)} laps old, P{int(r.position)}, stops so far {int(r.stops_so_far)}; "
            f"model {r[model]:.2f}, rule {r.tyre_life_rule:.2f}; pitted in the next 3 laps: {'yes' if r[P.TARGET] else 'no'}")


# --- Everything ------------------------------------------------------------------------------

def run(raw: dict, tuned: dict, chosen: str = "lightgbm") -> dict:
    table = P.build_table(raw)
    parts = P.split(table)
    train, val = parts["train"], parts["val"]
    models = P.ladder(tuned)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = {n: clone(models[n]).fit(train, train[P.TARGET]) for n in ["tyre_life_rule", chosen]}
    pred = pd.DataFrame({n: P.proba(m, val) for n, m in fitted.items()}, index=val.index)
    clusterer = CircuitClusterer().fit(train)
    ea = error_analysis(val, pred, chosen, raw, clusterer)
    cases = pick_cases(ea["frame"], chosen)
    return {"clusterer": clusterer, "feature_test": cluster_feature_test(train, models[chosen]),
            "errors": ea, "cases": cases, "shap": local_shap(fitted[chosen], ea["frame"], cases)}


def main() -> None:
    raw = P.load_inputs()
    tuned = P.tune(P.split(P.build_table(raw))["train"])[0]
    out = run(raw, tuned)
    cl = out["clusterer"]
    print(f"k = {cl.k_}\n", cl.silhouette_.round(3).to_string(), "\n", cl.centres().round(2).to_string())
    ft = out["feature_test"]
    print(ft["summary"].round(4).to_string(), "\n", ft["per_compound"].round(3).to_string(), "\nkeep:", ft["keep"])
    for v in out["errors"]["slices"].values():
        print("\n", v.round(3).to_string())
    print("\n", out["errors"]["worst_circuits"].round(3).to_string())
    ph = out["errors"]["phantom"]
    print(f"\nphantom positives: {ph['positives']} ({ph['share']:.1%})\n", ph["by_circuit"].round(3).to_string(),
          "\n", ph["sensitivity"].round(3).to_string())
    for name, c in out["shap"].items():
        print(f"\n{name}: {describe(c['row'], 'lightgbm')}\n", c["contrib"].round(3).to_string())


if __name__ == "__main__":
    main()
