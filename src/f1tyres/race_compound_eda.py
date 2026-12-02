"""EDA and diagnostics for the race x compound target (used by Checkpoint_2Dec.ipynb).

    why_change(laps)            where the variance in wear sits, and how much of per-lap
                                loss_s is the stint's reference offset
    normality_table(train)      Shapiro-Wilk, skew and tails per feature (and the target)
    shap_ridge(train, val)      mean |SHAP| per feature for the all-feature ridge
    tried_table(table, practice)  every practice idea we tried, scored the same four ways
    compound_guardrails(table, k)  range MAE and bias per compound, rule vs practice model
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres.split import split_frames
from f1tyres.stints import STINT_KEY, build_stints, range_mae


def why_change(laps: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Share of stint wear-rate variance explained by each grouping, and the stint-offset share.

    Each row: the R^2 of predicting every stint's wear slope by its group's mean. Slopes are
    clipped to [-0.1, 0.4] s/lap so a few unmeasurable stints don't set the scale.
    """
    st = build_stints(laps)
    y = st.wear_slope.clip(-0.1, 0.4)
    rows = []
    for label, keys in [("compound (= the rule)", ["compound"]),
                        ("season x compound", ["year", "compound"]),
                        ("circuit x compound", ["circuit", "compound"]),
                        ("race", ["race_id"]),
                        ("race x compound", ["race_id", "compound"]),
                        ("race x team", ["race_id", "team"]),
                        ("race x team x compound", ["race_id", "team", "compound"])]:
        m = y.groupby([st[k] for k in keys]).transform("mean")
        rows.append({"knowing only": label, "groups": st.groupby(keys).ngroups,
                     "share of variance explained": 1 - ((y - m) ** 2).mean() / y.var()})
    offset = laps.groupby(STINT_KEY)[C.TARGET].transform("median")
    return pd.DataFrame(rows).set_index("knowing only"), float(offset.var() / laps[C.TARGET].var())


def normality_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Shapiro-Wilk p, skew and excess kurtosis per column. Columns with < 5 values: discrete."""
    rows = []
    for c in cols or R.NUMERIC + [R.TARGET]:
        x = df[c].dropna()
        if x.nunique() < 5:
            rows.append({"feature": c, "n": len(x), "unique": x.nunique(), "verdict": "discrete"})
            continue
        rows.append({"feature": c, "n": len(x), "unique": x.nunique(), "skew": stats.skew(x),
                     "excess_kurtosis": stats.kurtosis(x), "shapiro_p": stats.shapiro(x)[1],
                     "verdict": "normal" if stats.shapiro(x)[1] > 0.05 else "not normal"})
    return pd.DataFrame(rows).set_index("feature")


def _group(name: str) -> str:
    """Map a preprocessed column back to its raw feature (one-hot and missing flags fold in)."""
    name = name.split("__", 1)[1].replace("missingindicator_", "")
    return next((c for c in R.CATEGORICAL if name.startswith(c + "_")), name)


def shap_ridge(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mean |SHAP| per raw feature for ridge_all on train and val, plus per-row train SHAP.

    Ridge is linear, so SHAP is exact (LinearExplainer): coefficient x (value - train mean),
    summed over the columns a raw feature expands into.
    """
    import shap

    model = R.ridge_all().fit(train, train[R.TARGET])
    prep, ridge = model[:-1], model[-1]
    names = [_group(n) for n in prep.get_feature_names_out()]
    Xtr = prep.transform(train)
    explainer = shap.LinearExplainer(ridge, Xtr)

    def per_feature(X):
        sv = pd.DataFrame(explainer.shap_values(X), columns=names)
        return sv.T.groupby(level=0).sum().T

    sv_train, sv_val = per_feature(Xtr), per_feature(prep.transform(val))
    summary = pd.DataFrame({"train": sv_train.abs().mean(), "val": sv_val.abs().mean()})
    summary["share_train"] = summary.train / summary.train.sum()
    summary = summary.sort_values("train", ascending=False)
    raw = train[[c for c in summary.index if c in train]].reset_index(drop=True)
    return summary, sv_train[summary.index], raw


def compound_guardrails(table: pd.DataFrame, practice: dict) -> pd.DataFrame:
    """Range MAE and bias per compound, rule vs practice model, in all three evaluations.

    bias = predicted range - true range: > 0 means the range is predicted too long, so the
    strategist would pit too late (the costly side).
    """
    from sklearn.base import clone

    from f1tyres.split import race_ordered_folds
    from f1tyres.stints import tyre_range

    train, val = (split_frames(table)[s] for s in ("train", "val"))
    first, second = (train[train.year == y] for y in C.TRAIN_YEARS)

    def scored(model, fit_on, score_on):
        d = score_on[["compound", R.TARGET]].copy()
        d["err"] = tyre_range(clone(model).fit(fit_on, fit_on[R.TARGET]).predict(score_on)) - tyre_range(d[R.TARGET])
        return d

    setups = {
        "CV inside 2023-24": lambda m: pd.concat(scored(m, train.iloc[a], train.iloc[b])
                                                 for a, b in race_ordered_folds(train)),
        "2023 -> 2024": lambda m: scored(m, first, second),
        "validation 2025": lambda m: scored(m, train, val),
    }
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for setup, run in setups.items():
            rule, prac = run(R.CompoundMedian()), run(R.ShrunkPractice(**practice))
            for comp in C.SLICKS:
                r, p = rule[rule.compound == comp].err, prac[prac.compound == comp].err
                rows.append({"evaluation": setup, "compound": comp, "rows": len(r),
                             "rule_mae": r.abs().mean(), "practice_mae": p.abs().mean(),
                             "rule_bias": r.mean(), "practice_bias": p.mean()})
    out = pd.DataFrame(rows)
    out["practice_better"] = out.practice_mae < out.rule_mae
    return out.set_index(["evaluation", "compound"])


def practice_shift(table: pd.DataFrame) -> pd.DataFrame:
    """Median practice wear, race wear and practice teams per season and compound (train + val)."""
    parts = split_frames(table)
    seen = pd.concat([parts["train"], parts["val"]])
    g = seen.groupby(["year", "compound"])
    out = pd.concat({"practice wear": g.practice_field_wear.median().unstack(),
                     "race wear": g[R.TARGET].median().unstack(),
                     "practice teams": g.practice_field_teams.median().unstack()}, axis=1)
    return out.reindex(columns=[(a, c) for a in ["practice wear", "race wear", "practice teams"] for c in C.SLICKS])


def tried_table(table: pd.DataFrame, practice: dict) -> pd.DataFrame:
    """Every version of the practice model we tried, scored the same four ways.

    CV inside 2023-24, 2023 -> 2024, validation 2025 r1-12, and the walk-forward over 2024 and
    2025 r1-12 (refit before every race). ``practice`` is the chosen model's k and reference.
    """
    def no_negative(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        bad = d.practice_field_wear < 0
        d.loc[bad, "practice_field_wear"], d.loc[bad, "practice_field_teams"] = np.nan, 0
        return d

    versions = [
        ("rule (compound median)", "the baseline", R.CompoundMedian(), table),
        ("practice vs last 6 races (chosen)", "the model", R.ShrunkPractice(**practice), table),
        ("practice vs fixed 2023-24 median", "first version", R.ShrunkPractice(practice["k"]), table),
        ("+ negative practice = missing", "drop wild practice runs", R.ShrunkPractice(**practice),
         no_negative(table)),
        ("+ b fitted on range MAE", "fix C", R.ShrunkPractice(**practice, fit_on="range"), table),
        ("+ range capped at 75% quantile", "fix B", R.ShrunkPractice(**practice, cap_q=0.75), table),
    ]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, why, model, data in versions:
            parts = split_frames(data)
            train, val = parts["train"], parts["val"]
            wf = R.walk_forward(data, {"m": model})
            rows.append({"version": name, "what": why,
                         "CV inside 2023-24": R.cv_range_mae(model, train),
                         "2023 -> 2024": R.season_cross_range_mae(model, train),
                         "validation 2025": range_mae(val[R.TARGET], model.fit(train, train[R.TARGET]).predict(val)),
                         "walk-forward (73 rows)": float((wf["m|range"] - wf.true_range).abs().mean())})
    return pd.DataFrame(rows).set_index("version")
