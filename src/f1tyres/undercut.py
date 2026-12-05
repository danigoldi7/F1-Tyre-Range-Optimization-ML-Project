"""The undercut check: when a car pits first from close behind, does it come out ahead?

A side question between the wear notebooks and PitPrediction.ipynb. Fixed before its result:

    case      at the end of lap L-1 car A is directly behind car B within GAP_MAX s; A pits at the
              end of lap L; B pits 1 .. RESPONSE_MAX laps later; no safety car / VSC from L-1 to
              B's stop + SETTLE
    outcome   A ahead of B at the end of lap (B's stop + SETTLE)
    inputs    known at lap L-1 only: gap, both tyre ages and compounds, A's next compound, laps left,
              pace difference over 3 laps, B's lap-time trend, the circuit's pit-lane time from
              earlier races (NOT how long B waits: that is in the future)
    split     train 2023-24, test 2025; 2026 not used
    baseline  the gap rule: undercut if gap <= g, g fitted on train

    uv run python -m f1tyres.undercut
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1tyres import config as C
from f1tyres.pitpredict import load_inputs, pit_loss_before

GAP_MAX, RESPONSE_MAX, SETTLE = 3.0, 5, 2
NUMERIC = ["gap", "age_a", "age_b", "age_diff", "laps_left", "pace_a_minus_b", "b_trend", "pit_loss"]
COMPOUNDS = ["comp_a", "comp_b", "new_comp_a"]


def build_cases(raw: dict, years=(2023, 2024, 2025)) -> pd.DataFrame:
    rows = []
    for r in raw["races"][raw["races"].year.isin(years)].itertuples():
        laps = raw["laps"][raw["laps"].session_key == r.session_key].copy()
        if laps.empty:
            continue
        laps["t0"] = pd.to_datetime(laps.date_start, utc=True, format="ISO8601")
        laps = laps.sort_values(["driver_number", "lap_number"])
        laps["t_end"] = laps.groupby("driver_number").t0.shift(-1)
        laps["t_end"] = laps.t_end.fillna(laps.t0 + pd.to_timedelta(laps.lap_duration, unit="s"))
        T = laps.pivot_table(index="lap_number", columns="driver_number", values="t_end", aggfunc="first")
        dur = laps.pivot_table(index="lap_number", columns="driver_number", values="lap_duration", aggfunc="first")
        st = raw["stints"][(raw["stints"].session_key == r.session_key) & raw["stints"].compound.isin(C.SLICKS)]
        st = st.dropna(subset=["lap_start", "lap_end"])
        last = st.groupby("driver_number").stint_number.transform("max")
        pits = st[st.stint_number < last]
        neutral = set(raw["neutral"][raw["neutral"].session_key == r.session_key].lap_number.astype(int))
        pit_loss = pit_loss_before(raw["pit_hist"], r.circuit, r.race_date)
        for a in pits.itertuples():
            L = int(a.lap_end)
            if L < 3 or L - 1 not in T.index:
                continue
            order = T.loc[L - 1].dropna().sort_values()
            if a.driver_number not in order.index:
                continue
            i = list(order.index).index(a.driver_number)
            if i == 0:
                continue
            b = order.index[i - 1]
            gap = (order[a.driver_number] - order[b]).total_seconds()
            b_stops = pits[(pits.driver_number == b) & (pits.lap_end > L) & (pits.lap_end <= L + RESPONSE_MAX)]
            if not 0 < gap <= GAP_MAX or b_stops.empty or ((pits.driver_number == b) & (pits.lap_end == L)).any():
                continue
            end = int(b_stops.lap_end.min()) + SETTLE
            if end not in T.index or pd.isna(T.loc[end, a.driver_number]) or pd.isna(T.loc[end, b]):
                continue
            if any(lap in neutral for lap in range(L - 1, end + 1)):
                continue
            b_stint = st[(st.driver_number == b) & (st.lap_start <= L - 1) & (st.lap_end >= L - 1)]
            a_next = st[(st.driver_number == a.driver_number) & (st.stint_number == a.stint_number + 1)]
            if b_stint.empty or a_next.empty:
                continue
            bs = b_stint.iloc[0]
            pa, pb = dur.loc[max(2, L - 3):L - 1, a.driver_number].dropna(), dur.loc[max(2, L - 3):L - 1, b].dropna()
            bt = dur.loc[max(2, L - 5):L - 1, b].dropna()
            rows.append({"race_id": r.race_id, "year": r.year, "lap": L, "gap": gap,
                         "age_a": a.tyre_age_at_start + (L - 1 - a.lap_start) + 1,
                         "age_b": bs.tyre_age_at_start + (L - 1 - bs.lap_start) + 1,
                         "comp_a": a.compound, "comp_b": bs.compound, "new_comp_a": a_next.iloc[0].compound,
                         "laps_left": r.race_laps - L,
                         "pace_a_minus_b": pa.mean() - pb.mean() if len(pa) and len(pb) else np.nan,
                         "b_trend": np.polyfit(np.arange(len(bt)), bt.to_numpy(), 1)[0] if len(bt) >= 3 else np.nan,
                         "pit_loss": pit_loss,
                         "success": int(T.loc[end, a.driver_number] < T.loc[end, b])})
    d = pd.DataFrame(rows)
    d["age_diff"] = d.age_b - d.age_a
    return d


def _X(df: pd.DataFrame, med: pd.Series, columns=None) -> pd.DataFrame:
    X = pd.get_dummies(df[NUMERIC + COMPOUNDS], columns=COMPOUNDS, dtype=float)
    X[NUMERIC] = X[NUMERIC].fillna(med)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def evaluate(cases: pd.DataFrame) -> dict:
    tr, te = cases[cases.year <= 2024], cases[cases.year == 2025]
    gaps = np.arange(0.2, GAP_MAX + 0.01, 0.1)
    best = float(max(gaps, key=lambda g: accuracy_score(tr.success, (tr.gap <= g).astype(int))))
    med = tr[NUMERIC].median()
    Xtr = _X(tr, med)
    Xte = _X(te, med, Xtr.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xtr, tr.success)
        gap_only = LogisticRegression().fit(tr[["gap"]], tr.success)
    p_logit, p_gap = logit.predict_proba(Xte)[:, 1], gap_only.predict_proba(te[["gap"]])[:, 1]
    rows = []
    for name, p, hard in [("gap rule", p_gap, (te.gap <= best).astype(int)),
                          ("logistic, all inputs", p_logit, (p_logit >= 0.5).astype(int))]:
        rows.append({"model": name, "accuracy": accuracy_score(te.success, hard),
                     "roc_auc": roc_auc_score(te.success, p), "brier": brier_score_loss(te.success, p)})
    bands = cases.groupby(pd.cut(cases.gap, [0, 1, 1.5, 2, GAP_MAX])).success.agg(["mean", "size"])
    return {"cases": cases, "gap_threshold": best, "bands": bands,
            "summary": pd.DataFrame(rows).set_index("model"), "n_train": len(tr), "n_test": len(te)}


def main() -> None:
    out = evaluate(build_cases(load_inputs()))
    print(out["bands"].round(2))
    print(f"gap rule threshold {out['gap_threshold']:.1f} s; {out['n_train']} train cases, {out['n_test']} test cases")
    print(out["summary"].round(3))


if __name__ == "__main__":
    main()
