"""Error analysis: slice validation errors by a column and compare models.

A slice table answers "where does the model miss, and in which direction?". Bias is
prediction minus actual: negative means the model is too optimistic (it predicts
less time lost than really happened).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1tyres import config as C

# Tyre-age bands for slicing. The pit decision lives in the older bands.
AGE_BINS = [0, 5, 10, 15, 20, 30, 80]
AGE_LABELS = ["1-5", "6-10", "11-15", "16-20", "21-30", "31+"]


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(age_band=pd.cut(df.tyre_age, AGE_BINS, labels=AGE_LABELS))


def slice_table(df: pd.DataFrame, preds: dict[str, np.ndarray], by: str) -> pd.DataFrame:
    """Laps, mean actual loss, and per-model MAE and bias for each value of ``by``."""
    d = df.copy()
    agg = {"laps": (C.TARGET, "size"), "actual_loss": (C.TARGET, "mean")}
    for name, pred in preds.items():
        d[f"err_{name}"] = np.abs(d[C.TARGET] - pred)
        d[f"bias_{name}"] = pred - d[C.TARGET]
        agg[f"mae_{name}"] = (f"err_{name}", "mean")
        agg[f"bias_{name}"] = (f"bias_{name}", "mean")
    return d.groupby(by, observed=True).agg(**agg)


def stint_metrics(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    stint_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Score lap predictions per stint: wear rate and total time lost, not just lap by lap.

    ``preds`` are aligned with the rows of ``df`` (as from ``model.predict(df[C.FEATURES])``).
    Per model:

    - ``lap_mae``: the usual per-lap MAE (s/lap).
    - ``rate_mae``: error in the stint's wear rate (s per lap of tyre age). Actual and
      predicted rates are both Theil-Sen fits on tyre age (``stints.wear_slope``), so a few
      wild laps can't set them. Only stints with a measurable rate count: the same rule as
      the stint-level target in ``stints.py`` (>= MIN_LAPS laps over >= MIN_AGE_SPAN laps of age).
    - ``stint_total_mae_s``: error in the total time the stint lost to wear (s per stint).
      Long stints weigh more, as they cost more time.
    - ``stint_lap_mae_s``: the same total error divided by the stint's laps (s/lap), so
      every stint weighs the same.
    """
    from f1tyres.stints import MIN_AGE_SPAN, MIN_LAPS, STINT_KEY, wear_slope

    keys = list(stint_keys or STINT_KEY)
    d = df[keys + ["tyre_age", C.TARGET]].copy()
    rows = []
    for name, pred in preds.items():
        d["predicted"] = np.asarray(pred, float)
        g = d.groupby(keys, sort=False)
        total_err = (g[C.TARGET].sum() - g["predicted"].sum()).abs()
        laps = g.size()
        span = g.tyre_age.max() - g.tyre_age.min()
        rate_err = [abs(wear_slope(s.tyre_age, s[C.TARGET]) - wear_slope(s.tyre_age, s["predicted"]))
                    for key, s in g if laps[key] >= MIN_LAPS and span[key] >= MIN_AGE_SPAN]
        rows.append({
            "model": name,
            "lap_mae": float((d[C.TARGET] - d["predicted"]).abs().mean()),
            "rate_mae": float(np.mean(rate_err)) if rate_err else np.nan,
            "stint_total_mae_s": float(total_err.mean()),
            "stint_lap_mae_s": float((total_err / laps).mean()),
            "stints": len(laps),
            "stints_with_rate": len(rate_err),
        })
    return pd.DataFrame(rows).set_index("model")
