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
