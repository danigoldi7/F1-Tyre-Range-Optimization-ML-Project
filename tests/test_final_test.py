"""The test-set walk-forward must never fit on the race it predicts, or on any later race."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from f1tyres.final_test import walk_forward_test


class OnlyThePast(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.last_seen_ = X.race_date.max()
        return self

    def predict(self, X):
        assert self.last_seen_ < X.race_date.min(), "fitted on the race it predicts, or later"
        return np.full(len(X), 0.05)


def test_test_walk_forward_only_fits_on_earlier_races():
    rows = []
    for year in (2023, 2024, 2025):
        for rnd in range(1, 25):
            date = pd.Timestamp(f"{year}-03-01") + pd.Timedelta(days=10 * rnd)
            for comp in ("MEDIUM", "HARD"):
                rows.append({"race_id": f"{year}-{rnd:02d}", "year": year, "round": rnd, "race_date": date,
                             "compound": comp, "race_laps": 57.0, "field_slope": 0.05})
    out = walk_forward_test(pd.DataFrame(rows), {"m": OnlyThePast()})
    assert set(out.race_id) == {f"2025-{r:02d}" for r in range(13, 25)}   # exactly the test races
