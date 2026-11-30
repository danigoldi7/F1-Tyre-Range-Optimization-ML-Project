"""Race-ordered CV folds and the locked test races.

The split mimics use: a strategist forecasts *future* races, and every lap of one
race shares its conditions (track, temperature, rubber), so laps are never shuffled
across races. Whole races go to one side, in date order.

    train       2023-2024
    validation  2025 rounds 1-12
    test        2025 rounds 13-24   (locked; opened once, at the end)
    stress      2026                (new cars and C-range; reported separately)
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from f1tyres import config as C


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Label every row train / val / test / stress from its race's year and round."""
    split = np.select(
        [
            df.year.isin(C.TRAIN_YEARS),
            (df.year == C.VAL_YEAR) & (df["round"] <= C.VAL_LAST_ROUND),
            (df.year == C.VAL_YEAR) & (df["round"] > C.VAL_LAST_ROUND),
            df.year == C.STRESS_YEAR,
        ],
        ["train", "val", "test", "stress"],
        default="unused",
    )
    return pd.Series(split, index=df.index, name="split")


def split_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / val / test / stress frames. Keep the test frame closed until the end."""
    s = assign_split(df)
    return {name: df[s == name] for name in ["train", "val", "test", "stress"]}


def race_ordered_folds(
    df: pd.DataFrame, n_folds: int = 4, min_train_races: int = 20
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV over whole races, in date order (for tuning inside train).

    Fold k trains on every race before block k and validates on block k, so a fold
    never sees a race from its own future. Yields positional indices, like sklearn.
    """
    order = df.groupby("race_id").race_date.first().sort_values().index.to_numpy()
    if len(order) <= min_train_races:
        raise ValueError(f"need more than {min_train_races} races, got {len(order)}")
    blocks = np.array_split(order[min_train_races:], n_folds)
    race = df.race_id.to_numpy()
    for k, block in enumerate(blocks):
        train_races = np.concatenate([order[:min_train_races], *blocks[:k]])
        yield np.flatnonzero(np.isin(race, train_races)), np.flatnonzero(np.isin(race, block))
