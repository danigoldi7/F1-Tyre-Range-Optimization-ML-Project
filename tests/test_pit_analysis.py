"""Circuit clusters learn from training rows only; phantom stops are stint changes with no tyre change."""

import numpy as np
import pandas as pd

from f1tyres.pit_analysis import NEW, CircuitClusterer, phantom_stops
from f1tyres.pitpredict import TARGET


def _rows(circuits, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k, circ in enumerate(circuits):
        stops = 1 + k % 3                                   # three kinds of track
        for d in range(10):
            for lap in range(2, 50):
                out.append({"race_id": f"r{k}", "circuit": circ, "driver_number": d, "lap": lap, "race_laps": 53,
                            "stops_so_far": min(stops, lap // (50 // (stops + 1))), "pit_loss": 20 + stops,
                            "neutral_now": int(rng.random() < 0.05 * stops),
                            "compound": "HARD" if stops == 1 else "MEDIUM", TARGET: 0})
    return pd.DataFrame(out)


def test_clusterer_sees_training_circuits_only():
    train = _rows([f"c{i}" for i in range(9)])
    cl = CircuitClusterer().fit(train)
    assert set(cl.map_) == set(train.circuit)
    later = _rows(["c0", "brand_new"], seed=1)
    labels = cl.transform(later).groupby("circuit").circuit_cluster.first()
    assert labels["brand_new"] == NEW and labels["c0"] != NEW


def test_clusterer_is_deterministic():
    train = _rows([f"c{i}" for i in range(9)])
    assert CircuitClusterer().fit(train).map_ == CircuitClusterer().fit(train).map_


def test_phantom_stop_is_same_compound_with_age_carrying_on():
    stints = pd.DataFrame([
        # car 1: a real stop on lap 20 (MEDIUM -> HARD, new tyres), then a phantom on lap 35 (HARD age carries on)
        {"session_key": 1, "driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 20, "compound": "MEDIUM", "tyre_age_at_start": 0},
        {"session_key": 1, "driver_number": 1, "stint_number": 2, "lap_start": 21, "lap_end": 35, "compound": "HARD", "tyre_age_at_start": 0},
        {"session_key": 1, "driver_number": 1, "stint_number": 3, "lap_start": 36, "lap_end": 50, "compound": "HARD", "tyre_age_at_start": 15},
        # car 2: two HARD stints, but the second on new tyres: a real stop
        {"session_key": 1, "driver_number": 2, "stint_number": 1, "lap_start": 1, "lap_end": 25, "compound": "HARD", "tyre_age_at_start": 0},
        {"session_key": 1, "driver_number": 2, "stint_number": 2, "lap_start": 26, "lap_end": 50, "compound": "HARD", "tyre_age_at_start": 0},
    ])
    raw = {"stints": stints, "races": pd.DataFrame({"session_key": [1], "race_id": ["r"]})}
    ph = phantom_stops(raw)
    assert ph[["driver_number", "pit_lap"]].values.tolist() == [[1, 35]]
