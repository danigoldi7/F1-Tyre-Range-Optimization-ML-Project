"""Checks on the stop-plan decision metric."""

import numpy as np

from f1tyres.strategy import best_plan, plan_cost, plans, regret, stint_laps


def test_every_plan_uses_two_compounds_and_at_most_three_stops():
    ps = plans(["SOFT", "MEDIUM", "HARD"])
    assert all(len(set(p)) >= 2 for p in ps)
    assert max(len(p) for p in ps) == 4 and min(len(p) for p in ps) == 2


def test_stint_lengths_are_optimal_against_a_brute_force_search():
    slopes = {"MEDIUM": 0.06, "HARD": 0.03}
    laps = stint_laps(("HARD", "MEDIUM"), slopes, 60)
    best = min(plan_cost(("HARD", "MEDIUM"), np.array([n, 60 - n], float), slopes) for n in np.arange(1, 60, 0.01))
    assert plan_cost(("HARD", "MEDIUM"), laps, slopes) <= best + 1e-6
    assert abs(laps[0] - 40) < 1e-9                      # 1/0.03 : 1/0.06 = 2 : 1


def test_a_perfect_prediction_has_no_regret_and_a_wrong_one_costs_time():
    true = {"SOFT": 0.12, "MEDIUM": 0.07, "HARD": 0.04}
    assert regret(true, true, 57)["regret_s"] == 0
    wrong = {"SOFT": 0.02, "MEDIUM": 0.07, "HARD": 0.04}  # thinks the soft barely wears
    r = regret(wrong, true, 57)
    assert r["regret_s"] > 0 and "S" in r["plan"]


def test_high_wear_needs_more_stops():
    low = best_plan({"MEDIUM": 0.02, "HARD": 0.015}, 57)
    high = best_plan({"MEDIUM": 0.25, "HARD": 0.2}, 57)
    assert len(high[0]) > len(low[0])
