"""The decision metric: what a wear prediction costs once it becomes a stop plan.

For each race the strategist picks the number of stops, the compounds (at least two different
ones, as the sporting rules require) and the stint lengths that lose the least time. We score a
model by its **regret**: the true time lost by the plan chosen from its PREDICTED wear rates,
minus the time lost by the best plan chosen from the TRUE wear rates. 0 = a perfect plan.

    time lost in a stint of n laps at wear rate s:  s * n^2 / 2     (the tyre-range model)
    time lost by a plan:                            sum over stints + PIT_LOSS_S per stop

With the stint lengths that minimise the total (n_i proportional to 1 / s_i), a set of stints
costs N^2 / (2 * sum 1/s_i) + PIT_LOSS_S * stops, so a plan is just a multiset of compounds.

Simplifications, fixed before any result: only wear and pit stops count (no compound pace
difference, safety cars, traffic or fuel); wear rates below MIN_SLOPE are treated as MIN_SLOPE
(a tyre does not get faster with age); a race can only use compounds with a measured wear rate.

    uv run python -m f1tyres.strategy
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres.stints import PIT_LOSS_S

MAX_STOPS = 3
MIN_SLOPE = 0.001        # s/lap per lap of age: "almost no wear"; avoids dividing by zero


def plans(compounds: list[str]) -> list[tuple[str, ...]]:
    """Every allowed plan: 2 to MAX_STOPS + 1 stints, at least two different compounds."""
    out = []
    for stints in range(2, MAX_STOPS + 2):
        out += [p for p in combinations_with_replacement(sorted(compounds), stints) if len(set(p)) >= 2]
    return out


def stint_laps(plan: tuple[str, ...], slopes: dict, race_laps: float) -> np.ndarray:
    """The stint lengths that minimise wear loss for these slopes: n_i proportional to 1/s_i."""
    inv = np.array([1 / max(slopes[c], MIN_SLOPE) for c in plan])
    return race_laps * inv / inv.sum()


def plan_cost(plan: tuple[str, ...], laps: np.ndarray, slopes: dict) -> float:
    """True time lost (s) by running ``plan`` with stint lengths ``laps`` at wear rates ``slopes``."""
    s = np.array([max(slopes[c], MIN_SLOPE) for c in plan])
    return float((s * laps**2 / 2).sum() + PIT_LOSS_S * (len(plan) - 1))


def best_plan(slopes: dict, race_laps: float) -> tuple[tuple[str, ...], np.ndarray, float]:
    """The plan, stint lengths and time lost that are best for these wear rates."""
    best = None
    for p in plans(list(slopes)):
        laps = stint_laps(p, slopes, race_laps)
        cost = plan_cost(p, laps, slopes)
        if best is None or cost < best[2]:
            best = (p, laps, cost)
    return best


def regret(pred: dict, true: dict, race_laps: float) -> dict:
    """Seconds lost by planning on ``pred`` instead of ``true``, and the two plans."""
    p_plan, p_laps, _ = best_plan(pred, race_laps)
    t_plan, _, t_cost = best_plan(true, race_laps)
    lost = plan_cost(p_plan, p_laps, true) - t_cost
    return {"regret_s": lost, "plan": "-".join(c[0] for c in p_plan), "best_plan": "-".join(c[0] for c in t_plan),
            "stops": len(p_plan) - 1, "best_stops": len(t_plan) - 1, "same_plan": p_plan == t_plan}


def score(rows: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Regret per race and model, from rows with race_id, compound, race_laps, the true slope
    (``R.TARGET``) and each model's predicted slope (``{model}|slope``)."""
    out = []
    for race, g in rows.groupby("race_id", sort=False):
        if g.compound.nunique() < 2:
            continue
        true = dict(zip(g.compound, g[R.TARGET]))
        for m in models:
            r = regret(dict(zip(g.compound, g[f"{m}|slope"])), true, float(g.race_laps.iloc[0]))
            out.append({"race_id": race, "year": int(g.year.iloc[0]), "model": m, **r})
    return pd.DataFrame(out)


def summary(reg: pd.DataFrame, base: str = "compound_median", n_boot: int = 5000) -> pd.DataFrame:
    """Mean and median regret per model, how often the plan is the best one, and the paired
    90% CI of the difference to ``base`` (resampling races)."""
    wide = reg.pivot(index="race_id", columns="model", values="regret_s")
    rng = np.random.default_rng(C.SEED)
    draws = rng.integers(0, len(wide), (n_boot, len(wide)))
    rows = []
    for m in wide:
        g = reg[reg.model == m]
        row = {"model": m, "races": len(g), "mean_regret_s": g.regret_s.mean(), "median_regret_s": g.regret_s.median(),
               "same_plan_as_best": g.same_plan.mean(), "same_stops_as_best": (g.stops == g.best_stops).mean()}
        if m != base:
            d = (wide[m] - wide[base]).to_numpy()
            boot = d[draws].mean(1)
            row.update({"vs_rule_s": d.mean(), "ci_lo": np.quantile(boot, 0.05), "ci_hi": np.quantile(boot, 0.95)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def run(table: pd.DataFrame, models: dict) -> dict:
    """The walk-forward predictions turned into plans, scored per race."""
    wf = R.walk_forward(table, models)
    wf = wf.merge(table[["race_id", "compound", "race_laps"]], on=["race_id", "compound"])
    reg = score(wf, list(models))
    return {"wf": wf, "regret": reg, "summary": summary(reg),
            "by_year": {y: summary(g) for y, g in reg.groupby("year")}}


def main() -> None:
    import warnings

    from f1tyres.split import split_frames

    warnings.filterwarnings("ignore")
    laps = pd.read_parquet(C.MODEL_TABLE)
    table = R.build_table(laps)
    practice, _ = R.pick_reference(split_frames(table)["train"])
    out = run(table, {"compound_median": R.CompoundMedian(), "shrunk_practice": R.ShrunkPractice(**practice)})
    print(out["summary"].round(2).to_string())
    for y, s in out["by_year"].items():
        print(f"\n{y}:\n{s.round(2).to_string()}")


if __name__ == "__main__":
    main()
