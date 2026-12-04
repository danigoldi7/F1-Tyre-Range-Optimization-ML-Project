"""Open the locked test set (2025 rounds 13-24) once, exactly as docs/test_set_plan.md says.

    frozen     the practice model (k = 1, reference = practice_ref_w6) vs the rule
    primary    walk-forward: refit before every test race on every earlier race
    secondary  static: fit once on 2023 - 2025 round 12
    metrics    range MAE (laps) with a 90% CI, stop-plan regret (s per race), per compound

    uv run python -m f1tyres.final_test
"""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.base import clone

from f1tyres import config as C
from f1tyres import race_compound as R
from f1tyres import strategy as St
from f1tyres.split import split_frames
from f1tyres.stints import range_mae, tyre_range

FROZEN = {"k": 1.0, "reference": "practice_ref_w6"}    # docs/test_set_plan.md
PRIMARY = ("shrunk_practice", "compound_median")


def models(table: pd.DataFrame) -> dict:
    """The frozen model, the rule, and the other seven (settings as in section 5, for information)."""
    train = split_frames(table)["train"]
    chosen, _ = R.pick_reference(train)
    assert chosen == FROZEN, f"the CV choice on train changed: {chosen} != {FROZEN}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned, _ = R.tune(train)
    return R.ladder(FROZEN, tuned)


def walk_forward_test(table: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Before each test race, refit on every earlier race (train, validation, earlier test races)."""
    parts = split_frames(table)
    seen = pd.concat([parts["train"], parts["val"], parts["test"]]).sort_values("race_date")
    test = parts["test"]
    order = test.groupby("race_id").race_date.first().sort_values()
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for race, date in order.items():
            before, now = seen[seen.race_date < date], seen[seen.race_id == race]
            row = now[["race_id", "year", "compound", "race_laps", R.TARGET]].assign(true_range=tyre_range(now[R.TARGET]))
            for name, model in models.items():
                p = clone(model).fit(before, before[R.TARGET]).predict(now)
                row[f"{name}|slope"], row[f"{name}|range"] = p, tyre_range(p)
            out.append(row)
    return pd.concat(out, ignore_index=True)


def static_test(table: pd.DataFrame, models: dict) -> pd.DataFrame:
    parts = split_frames(table)
    fit_on, test = pd.concat([parts["train"], parts["val"]]), parts["test"]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, model in models.items():
            p = clone(model).fit(fit_on, fit_on[R.TARGET]).predict(test)
            rows.append({"model": name, "range_mae_laps": range_mae(test[R.TARGET], p),
                         "range_bias_laps": float((tyre_range(p) - tyre_range(test[R.TARGET])).mean())})
    return pd.DataFrame(rows).set_index("model")


def run(table: pd.DataFrame) -> dict:
    ms = models(table)
    wf = walk_forward_test(table, ms)
    names = list(ms)
    rng = R.walk_forward_summary(wf, names)
    ci = {m: R.paired_bootstrap(wf, m, "compound_median") for m in names if m != "compound_median"}
    reg = St.score(wf, names)
    return {"wf": wf, "range": rng, "range_ci": ci, "regret": reg, "regret_summary": St.summary(reg),
            "static": static_test(table, ms), "rows": len(wf), "races": wf.race_id.nunique()}


def main() -> None:
    table = R.build_table(pd.read_parquet(C.MODEL_TABLE))
    out = run(table)
    m, b = PRIMARY
    r = out["range"].set_index(["slice", "model"])
    ci = out["range_ci"][m]
    print(f"TEST SET: {out['rows']} rows, {out['races']} races (2025 rounds 13-24)")
    print(f"1. Range MAE, walk-forward: model {r.loc[('all', m), 'range_mae_laps']:.2f} vs rule "
          f"{r.loc[('all', b), 'range_mae_laps']:.2f} laps; difference {ci['diff_laps']:+.2f} "
          f"(90% CI {ci['lo']:+.2f} .. {ci['hi']:+.2f})")
    s = out["regret_summary"]
    print(f"2. Stop-plan regret: model {s.loc[m, 'mean_regret_s']:.2f} vs rule {s.loc[b, 'mean_regret_s']:.2f} s/race "
          f"(median {s.loc[m, 'median_regret_s']:.2f} vs {s.loc[b, 'median_regret_s']:.2f}); difference "
          f"{s.loc[m, 'vs_rule_s']:+.2f} (90% CI {s.loc[m, 'ci_lo']:+.2f} .. {s.loc[m, 'ci_hi']:+.2f})")
    print("3. Per compound:")
    print(out["range"][out["range"].model.isin(PRIMARY) & out["range"].slice.isin(C.SLICKS)]
          .pivot(index="slice", columns="model", values=["range_mae_laps", "range_bias_laps"]).round(2))
    print("\nSecondary, static:\n", out["static"].loc[list(PRIMARY)].round(2))


if __name__ == "__main__":
    main()


def practice_signal_by_split(table: pd.DataFrame) -> pd.DataFrame:
    """Within-compound correlation of practice (against the last 6 races) with race wear, per
    split: does the signal the model relies on still hold in the test races?"""
    rows = []
    for name, d in split_frames(table).items():
        if name == "stress":
            continue                                   # 2026 stays closed
        d = d.dropna(subset=["practice_vs_ref"])
        dy = d[R.TARGET] - d.groupby("compound")[R.TARGET].transform("median")
        rows.append({"split": name, "rows": len(d), "practice_vs_race_wear_r": d.practice_vs_ref.corr(dy),
                     "median_wear_HARD": d.loc[d.compound == "HARD", R.TARGET].median(),
                     "median_wear_MEDIUM": d.loc[d.compound == "MEDIUM", R.TARGET].median(),
                     "median_wear_SOFT": d.loc[d.compound == "SOFT", R.TARGET].median(),
                     "share_at_60_lap_cap": (tyre_range(d[R.TARGET]) >= 60).mean()})
    return pd.DataFrame(rows).set_index("split")
