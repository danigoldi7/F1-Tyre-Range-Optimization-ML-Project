# The 2026 test for the in-race question: the plan, fixed before it is opened

Written and committed on 4.12, **before any code reads a 2026 race**. 2026 has been closed since
the proposal (26.11): new cars and a recalibrated C-range make it a hard test for any model fitted
on 2023–25. It is opened **once**; nothing is tuned, chosen or changed after.

## What is frozen

| | |
|---|---|
| **Primary model** | `shrunk_observed` from `InRace_Strategy.ipynb`: the rule moved toward the field's wear so far by laps seen, w = n / (n + 25). Chosen by the rule in `docs/inrace_plan.md` |
| **Baseline** | the rule: the compound's median `rest_slope` on the races before |
| **Secondary, named now** | the same model with an early reading of the field's wear ≤ 0 treated as *not measured yet* (falls back to the rule). Designed after seeing 2025, which is why it is secondary |
| **Not changed** | inputs, decision points (25 / 33 / 40 / 50%), the table's rules, the metrics |

## How it is scored

Walk-forward over every 2026 race: before each one, both models are refitted on every earlier
race (2023 – 2025 and earlier 2026 races); fitting means only the rule's medians.

## Metrics, in this order

1. **Range MAE (laps) at 33%**, the primary number: primary model vs rule, 90% CI of the
   difference (paired bootstrap over races). Then every other decision point.
2. **Seconds per re-plan** at each decision point, with the same CI.
3. **Guardrails:** range MAE and bias per compound.
4. The secondary model, scored the same way, reported after the primary.

## What counts as what

- **Better** if the mean is lower than the rule's; **confirmed** if the 90% CI of the difference
  is entirely below 0.
- If the rule wins, that is the result.
