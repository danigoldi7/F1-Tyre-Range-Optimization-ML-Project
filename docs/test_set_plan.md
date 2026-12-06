# The locked test set: the plan, fixed before it is opened

Written and committed on 4.12, **before any code reads a test race's target**. The test set
(2025 rounds 13–24, 25 race × compound rows, 11 races) has been locked since the proposal
(26.11). It is opened **once**; nothing is tuned, chosen or changed after.

## What is frozen

| | |
|---|---|
| **The model** | the practice model (`shrunk_practice`): the compound's median wear + b × (this weekend's practice − the median of the last 6 races), clipped to its 5–95% range and weighted by teams / (teams + 1). Settings as chosen by CV inside 2023–24: `k = 1`, `reference = practice_ref_w6`, least-squares b, no cap |
| **The baseline** | the rule (`compound_median`): the compound's median wear rate |
| **Not changed** | no new features, no fallback, no exclusions. Every test race is scored, including any rule-forced race |

## How it is scored

**Primary: walk-forward**, as the strategist would use it and as in section 8. Before each test
race, both models are refitted on every earlier race (2023, 2024, all of 2025 before it,
including earlier test races), then predict it. Fitting means only what the model already
does on new data (the compound medians, b); the settings above stay fixed.

**Secondary: static.** Both fitted once on 2023 – 2025 round 12, then predicting all test races.

## Metrics, in this order

1. **Range MAE (laps)**, the ML metric: the model vs the rule, with a 90% CI of the
   difference (paired bootstrap over races).
2. **Stop-plan regret (seconds per race)**, the decision metric of section 11: mean and
   median, how often the number of stops is right, 90% CI of the difference.
3. **Guardrails:** range MAE and bias per compound.

The other seven models are scored the same way **for information only**: the claim is the
practice model vs the rule, chosen before the test set was opened.

## What counts as what

- **The model is better** on a metric if its mean is lower than the rule's. **Confirmed** if
  the 90% CI of the difference is entirely below 0.
- With 25 rows and 11 races, an inconclusive result is likely. It is reported as it is.
- If the rule wins, that is the result.
