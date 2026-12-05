# Pit-stop prediction: the project card, fixed before any result

Written and committed on 4.12, before any model for this question is fitted (apart from the
20-minute feasibility check described below). Notebook: `PitPrediction.ipynb`. Code:
`src/f1tyres/pitpredict.py`.

## Why this question

Two wear questions failed on unseen data (`Checkpoint_2Dec.ipynb`: before the race;
`InRace_Strategy.ipynb`: during the race): wear measured from public lap times mixes in tyre
saving, fuel, track evolution and energy management, and nothing predicts it better than one
median per compound. An undercut-outcome check (192 cases in three seasons) found the gap decides
almost everything and no model beats the gap rule. **What teams do is recorded exactly:** when each
car pits. A feasibility check (train 2023–24, scored on 2025) beat a tyre-age baseline clearly
(PR-AUC 0.28 vs 0.18). **So 2025 has been seen; 2026 decides.**

## Project card

| | |
|---|---|
| **Decision** | On the pit wall, every lap: will a rival box soon? Cover the undercut (box first), wait for the overcut, or ignore |
| **User and action** | The strategist, at the end of every racing lap, for every rival |
| **Question** | **At the end of lap L, will this car make a pit stop on lap L+1, L+2 or L+3?** |
| **Unit** | one car × lap: every car running at the end of lap L, laps 2 to race distance − 4, in the dry races of the lap table |
| **Target** | `pit_next3`: 1 if the car's stint ends (in-lap) on lap L+1, L+2 or L+3, else 0 |
| **Inputs** | only what is known at the end of lap L: the car's compound, tyre age, stops so far, whether it has used two compounds, laps left, position, gaps to the cars ahead and behind, its recent lap-time trend; the field's stops so far and in the last 3 laps, whether the car directly ahead or behind pitted in the last 2 laps; whether a safety car or VSC is out; the circuit's typical pit-lane time from earlier races |
| **Split** | by time, whole races: **train 2023–24**, **validation 2025** (seen in the feasibility check: read, not decisive), **test 2026** (locked, opened once) |
| **Baseline** | the tyre-life rule: P(pit in 3 laps \| compound, tyre age in 3-lap bands), from the training races |

## Metrics

| Level | Metric |
|---|---|
| ML (primary) | **PR-AUC** (average precision): stops are ≈9% of rows, so it measures how well real stops are ranked first |
| ML (also) | ROC-AUC, Brier score (are the probabilities right?), log loss |
| Decision | **alerts**: with the alert threshold set on the training races so that half the alerts are right (precision 0.5), the share of real stops that get an alert beforehand (recall) |
| Guardrail | no compound on which PR-AUC is below the baseline's, in CV and from 2023 to 2024 |

**Success criterion:** PR-AUC **≥ 15% above the baseline** in CV inside 2023–24, **and on the 2026
test with the 90% CI of the difference above 0** (paired bootstrap over races). Brier score not
worse than the baseline's on 2026.

## Models and selection

The baseline; logistic regression; random forest; LightGBM; all on the same inputs, lightly tuned
by CV inside 2023–24. **Selection: the highest CV PR-AUC among the models that pass the guardrail.**
Validation 2025 is read, never used to choose. The chosen model is then frozen and scored once on
2026, by walk-forward-free static fit on 2023–2025 (the pit decisions of a season don't need
refitting race by race to be predicted; a static fit is the conservative choice).

## Rules against leakage

- Inputs use laps ≤ L of this race and earlier races; the target uses laps L+1 .. L+3. A test
  checks it.
- No input may use when a rival will pit, only when they already did.
- 2026 is not read until the selection is done and the code that opens it is committed.
