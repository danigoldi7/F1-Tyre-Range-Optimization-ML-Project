# In-race question: the project card, fixed before any result

Written and committed on 4.12, before any in-race model is fitted or scored. Notebook:
`InRace_Strategy.ipynb`. Code: `src/f1tyres/inrace.py`.

## Why a new question

The pre-race question ("how fast will each compound wear at the next race?") is answered in
`Checkpoint_2Dec.ipynb`: on the locked test set no model beats the median rule. What did work is
the measurement: one wear rate per race and compound is reliable (r = 0.85 between halves of the
field). The race itself explains most of the variance, and during the race the other cars
measure it. A quick check on 2023 – 2025 r12 (no test races, no 2026) showed the field's wear so far
predicts the race's wear far better than the rule by 40% of the race. That check overlapped
its inputs with its target; this card removes the overlap.

## Project card

| | |
|---|---|
| **Decision** | During the race, re-plan the rest of it: keep or change the stop plan (one more stop or two), which compound to fit next, when to open the pit window |
| **User and action** | The strategist on the pit wall, at a **decision point**: after 25%, 33%, 40% or 50% of the race distance |
| **Question** | At this point, **how fast will each compound wear for the rest of today's race?** |
| **Unit** | one race × compound × decision point, where the rest of the race has ≥ 3 measurable stint segments on that compound |
| **Target** | `rest_slope`: seconds lost per lap of tyre age on that compound **on laps after the decision lap only**, pooled over the field with a free offset per stint (the race × compound method). No lap used as an input is in the target |
| **Inputs** | only what is known at the decision lap: the field's laps on this compound so far (their pooled wear rate, laps and stints observed), the field's wear on the other compounds so far, the measured track temperature so far, the decision point, and the pre-race features (compound, C-grade, circuit type, practice against the last 6 races, circuit history) |
| **Split** | by time, whole races: **train 2023–24**, **validation 2025** (all rounds), **test 2026** (locked, opened once with a plan committed beforehand) |
| **Baseline** | the rule: the compound's median `rest_slope` on the training races (what the pre-race plan assumes) |

## Success metrics

| Level | Metric |
|---|---|
| ML | range MAE (laps), per decision point and overall; skill against the rule |
| Decision | seconds lost by re-planning the rest of the race on the predicted wear instead of the true wear (pit at the decision lap, then 0–2 more stops, any measured compound) |
| Guardrails | no compound worse than the rule; no systematic bias toward too-long ranges |

**Success criterion: at the 33% decision point, beat the rule by ≥ 10% in range MAE both in CV
inside 2023–24 and in the walk-forward over 2024–2025, with no compound worse than the rule.**
Reported alongside: every other decision point, the decision metric, validation 2025.

## Models and selection

Rule; the field's wear so far (falls back to the rule); the rule shrunk toward the field's wear
so far by laps observed (`n / (n + k)`, k by CV); ridge, Huber, random forest and LightGBM on all
inputs, lightly tuned by CV inside 2023–24. **Selection: the lowest CV range MAE among the models
with no compound worse than the rule in CV and from 2023 to 2024.** Validation and the
walk-forward are read, never used to choose.

## Rules against leakage

- Inputs use laps with `lap_number ≤ decision lap` of this race, and earlier races; the target
  uses laps with `lap_number > decision lap`. A test checks it.
- 2026 is not read for anything until its plan is committed.
