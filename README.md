# From tyre wear to pit stops: what public F1 data can tell a race strategist

Final project, TCDS27 Advanced Data Science — Daniel Goldberg & Lior Sarid.

**Main notebook: [`Final_6Dec.ipynb`](Final_6Dec.ipynb)**, the whole story from the raw data to the
recommendation, with every output saved (readable without running it).

## The answer in five lines

1. **We set out to predict tyre wear** so the strategist could plan stops, and built a reliable measure of it
   (one wear rate per race and compound; half the field agrees with the other half at r = 0.85).
2. **Before the race, no model beats one median per compound** on the locked test set (Q1).
3. **During the race, the race's own laps help in 2023–24 but not in 2025 or on the locked 2026 test** (Q2):
   public lap times mix wear with tyre saving, fuel, track evolution and energy management.
4. **So we asked what teams *do*: will this car pit in the next 3 laps?** On the locked 2026 test (new cars),
   LightGBM ranks the coming stops **79% better than the tyre-life rule** (PR-AUC 0.29 vs 0.16, 90% CI of the
   difference +0.09 to +0.18), with calibrated probabilities (Q3).
5. **For the pit wall:** a ranked watch-list of the rivals most likely to box, every lap. Trust it least at
   multi-stop tracks and when a safety car comes out. **For a director:** from public data, rivals'
   behaviour is predictable; tyre wear isn't.

## Contents

| Path | What |
|---|---|
| **`Final_6Dec.ipynb`** | **The main notebook (6.12).** The problem, the data and how the tests were kept honest; the wear EDA; Q1 (wear before the race), Q2 (wear during the race), the undercut side check, and **Q3, the main result**, with circuit clusters, error analysis and three explained cases; what a strategist and a director can do with it; limits; how to reproduce |
| *Working notebooks, in the order the work happened:* | |
| `F1_api.ipynb` | Downloads the race data from the [OpenF1 API](https://openf1.org) (2023 through Qatar 2026) and Pirelli C1–C6 grades ([ARIS](https://github.com/AnassNadeem/ARIS)) |
| `EDA_Pipeline.ipynb` | The first checkpoint version: cleaning funnel, lap-level EDA, race-ordered split, baseline ladder |
| `Checkpoint_2Dec.ipynb` | Q1 in full (the 2.12 checkpoint): one wear rate per race × compound, EDA, eight models, the selection rule, SHAP, walk-forward, the decision metric in seconds, and the locked test (`docs/test_set_plan.md`) |
| `InRace_Strategy.ipynb` | Q2 in full: at 25–50% of a race, how fast will each compound wear for the rest of it? (`docs/inrace_plan.md`, `docs/inrace_test_plan.md`) |
| `Undercut_Check.ipynb` | Side check: when a car pits first from close behind, does it come out ahead? |
| `PitPrediction.ipynb` | Q3 in full: project card (`docs/pit_plan.md`), the car × lap table, EDA, four models and the selection rule, guardrails and calibration, global SHAP, alerts for the pit wall, the 2026 test opened once, recalibration, **circuit clusters (k-means + PCA), error analysis by subgroup, three local SHAP cases** (`docs/pit_analysis_plan.md`) |
| `src/f1tyres/` | All pipeline code (see below); the notebooks only call it |
| `tests/` | 51 tests: cleaning, splits, that no input ever uses the future, the clustering and the label checks |
| `docs/` | The final report (`F1_Final_Report.pdf`, 6 pages, with the model card), the final presentation (`F1_Final_Presentation.pptx`), the proposal (`F1_Project_Proposal.pptx`), the scripts that built both, and every project card and test plan, each committed before its result |
| `data/raw/` | The API data, committed: OpenF1 race and practice tables, Pirelli grades, Open-Meteo forecasts |

## Quick start (for testers and graders)

All the data is in the repository (`data/raw/`), so nothing is downloaded and no API key is needed.

```bash
git clone https://github.com/danigoldi7/F1-Tyre-Range-Optimization-ML-Project.git
cd F1-Tyre-Range-Optimization-ML-Project
uv sync                      # exact locked versions (install uv: see Setup)
uv run jupyter lab           # open Final_6Dec.ipynb -> Run All (about 5 minutes on an M-series laptop; allow 15 on a slower CPU)
```

Without uv: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`, then `jupyter lab`.

On **Google Colab**: `!git clone https://github.com/danigoldi7/F1-Tyre-Range-Optimization-ML-Project.git`, `%cd F1-Tyre-Range-Optimization-ML-Project`, `!pip install -q -e .`, then run the notebook cells. The notebooks import from `src/` even when the package isn't installed.

**macOS only:** LightGBM needs OpenMP. If `import lightgbm` fails, run `brew install libomp`.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`, so every machine gets the same versions (Python 3.12, `.python-version`). `requirements.txt` holds the same versions for pip users (`uv export --no-hashes --no-emit-project`).

1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).
2. From the repository root: `uv sync`.
3. Open the notebooks with the project environment: `uv run jupyter lab`.

The random seed is fixed in one place (`src/f1tyres/config.py`, `SEED = 42`).

## Run the pipeline from the command line

```bash
uv run python -m f1tyres.clean            # raw parquet -> data/processed/model_laps.parquet (~10 s)
uv run python -m f1tyres.validate         # data checks on the raw and cleaned data (0 failures expected)
uv run pytest                             # 51 tests
uv run python -m f1tyres.race_compound    # Q1 model ladder        (MLflow experiment: race-compound)
uv run python -m f1tyres.final_test       # Q1 locked test (2025 rounds 13-24)
uv run python -m f1tyres.inrace           # Q2 model ladder        (MLflow: in-race)
uv run python -m f1tyres.undercut         # undercut side check
uv run python -m f1tyres.pitpredict       # Q3 model ladder        (MLflow: pit-prediction)
uv run python -m f1tyres.pit_analysis     # Q3 circuit clusters, error analysis, local SHAP
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The data refreshers (`f1tyres.forecast`, `f1tyres.practice`, `F1_api.ipynb`) read from the committed cache and only fetch races that are missing.

## How the tests were kept honest

- **Split by time, whole races:** train 2023–24, validation 2025, test 2025 rounds 13–24 for Q1 and the
  2026 season for Q2 and Q3. Laps are never shuffled across races; CV inside 2023–24 uses expanding,
  race-ordered folds (`split.race_ordered_folds`).
- **No leakage:** every step that learns from data (imputation, scaling, one-hot encoding, the circuit
  clustering) lives inside a scikit-learn `Pipeline`, fitted on training folds only. Every input is known at
  prediction time; tests check that changing future laps changes no input.
- **Pre-registration:** for each question the project card (target, metric, baseline, success criterion,
  selection rule) and the test plan were committed to git **before** the first result:

  | Question | Card / plan | Test opened |
  |---|---|---|
  | Q1 | `docs/test_set_plan.md` (`8e9836b`) | `1291385` |
  | Q2 | `docs/inrace_plan.md` (`207a046`), `docs/inrace_test_plan.md` | `f3fe2ae` |
  | Q3 | `docs/pit_plan.md` (`5220172`) | `d70c0e4` |
  | Q3 analysis | `docs/pit_analysis_plan.md` (`8ec310e`) | uses 2025 only |

- **The 2026 season was read twice, for two different questions:** first as the Q2 test (wear during the
  race), then as the Q3 test (pit stops). The Q3 card was committed after the Q2 test had been opened; its
  target, inputs and models share nothing with Q2, and no Q3 choice was made on 2026.

## What the code in `src/f1tyres/` does

| File | Job |
|---|---|
| `config.py` | Paths, random seed, cleaning thresholds, split years, feature list: every setting in one place |
| `clean.py` | Raw OpenF1 race tables → one clean lap per row, with the wear target and the pre-race features (history features use earlier races only) |
| `validate.py` | Automatic data checks (completeness, duplicates, race-only sessions, course size rules, history looks only backwards) |
| `split.py` | Labels each race train / val / test / stress and builds race-ordered CV folds |
| `features.py`, `train.py` | The first, lap-level pipeline and baseline ladder (checkpoint `EDA_Pipeline.ipynb`) |
| `stints.py` | Stint-level wear rate (Theil–Sen) and tyre range in laps |
| `race_compound.py` | **Q1:** one wear rate per race × compound; eight models, tuning, the selection rule and guardrail, CV, 2023 → 2024 and validation; walk-forward |
| `race_compound_eda.py`, `errors.py` | Q1 diagnostics: variance decomposition, normality, SHAP for the ridge, error slices |
| `race_team.py` | The pre-registered per-team adjustment for Q1 (result: dropped) |
| `practice.py`, `forecast.py` | Pre-race inputs: practice long-run wear (FP1–FP3) and the day-before weather forecast (Open-Meteo) |
| `walkforward.py`, `experiments.py` | Q1 walk-forward refits and exploratory attempts (not logged) |
| `strategy.py` | The decision metric: turns predicted wear into the stop plan a strategist would pick and scores its regret in seconds |
| `final_test.py` | Opens the Q1 locked test once, as `docs/test_set_plan.md` says |
| `inrace.py` | **Q2:** the in-race table, models, selection, walk-forward, re-plan regret, the 2026 test |
| `undercut.py` | The undercut side check |
| `pitpredict.py` | **Q3:** the car × lap table (inputs from laps ≤ L, target a stop on L+1..L+3), the tyre-life rule, logistic / random forest / LightGBM tuned by grid search in race-ordered CV, PR-AUC, alerts, guardrail and selection, bootstrap CI over races, the 2026 test, recalibration |
| `pit_analysis.py` | **Q3 judgement:** circuit strategy clusters (k-means + PCA, inside the Pipeline) and the pre-registered test of the cluster as an input; error analysis by subgroup; phantom stops (stints with no tyre change) as a label-noise check; three local SHAP cases |

## Data coverage and known gaps

- **Races only as rows:** every row is from a Grand Prix race. Qualifying and sprints are never used; practice long runs are only a pre-race input for Q1.
- **2023–2025 complete**, 70 races; **2026: 22 races, through Qatar (29 Nov 2026)** (Bahrain and Saudi Arabia cancelled; Abu Dhabi not yet raced). Wet races are excluded: 81 dry races in all.
- **Miami 2025:** OpenF1 is missing about 40% of its laps; the laps that exist are used.
- **Phantom stops:** OpenF1 sometimes starts a new stint on the same, still-ageing tyres (a pit-lane pass, a red flag or a glitch). 256 in all seasons, most in Montreal 2025 (40% of that race's "stops"). The Q3 target counts them; removing them changes the 2025 result from +87% to +91% over the rule (`pit_analysis.py`).
- **Pirelli grades** are missing for some 2026 races; they're left missing, never guessed.

## Data licences and sources

- OpenF1 ([openf1.org](https://openf1.org)): CC BY-NC-SA 4.0 (non-commercial, educational use)
- ARIS `nominations.json` ([github.com/AnassNadeem/ARIS](https://github.com/AnassNadeem/ARIS)): MIT
- Weather forecasts: [Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0 (free tier, non-commercial use)

## Use of AI tools

We used **Claude (Claude Code)** throughout, as a pair programmer and reviewer:
- **Code:** it wrote most of the first drafts of the `src/f1tyres` modules (cleaning, splits, model ladders,
  the pit-stop table, clustering and error analysis) and the tests, from our specifications.
- **Notebooks:** it drafted the notebook cells and text, which we edited.
- **Review:** it checked the work against the course requirements and suggested leakage tests.

The decisions were ours: the questions, the targets and units, the metrics, the success criteria and the
pivots between questions. We ran every step, read every output, and checked each claim in the notebooks
against the numbers it reports. We can explain every line.

The record of how we used it: [`docs/ai_conversations.md`](docs/ai_conversations.md) summarises each of the seven
sessions (24.11 to 6.12), and [`docs/ai_prompts_log.md`](docs/ai_prompts_log.md) lists every prompt we typed, word for word.
