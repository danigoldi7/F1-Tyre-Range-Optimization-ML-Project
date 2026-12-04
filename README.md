# How many laps will each tyre compound last?

Final project, TCDS27 Advanced Data Science — Daniel Goldberg & Lior Sarid.

## Contents

| Path | What |
|---|---|
| `Final_6Dec.ipynb` | **The final presentation (6.12): the whole project in one notebook.** The problem, the data and how the tests were kept honest; the wear EDA; Q1 (wear before the race), Q2 (wear during the race), the undercut side check, and **Q3, the main result: will this car pit in the next 3 laps?** (2026 test: PR-AUC 0.29 vs 0.16, +79%); what a strategist and a director can do with it |
| `Undercut_Check.ipynb` | **Side check:** when a car pits first from close behind, does it come out ahead? 192 cases 2023–25: within 1 s it worked 88% of the time, beyond 2 s a third; no model beats the gap rule on 2025 |
| `PitPrediction.ipynb` | **The question that works:** at the end of each lap, will this car pit in the next 3 laps? Project card fixed before any result (`docs/pit_plan.md`), the car × lap table, EDA, four models with a selection rule, guardrails and calibration, SHAP, alerts for the pit wall, and the 2026 test opened once: PR-AUC 0.29 vs 0.16 for the tyre-life rule (+79%, CI above zero) |
| `InRace_Strategy.ipynb` | **The in-race question:** at 25–50% of a race, how fast will each compound wear for the rest of it? The whole procedure: project card (fixed before any result, `docs/inrace_plan.md`), the in-race table, EDA, seven models with a selection rule, error against race progress, walk-forward, the re-plan decision metric, and the 2026 test plan (`docs/inrace_test_plan.md`) |
| `Checkpoint_2Dec.ipynb` | **The 5-minute checkpoint (2.12), race × compound model:** why we moved from one lap to one wear rate per race and compound, EDA (target, reliability, practice vs race, normality, the practice shift between seasons), eight models (rules, the practice model, ridge, Huber, random forest, LightGBM, nearest races) chosen between by a rule fixed in advance (lowest CV error among the models worse than the baseline on no compound), all logged to MLflow and scored three ways; the chosen model is the compound's median + this weekend's practice against the last 6 races; the per-compound guardrails, SHAP, a walk-forward over 2024 and 2025 rounds 1–12, and what we tried and dropped. The earlier lap-level version is in the git history (commit `7bce368`) |
| `EDA_Pipeline.ipynb` | Checkpoint: cleaning funnel, EDA, race-ordered split, baseline ladder and first validation MAE |
| `F1_api.ipynb` | Downloads Grand Prix race data from the [OpenF1 API](https://openf1.org) (2023 through Qatar 2026, 29 Nov; the 2026 season is still in progress) and Pirelli C1–C6 compound grades ([ARIS](https://github.com/AnassNadeem/ARIS)) |
| `data/raw/openf1/` | API response cache, one gzipped JSON per endpoint and race |
| `data/raw/*.parquet` | One combined table per endpoint, plus `pirelli_compounds.parquet` |
| `data/raw/openf1_practice/`, `openf1_practice_*.parquet`, `practice_wear.parquet` | Practice sessions (FP1–FP3) laps and stints from OpenF1, and the wear rate of each driver's/team's practice long runs (rebuilt with `uv run python -m f1tyres.practice`) |
| `data/raw/openmeteo/`, `openmeteo_forecast.parquet` | Day-before weather forecast per race from [Open-Meteo](https://open-meteo.com/) (cached API answers; rebuilt with `uv run python -m f1tyres.forecast`) |
| `docs/` | Project proposal (`F1_Project_Proposal.pptx`) and the scripts that made it; `test_set_plan.md`, the test-set plan committed before the test set was opened |

The data is committed, so you don't have to download it again. Rerunning `F1_api.ipynb` reads from the cache and only fetches races that are missing.

## Quick start (for testers and graders)

All the data is in the repository (`data/raw/`), so nothing is downloaded and no API key is needed.

```bash
git clone https://github.com/danigoldi7/F1-Tyre-Range-Optimization-ML-Project.git
cd F1-Tyre-Range-Optimization-ML-Project
uv sync                      # exact locked versions (see Setup below to install uv)
uv run jupyter lab           # open EDA_Pipeline.ipynb -> Run All (about 1 minute)
```

Without uv: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`, then `jupyter lab`.

On **Google Colab**: run `!git clone https://github.com/danigoldi7/F1-Tyre-Range-Optimization-ML-Project.git && cd F1-Tyre-Range-Optimization-ML-Project && pip install -q -e .`, then `%cd F1-Tyre-Range-Optimization-ML-Project` and run the notebook cells. The notebook imports from `src/` even when the package isn't installed.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`, so every machine gets the same versions.

1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).
2. From the repository root, create the environment (uv downloads Python 3.12 if needed):

   ```bash
   uv sync                  # everything needed to run the pipeline and notebooks
   uv sync --all-extras     # also the Streamlit demo
   ```

3. Open the notebooks with the project environment: `uv run jupyter lab`.

## Run the pipeline

```bash
uv run python -m f1tyres.forecast # day-before weather forecasts (cached; only fetches new races)
uv run python -m f1tyres.practice # practice long-run wear (cached; first download ~20 min)
uv run python -m f1tyres.clean   # raw parquet -> data/processed/model_laps.parquet (~10 s)
uv run python -m f1tyres.validate # data checks on the raw and cleaned data (0 failures expected)
uv run python -m f1tyres.train   # lap-level baseline ladder, validation MAE, logged to MLflow
uv run python -m f1tyres.race_compound  # race x compound ladder (CV, 2023->2024, validation), logged to MLflow
uv run pytest                    # checks on cleaning, split and models
```

Or open `EDA_Pipeline.ipynb` and *Run All*. It does both steps and shows the results.

**macOS only:** LightGBM needs OpenMP. If `import lightgbm` fails, run `brew install libomp`.

## Layout

| Path | What |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependencies, locked versions, Python 3.12 |
| `requirements.txt` | The same locked versions for pip users, made with `uv export --no-hashes --no-emit-project` |
| `src/f1tyres/` | Pipeline code: `config`, `clean`, `features`, `split`, `train` |
| `data/processed/` | Tables built by the pipeline (not committed; rebuilt on every run) |
| `tests/` | Tests, run with `uv run pytest` |
| `mlflow.db`, `mlruns/` | MLflow runs (not committed); browse with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` |

## What the notebook does

`EDA_Pipeline.ipynb` tells the story top to bottom. Each code cell has a one-line note above it.

| Section | What happens |
|---|---|
| Setup | Load libraries and our code from `src/` |
| 1. Clean the data | Grand Prix races only (no qualifying, practice or sprints). Keep only laps that reflect tyre wear (no pit, safety-car, wet or traffic laps) and compute the target: seconds lost vs the stint's first laps, fuel-corrected |
| 2. What's left | Size of the clean table (≈74k laps, 81 races), the 24 pre-race features (23 used by the models) and what each means, missing values |
| 3. EDA | Wear by compound, Pirelli grade, circuit, temperature; a race strategy chart; which tracks eat tyres; when a stint has lost a pit stop's worth of time; circuit coverage and street vs permanent tracks |
| 4. The split | Train 2023–24, validation 2025 rounds 1–12, test 2025 rounds 13–24 (closed), 2026 stress test |
| 5. Baselines | The ladder (prior, rule, ridge, LightGBM defaults) in sklearn Pipelines; first validation MAE: **0.684 s/lap** (one wear line per compound). A feature ablation on train-CV shows which features help |
| 6. Next steps | Plan for the final submission |

## What the code in `src/f1tyres/` does

| File | Job |
|---|---|
| `config.py` | Paths, random seed, cleaning thresholds, split years, feature list: every setting in one place |
| `clean.py` | Raw OpenF1 race tables → one clean lap per row, with the target and the 24 pre-race features (history features use earlier races only). Run alone: `uv run python -m f1tyres.clean` |
| `split.py` | Labels each race train / val / test / stress and builds time-ordered CV folds, so the model never trains on the future |
| `features.py` | The preprocessing Pipeline (fill missing values, one-hot encode, scale, wear terms), fitted on training data only to avoid leakage |
| `train.py` | The baseline models, scoring on validation, train-CV feature ablation, and MLflow logging. Run alone: `uv run python -m f1tyres.train` |
| `stints.py` | Stint-level target: each stint's wear rate (Theil–Sen), scored in laps of tyre range (`tyre_range`, `range_mae`) |
| `race_compound.py` | **The current target:** one wear rate per race and compound, pooled over the field with a free offset per stint; the practice field wear feature; the ladder of eight models (rules, practice model, ridge, Huber, random forest, LightGBM, nearest races), light tuning and the selection rule with the guardrail, scored by CV, 2023 → 2024 and validation; practice references from earlier races only (`practice_ref_w6`: the last 6 races), and a walk-forward that refits before every race of 2024 and 2025 rounds 1–12. Run alone: `uv run python -m f1tyres.race_compound` |
| `race_team.py` | The pre-registered per-team adjustment (race × compound × team): target, team practice laps, the adjusted model vs its baseline in CV, 2023 → 2024, validation and walk-forward, and the decision rule (result: dropped). Run alone: `uv run python -m f1tyres.race_team` |
| `strategy.py` | The decision metric: turns predicted wear into the stop plan a strategist would pick (1–3 stops, two compounds, best stint lengths) and scores its regret, the seconds it loses against the plan from the true wear. Run alone: `uv run python -m f1tyres.strategy` |
| `final_test.py` | Opens the locked test set (2025 rounds 13–24) once, exactly as `docs/test_set_plan.md` (committed before) says: the frozen practice model vs the rule, walk-forward and static, in laps of range and seconds per race. Run alone: `uv run python -m f1tyres.final_test` |
| `inrace.py` | The in-race table (inputs from laps up to the decision lap, target from laps after it), the models, tuning and selection, walk-forward and re-plan regret, MLflow (experiment `in-race`). Run alone: `uv run python -m f1tyres.inrace` |
| `pitpredict.py` | Pit-stop prediction: the car × lap table built from raw laps and stints (inputs from laps up to L, target a stop on L+1..L+3), the tyre-life baseline, logistic / random forest / LightGBM, PR-AUC, calibration and alerts, the guardrail and selection, MLflow (experiment `pit-prediction`), and `open_test` for 2026. Run alone: `uv run python -m f1tyres.pitpredict` |
| `undercut.py` | The undercut side check: when a car pits first from ≤ 3 s behind, does it come out ahead? The gap rule against a model with every input known at the decision. Run alone: `uv run python -m f1tyres.undercut` |
| `race_compound_eda.py` | Diagnostics for the checkpoint: where wear variance sits, normality per feature, SHAP for the ridge, the rejected practice filter, per-compound guardrails |
| `errors.py` | Error analysis: slice validation errors by a column (e.g. tyre age) and compare models' MAE and bias |
| `practice.py` | Practice long-run wear per driver and team, per compound, from the same weekend's FP1–FP3 (a pre-race input; the rows stay race laps) |
| `forecast.py` | Third data source: the air temperature forecast the day before each race (Open-Meteo, GFS model), averaged over the race window |
| `validate.py` | Automatic data checks (completeness, duplicates, race-only sessions, course size rules, history looks only backwards). Run alone: `uv run python -m f1tyres.validate` |

## Data coverage and known gaps

- **Races only as rows:** every lap we predict is from a Grand Prix race. Qualifying and sprints are never used. Practice long runs (FP1–FP3, before the race) are used only as a pre-race input.
- **2023–2025 complete**, 70 races. **2026: 22 races, through Qatar (29 Nov 2026)**. Bahrain and Saudi Arabia 2026 were cancelled, and Abu Dhabi (6 Dec) hadn't been raced when the data was downloaded. 2026 is only a stress test, never used for training or model choice.
- **Miami 2025:** OpenF1 itself is missing about 40% of its laps. The laps that exist are used.
- **Pirelli grades** are missing for some 2026 races (no published nomination in the ARIS file yet); they're left missing, never guessed.

## Data licences

- OpenF1: CC BY-NC-SA 4.0 (non-commercial, educational use)
- ARIS `nominations.json`: MIT
- Weather forecasts: [Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0 (free tier, non-commercial use)

## Use of AI tools

We used Claude (Claude Code) as a coding assistant: to scaffold the `src/f1tyres` modules
(cleaning filters, race-ordered split, baseline ladder), write tests, and draft the checkpoint
notebook. We reviewed and ran every step, and checked each claim in the notebook against its output.
