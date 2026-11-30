# How many laps will each tyre compound last?

Final project, TCDS27 Advanced Data Science — Daniel Goldberg & Lior Sarid.

## Contents

| Path | What |
|---|---|
| `EDA_Pipeline.ipynb` | Checkpoint: cleaning funnel, EDA, race-ordered split, baseline ladder and first validation MAE |
| `F1_api.ipynb` | Downloads race data from the [OpenF1 API](https://openf1.org) (2023–2026) and Pirelli C1–C6 compound grades ([ARIS](https://github.com/AnassNadeem/ARIS)) |
| `data/raw/openf1/` | API response cache, one gzipped JSON per endpoint and race |
| `data/raw/*.parquet` | One combined table per endpoint, plus `pirelli_compounds.parquet` |
| `docs/` | Project proposal (`F1_Project_Proposal.pptx`) and the scripts that made it |

The data is committed, so you don't have to download it again. Rerunning `F1_api.ipynb` reads from the cache and only fetches races that are missing.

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
uv run python -m f1tyres.clean   # raw parquet -> data/processed/model_laps.parquet (~10 s)
uv run python -m f1tyres.train   # baseline ladder, validation MAE, logged to MLflow
uv run pytest                    # checks on cleaning, split and models
```

Or open `EDA_Pipeline.ipynb` and *Run All*. It does both steps and shows the results.

**macOS only:** LightGBM needs OpenMP. If `import lightgbm` fails, run `brew install libomp`.

## Layout

| Path | What |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependencies, locked versions, Python 3.12 |
| `src/f1tyres/` | Pipeline code: `config`, `clean`, `features`, `split`, `train` |
| `data/processed/` | Tables built by the pipeline (not committed; rebuilt on every run) |
| `tests/` | Tests, run with `uv run pytest` |
| `mlflow.db`, `mlruns/` | MLflow runs (not committed); browse with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` |

## Data licences

- OpenF1: CC BY-NC-SA 4.0 (non-commercial, educational use)
- ARIS `nominations.json`: MIT

## Use of AI tools

We used Claude (Claude Code) as a coding assistant: to scaffold the `src/f1tyres` modules
(cleaning filters, race-ordered split, baseline ladder), write tests, and draft the checkpoint
notebook. We reviewed and ran every step, and checked each claim in the notebook against its output.
