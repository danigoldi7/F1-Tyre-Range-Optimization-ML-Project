# How many laps will each tyre compound last?

Final project, TCDS27 Advanced Data Science — Daniel Goldberg & Lior Sarid.

## Contents

| Path | What |
|---|---|
| `F1_api.ipynb` | Downloads race data from the [OpenF1 API](https://openf1.org) (2023–2026) and Pirelli C1–C6 compound grades ([ARIS](https://github.com/AnassNadeem/ARIS)) |
| `data/raw/openf1/` | API response cache, one gzipped JSON per endpoint and race |
| `data/raw/*.parquet` | One combined table per endpoint, plus `pirelli_compounds.parquet` |
| `docs/` | Project proposal (`F1_Project_Proposal.pptx`) and the scripts that made it |

The data is committed, so you don't have to download it again. Rerunning `F1_api.ipynb` reads from the cache and only fetches races that are missing.

## Setup

Python 3.12 with `pandas`, `pyarrow`, `requests`, `jupyter`.

## Data licences

- OpenF1: CC BY-NC-SA 4.0 (non-commercial, educational use)
- ARIS `nominations.json`: MIT
