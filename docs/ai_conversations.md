# How we used Claude Code: the sessions

Daniel worked with **Claude Code** (Anthropic's coding assistant, run in the terminal on our repository) in seven
sessions, from the proposal on 24.11 to the final submission on 6.12. This file says what each session was for
and what came out of it. Every prompt we typed is in [`ai_prompts_log.md`](ai_prompts_log.md), word for word.

**Not in this log:** Lior's own sessions, including the 6.12 leakage audit (a ChatGPT review flagged a
look-ahead in the pit-stop table; Claude Code confirmed and fixed it, which moved the 2026 result from +79% to +81%).

**How we worked:** we set the direction and made the decisions (the question, the targets, the metrics, when a
result was not good enough, when to change the question). Claude wrote most first drafts of the code, tests and
notebook text, explained methods when we asked, and checked the work against the course requirements. We ran
every step, read the outputs, and asked for explanations of anything we did not understand.

| # | Date | Session | Main outcome |
|---|---|---|---|
| 1 | 24.11 | Proposal: data source and question | OpenF1 chosen; API download script; one-page proposal slide answering the six questions |
| 2 | 25.11 | Proposal fixes and the repository | Pirelli grades added as a source; GitHub repository created and shared with Lior |
| 3 | 30.11–2.12 | Checkpoint (2.12) | Clean data, EDA, weather and practice inputs, baseline pipeline, first validation number |
| 4 | 2.12 | Trying to beat the median | An L1 (median) model added to the baseline ladder |
| 5 | 2.12 | Walk-forward and a new target | Walk-forward evaluation, recency weighting, stint-level target; first pull request |
| 6 | 2.12–5.12 | From wear to pit stops | Race × compound target; locked test (Q1 fails); in-race question (Q2 fails); undercut check; pit-stop model (Q3 works on 2026); final notebook |
| 7 | 5.12–6.12 | Final check and submission | Requirement audit; clusters, error analysis, local SHAP; README; report and model card; slides; pull request #3 |

## 1. Proposal: data source, question and proposal slide (24.11)

- We gave Claude the course guide (`ml_Project.pdf`) and the [OpenF1 API](https://openf1.org) we had chosen.
- Claude read the API documentation, and wrote a download script that respects the server's rate limits (`F1_api.ipynb`).
- We discussed the question. Our first idea was how many laps each tyre compound lasts; we checked whether
  Pirelli compound grades (C1–C5) were available and added them.
- Claude built the proposal slide (`docs/F1_Project_Proposal.pptx`) and revised it until it answered the guide's six questions.

## 2. Proposal fixes and the GitHub repository (25.11)

- The data sources on the slide were corrected (OpenF1 + Pirelli via ARIS) and the race and lap counts updated.
- Claude set up the folder as a Git repository on GitHub, renamed it to *F1 Tyre Range Optimization – ML project*,
  and added Lior as a collaborator with write access.

## 3. Checkpoint: data, cleaning, EDA, baseline pipeline (30.11–2.12)

- Work moved to a personal branch. Claude ran the API download so all data is committed, and added a `.gitignore` for secrets.
- Built the checkpoint: the cleaning funnel, EDA (by compound, circuit, temperature), the race-ordered split,
  a baseline ladder in scikit-learn Pipelines, and the first validation number.
- Added the 2026 season up to Qatar, the day-before weather forecast (Open-Meteo) and practice long-run wear as inputs,
  and checked whether each one improved the model.
- We asked Claude several times to check the checkpoint against the course slides.

## 4. Trying to beat the median (2.12)

- We asked how to find a model better than the plain mean or median; Claude added an L1 (median) regression rung to `train.py`.

## 5. Walk-forward, recency weighting, stint-level target (2.12)

- Claude explained the models in the notebook when we asked (for example `QuantileRegressor`).
- Added a walk-forward evaluation (refit before every race) with recency weighting.
- We questioned whether the target itself was right; Claude built a stint-level target and checked whether wear differs by circuit.
- Opened the first pull request to `main`.

## 6. Race × compound target, locked test, in-race question, pit-stop model, final notebook (2.12–5.12)

- We restarted the analysis: one wear rate per race and compound, SHAP and normality checks, more model families,
  and a decision metric in seconds (the regret of the stop plan).
- The locked test set was opened once, per a plan committed first: the wear model did not beat the median (Q1).
- We decided the result was not good enough and changed the question twice: wear during the race (Q2, failed on
  2026), then an undercut check, then **will this car pit in the next 3 laps?** (Q3), which beat the tyre-life rule
  by 79% on 2026 (+81% after Lior's leakage fix on 6.12). Each question had its project card committed before any result.
- Recalibrated the pit-stop probabilities, wrote the story, and built `Final_6Dec.ipynb` with the whole project.

## 7. Requirement check, error analysis, README, report and slides (5.12–6.12)

- Claude checked the repository against every requirement in the course guide and listed what was missing.
- Added the missing parts, with their plan committed first: circuit clusters (k-means + PCA), error analysis by
  subgroup, a check for phantom stops in the OpenF1 labels, and three local SHAP cases.
- Rewrote the README; wrote the report (6 pages, model card at the end) and the 10-slide presentation with speaker notes.
- We decided the report should centre on Q3 and show the wear questions as how we got there.
- Claude explained the slides (PR-AUC, ROC-AUC, Brier score, confidence intervals, the model choice, the error analysis)
  so we can present and answer questions.
