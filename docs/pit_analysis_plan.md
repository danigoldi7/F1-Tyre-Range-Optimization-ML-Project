# Pit-stop model: unsupervised layer, error analysis and local cases (plan)

Written and committed **before** any of these results were computed. The chosen model
(LightGBM), its tuning and the 2026 test result are frozen; nothing here changes them unless the
rule in step 1 says so, and then only after checking on 2023–24 CV.

## 1. Unsupervised layer: circuit strategy profiles

- **Why:** the pit wall needs to know at which kind of track the watch-list can be trusted. Circuits
  differ in how many stops they force, how costly a stop is and how often a safety car scrambles the plan.
- **Profile per circuit, from 2023–24 races only:** median pit-lane time, stops per car, share of
  one-stop cars, first stint as a share of race distance, share of laps under SC/VSC, share of laps on
  HARD. Standardised (scaler fitted on 2023–24 circuits only).
- **Method:** k-means, k from 2 to 5 chosen by the silhouette score, `random_state = 42`; a 2-D PCA
  of the same profiles for the picture. A circuit first raced after 2024 has no profile and is
  labelled `new circuit`, never guessed.
- **Use 1 (error analysis):** PR-AUC of the model and the tyre-life rule per cluster on validation 2025.
- **Use 2 (a feature?):** add the cluster as a categorical input. **Kept only if** CV PR-AUC inside
  2023–24 rises by ≥ 0.005 **and** no compound gets worse in CV; otherwise dropped. 2025 and 2026 are not
  used for this decision.

## 2. Error analysis on validation 2025

The model and the rule are fitted on 2023–24 and scored on 2025. PR-AUC of both, the lift, the stop
rate and the row count per slice: compound, stops so far, race phase (lap share in thirds), a neutralised
lap now or just before, whether the stop itself came under SC/VSC, circuit cluster, and the 5 worst circuits.
2026 is not used: it has been opened once already.

## 3. Three local SHAP cases (validation 2025)

The TreeExplainer on the chosen model fitted on 2023–24, for:
1. **a hit:** the highest-probability row that was followed by a stop;
2. **a false alarm:** the highest-probability row not followed by a stop;
3. **a miss:** the lowest-probability row followed by a stop (the base-rate stop the model missed).

Each one gets its top contributions and a one-paragraph reading: did the model learn something real
or take a shortcut?
