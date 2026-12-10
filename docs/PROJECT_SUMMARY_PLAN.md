# Project summary document: the plan

> **Status (2026-11-23):** plan approved; S0 done (branch `docs/project-summary`, this document,
> the environment checks). S1a, S1b done. Paused (2026-11-24) for the simulator revision (P12);
> its step 1 (neighborhoods) is merged (PR #29) and `main` is merged into this branch.
> **The order is now P13: section 2 part by part, S1c.1–S1c.5, each part analyzed for realism
> before it is written.** S1c.1 done (2.1 written). The simulator's step 2 (buildings and the room
> mix) is merged (PR #30) and `main` is merged into this branch. S1c.2 done (2.2 written; the
> children count gets a simulator step: a stronger household-size relation and a cap). The
> simulator's step 3 (children per apartment, the building-size scales) is merged (PR #31) and
> `main` is merged into this branch. S1c.3 done (2.3's first half written).
> The cohort split gets a
> simulator step: Israel's cohort levels, a planned-school term, the negligible bonus dropped.
> The simulator's step 4 (the cohort split) is merged (PR #32) and `main` is merged into this
> branch. S1c.4 done (2.3's second half written, committed `dac973f`). Sections 2.1–2.3 were then
> shortened to P14 (2026-11-25, reviewed by Fable 5.2, check passing; committed `772accc`). The
> user's verification of it rewrote 2.3's crowding bullet (`f932c41`). S1c.5 done (2026-11-25:
> 2.4 rewritten, the old 2.5 removed, the columns now 2.5, section 1's counts; reviewed by Fable
> 5.2). Section 2 is complete. S2 done (2026-11-25: section 3 written, one subsection per feature;
> a new count-GLM candidate decided, P15). **Next (P15): plan the rerun of notebooks 03 and 04 on the
> realistic simulator, in a new session (Fable 5.2), from `main`; then S3a.** The implementation
> record is §9. Replaced by `docs/NEXT_PHASE_PLAN.md` (2026-11-28): simulator steps 5–7 merged
> (PRs #34–#36); AS1 done (2026-11-30: section 2 and section 1's apartment count for the
> simulator after steps 5–7). AS2 done (2026-12-01: section 3 for the same data). B1–C5 and F1
> done; C6 done (2026-12-02: section 6, per cohort first). C7 done (2026-12-02: section 7).
> D1, D2 done (2026-12-02). D3 done (2026-12-10: the deck finished by the user in Claude
> Desktop; its markdown and .pptx files removed, its figures git-ignored, see §9 "D3 close").
> S3a done (2026-12-10: section 4's opening, 4.1 and 4.2). **Next: S3b (Opus 5.5, the same
> session), then S4a, S4b (section 5), then C8a and C8b.**

The project is documented in 62 files under `docs/`, most of them plans and work records. No
single document tells a new reader what the task is, how the data is generated, how it is
preprocessed, what the two models are, how they were tuned and what the results say. This plan
produces that document, `docs/PROJECT_SUMMARY.md`, in its own PR.

## 1. Decisions

| # | Decision |
|---|---|
| P1 | Reader: a technical reader new to the repo. Self-contained, full formulas, short motivation per choice, about 600–900 lines, links to the detailed docs. |
| P2 | Structure: 7 sections (§2), not the 4 first proposed. |
| P3 | Results as markdown tables plus about 6–8 static PNGs committed under `docs/figures/`. |
| P4 | New analyses are first computed by git-ignored scripts under `.mlflow-check/summary/`. Those the user finds valuable are then promoted to notebook 04 (S9, planned separately). |
| P5 | Model 3 (Dirichlet-multinomial) gets a marked placeholder section; the user adds it later. |
| P6 | A new PR: branch `docs/project-summary` from `main`, a draft PR opened after the first commit. |
| P7 | Small sub-tasks, one stop each, so each can be verified alone. |
| P8 | Each sub-task names its implementing model. Sonnet 5.5 or Opus 5.5 by default; Fable 5.2 only for the hard ones (S5d, S7a, S7b, the S8b review). |
| P9 | The PNGs are drawn with matplotlib (and shap's own matplotlib plots). `kaleido` is not installed and is not added. The PNGs therefore differ in look from notebook 04's Plotly figures. |
| P10 | Depth where it matters (user, 2026-11-23): sections 2 (data generation), 3 (preprocessing) and 4 (models) are specific and in LaTeX: every generated variable, every transform and every model has its formula, with its symbols defined, in the order the code applies them. Section 1 stays lean (no seeds, config defaults or overrides there). Cross-validation belongs to section 5 (tuning), not section 1. |
| P12 | The realistic simulator first (user, 2026-11-24). Section 2 questioned the neighborhood model; the user chose to make the simulator realistic, calibrated to Israel, step by step (neighborhoods first), in separate PRs from `main` (`docs/SIMULATOR_REALISM_PLAN.md`). This branch merges `main` after each simulator PR. The order becomes: simulator step(s) → S1c and S2–S4b (the documentation) → the reruns (notebooks 03 and 04 on the new data) → S5a onward. The results of the run at `da6afc9` (§3) are superseded then. **The order of the simulator steps and S1c is replaced by P13;** the rest holds. |
| P11 | The reader's view (user, 2026-11-24), for the whole summary: no implementation details (no Python names or calls, file paths, line numbers, config keys or notebook names; dataset column names and links to the detailed docs stay). Formulas carry their actual values inline, with no notation or parameter tables: distributions labeled, e.g. $\mathcal N(\mu=0, \sigma^2=1^2)$, linear formulas with plain coefficients explained in words. Each section opens by describing and motivating its subject. Code lines go only into §9, the record. |
| P13 | Section 2 part by part (user, 2026-11-24); replaces P12's order. Section 2 is written one part at a time, in draw order: 2.1 neighborhoods, 2.2 buildings, 2.3 total children, 2.3 the cohort split, then 2.4–2.6 and section 1's counts (S1c.1–S1c.5). Each part is written for the simulator as it stands when its sub-task starts. Before a part is written it is analyzed with the user: is this model realistic for Israel? The user decides: **keep**, or **a simulator step** (planned in `docs/SIMULATOR_REALISM_PLAN.md`, its own PR from `main`; this branch merges `main` after it). A part is written only after its decision has taken effect, so no part is written twice. 2.1 needs no analysis: step 1 was its step. After section 2: S2–S4b, the reruns, S5a onward, as in P12. |
| P14 | Concise (user, 2026-11-25), for the whole summary from section 2 on: clear, informative and concise. The formulas carry the content, each symbol defined once with its reference values. Prose only where a formula does not show it: what a non-obvious variable means, a multiplier or scale not visible at a glance, effects that combine or cancel, why a number that looks odd is what it is, the terms absent by design. No obvious motivations and no restatement of a formula in words. Replaces the S1c notes "the explanations must be better" and "each relation is motivated" (§7). Sections 2.1–2.3 were shortened to it. |
| P15 | The reruns after S2 (user, 2026-11-25); changes P12's order. Notebooks 03 and 04 are rerun on the realistic simulator right after S2, planned in a new session (Fable 5.2) from `main`, before S3a. The rerun's PR adds one candidate for the count GLMs: $z(\log(H_j - 1))$ in place of $z(H_j)$ (§9 S2: the analysis and the reason). No other new candidate; `n_apartments` stays out of the linear models. The new store replaces §3's run ids. |

The summary describes **the path the notebooks run**: the `student_simulator` package and the
new `preprocessing.py`, `feature_engineering`, `modeling`, `hyperparameter_tuning` and
`inspection` packages. The old stack (`models/`, `modeling_config.py`, the 6-room reference) is
not described.

## 2. The summary's outline

1. **Task and settings**: 2–5 lines on the task, then a setup table (unit = building, 3 cohort
   targets, 1,523 buildings / 150 neighborhoods / 61,450 apartments, 913/305/305 split).
2. **Data generation process**: neighborhood → building → apartment → outcomes → aggregation, in
   draw order, one formula per variable with its values inline (P11), a column table of the dataset.
   Each hidden value is named where it is introduced; there is no separate "what is hidden"
   section (user, 2026-11-25).
3. **Preprocessing**: room counts → shares (3 rooms the reference), the exposure, one table of
   feature × model family (transform, formula, motivation), the candidate variants, the checks.
4. **Models**: 4.1 the shared exposure treatment (weighted rate vs log offset, the Poisson
   equivalence); 4.2 Model 1, independent cohorts; 4.3 Model 2, total × probability (the
   multinomial likelihood identity, calibration); 4.4 Model 3, a placeholder (the planned
   formulation, marked "not implemented in the new stack").
5. **Tuning and evaluation protocol**: split roles, 5-fold CV, TPE, the composite RMSE objective,
   the 24 studies, the search-space table, the six metrics, the grouped bootstrap, selection and
   the single test evaluation.
6. **Results and model inspection**: the 24 runs, the two best runs and their hyperparameters,
   validation and test scores with CIs and the paired difference, permutation importance and SHAP
   (composite and per cohort), best and worst buildings, biases.
7. **Discussion**: 7.1 which model when; 7.2 why the models fail where they do; 7.3 why
   `n_apartments` has low importance; 7.4 future steps.

## 3. Sources

| Section | Code | Existing doc to adapt |
|---|---|---|
| 2 | `src/student_simulator/{neighborhood,building,apartment,outcomes,features,pipeline}.py`, `configs/simulation.yml`, the overrides at `notebooks/03_hyperparameter_tuning.py:107-126` | `docs/SIMPLIFIED_MODEL_PLAN.md` §6 (LaTeX already) |
| 3 | `src/age_group_prediction/preprocessing.py`, `feature_engineering/{transforms,transformer}.py`, the declarations at `notebooks/03_hyperparameter_tuning.py:505-774` | `docs/FEATURE_TRANSFORMATIONS.md` |
| 4 | `modeling/{base,count_model,negative_binomial,independent_cohorts,cohort_probability,total_times_probability}.py`; Model 3: `models/bayesian_components.py:29-155` | `docs/INDEPENDENT_COHORT_MODELS.md`, `docs/TOTAL_TIMES_PROBABILITY_MODEL.md`, `docs/BAYESIAN_CONDITIONAL_MODEL_OVERVIEW.md` |
| 5 | `hyperparameter_tuning/{cross_validation,search_spaces,builders,components,aggregation}.py`, `scoring.py`, `inspection/bootstrap.py`, `splitting/splitters.py` | `docs/HYPERPARAMETER_TUNING.md`, `docs/MLFLOW_RUNS.md` |
| 6–7 | the final run's tables in `.mlflow-check/`, `inspection/{permutation,shap_values}.py` | `docs/EXPERIMENT_NOTEBOOK_HANDOFF.md` status block, `docs/MODEL_INSPECTION.md` |

**The results' store.** `.mlflow-check/mlflow.db` with `.mlflow-check/mlartifacts/` (git-ignored),
experiment `age-group-check`: 24 tuning runs of 2026-12-01 at code `367bece` (tag
`rerun-tuning`), config hash `8695d635`. Model 1's best tuning run is
`2d7a055611c142e7903ef6162276aafd`, Model 2's is `aba4c8b3ebc749398e22d33fc35dc1ff`. C5
(2026-12-02, HEAD `3681b14`) logged the best runs' run `5d300d28b23642d3a1532339c2472a3d` and the
final run `f1b7b2aab52d4b1e824296fe1e3fb9ea` into the same store. A model is rebuilt from its
tuning run (an example: `.mlflow-check/rerun/b2_recipe.py`). The old final run's
tables were `test_scores`, `test_difference`, `val_against_test`, `test_importance`,
`test_buildings`, `test_building_scores` and `test_shap_values`. The old store (26 runs at
`da6afc9`, old data) is in `.mlflow-check/backup_da6afc9/`; MLflow reads it only if moved back
(its artifact paths are absolute).

**Doc/code disagreements the summary must not copy.** Code wins; fixing these docs is out of scope.

- The root README's `StudentPopulationSimulator(config).run()` example; the code is
  `StudentPopulationSimulator.from_config(config).simulate()`.
- `FEATURE_ENGINEERING.md` (6-room reference, shares over `n_apartments`) and
  `DATA_AND_SPLITTING.md` (the known-neighborhood split) describe the old stack. The notebooks
  use the 3-room reference and `Splitter("random")`.
- Superseded tuning decisions: `n_trials` 200 and 400 (now 100, 10 startup, D31), the deviance
  objective (now RMSE, D42), coordinate descent for Model 2 (now joint, D40).
- `SIMPLIFIED_MODEL_PLAN.md` mentions a long room table and a stored building total; the dataset
  is wide (`3_rooms … 6_rooms`) and has no total column.
- `FEATURE_TRANSFORMATIONS.md`'s reference statistics come from about 250 buildings; the
  notebooks use 1,523.

## 4. Facts found in the exploration (2026-11-23)

Each session re-verifies what it uses; these are leads, not sources.

**Simulator** (`src/student_simulator/`, parameters in `configs/simulation.yml`, seed 42).
These facts predate the simulator's step 1 (PR #29). The neighborhood model and five downstream
values have changed since (`docs/SIMULATOR_REALISM_PLAN.md` §2–§3), and the counts are now 1,523
buildings and a 913 / 305 / 305 split. Later steps may change more.
- Notebooks override to 150 neighborhoods and a building rate of 9: 1,529 buildings, 61,317
  apartments. Targets `n_kindergarten`, `n_elementary`, `n_highschool`; no total column.
- Neighborhood: SES, median age, household size (depends on age), daycares (Poisson, log-linear
  in SES and age), school status (categorical).
- Building: $B_j = 1 + \text{Poisson}(\text{rate})$; apartments
  $A_b = \text{clip}(\text{round}(\mathcal N(40, 12^2)), 12, 80)$, **independent of every feature**;
  room mix: a tilt of base shares by household size and SES, then Dirichlet, then multinomial.
- Apartment total: NB2 with $\log\mu_i$ linear in room dummies (3 rooms the reference), SES²,
  scaled household size, daycare saturation $1 - e^{-D/3}$, school dummies, scaled median age, a
  rooms × household-size interaction, plus a building and a neighborhood random effect.
  **No building-size term and no linear SES term.**
- Cohort split: one lifecycle score $\theta_i$ (rooms, daycare saturation, age, household size, a
  positive-part interaction, a building random effect), a softmax over the three cohorts, a
  multinomial of the apartment's total.
- The building's counts are the sums over its apartments, so the expected count is proportional
  to `n_apartments`. The random effects are returned by the simulator but are not dataset columns.

**Preprocessing.**
- `ShareTransformer(("3_rooms","4_rooms","5_rooms","6_rooms"), reference_column="3_rooms")`: shares
  over the row sum, the 3-room share dropped, the counts dropped.
- `ExposureTransformer("n_apartments")`: the raw count as the exposure.
- Trees: every feature passed through, `school_status` one-hot, `n_apartments` kept as a feature.
  GLMs: standardize `ses`, `avg_household_size`, `median_age`; shares centered then divided by
  0.1; daycares divided by 2; `n_apartments` not a feature (exposure only). Candidate variants add
  SES² around 0, a relative-saturation daycare transform, and share interactions.

**Models.**
- `CountModel`: $\hat\mu_b = E_b \hat f(x_b)$. LightGBM and `PoissonRegressor` fit the rate
  `y / exposure` with `sample_weight=exposure`; NB2 takes the raw exposure as a log offset.
- Model 1 (`IndependentCohortModels`): one `CountModel` per cohort. Families `lgbm_poisson`,
  `lgbm_gaussian`, `poisson_glm`, `nb2`.
- Model 2 (`TotalTimesProbabilityModel`): $\hat C_{b,k} = \hat\mu_b \hat p_{b,k}$; the total is a
  `CountModel` on the cohorts' sum; the probabilities are a classifier (`logistic` or `lgbm`) on
  weighted categorical rows, with optional calibration on building folds; no exposure.
- Model 3 exists only in the old stack (`models/bayesian_components.py`): NB2 total with a
  neighborhood random effect, Dirichlet-multinomial composition, Pyro NUTS.

**Tuning.** Optuna TPE, no pruning, 100 trials (10 startup), 5-fold CV inside the training part,
objective the pooled (composite) RMSE over all building × cohort cells, mean over folds. 8 Model 1
studies and 16 Model 2 studies (family × exposure on/off). Selection on the validation part, then
a refit on train + validation and one test evaluation. Bootstrap: 1,000 resamples of
neighborhoods, percentile 95% CI, paired differences.

**Results.**
_The old store's numbers, on the old data: superseded (§3)._

- Best runs: Model 1 `lgbm_gaussian` with exposure (validation RMSE 4.5858); Model 2
  `lgbm_poisson` + `logistic` with exposure (4.4941).
- Test composite RMSE 4.2118 against 4.1603; the difference −0.0516, CI [−0.130, 0.027]. Only the
  composite log loss's interval excludes 0.
- Both under-predict the test total: 7,062 and 7,044 against 7,399. Kindergarten bias is largest.
- Importance (composite, both models): `avg_household_size` first, `median_age` second, then
  `6_rooms_share` and `ses`. `n_apartments` ranks 5–8 of 9 by permutation and 7–9 by SHAP.
- GLM runs without the exposure: validation RMSE 5.40–5.44 against 4.61–4.66 with it. LightGBM
  without it: 4.656 against 4.586.

**The `n_apartments` hypothesis (S5c tests it).** Permutation importance and SHAP keep each row's
exposure fixed while the `n_apartments` column is shuffled. The size effect is carried by the
exposure, so the measurement shows only departures from proportionality, which the simulator does
not have. In `test_shap_values.csv` the `base_value` correlates 1.0 with `n_apartments`.

## 5. Workflow

- The user commits and pushes; a draft PR after S0's commit. Commit messages in a `text` block,
  no `Co-Authored-By` line, no "Generated with" line.
- One sub-task per session, on the model §6 names. At each stop the next session's prompt is
  printed in the chat as one block (the opening of §8, a blank line, the sub-task's text), with
  the model to select named above it.
- At each stop: the diff, the check's output, the commit message, and §9 updated. On the
  sub-tasks marked "review", an independent review subagent runs before the stop and its findings
  are reproduced before being fixed.
- Scripts and their outputs live in `.mlflow-check/summary/` (git-ignored), run with
  `~/.venvs/age-group-prediction/bin/python`. One script per sub-task. Each check runs once.
- If a plan assumption breaks, the session stops and reports with the evidence.
- No file under `src/` or `notebooks/` changes in S0–S8b, so the test suite is not rerun. A
  simulator step is never done on this branch.
- **The section 2 loop (P13), per sub-task S1c.k:** write part k, run the check, run the review,
  then analyze part k+1 with the user. The user decides: keep, or a simulator step.
  - **Keep:** the decision is recorded in §9, and the session prints S1c.k+1's prompt.
  - **A step:** the findings are recorded in §9, and the session prints the step's planning
    prompt (§8) with the findings in it. The step is planned and built from `main`, in its own
    PR. After it merges, the user merges `main` into this branch, and S1c.k+1 starts.

## 6. Sub-tasks

> **S5a–S9 are replaced by `docs/NEXT_PHASE_PLAN.md` (2026-11-28).** S3a–S4b stay here and run
> after that plan's B2 and C5. This plan's §9 also records that plan's sub-tasks done on this
> branch (AS1, AS2, F1, C6, C7, D1–D3, C8a, C8b).

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| S0 | Setup: branch, plan doc, environment checks | Sonnet 5.5 (done by the planning session) | no | ✅ |
| S1a | Skeleton + section 1 (task and settings) | Sonnet 5.5 | no | ✅ |
| S1b | Section 2 (data generation process) | Opus 5.5 | yes | ✅ |
| S1c.1 | Section 2.1 (neighborhoods, the step-1 model); then the analysis of 2.2 (buildings per neighborhood, apartments per building, the room mix) | **Fable 5.2** | yes |✅ |
| S1c.2 | Section 2.2 (buildings); then the analysis of 2.3's first half (the hidden effects, the children count per apartment) | **Fable 5.2** | yes | ✅ |
| S1c.3 | Section 2.3, first half (the scaled values, the hidden effects, total children); then the analysis of the cohort split | **Fable 5.2** | yes | ✅ |
| S1c.4 | Section 2.3, second half (the cohort split); no analysis follows | Opus 5.5 | yes | ✅ |
| S1c.5 | Sections 2.4–2.5 (the old 2.5 removed), the section's opening, section 1's counts, every seed-42 number | Opus 5.5 (review Fable 5.2) | yes | ✅ |
| S2 | Section 3 (preprocessing); starts after S1c.5 | Opus 5.5 | yes | ✅ |
| S3a | Section 4.1–4.2 (exposure treatment, Model 1) | Opus 5.5 | yes | ✅ |
| S3b | Section 4.3–4.4 (Model 2, Model 3 placeholder) | Opus 5.5 | yes | |
| S4a | Section 5, part 1 (split, CV, tuner, objective, studies, search space) | Sonnet 5.5 | no | |
| S4b | Section 5, part 2 (metrics, bootstrap, selection, test, MLflow) | Sonnet 5.5 | yes | |
| S5a | Analysis: rebuild the two best models, score tables, best/worst buildings | Opus 5.5 | no | |
| S5b | Analysis: error and bias by size, cohort and feature bins | Sonnet 5.5 | no | |
| S5c | Analysis: the `n_apartments` test | Opus 5.5 | yes | |
| S5d | Analysis: the noise floor from the simulator | **Fable 5.2** | yes | |
| S5e | The PNGs | Sonnet 5.5 | no | |
| S6a | Section 6, part 1 (runs, best runs, scores, the difference) | Sonnet 5.5 | no | |
| S6b | Section 6, part 2 (permutation, SHAP, best/worst, biases) | Opus 5.5 | yes | |
| S7a | Section 7.1–7.2 (which model when, why they fail) | **Fable 5.2** | yes | |
| S7b | Section 7.3–7.4 (`n_apartments`, future steps) | **Fable 5.2** | yes | |
| S8a | Links, README entries, render check | Sonnet 5.5 | no | |
| S8b | Whole-document review against the code | **Fable 5.2** | is the review | |
| S9 | Promote the valued analyses to notebook 04 | planned separately | — | |

Why Fable on four: S5d derives expected building counts from the simulator's formulas, and a
mistake there silently misstates what is achievable; S7a and S7b are the interpretation, where a
wrong causal claim is the main risk; S8b is the one read not anchored on an implementing session.

Why Fable on S1c.1–S1c.3 (P13): each holds a realism analysis, which is the Fable consult the
realism plan requires per step (its R2), with real-world targets from Fable's memory (its R10). A
wrong verdict costs a whole simulator PR, or leaves an unrealistic model in. One Fable session
also avoids relaying the discussion with the user through a subagent. S1c.4 and S1c.5 only write
against the code, with a check and a review. The review subagent is Opus 5.5 in all five.

## 7. The sub-tasks in detail

### S0. Setup
Done when:
- [x] Branch `docs/project-summary` created from `main`.
- [x] This document written.
- [x] `find src notebooks configs docs .mlflow-check -flags +dataless`: 0 files.
- [x] `kaleido` not installed; the user chose matplotlib (P9).

### S1a. Skeleton + section 1 (Sonnet 5.5)
Create `docs/PROJECT_SUMMARY.md` with the 7 headings and their sub-headings (§2), a short "what
this document covers" note (the notebooks' path; results from the run at `da6afc9`), and section 1.
Done when:
- [x] `check_s1a.py` runs the simulator with the notebooks' overrides and the notebooks' split,
      and prints the building, neighborhood and apartment counts, the column list and the split
      sizes.
- [x] The setup table matches that output (expected 1,529 / 150 / 61,317 and 917 / 306 / 306).
- [x] Sections 2–7 hold headings only.

### S1b. Section 2, data generation (Opus 5.5, review)
Neighborhood; building (count, apartments, room mix: tilt → Dirichlet → multinomial); apartment;
total children (the NB2 log-linear mean with random effects); cohort split (lifecycle score,
softmax, multinomial); aggregation to the building. Values inline (P11), the dataset's column
table. Adapt `docs/SIMPLIFIED_MODEL_PLAN.md` §6; follow the code where they differ.
LaTeX per P10: no variable, transform or model is described in words only.
Done when:
- [x] Every generated variable has its formula, in draw order.
- [x] `check_s1b.py` reads every value written into section 2 and compares it with
      `configs/simulation.yml` plus the notebooks' overrides: zero mismatches, every value covered.
- [x] The section states what is hidden from the models (the random effects, apartment-level rows).
- [x] Review findings reproduced and fixed.

### S1c. Section 2, part by part (P13)
Five sub-tasks, S1c.1–S1c.5, in the loop of §5. The rules common to all five:
- **The user's notes (2026-11-24)** apply to every part:
  - ~~The explanations must be better throughout; each relation is motivated.~~ Replaced by P14
    (2026-11-25): concise, formulas first, prose only where it informs.
  - Each variable says what it represents (once).
  - No explanation of what clipping does.
  - P10, P11 and P14 hold.
- **One check script, `check_s1c.py`,** adapted from `check_s1b.py`. It grows by one part per
  sub-task and always checks every part written so far: each inline value against the config plus
  the notebooks' overrides, and no implementation detail. A later simulator step that changes an
  earlier part's value (as step 1 changed five downstream values) therefore fails the check, and
  that part is corrected in the same sub-task.
- **Population statements** (a mean, a correlation, a profile over bins) are checked on a large
  draw. **Numbers that depend on the seed-42 dataset** (building and apartment totals, realized
  ranges) are not written before S1c.5, when the simulator is final.
- Each sub-task updates its level's bullet in section 2's opening.
- **The analysis of the next part** reads that part's code and its current section text, and
  takes its row in `docs/SIMULATOR_REALISM_PLAN.md` §7 as leads. Per component it shows what the
  simulator does, what Israel looks like (with a confidence), what a change would do to the
  benchmark, and a recommended verdict. The user decides.
- One commit per sub-task, after the decision is recorded in §9.

### S1c.1. Section 2.1, neighborhoods; then the analysis of 2.2 (Fable 5.2, review)
Write 2.1 for the step-1 model: the five draws in the order of the realism plan's §2. Notes for
this part:
- SES: the neighborhood's low or high socioeconomic class, on a national index (relative to the
  whole population, not to the city: a global feature).
- Median age: the median age of the residents of neighborhood $j$.
- Why household size falls with median age and follows a reverse-J in SES, why daycares follow
  demand and purchasing power, why school status follows the demographics.

Leads for the analysis of 2.2: large-household, low-SES areas get larger apartments, where in
Israel they are crowded; building size may depend on the area.
Done when:
- [x] Each of the five draws has its formula with its values inline and its motivation.
- [x] `check_s1c.py` passes on 2.1.
- [x] Review findings reproduced and fixed.
- [x] The analysis of 2.2 is shown, and the user's decision is recorded in §9.

### S1c.2. Section 2.2, buildings; then the analysis of the children count (Fable 5.2, review)
Starts after 2.2's decision has taken effect (if a step: its PR merged into this branch). Write
2.2 for the simulator as it then is: buildings per neighborhood, apartments per building, the
room mix.
Leads for the analysis of 2.3's first half: the negative binomial's tail, the zero share (0.52
against about 0.60 real), the count too flat at small households.
Done when:
- [x] Each draw of 2.2 has its formula with its values inline and its motivation.
- [x] `check_s1c.py` passes on 2.1–2.2.
- [x] Review findings reproduced and fixed.
- [x] The analysis of the children count is shown, and the user's decision is recorded in §9.

### S1c.3. Section 2.3, total children; then the analysis of the cohort split (Fable 5.2, review)
Starts after the children count's decision has taken effect. Write the first half of 2.3: the
scaled values, the hidden effects of the building and the neighborhood, the expected count and
its draw.
Leads for the analysis of the cohort split: reference shares 40/35/25% against a real 27/38/35%
for ages 3–6 / 7–12 / 13–18; the household-size coefficient pushes large-household areas toward
high school, the opposite of Israel.
Done when:
- [x] Each term of the expected count is explained and motivated.
- [x] `check_s1c.py` passes on 2.1 through the first half of 2.3.
- [x] Review findings reproduced and fixed.
- [x] The analysis of the cohort split is shown, and the user's decision is recorded in §9.

### S1c.4. Section 2.3, the cohort split (Opus 5.5, review)
Starts after the cohort split's decision has taken effect. Write the second half of 2.3: the
building's second hidden effect, the lifecycle score, the cohort probabilities and their draw. No
analysis follows: 2.4–2.6 are derived from the parts above, not modelled.
Done when:
- [x] Each term of the score is explained and motivated.
- [x] `check_s1c.py` passes on 2.1–2.3.
- [x] Review findings reproduced and fixed.

### S1c.5. Sections 2.4–2.5, the opening, section 1's counts (Opus 5.5, review)
**First, the verification of the shortened 2.1–2.3** (P14, §9 "Shortening of 2.1–2.3"): if the
working tree still holds it uncommitted, show the user `git diff --stat` and the check's last
output, and ask for the user's review of 2.1–2.3. Each point the user raises is reproduced (or
read against the code), fixed, and the check rerun once if a checked sentence changed. The user
then commits, before 2.4 is touched.

**Then S1c.5, in P14's style** (formulas first; prose only where a formula does not show it; the
intuition for every non-trivial form and sign kept). Known points, from S1c.3–S1c.4 and the
shortening:
- The count is capped at 10 (2.3), so an apartment's expected count is slightly below $\mu_i$, and
  2.4's closed form $A_b e^{u_b + w_j} \sum_r s_{br} e^{\bar\eta_{jr}} p_k$ is not exact. Re-derive
  it with the cap, or state it as an approximation and measure the gap.
- 2.4 writes $N_{ik}$, 2.3 writes $N_{i,\mathrm{kg}}$; $\bar\theta_{jr}$ uses the new score.
- 2.5 omits the hidden values of 2.2 ($T_b$, $\rho_j$, $\tau_j$, $\varepsilon^{A}_b$).
- The apartment order's permutation draw is not mentioned in section 2.
- Section 1 and 2.6: the draw gave 1,523 buildings, 61,450 apartments and a 913 / 305 / 305 split
  (S1c.3's record); re-measure.

Rewrite 2.4 (the sums and the expectations, their constants re-derived), 2.5 (what is hidden) and
2.6 (the columns). **Changed by the user (2026-11-25):** the old 2.5 is removed, each hidden value
named where it is introduced; the old 2.6 becomes 2.5, the column table only; 2.4 keeps only what
is relevant (the exact form with the capped mean, the closed form as an approximation with its
gap); the seed-42 numbers are section 1's counts and 2.4's gap. Re-read section 2's opening against the finished parts. Add the seed-42
numbers left out of S1c.1–S1c.4, and correct section 1's counts and split sizes (stale at
1,529 / 61,317 and 917 / 306 / 306).
Done when:
- [x] `check_s1c.py` passes on all of section 2, and now also checks: the column table against
      the dataset, that every config key is covered, section 1's counts and split sizes, and
      every seed-42 number (by the user's decision: section 1's counts and 2.4's gap).
- [x] 2.4's closed form is checked against the sum over the apartments' expected counts.
- [x] Review findings reproduced and fixed.

### S2. Section 3, preprocessing (Opus 5.5, review)
`ShareTransformer` (the formula, the 3-room reference and why); `ExposureTransformer`; the
transform vocabulary in use; the feature × family table (trees, count GLMs, logistic) with formula
and motivation per feature; the candidate variants per family; where statistics are learned (the
training fold only); the validation checks.
LaTeX per P10: no variable, transform or model is described in words only.
Done when:
- [x] `check_s2.py` builds each candidate transformer from the notebook's declarations, fits it on
      the training part and prints its output columns; the doc agrees feature by feature (the user
      replaced the tables by one subsection per feature).
- [x] Every transform has a one-line motivation traced to `FEATURE_TRANSFORMATIONS.md` or a
      docstring (§9 S2), except the new household-size candidate, traced to S2's analysis.
- [x] Review findings reproduced and fixed.

### S3a. Section 4.1–4.2 (Opus 5.5, review)
4.1 `CountModel`: $\hat\mu_b = E_b \hat f(x_b)$; the weighted-rate form and its Poisson
equivalence to the log offset (the derivation); the Gaussian case; NB2 taking the raw exposure.
4.2 Model 1: the formulation, the four families (loss, link, penalty), motivation, trade-offs.
LaTeX per P10: no variable, transform or model is described in words only.
Done when:
- [x] `check_s3a.py` fits a Poisson GLM on the training part both ways (rate with weights, and
      offset) and prints the largest prediction difference.
- [x] Each formula's code line is listed in §9.
- [x] Review findings reproduced and fixed.

### S3b. Section 4.3–4.4 (Opus 5.5, review)
4.3 Model 2: total × probability; the multinomial likelihood identity (weighted rows); the
logistic and LightGBM classifiers; calibration on building folds; exact reconciliation;
motivation and trade-offs. 4.4 Model 3: the planned NB2 × Dirichlet-multinomial formulation from
the old stack, marked not implemented in the new stack, with a "to be added" note.
LaTeX per P10: no variable, transform or model is described in words only.
Done when:
- [ ] `check_s3b.py` rebuilds Model 2's best run and prints the largest
      $|\sum_k \hat C_{b,k} - \hat\mu_b|$ on the validation part.
- [ ] Each formula's code line is listed in §9.
- [ ] Section 4.4 is clearly a placeholder.
- [ ] Review findings reproduced and fixed.

### S4a. Section 5, part 1 (Sonnet 5.5)
The split and each part's role; 5-fold CV inside the training part; TPE (seeds, 100 trials, 10
startup, no pruning and why); the composite RMSE objective (the formula, why not a weighted sum,
why RMSE over the deviance); the 8 + 16 studies; the per-cohort transformer categoricals; the
search-space table.
Done when:
- [ ] `check_s4a.py` prints the search space drawn from `search_spaces.py` (parameter, range, log)
      and the settings from the final run's `settings.json`; the doc's tables agree.
- [ ] No superseded decision is stated as current (§3).

### S4b. Section 5, part 2 (Sonnet 5.5, review)
The six metrics with formulas; the grouped bootstrap (neighborhoods, 1,000 resamples, percentile
CI, the paired difference); run selection on validation; the refit on train + validation and the
single test evaluation; one paragraph on what MLflow holds.
Done when:
- [ ] Each metric's `scoring.py` line is listed in §9.
- [ ] The bootstrap settings are read from the final run's `settings.json`.
- [ ] Review findings reproduced and fixed.

### S5a. Rebuild, score tables, best/worst buildings (Opus 5.5)
`s5a.py` reads the final run's tables, rebuilds the two best models by the notebook's path (the
`read_tuning_run` / `rebuild_best_run` logic in `notebooks/04_model_inspection.py`, the builders
in `hyperparameter_tuning/builders.py`), refits on train + validation, and writes CSVs: the 24
runs' validation table; the best runs' validation and test scores with CIs; the difference table;
the best and worst 5 test buildings per model with features and true and predicted counts; the
test predictions for S5b–S5e.
Done when:
- [ ] The rebuilt models' test predictions equal `test_buildings.csv`.
- [ ] The score table equals `test_scores.csv` to the last digit.
- [ ] The tables are shown at the stop.

### S5b. Error and bias by size, cohort, feature bins (Sonnet 5.5)
`s5b.py`, from S5a's saved predictions: RMSE and bias by `n_apartments` quintile, by cohort, by
bins of household size and median age, by true-count bins; the children-per-apartment rate in the
train, validation and test parts (does the split explain the under-prediction?).
Done when:
- [ ] Each binning's rows sum to 306 buildings.
- [ ] The pooled bias equals `test_scores.csv`.
- [ ] The tables are shown at the stop.

### S5c. The `n_apartments` test (Opus 5.5, review)
`s5c.py`: permutation importance on the test part, with notebook 04's seed and repeats, in three
arms: (a) the feature shuffled, the exposure fixed (the existing measurement); (b) the exposure
shuffled, the feature fixed; (c) both shuffled together. Plus the exposure on/off pairs from the
24 runs and the correlation of SHAP `base_value` with `n_apartments`.
Done when:
- [ ] Arm (a) equals `test_importance.csv` for `n_apartments`.
- [ ] The three arms are shown at the stop, for both models, composite and per cohort.
- [ ] Review findings reproduced and fixed.

### S5d. The noise floor (Fable 5.2, review)
`s5d.py`: from the simulator's formulas and its returned random effects, the expected cohort
counts per test building (i) given the features and the true random effects, (ii) given the
features only. Their composite and per-cohort RMSE on the test part are the floor the models'
scores are read against. The derivation goes into §9.
Done when:
- [ ] Over many redraws of the outcomes for fixed buildings, the mean count converges to
      expectation (i).
- [ ] The oracle's RMSE and bias on test are shown next to both models' at the stop.
- [ ] Review findings reproduced and fixed.

### S5e. The PNGs (Sonnet 5.5)
`s5e.py`, matplotlib (P9), into `docs/figures/`: permutation importance (both models); a SHAP
beeswarm per model (total); predicted against true; error by size; the three `n_apartments` arms;
one worst-case waterfall. The user chooses which stay.
Done when:
- [ ] Each file opens and is under 300 KB.
- [ ] Every plotted value comes from S5a–S5d's output files or the final run's tables.
- [ ] The figures are shown at the stop.

### S6a. Section 6, part 1 (Sonnet 5.5)
The 24 runs table; the two best runs and their hyperparameters; validation and test scores with
CIs; the paired difference; validation against test.
Done when:
- [ ] `check_s6a.py` extracts every number in the part and matches it to S5a's files.

### S6b. Section 6, part 2 (Opus 5.5, review)
Permutation importance and SHAP (composite and per cohort, with the figures); train against
validation importance; best and worst buildings (what they have in common); biases by cohort,
size and bins. Descriptive only; the interpretation is section 7.
Done when:
- [ ] `check_s6b.py` matches every number to S5a–S5c's files and `test_importance.csv`.
- [ ] No causal claim appears in section 6.
- [ ] Review findings reproduced and fixed.

### S7a. Section 7.1–7.2 (Fable 5.2, review)
7.1 Which model when: what the intervals do and do not support; per-cohort differences;
reconciliation; cost; exposure sensitivity by family. 7.2 Why the models fail: the error against
the noise floor; variance growing with size; the hidden random effects; the under-prediction and
its cause as S5b measured it.
Done when:
- [ ] Every claim cites a table, a figure or an S5 number.
- [ ] Claims the numbers do not support are dropped or stated as open questions.
- [ ] Review findings reproduced and fixed.

### S7b. Section 7.3–7.4 (Fable 5.2, review)
7.3 Why `n_apartments` has low importance: the generating process, the exposure, what permutation
and SHAP hold fixed, S5c's three arms. 7.4 Future steps, each tied to a finding. Candidates:
Model 3 for uncertainty and neighborhood effects; a split grouped by neighborhood; importance
that moves the feature and the exposure together; distributional metrics; the total's bias.
Done when:
- [ ] As S7a.
- [ ] Each future step names the finding that motivates it.
- [ ] Review findings reproduced and fixed.

### S8a. Links and render (Sonnet 5.5)
Add the summary to `docs/README.md` and the root `README.md`. Check that every relative link and
image path resolves. Check the LaTeX in the VS Code preview and on the GitHub branch view (blank
lines around `$$`, no `_` clashes inside inline math).
Done when:
- [ ] `check_s8a.py` reports zero broken links and image paths.
- [ ] The render problems found are listed in §9 and fixed.

### S8b. Whole-document review (Fable 5.2)
A fresh session reads the summary against the code as a new reader would: wrong formulas, numbers
without a source, claims the results do not support, gaps. Findings reproduced, then fixed. Then
the PR description.
Done when:
- [ ] The findings and each one's resolution are listed in §9.
- [ ] The PR description is printed in the chat.

### S9. Promote the valued analyses to notebook 04
Planned separately after the user's review of S5: it changes the notebook and replaces the final
MLflow run.

## 8. Session prompts

Each session gets the opening, a blank line, then its sub-task's text.

**The opening:**

```text
We are writing docs/PROJECT_SUMMARY.md on branch docs/project-summary. Read
docs/PROJECT_SUMMARY_PLAN.md first: §1 decisions, §2 the outline, §3 sources and the doc/code
disagreements, §4 facts (leads to re-verify, not sources), §5 workflow, §7 your sub-task, §9 the
record. Rules: do only this sub-task; code wins over docs; write for a technical reader new to
the repo, with no implementation details in the summary (P11); scripts and outputs go in .mlflow-check/summary/ and run with
~/.venvs/age-group-prediction/bin/python; run each check once; change nothing under src/ or
notebooks/; do not commit. If a plan assumption breaks, stop and show the evidence. At the stop:
show the diff and the check's output, tick the sub-task's "done when" boxes and add its entry to
§9, write the commit message in a text block (no Co-Authored-By line), and print the next
sub-task's prompt (this opening, a blank line, its text) in one code block, naming the model to
select.
```

**Per sub-task:**

| Sub-task | Text after the opening |
|---|---|
| S1a | `Implement S1a: the skeleton and section 1 (task and settings), with check_s1a.py.` |
| S1b | `Implement S1b: section 2 (the data generation process), with check_s1b.py comparing the parameter table with configs/simulation.yml. Run an independent review subagent before the stop.` |
| S1c.1 | `Implement S1c.1: write section 2.1 (neighborhoods) for the step-1 model in docs/SIMULATOR_REALISM_PLAN.md §2–§3, with check_s1c.py (adapted from check_s1b.py) covering 2.1. Read §7 "S1c" first for the rules common to S1c.1–S1c.5. Run an independent review subagent (Opus 5.5). Then analyze section 2.2 with me (buildings per neighborhood, apartments per building, the room mix): is it realistic for Israel? Record my decision in §9 and print the prompt it leads to.` |
| S1c.2 | `Implement S1c.2: write section 2.2 (buildings) for the simulator as it now is, with check_s1c.py extended to 2.2. Read §7 "S1c" first for the common rules and §9 for 2.2's decision. Run an independent review subagent (Opus 5.5). Then analyze the first half of section 2.3 with me (the hidden effects, the children count per apartment): is it realistic for Israel? Record my decision in §9 and print the prompt it leads to.` |
| S1c.3 | `Implement S1c.3: write the first half of section 2.3 (the scaled values, the hidden effects, total children per apartment) for the simulator as it now is, with check_s1c.py extended to it. Read §7 "S1c" first for the common rules and §9 for the decision. Run an independent review subagent (Opus 5.5). Then analyze the cohort split with me: is it realistic for Israel? Record my decision in §9 and print the prompt it leads to.` |
| S1c.4 | `Implement S1c.4: write the second half of section 2.3 (the cohort split) for the simulator as it now is, with check_s1c.py extended to it. Read §7 "S1c" first for the common rules and §9 for the decision. Run an independent review subagent before the stop.` |
| S1c.5 | `First verify with me the shortened sections 2.1–2.3 (P14; §9 "Shortening of 2.1–2.3"; uncommitted in the working tree): show the diff stat and the check's last output, take my review points, reproduce and fix each, and wait for my commit. Then implement S1c.5 in P14's style: rewrite sections 2.4–2.6, re-read section 2's opening, add the seed-42 numbers and correct section 1's counts, with check_s1c.py extended to the columns, the config-key coverage and the counts. Read §7 "S1c" and "S1c.5" first (the known points: the cap at 10 and 2.4's closed form, the notation, 2.5's missing hidden values, the permutation draw). Run an independent review subagent before the stop.` |
| S2 | `Implement S2: section 3 (preprocessing), with check_s2.py printing each candidate transformer's output columns. Write it in P14's style (formulas first, prose only where a formula does not show it, only relevant information, as simple as possible). Before writing, have a Fable 5.2 subagent verify your plan and its assumptions against the code. Run an independent review subagent (Fable 5.2) before the stop.` |
| S3a | `Implement S3a: sections 4.1–4.2 (the exposure treatment and Model 1), with check_s3a.py for the Poisson rate/offset equivalence. Write it in P14's style (formulas first, prose only where a formula does not show it, only relevant information, as simple as possible). Before writing, have a Fable 5.2 subagent verify your plan and its assumptions against the code. Run an independent review subagent (Fable 5.2) before the stop.` |
| S3b | `Implement S3b: sections 4.3–4.4 (Model 2 and the Model 3 placeholder), with check_s3b.py for the reconciliation. Run an independent review subagent before the stop.` |
| S4a | `Implement S4a: section 5, part 1 (split, CV, tuner, objective, studies, search space), with check_s4a.py.` |
| S4b | `Implement S4b: section 5, part 2 (metrics, bootstrap, selection, test evaluation, MLflow). Run an independent review subagent before the stop.` |
| S5a | `Implement S5a: s5a.py only, no summary text. Rebuild the two best models, write the score tables and the best and worst buildings, and show the tables.` |
| S5b | `Implement S5b: s5b.py only, no summary text. Error and bias by size, cohort and feature bins, and the rate per part; show the tables.` |
| S5c | `Implement S5c: s5c.py only, no summary text. The three-arm n_apartments permutation test; show the arms. Run an independent review subagent before the stop.` |
| S5d | `Implement S5d: s5d.py only, no summary text. The noise floor from the simulator's expected counts, with the derivation in §9. Run an independent review subagent before the stop.` |
| S5e | `Implement S5e: s5e.py, the matplotlib PNGs into docs/figures/; show them so I can choose which stay.` |
| S6a | `Implement S6a: section 6, part 1 (runs, best runs, scores, the difference), with check_s6a.py.` |
| S6b | `Implement S6b: section 6, part 2 (permutation, SHAP, best and worst buildings, biases), descriptive only, with check_s6b.py. Run an independent review subagent before the stop.` |
| S7a | `Implement S7a: sections 7.1–7.2 (which model when, why the models fail). Every claim cites a number. Run an independent review subagent before the stop.` |
| S7b | `Implement S7b: sections 7.3–7.4 (n_apartments, future steps). Every claim cites a number. Run an independent review subagent before the stop.` |
| S8a | `Implement S8a: the README entries, the link check (check_s8a.py) and the render check.` |
| S8b | `Implement S8b: review the whole summary against the code as a new reader; reproduce each finding before fixing it; then write the PR description.` |

**A simulator step's planning session (P13).** Printed by an S1c session when the user decides a
part needs a step. It is a prompt of its own, without the opening above. Model: Fable 5.2. The
session fills in the three bracketed fields.

```text
Plan step <n> of the realistic simulator (<component>) in docs/SIMULATOR_REALISM_PLAN.md, on a
new branch from main (R9). Read its §1 (decisions), §7 (this step's known issues) and §8–§10
(how step 1 was split, prompted and recorded). The analysis that decided this step, from the
project summary's session: <findings>. Run a Fable design consult on the design and its values,
then write the step's plan in step 1's form: the model, the downstream consistency, the config,
the tests, the sub-tasks with a model each, the session prompts and a record entry. Do not
implement and do not commit; stop for my review of the plan.
```

After the step's PR is merged: merge `main` into `docs/project-summary`, then start the next
S1c sub-task with its prompt above.

**The rerun's planning session (P15).** A prompt of its own, without the opening. Model: Fable 5.2.
It is printed at S2's stop; after the rerun's PR and the guided run, merge `main` into this branch,
point §3 at the new store, check section 3.2 against the merged declarations, then start S3a.

## 9. Implementation record

### S0 (2026-11-23, the planning session)
- Branch `docs/project-summary` created from `main` at `bbe232b`.
- Offloaded files under `src`, `notebooks`, `configs`, `docs`, `.mlflow-check`: 0.
- Env: `kaleido` not installed; `plotly` 7.1.0, `matplotlib` 3.11.1, `shap` 0.53.0. Decision P9.
- This session ran on Fable 5.2, not Sonnet 5.5: it held the exploration's findings that §3 and
  §4 record.

### S1a (2026-11-23)
- Created `docs/PROJECT_SUMMARY.md`: title, scope note, section 1, headings only for sections 2-7
  (4.1-4.4, 7.1-7.4).
- `.mlflow-check/summary/check_s1a.py` (output in `check_s1a.out`) mirrors notebook 03's overrides
  (150 neighborhoods, rate 9.0), simulator, `ShareTransformer` and `Splitter("random")`. Output: 1,529
  buildings, 150 neighborhoods, 61,317 apartments, seed 42, split 917 / 306 / 306; raw columns
  `building_id, neighborhood_id, ses, avg_household_size, median_age, n_daycares_500m,
  school_status, 3_rooms..6_rooms, n_apartments, n_kindergarten, n_elementary, n_highschool`; after
  shares `4_rooms_share, 5_rooms_share, 6_rooms_share` replace the room counts. All as §4 expected.

### S1b (2026-11-23)
- Wrote section 2 of `docs/PROJECT_SUMMARY.md` with sub-sections 2.1 notation, 2.2 neighborhoods,
  2.3 buildings and room mix, 2.4 apartments and transforms, 2.5 total children, 2.6 cohort split,
  2.7 aggregation (the conditional expectation, proportional to `n_apartments` at fixed shares),
  2.8 what is hidden, 2.9 parameters (67 rows), 2.10 the dataset's columns. Formulas are in
  symbols; the values are in 2.9.
- Code facts not in §4: household size and daycares center age at `neighborhood.median_age_mean`,
  the outcome models at `features.median_age_reference`. The room-tilt pivot 4 is a literal
  (`features.py:107`), not `room_reference`. $A_b$ is rounded with `np.rint` before clipping.
  Notebook 01 uses `from_config`; notebooks 02–04 build the five components by hand (same result).
- Each formula's code: $S_j$ `neighborhood.py:86-96`; $M_j$ `:98-113`; $H_j$ `:115-136`;
  $D_j$ `:138-155`; $Z_j$ `:157-178`; $B_j$ `building.py:102-105`; $A_b$ `:154-165`;
  $q_j$, $\omega_{jr}$ `features.py:84-109`; Dirichlet and multinomial `building.py:210-220`;
  permutation `apartment.py:50`; transforms `features.py:8-43`, `outcomes.py:180-201`;
  $u_b$, $w_j$ `outcomes.py:90-99`; $\log\mu_i$ `outcomes.py:123-178`; NB2 `outcomes.py:224-234`;
  $v_b$ `outcomes.py:278-282`; $\theta_i$ `outcomes.py:306-324, 344-387`; $p_{ik}$
  `outcomes.py:326-342`; cohort multinomial `outcomes.py:295-300`; $C_{bk}$ `pipeline.py:39-71`.
- `.mlflow-check/summary/check_s1b.py` (output `check_s1b.out`), one run:
  (1) the parameter table against `configs/simulation.yml`, with the overrides read from notebook
  03's source: 67 rows, 0 mismatches. Every YAML leaf has a row; the two override lists are
  asserted empty and excluded. (2) The column table against the simulated dataset: equal names and
  order, 1,529 rows. (3) Beyond the plan: a numpy redraw of the dataset from section 2's formulas,
  in its stated order, with the values parsed from the doc's table. It is exactly equal to the
  simulator's dataset in every column and in $u_b$, $w_j$, $v_b$. (4) Beyond the plan: 2.7's
  closed form against $\sum_i \mu_i p_{ik}$: max abs diff 3.2e-14. The mean expected building
  total is 24.169 against 24.153 observed.
- Review (independent subagent): no errors in the formulas, values, draw order, 2.7 or 2.8. It
  reported 13 points; each one was reproduced against the code or the doc text, then fixed:
  (1) not all notebooks call `from_config`: reworded; (2) SES also acts through the daycares and
  the room mix; (3) clip caps values, it does not remove them: meanings and the notation row;
  (4) the reference neighborhood behind $\beta_0$ stated, and "per unit of its term";
  (5) $B_j$ added to the notation table, and "every other symbol is a constant" corrected;
  (6) the $s$ and $c$ clashes in $\mathcal N$ and clip; (7) the code name for $(x)_+$ is
  `np.maximum`; (8) $\tilde H_j$ defined once, and $h_0$ vs $H_{\mathrm{ref}}$ noted;
  (9) $\bar\eta_{jr}$, $\bar\theta_{jr}$ for the effect-free terms; (10) $x_b$ defined, and the
  effects' independence of $x_b$ stated; (11) the cohort expectation given the features
  written out, with only the integral over $v$ open; (12) the noise statement made precise;
  (13) `\{` in inline math replaced by `\lbrace`, and the inline formula with `\,` moved into a
  display block. The fixes changed only prose and the meaning cells of 2.9, which the check does
  not parse, so the check was not rerun.
- Length: section 2 is about 400 lines, 67 of them the parameter table. The whole document may
  pass P1's 600–900 lines; S8b decides.
- **Revision (2026-11-24, after the user's review; decision P11):**
  - The opening paragraph was replaced by a description and motivation of the levels, in draw
    order: neighborhood (the context); building (count, size, room mix); apartment (where the
    children are generated); building sums (the prediction level). It also says why the
    simulation runs per apartment and then sums.
  - The notation table and the 67-row parameter table were removed. Every formula now carries its
    values inline. Distributions are labeled ($\mathcal N(\mu=0, \sigma^2=1^2)$); linear formulas
    use plain coefficients explained in words.
  - Every implementation detail was removed (code calls, file and line references, config keys,
    notebook names), as was the link to `SIMPLIFIED_MODEL_PLAN.md`. Section 2 is now 2.1
    neighborhoods, 2.2 buildings, 2.3 apartments, 2.4 building sums and expectations, 2.5 what
    is hidden, 2.6 the dataset's columns, about 345 lines. The column table keeps its Symbol
    column, which maps each column to its formula.
  - `check_s1b.py` was rewritten and run once:
    - (1) 78 numbers in 27 formulas, read where the doc writes them, match the config plus the
      notebook's overrides, read from notebook 03's source: 0 mismatches. 67 of 69 config keys
      are covered; the 2 empty override lists are asserted empty.
    - (2) The column table equals the dataset's columns.
    - (3) 0 implementation-detail hits, and no backticked token other than a dataset column.
    - The first run's redraw was not repeated: the formulas are unchanged.
  - Second review (independent subagent): no errors in the formulas, values, draw order,
    expectations or hidden-variable claims. It raised 16 points:
    - Reproduced and fixed (13):
      - (1) three hidden effects, not two kinds.
      - (2) the 1.35 holds at 4 rooms and the room multipliers at household size 2.6; the
        interaction's 1.22 and 1.65 were added.
      - (3) the tilt also lowers the 4-room share.
      - (4) the $q_j = 1$ example lay outside the data (realized −0.57 to 0.60); it is now
        $q_j = 0.5$ (multipliers 0.78/1/1.28/1.65, shares 22/36/27/16%).
      - (5) $A_b$ is independent of the neighborhood features, not of the room counts.
      - (6) SES reaches the score indirectly.
      - (7) $w_j$ belongs to the neighborhood.
      - (8) $x_b$ defined.
      - (9) NB2 explained.
      - (10) the averaged factor is the constant 1.053.
      - (11) "building by building".
      - (12) a motivation for school status and for daycares in the score.
      - (14) the link to an outdated doc dropped.
    - Not reproduced (1): (13) "section 7.3 points nowhere". The heading exists; the forward
      references go to S8b's link check.
    - Kept by choice (2): (15) the Symbol column, flagged for the user; (16) `\mathbb 1`
      renders as a plain 1 in MathJax, which is acceptable, and the check's templates read it.
  - None of these fixes touched a formula block that the check reads, so the check was not rerun.
- **Paused (2026-11-24).** The user's notes on the revised section 2:
  - Opening: the two building bullets merged into one ("Building: the level we predict"); the
    "why simulate apartments" paragraph replaced by its hidden-effects sentence. Applied.
  - Section 2.1: the explanations are not good enough, and the neighborhood model itself was
    questioned:
    - household size against median age and SES;
    - daycares against age and SES;
    - the order of the draws.
  - Two Fable consults:
    - The negative age slope of household size is right: the median age counts the children.
    - Household size should follow a reverse-J in SES.
    - Daycares should follow demand (household size, young age) and purchasing power (SES).
    - Demographics come before facilities.
  - The user chose a realistic, Israel-calibrated simulator first (P12). The design, the values
    and the sub-tasks are in `docs/SIMULATOR_REALISM_PLAN.md`. Sections 2.1–2.6 are rewritten in
    S1c; the notes are in §7 S1c.

### Re-plan (2026-11-24, Fable 5.2; decision P13)
- The simulator's step 1 (neighborhoods) is merged as PR #29 (`876f045`), and `main` is merged
  into this branch.
- The user changed the order: section 2 is written part by part, and each part is analyzed for
  realism in Israel before it is written (P13). P12's "all simulator steps, then S1c" is replaced.
- S1c is split into S1c.1–S1c.5 (§6, §7), with a prompt each and a prompt for a simulator step's
  planning session (§8). The loop is in §5.
- `docs/SIMULATOR_REALISM_PLAN.md`: its status line and a note above its §7 now point to P13.
- No summary text was written.

### S1c.1 (2026-11-24, Fable 5.2; review Opus 5.5)
- **Section 2.1 written** for the step-1 model, and the neighborhood bullet of section 2's
  opening. The five draws in order, each with what it represents, its formula with the values
  inline and its motivation. The reference neighborhood (SES 0, median age 31, household size
  3.0) is introduced there.
- **The user's choices** (asked before writing):
  - formulas only: no population statistics (means, bands, correlations) in 2.1;
  - Israel named, and the lowest-SES areas as largely Haredi and Arab communities;
  - no real-world figures.
- **Symbols:** the noises are $\varepsilon^{M}_j$ and $\varepsilon^{H}_j$; the school weights
  are $\psi_{jz}$ ($\omega$ is taken by the room shares of 2.2).
- **Each formula's code:** $S_j$ `neighborhood.py:93-108`; $M_j$ `:110-126`; $H_j$ `:128-150`;
  $D_j$ `:152-169`; $Z_j$ `:171-204`.
- **`.mlflow-check/summary/check_s1c.py`** (output `check_s1c.out`), covering the opening and 2.1:
  - 35 numbers in 10 formulas against the config plus notebook 03's overrides: 0 mismatches;
    25 of 25 `neighborhood` keys covered.
  - Derived numbers: the six $e^x$ multipliers; the combined SES effect on household size
    ($-0.41$, $0.18$, minimum 1.139, written 1.1); the direct minimum (0.556, written 0.6); the
    daycare log-rate shift at SES −2.5 over all paths (+0.033, "roughly cancel"). 0 problems.
  - 0 implementation-detail hits, no backticked token, no explanation of clipping.
  - It ran twice: the review's fixes changed checked sentences and added two derived numbers.
- **Review (independent subagent, Opus 5.5):** no error in a formula, a value or the draw order.
  - Reproduced and fixed (3):
    - "it cannot fully separate their effects" overreached: the three features are correlated
      (about 0.6–0.75), not collinear. Now "harder to estimate than if they were independent".
    - "grow slightly again at the top" was said of the direct SES terms, where the rise is 40% of
      the fall. The direct minimum (0.6) and the combined reverse-J (minimum 1.1) are now stated
      separately.
    - "the daycares follow the population" ignored purchasing power, which at the lowest SES
      cancels the demand. The bullet, the daycare paragraph and the closing say so now.
  - Clarity points applied (4): the multipliers hold with the other values fixed; why a young
    neighborhood gets a planned school; why school status has no SES term; "the formulas of this
    section".
  - Expected, left for S1c.2–S1c.3: 2.2 and 2.3 still center on 2.6 and 37.
- **The analysis of 2.2** (`s1c1_analysis_2_2.py`, 400,000 neighborhoods; real-world figures from
  Fable's memory, not looked up):

  | Component | The simulator | Israel (confidence) |
  |---|---|---|
  | Buildings per neighborhood | $1 + \mathrm{Poisson}(9)$ | a sample-size setting, not a model |
  | Apartments per building | normal, mean 40.0, SD 11.9, skew 0.06, the same everywhere | right-skewed: many buildings of 8–24 apartments, few towers (medium); alike within a neighborhood (high); larger in younger, newer neighborhoods (low) |
  | Room mix | mean rooms 4.27 / 4.16 / 4.13 / 4.17 / 4.28 over five SES bands; correlation with household size 0.73, with SES 0.04; people per room 1.04 / 0.85 / 0.73 / 0.67 / 0.67 | apartment size rises with SES, and the poorest areas do not have the largest apartments (medium); about 1.3 people per room in Haredi and Arab areas (medium) |
  | Base shares | 30 / 38 / 22 / 10% for 3–6 rooms | 10–13% of homes have 1–2 rooms; 6 rooms nearer 3–5% in apartment buildings (medium) |
  | Between buildings | a share's SD 0.05–0.09 | probably larger (low) |

- **The user's decision (2026-11-24): a simulator step for 2.2**, covering the room mix and the
  building size. The room categories stay 3–6, with a lower 6-room share. Buildings per
  neighborhood and the between-building variation are kept. S1c.2 waits for that step's PR to be
  merged into this branch.

### S1c.2 (2026-11-24, Fable 5.2; review Opus 5.5)
- **Before the start:** the merge of `main` (`4a818da`, PR #30) was open, with one conflict in
  the status line of `docs/SIMULATOR_REALISM_PLAN.md`. It was resolved with `main`'s line (the P13
  pointer stays in the note above that plan's §7) and committed as `5c1cde1`.
- **Section 2.2 written** for the step-2 model, with the building bullet and the hidden-values
  paragraph of section 2's opening. In draw order: buildings per neighborhood, the two hidden
  neighborhood values, the hidden building type, apartments per building, the room tilt, the
  expected shares, the Dirichlet and the multinomial.
- **The user's choices** (asked before writing): the same as 2.1 (formulas only, Israel named, no
  real-world figures).
- **Symbols:** $\rho_j$ the tower propensity, $\tau_j$ the texture, $T_b$ the type, $m_b$ the
  type's median, $\varepsilon^{A}_b$ the building's deviation, $q_b$ the tilt (now per building),
  $\omega_{br}$ the expected shares (now per building). $\tilde M_j$ and $\tilde H_j$ are defined
  here on the new references (31 and 10; 3.0 and 0.75).
- **Each formula's code:** $B_j$ `building.py:109-128`; $\rho_j$, $\tau_j$ `:185-194`; $T_b$
  `:195-208`; $A_b$ `:209-224`; $q_b$ `:241-259` and `features.py:113-117`; $\omega_{br}$
  `features.py:118-120`; the Dirichlet and the multinomial `building.py:265-275`.
- **`check_s1c.py`** extended to 2.2 and run once, after the review's fixes (output
  `check_s1c.out`):
  - 62 numbers in 22 formulas against the config plus notebook 03's overrides: 0 mismatches; 50
    of 50 `neighborhood` and `building` keys covered (the two override lists asserted empty).
  - Derived numbers: 12 $e^x$ statements; the reference tower chance (0.0871, written 9%); the
    tilt change of a doubled building (0.2218, written 0.22) and of a tower (0.35); 12 statements
    in words; the worked example at SES 1 (multipliers 0.84 / 1 / 1.19 / 1.42, shares
    25 / 40 / 28 / 7%, computed with the simulator's own function). 0 problems.
  - 0 implementation-detail hits, no backticked token, no explanation of clipping.
  - New part 4: the 12 qualitative claims of 2.2 as signs on a large draw (20,000 neighborhoods,
    199,155 buildings): all hold. Size mean 40.7, median 32, skew 2.19; correlation with SES
    +0.19, with median age +0.14; intraclass correlation of log size 0.28; mean rooms 3.87 where
    SES is under −1.5 against 4.04 elsewhere. None of these numbers is in the text.
- **Review (independent subagent, Opus 5.5; its script in `review_s1c2/`):** no error in a
  formula, a value, a symbol or the draw order.
  - Reproduced and fixed (9):
    - "the strongest term, 0.35 per SES unit" compared coefficients in different units. Now the
      term's range over the SES scale (−0.875 to 0.875), and a tower's size term (0.35) against it.
    - "more than any single feature does" (the propensity) fails over SES's whole range. Now
      "more than one SES unit or a planned school does".
    - "Large poor households live in small apartments" claimed a household-level match that the
      model does not make. Now a statement about neighborhoods.
    - The worked example's tilt of 0.35 needs household size 3.0, which SES 1 does not give on
      average (2.77). The example now states both values.
    - $\tau_j$ was called a size; it is a log shift. Its factor per standard deviation (1.22) and
      the building deviation's (1.25) were added.
    - "Dividing by 2 keeps the shift gradual" replaced by the reading of $e^{q_b}$ and
      $e^{-q_b/2}$; the size term got a motivation.
    - The size term takes back part of the SES term at high SES: one sentence added.
    - The opening's bullet: the type sets the typical size, not the size; household size added.
    - "a long tail" is now "a smaller group of towers around 90".
  - Kept by choice (2): "6 to 10 floors" is the user's definition of a texture building (realism
    plan R12), not a statistic; `\mathbb 1` as in S1b.
  - Left for S1c.3: section 2.3 still defines $\tilde M_j$ on 37 and says $\tilde H_j$ uses 2.6,
    which now contradicts 2.2.
- **The analysis of 2.3's first half** (`s1c2_analysis_2_3.py`, the full simulator on 1,000
  neighborhoods at rate 9, seed 42: 410,300 apartments; it ran twice, the first output had a
  truncated table; real-world figures from Fable's memory, not looked up):

  | Component | The simulator | Israel (confidence) |
  |---|---|---|
  | Level | 0.89 children aged 3–18 per apartment | about 0.9–0.95 per household (medium) |
  | Zero share | 0.50 | about 0.60 (medium) |
  | Family size | 1.79 per apartment with children; 57% of them hold one child | about 2.4; one-child households nearer a third (medium) |
  | Tail | maximum 40; 1.0% hold 6 or more, 0.3% 8 or more, 0.11% 10 or more | 6 or more at about 1% is plausible (low); above 10–12 does not occur (high) |
  | Household size | 0.45 / 0.61 / 0.72 / 0.89 / 1.09 / 1.39 / 2.09 children at household size 2.05 / 2.43 / 2.82 / 3.23 / 3.70 / 4.21 / 4.98; slope 0.51 per person | size minus the adults: about 0.1–0.2 at 2.05, 1.0 at 3.2, 2.5–2.7 at 5.0; slope about 0.8–0.9 (high for the direction, medium for the levels) |
  | Rooms | 0.54 / 0.87 / 1.27 / 1.54 at 3 / 4 / 5 / 6 rooms | a 2–3 times gap is plausible (low to medium) |
  | Rooms × household size | where household size is over 4.5: 0.97 at 3 rooms, 5.78 at 6 rooms | an average near 6 is not plausible (medium) |
  | Hidden effects | SD 0.25 and 0.20; 35% of the variance of the log expected count; a building's total against its expectation: relative RMSE 0.40 from the features alone, 0.23 with the effects known | they exist (medium); their size cannot be calibrated from memory (low) |
  | Daycares, school status, median age | each at most a factor of 1.11–1.12 across its range | plausible as small associations (low) |

  - With the same expected counts, a larger dispersion lowers the zero share (0.48 at $\phi = 6$,
    0.46 for a Poisson draw), so the tail and the zero share need different fixes.
- **The user's decision (2026-11-24): a simulator step for the children count**, kept at the
  apartment level (the user asked whether to model the building directly; children belong to
  households, the room effect is an apartment's, and the sums give the building's behaviour).
  Its scope, kept simple at the user's request: **a stronger household-size relation** (children
  follow household size minus the adults; the rooms × household-size interaction is dropped if
  the stronger term makes it unnecessary) **and a cap on the count**. Not in the step: the zero
  share and family size (invisible in building sums; a two-part draw would be one more model
  part), the hidden effects' sizes, the main room effects, the daycare, school-status and
  median-age terms. S1c.3 waits for that step's PR to be merged into this branch.
- **A second decision, on 2.2's building size (the user's note, 2026-11-24):** the texture shift
  (SD 0.20, the neighborhood) and the building's deviation (SD 0.22) have about the same scale,
  so only 45% of the size variation of texture buildings is between neighborhoods, and texture
  buildings inside one neighborhood range from about 21 to 43 apartments. The building's
  deviation should be the smaller one: a neighborhood's buildings share an era, a plan and plot
  sizes, and the towers already give the contrast inside a neighborhood. **Decided: changed
  inside step 3**, to about 0.25 (neighborhood) and 0.15 (building), which keeps the combined
  log spread (0.29 against 0.30) and puts 74% of it between neighborhoods (a range of 23–38
  inside one). The figures are from the formula; the step's consult confirms the values on a
  draw. Section 2.2 is committed for the simulator as it is (0.20 with 1.22, 0.22 with 1.25);
  S1c.3's check fails on those two values and corrects them.

### S1c.3 (2026-11-25, Fable 5.2; review Opus 5.5)
- **Before the start:** the simulator's step 3 is merged (PR #31, `3ab0360`) and `main` is merged
  into this branch (`f14c3da`). Two stale status notes were corrected: this plan's header and the
  step-3 note of `docs/SIMULATOR_REALISM_PLAN.md`.
- **Section 2.3's first half written** for the step-3 model, from the heading to "The cohort
  split", with the apartment bullet of section 2's opening. In draw order: the values used, the
  two hidden effects, the expected count, the draw and its cap, one bullet per term, the two
  absent terms. The cohort-split half keeps its S1b text until S1c.4.
- **Section 2.2 corrected** (the second decision of S1c.2): $\tau_j$ has SD 0.25 (factor 1.28)
  and $\varepsilon^{A}_b$ SD 0.15 (factor 1.16), with one sentence on what the order means.
- **The writing choices** of 2.1 and 2.2 were assumed, not asked again (stated in the session's
  plan, which the user approved): formulas only, Israel named, no real-world figures.
- **Symbols:** $L_j$ the household term (the realism plan's $x_j$; $x_b$ is taken by 2.4), and
  $N^{*}_i$ the count before the cap. The room effects stay as indicators with their values. The
  SES² term (coefficient 0) is not in the formula; the text says there is no direct SES term.
- **Each formula's code:** $L_j$ `features.py:18-42`; $c_i$, sat `features.py:55-70`; $u_b$,
  $w_j$ `outcomes.py:92-101`; $\log\mu_i$ `outcomes.py:128-227`; the draw `outcomes.py:229-239`;
  the cap `outcomes.py:119-121`; $\tau_j$ `building.py:189-194`; $\varepsilon^{A}_b$ `:214-216`.
- **`check_s1c.py`** extended to 2.3's first half and run once, after the review's fixes (output
  `check_s1c.out`):
  - 82 numbers in 30 formulas against the config plus notebook 03's overrides: 0 mismatches; 67
    of 67 `neighborhood`, `building` and `total_children` keys covered (the two override lists
    asserted empty, the SES² coefficient asserted 0).
  - Derived numbers: 22 $e^x$ statements; 18 statements in words; the powers by rooms
    (1.15 / 1.0 / 0.85 / 0.70); the 6-to-3-room ratios (2.5857, 3.9748, 1.8308, written 2.59,
    4.0, 1.8); the doubling and halving household sizes; the saturation example. 0 problems.
  - 0 implementation-detail hits, no backticked token, no explanation of clipping.
  - Part 4 (2.2's 12 claims, 20,000 neighborhoods): all hold. The intraclass correlation of log
    size is now 0.377 (0.279 before step 3).
  - New part 5: 8 qualitative claims of 2.3's first half on one full draw (1,000 neighborhoods,
    411,814 apartments): all hold. Children ÷ ($H$ − 1.7) at 4 rooms is 0.92–1.08 of the middle
    band; the 6-to-3-room ratio is 3.65 where household size is under 2.6 and 1.81 over 4.5; zero
    share 0.510 against 0.469 for a Poisson draw; maximum 10; the household term's SD over
    apartments is 0.465 against 0.321 for rooms. None of these numbers is in the text.
- **Review (independent subagent, Opus 5.5; its script and output in `review_s1c3/`):** no error
  in a formula, a value, a symbol, a derived number or the draw order.
  - Reproduced and fixed (13):
    - "$H_j - 1.7$ is the part of the household that children fill" overreached: children aged
      3–18 are about 60% of it (0.92 children at an excess of 1.52, the realism plan's 12.2). It
      is now the excess over a household without such children.
    - "the household members beyond the adults" contradicted the definition of 1.7, which holds
      younger and older children too. Reworded in the bullet and in the opening.
    - The crowding example at household size 5.0 lay outside the benchmark's data (realized 1.80
      to 4.57). It is now 4.5, with a ratio of 1.8.
    - "the few families with children live in the large apartments": now "are concentrated in",
      and the small ones "mostly" hold singles and couples.
    - The opening's "the small apartments are full too": now "hold many children too".
    - "many hold no children" tied the zeros to the overdispersion, which adds only 4 points
      (0.510 against 0.469). Now "somewhat more of them".
    - "Building size acts only through the room mix" holds inside a neighborhood. Across
      neighborhoods large buildings stand where households are smaller; both are now said.
    - The paths of SES: "mainly through the household size, and also through the other
      neighborhood values and the room mix".
    - Which step uses $\tilde M_j$ and which $\tilde H_j$.
    - 0.41 is the baseline, not a typical apartment.
    - "exactly proportional" holds with the other terms fixed.
    - 2.2: "smaller than the neighborhood's texture" compared two draws; now their standard
      deviations (0.15 against 0.25), and $\tau_j$ is called the shift.
    - 2.2: "every building there is $e^{\tau_j}$ times larger": now its size is multiplied.
  - Kept by choice (1): $\mu$ in $\mathcal N(\mu=0, \ldots)$ next to $\mu_i$; the label is P11's
    form.
  - Left for S1c.5: section 1's counts are stale (the draw now gives 1,523 buildings and 61,450
    apartments); the apartment order's permutation draw is not mentioned in section 2.
- **The analysis of the cohort split** (`s1c3_analysis_cohort.py`, the full simulator on 1,000
  neighborhoods at rate 9, seed 42: 411,814 apartments, 361,885 children; it ran three times,
  the first two stopped on a wrong attribute and a missing column; real-world figures from
  Fable's memory, not looked up):

  | Component | The simulator | Israel (confidence) |
  |---|---|---|
  | Level | 40 / 34 / 26% kindergarten / elementary / high school | about 27 / 38 / 35% for ages 3–6 / 7–12 / 13–18 (medium-high): the bands are 4, 6 and 6 years wide, so a stable population gives 25 / 37.5 / 37.5, and 2% yearly growth 28 / 38 / 34 |
  | Household size (+0.15) | flat: kindergarten 36–41% in every household-size band, 39% over 4.5 | a mild tilt to the young where households are large: about 31 / 38 / 30 at 4% growth (medium) |
  | Median age (+0.25) | kindergarten 43% to 30%, high school 24% to 37%, youngest to oldest band | right direction (high), plausible size (medium) |
  | Rooms (+0.30) | the strongest term: kindergarten 53 / 43 / 32 / 22% at 3 / 4 / 5 / 6 rooms | right direction (medium); a 30-point gap is probably too wide (low) |
  | Daycares (−0.20) | kindergarten 35% with none, 42% with 5–7 | plausible, small (medium) |
  | Rooms × age bonus (+0.12) | mean +0.01, 95th percentile +0.07 of a score whose SD is 0.36 | negligible |
  | Building effect (SD 0.20) | SD of a building's expected kindergarten share 0.082, from the features alone 0.050; observed 0.113 (buildings with 20 or more children) | buildings fill with one generation of families (medium-high); the size cannot be calibrated (low) |
  | Planned school, tower-sized buildings | no effect: kindergarten 41% against 39–40%, and 40.3% against 39.9% | new neighborhoods and new buildings hold younger children (medium) |

  - **The household-size lead is overstated.** The coefficient only cancels the median-age term
    in large-household areas (median age 21). At 0 the kindergarten share would be 52% where
    household size is over 4.5 against 32% under 2.2, and at −0.15 it would be 64% against 26%.
    About +0.10 gives the mild real tilt.
  - With reference shares of 27 / 38 / 35% the realized shares are 28 / 37 / 36%. The totals do
    not change; only the split between the three targets moves.
- **The user's decision (2026-11-25):** asked to choose between a values-only step, a fuller step
  and keeping the model, the user answered: it does not have to be exact; add relations where
  they make the model more realistic, without overcomplicating. **A simulator step for the cohort
  split**, with the scope chosen by this session under that instruction:
  - the reference shares move to about 27 / 38 / 35%;
  - one new relation: a planned school shifts the split toward kindergarten (a new, growing
    neighborhood);
  - the rooms × age bonus is dropped, so the score keeps five terms;
  - the household-size coefficient is re-checked by the step's consult (about +0.10), and the
    room coefficient's size with it.
  - Not in the step: a building-size term (the consult may propose it, the default is no), the
    building effect's SD, the daycare and median-age terms.
  S1c.4 waits for that step's PR to be merged into this branch.

### S1c.4 (2026-11-25, Opus 5.5; review Opus 5.5)
- **Before the start:** the simulator's step 4 is merged (PR #32, `81c8cc5`) and `main` is merged
  into this branch (`862a682`).
- **Section 2.3's second half written** for the step-4 model, from "The cohort split" to section
  2.4, with the apartment bullet of section 2's opening (how old the children are). In draw order:
  the three cohorts with their age bands (3–6, 7–12, 13–18), the hidden building effect $v_b$, the
  life-cycle score and one bullet per term, the probabilities, why the reference probabilities are
  22.5 / 38.5 / 39.0%, the multinomial, the three absent terms (SES, an existing school, building
  size).
- **The user's choice** (asked before writing): state the population split, about 27 / 38 / 35% of
  all children, to explain the reference probabilities, with the band widths (4, 6, 6 years) as
  the reason kindergarten is smallest; checked on a large draw, no Israeli statistic cited.
- **Symbols:** $v_b$, $\theta_i$, $p_{i,k}$ and $\mathbf p_i$ as before; the subscripts kg / el / hs
  are now defined at their first use in 2.3. The score reuses $c_i$, $\mathrm{sat}(D_j)$,
  $\tilde M_j$ and $\tilde H_j$. One worked number: a planned school multiplies the odds of high
  school against kindergarten by $e^{-(1.0 + 1.1) \cdot 0.25} \approx 0.59$.
- **Each formula's code** (`src/student_simulator/outcomes.py`): $v_b$ `:284-288`; $\theta_i$
  `:312-330` with its features `:350-380` and coefficients `:382-390`; the probabilities
  `:332-348`; the multinomial `:301-306`.
- **`check_s1c.py`** extended to the cohort split (output `check_s1c.out`). It ran four times:
  the review's fixes changed three sentences that it reads and added two claims (second run); the
  user's crowding note added a checked sentence (third run), whose check had a sign error in its
  own diagnostic, the product term (fourth run). The text was right in both runs.
  - 93 numbers in 33 formulas against the config plus notebook 03's overrides: 0 mismatches; 78
    of 78 `neighborhood`, `building`, `total_children` and `cohort` keys covered.
  - Derived numbers: 10 cohort statements in words; the probabilities at $\theta = 0$ from the
    simulator's own softmax; the planned school's odds (0.5916, written 0.59). 0 problems.
  - 0 implementation-detail hits, no backticked token, no explanation of clipping.
  - Parts 4 and 5 unchanged: all claims hold.
  - New part 6: 14 claims of the cohort split on part 5's draw (1,000 neighborhoods, rate 9,
    seed 42, 361,885 children), all hold:
    - the split 27.1 / 38.1 / 34.8% (written 27 / 38 / 35); planned schools in 18.8% of the
      neighborhoods; mean score −0.149 (−0.135 by children);
    - kindergarten 34.8 / 28.3 / 22.5 / 17.4% at 3–6 rooms, 33.0% to 18.9% over six median-age
      bands, 29.8% with 5 or more daycares against 22.9% with none, 34.0% where a school is
      planned against 25.3% (32.9% against 24.4% at median age 28–34), 31.2% where household
      size is over 4.5 against 26.4% at 3.0–3.45;
    - in that household comparison the child-weighted score changes by −0.241 (median age),
      −0.046 (rooms), −0.011 (daycares) and +0.118 (household size);
    - over the 5th to 95th percentile scores (−0.674 to 0.381), elementary moves from 38.0% to
      34.0%, kindergarten from 43.6% to 13.6% and high school from 18.4% to 52.4%;
    - the cohorts sum to $N_i$; corr($u_b$, $v_b$) −0.003 over 10,050 buildings; the SD of a
      building's expected kindergarten share is 0.078 with $v_b$ and 0.054 from the features alone.
- **Review (independent subagent, Opus 5.5; its script and output in `review_s1c4/`, with this
  session's reproduction in `review_s1c4/s1c4_repro.py`):** no error in a formula, a value, the
  draw order or a derived number.
  - Reproduced and fixed (9):
    - Error: "younger and have more daycares" gave the wrong reason. Large-household
      neighborhoods have about the same number of daycares (term change −0.011); the score falls
      through median age and rooms. Now "younger (section 2.1) and have smaller apartments
      (section 2.2)", and part 6 checks the decomposition.
    - Error: "how many children a building holds says nothing about how old they are". Over
      buildings, children per apartment correlates +0.13 with the kindergarten share through the
      features. Now: a building with more children than its features explain does not, for that
      reason, hold younger or older ones.
    - "The weakest term" holds by spread over apartments (0.040 against 0.050 for daycares), but
      across household-size bands the term moves 0.19 against the daycares' 0.04. Dropped.
    - The household-size motivation talked about one family's oldest child. It is now about
      neighborhoods: a household grows as its children are born.
    - "A negative one younger children": the average score is negative, so this is now "a higher
      score means older children, a lower score younger ones".
    - "Each room above 4 adds 0.20" now also says that each room below 4 removes 0.20.
    - The split's reading: "of all the children" (27.1 / 38.1 / 34.8), not the mean probability
      (27.4 / 38.2 / 34.4).
    - kg / el / hs defined at their first use; "lifecycle" spelled "life-cycle".
    - The elementary probability is not fixed (it peaks at $\theta \approx -0.31$): now "moves
      less than the other two", which part 6 checks.
  - Left for S1c.5: 2.4 writes $N_{ik}$ where 2.3 writes $N_{i,\mathrm{kg}}$.
- **The user's note (after the stop):** in $\log\mu_i$ a large apartment in a small-household
  neighborhood gets a positive crowding term; should it not be the opposite? It is intended:
  together with the household term the effect is $(1 - 0.15\,c_i)\,L_j$, still negative for every
  room count, and the crowding term only sets how the drop is shared. At household size 2.2 the
  product term alone is $+0.287$ at 6 rooms, but a 3-room apartment expects 0.3333 and a 6-room one
  0.5123 of its reference-neighborhood count. At the user's choice, one sentence saying this was
  added to 2.3's crowding bullet (S1c.3's text), with its check in part 2.
- **Left for S1c.5:** sections 2.4–2.6 (2.4's expectations with the new score, 2.6's row count),
  section 1's counts and split sizes, the apartment order's permutation draw, every seed-42
  number.

### Shortening of 2.1–2.3 (2026-11-25, Opus 5.5; review Fable 5.2; decision P14)
- **The user's request:** make 2.3 shorter: formulas first, no explanation of obvious things,
  only what is relevant and informative. Asked for the scope, the user chose 2.1–2.3 now and the
  style for every later part (P14). Asked how far to cut: "clear, informative and concise". After
  the first draft: keep the intuition for everything non-trivial, so that each formula's
  derivation stays understandable.
- **Lengths:** 2.1–2.3 went from 462 to 330 lines (2.1 76, 2.2 113, 2.3 141). The prose went from
  369 to 237 lines; the 22 formula blocks (93 lines) are byte-identical, asserted by the rewrite
  script. Dropped:
  - restatements of a formula in words;
  - obvious motivations (larger households need rooms, the indicator's definition);
  - repeated cross-references;
  - the direct SES minimum of household size (0.6);
  - the per-year household-size slope in words;
  - the explicit "many buildings near 30 and a group of towers near 90";
  - the base shares in words.
- The crowding sentence of S1c.4's follow-up was kept, compressed.
- **Review (Fable 5.2, independent; its script in `review_shorten/check_claims.py`; this session's
  reproduction in `review_shorten/s1c_shorten_repro.py`).** Two passes: the second applied the
  user's intuition criterion. 22 items:
  - **Errors introduced by the shortening (3), reproduced and fixed:**
    - "buildings differ more between neighborhoods than inside one" lost "of the same type". Over
      all buildings the log-size variance is 0.148 within against 0.090 between; under 52
      apartments it is 0.025 against 0.049. Part 4 of the check now tests the typed claim.
    - The 9% tower chance lost "no planned school and $\rho_j = 0$": averaged over $\rho_j$ it is
      11.9%.
    - The room multipliers hold at household size 3.0 only, because of the crowding term.
  - **Intuition restored (9):**
    - why household size falls with median age;
    - why the texture $\tau_j$ exists;
    - why household size raises the odds of an existing school;
    - why the daycare, school and median-age terms of the count have their signs;
    - why the step to 6 rooms is small;
    - why rooms, daycares and median age have their signs in the score;
    - elementary as the pivot, being the middle cohort;
    - the size term taking back part of the SES term at high SES (towers by SES tercile 9.8 /
      15.9 / 26.5%);
    - the reason for $v_b$ (apartments sold within a few years), from this session's own pass.
  - **Clarity (5), applied:**
    - "raises … by 0.74" reworded;
    - "unmeasured draws" (draws read as samples);
    - the baseline sentence;
    - "against none" for the planned-school odds;
    - the exposure and section 7.3 references separated.
  - **Cuts (3), applied:**
    - 2.2's repeated sentence on the hidden values;
    - "the three counts sum exactly to $N_i$" (the multinomial's definition);
    - the concentration sentence, replaced by its scale: a 4-room share SD of 0.088 around 41%,
      written as about 9 points and checked.
  - **Withdrawn by the reviewer (1):** the cut of "the deviations multiply the size, because
    building sizes are right-skewed": it is the reason for the form.
  - **Not applied (1):** "a model cannot cleanly separate their effects" (optional). S1c.1's
    review replaced exactly that overreach.
- **`check_s1c.py`**, run twice: after the rewrite, and after the fixes, which changed checked
  sentences. The review's numbers were reproduced by a separate script
  (`review_shorten/s1c_shorten_repro.py`). The result:
  - part 1 unchanged: 93 numbers in 33 formulas, 0 mismatches, 78 of 78 keys; the two anchors in
    2.1's opening moved to "**reference neighborhood**";
  - part 2 mirrors the new text: 14 statements in words for 2.1–2.3's first half and 5 for the
    cohort split; the checks of removed sentences are gone;
  - part 4 lost the "near 30" claim and gained the typed between/within claim;
  - 0 problems; 0 implementation-detail hits; every claim of parts 4–6 holds.
- **The user's verification (2026-11-25, Opus 5.5; S1c.5's first step).** The shortening was
  already committed (`772accc`), not uncommitted as §7 assumed. The user's one point: the crowding
  bullet did not make clear why a positive product term still gives fewer children. At the user's
  choice it was rewritten:
  - the product term is a fraction of the household term, so the two combine into one power;
  - large apartments follow household size less steeply, in both directions;
  - at household size 2.2 the product term is $+0.29$ at 6 rooms against the household term's
    $-0.96$, an offset of 30%.
  - Before the rewrite, a Fable 5.2 subagent checked S1c.5's plan against the code (its script is
    `review_s1c5_plan/verify.py`); its points are in S1c.5's entry.
  - `check_s1c.py` part 2 reads the new wording and also checks $+0.29$ (+0.2867), $-0.96$
    (−0.9555) and 30% (30.0%). It ran once: 0 mismatches, 0 problems, 0 hits, every claim holds.

### S1c.5 (2026-11-25, Opus 5.5; verification and review Fable 5.2)
- **Before the start:** the user's verification of the shortened 2.1–2.3 rewrote the crowding
  bullet (committed `f932c41`; see "Shortening of 2.1–2.3").
- **The user's decisions (asked in the session):**
  - 2.4 states the exact expectation with the cap, then the familiar closed form as an
    approximation with its gap; the capped mean is $g(\mu)$ ($m_b$ is taken in 2.2);
  - 2.4 keeps only relevant information and is kept simple;
  - the old 2.5 ("what is hidden") is removed, provided each hidden value is named where it is
    introduced; the old 2.6 becomes 2.5, the column table only (no paragraph on repetition or
    ids, no seed-42 ranges).
- **A Fable 5.2 check of the plan, before the writing** (`review_s1c5_plan/verify.py`). Every
  point held: the crowding numbers, the exact form, proportionality with the cap, the
  permutation, section 1's counts. Applied:
  - the stated gap is the one of the formula shown (features only), not the effects-given one;
  - the symbol $g$;
  - $T_b$, $\varepsilon^{A}_b$, $\mathbf g_b$ and the apartments are declared hidden where they
    are introduced;
  - $\bar\eta_{jr}$, $\bar\theta_{jr}$ are defined by reference to 2.3, with no repeated
    coefficients;
  - the split settings are parsed in the check, since `check_s1a.py` hardcodes them;
  - this plan's stale counts and "2.4–2.6".
- **Written:**
  - **Section 1:** 1,523 buildings, 61,450 apartments, split 913 / 305 / 305. The sentence on
    the unit of prediction (it repeats the table) and two blank lines were dropped.
  - **Section 2's opening:** "The data are simulated…" dropped (it repeats section 1). The
    hidden-values paragraph now names the building values (type, size deviation, own room mix)
    and says they reach the children only through the observed room counts. It also says the
    three effects are independent of every feature and of each other.
  - **2.2:** "hidden" added to $T_b$, $\varepsilon^{A}_b$ and $\mathbf g_b$.
  - **2.3:** the apartments are not in the data, only their counts by rooms and their cohort
    sums.
  - **2.4:**
    - the sum $C_{b,k}$;
    - $\bar\eta_{jr}$, $\bar\theta_{jr}$ and $g(\mu_i) = \mathbb E[\min(N^*_i, 10)]$;
    - the exact expectation given the effects;
    - proportional to $A_b$;
    - the approximate total $1.053\,A_b \sum_r s_{br} e^{\bar\eta_{jr}}$, with what the exact
      sum holds instead and its gap (0.09% overall, at most 0.66% for one building);
    - the noise sentence.
    - Dropped: the per-cohort expectation given $x_b$ with its open integral over $v$, the list
      of four quantities, the sentence on the absent total column.
  - **2.5 (was 2.6):** the column table with one lead line. The ids' roles moved into their
    cells. The paragraph after the table was dropped.
  - **Not written:** the apartment-order permutation. It changes which random number an
    apartment gets, not any distribution, and the dataset keeps only building sums (P11, P14).
- **Each formula's code:** the cap `outcomes.py:119-121`; the NB2 draw `:229-239`; $\theta_i$
  `:312-330`; $p_k$ `:332-348`; the sums `pipeline.py` `aggregate_to_buildings`; the
  permutation `apartment.py:50`.
- **`check_s1c.py`**, extended and run once after the review's fixes (output `check_s1c.out`):
  - part 1 over all of section 2: 93 numbers, 0 mismatches; **85 of 85 config keys** (the
    `simulation` and `features` sections added; `apartment` asserted empty; every top-level
    section asserted checked);
  - part 2: the crowding numbers; the averaged factor (1.0526, written 1.053, also in the
    total's formula); the cap in $g$; 0 problems;
  - part 3 over sections 1–2: 0 hits; 18 backticked tokens, each a dataset column (part 7);
  - parts 4–6 unchanged: every claim holds;
  - **new part 7:**
    - the benchmark dataset built as notebook 03 builds it equals the stages' draw;
    - the column table equals the dataset's columns, and each Level matches (neighborhood
      columns constant within a neighborhood);
    - section 1's counts 150 / 1,523 / 61,450;
    - the split from the notebook's parsed settings (random, seed 42, 0.2, 0.2): 913 / 305 / 305.
    - 0 problems.
  - **new part 8:**
    - $\bar\eta$ and $\bar\theta$ are constant within (neighborhood, rooms);
    - the room-share form against the sum of $g(\mu_i)\,p_k(\theta_i)$ over the apartments: max
      abs diff 2.8e-14 over 1,523 buildings;
    - given the features (Gauss–Hermite over $u + w$), exact total 54,039.2 against the
      approximation's 54,086.4: 0.087% overall, 0.000% to 0.656% per building (written 0.09 and
      0.66);
    - given the effects (not written): 0.067%, worst 2.8%;
    - observed 51,932 against the effects-given 51,964.4 (0.9994).
    - 0 problems.
- **Review (independent subagent, Fable 5.2; its scripts in `review_s1c5/`):** no error in a
  formula or a number.
  - Reproduced and fixed (10):
    - check bug: `\mu` in a raw regex is a bad escape and would have crashed part 2
      (reproduced: `re.error: bad escape \m`);
    - check bug: the split sizes were searched in section 2's text, not section 1's (read: `flat`
      is built from section 2). After both, every regex literal outside the templates was
      compiled statically before the run;
    - "the exact value" was undefined: the sentence now says what the exact sum holds;
    - the opening's two "They" (the building values, the effects) are now named; the second is
      false of the building values, whose type depends on SES;
    - $\bar\eta_{jr}$ is "the log mean before the cap", since the apartment expects $g(\mu_i)$;
    - the noise sentence no longer points at the approximate total;
    - cuts in 2.4: the apartments sharing the building (2.3 says it), the absent total (section
      1 says it); a tighter middle;
    - cuts in the openings: section 2's first sentence, section 1's unit sentence, blank lines;
    - 2.3: the room counts are also sums, and they are observed;
    - part 8's room-share form uses the simulator's own $\bar\eta$, $\bar\theta$: a comment
      states what it tests. The reviewer's script computed them from the written formulas: 5.7e-14.
- **The user's note (after the stop):** the expectation in 2.4 was unclear: why a sum over rooms
  and not over apartments, and what $g$ and $p_k$ are. At the user's choice 2.4 now takes that
  path:
  - first the sum over the apartments, $\sum_{i \in b} g(\mu_i)\, p_k(\theta_i)$, with $g$ the
    apartment's expected number of children after the cap and $p_k(\theta_i) = p_{i,k}$ a child's
    cohort probability;
  - then why it groups by room count (inside a building, $\mu_i$ and $\theta_i$ depend only on the
    rooms);
  - then the grouped form, which uses only the observed room counts.
  - The check ran once more (its 2.4 regexes still match): 85 of 85 keys, 0 mismatches, 0
    problems, every claim holds, parts 7–8 with 0 problems (max abs diff 2.8e-14, gap 0.087% /
    0.656%).
- **Next:** S2 (section 3, preprocessing), Opus 5.5, in a new session.

### S2 (2026-11-25, Opus 5.5; plan check, analysis and review Fable 5.2)
- **A Fable 5.2 check of the plan, before writing** (read-only). Every number reproduced. Applied:
  - the size statements: the logistic model never sees size; with the exposure off a linear count
    model sees none;
  - the variants written exactly ($S_j^2$ raw beside the linear SES column; products of the
    transformed columns, $D_j/2$ uncentered);
  - the counterparts in section 2 worded as "of the same kind", not the same term;
  - the stale "simulator's 0.05" SES² coefficient (now 0.0) not carried over.
- **Section 3 written, then reshaped by the user four times:**
  - from two tables (base by family, candidates by family) to one table per feature;
  - then to per-feature bullets, with "the fitted statistics and checks" (old 3.3–3.4) removed;
  - then to one subsection per feature (3.2: SES, household size, median age, daycares, school
    status, room shares, number of apartments, interactions), with no per-model usage and each
    interaction motivated separately;
  - school status named as one-hot with none as the reference, and the "departures from
    proportionality" of `n_apartments` explained.
  - A Fable 5.2 check of the per-feature draft (`s2_draft_v4.md`) found, and the fixes applied:
    - an error: the "two pairs" read as household size × SES (they are two share interactions in
      one candidate);
    - SES² is not large at high SES in the simulator: the SES shift of household size is −0.10
      at SES 2 and positive only above about 2.28;
    - shares × household size had the wrong sign (the room effect is weaker where households are
      large: 0.143 / 0.095 / 0.058 at household size 2.2 / 3.0 / 4.5);
    - shares × median age stated a relation the additive score does not have.
- **The candidates analysis (Fable 5.2, `review_s2_candidates/`; the user's questions).** It fitted
  on the training part and scored on validation, with a cluster bootstrap and 40 fresh draws under
  a random and a grouped split.
  - A log form of household size is a real gain for the total: deviance 6.020 → 5.670 with
    $\log(H-1)$, 40 of 40 draws; reproduced independently (6.020 / 5.745 / 5.670 for $z(H)$,
    $\log H$, $\log(H-1)$).
  - Nothing else helps; SES² and median age² gain only under the random split. The probability
    model has almost no headroom (the true probabilities beat the base by 0.0006 per child).
  - `n_apartments` in the linear models: with the exposure its coefficient is −0.025 ± 0.034;
    without it $\log A_b$ rebuilds the exposure (coefficient 0.975, 99.6% of the gain). It stays out.
  - Caveat for section 7: the random split flatters neighborhood-level columns.
- **The user's decision (P15):** add $z(\log(H_j - 1))$ as a swap candidate for $z(H_j)$ in the
  count GLMs, in the rerun's PR; its reason is in 3.2. `check_s2.py` shows it is buildable from the
  existing transforms (center at 1, log, standardize), so no source change. It is marked "planned,
  not yet declared" in the check until that PR.
- **Each formula's code:**
  - the shares `preprocessing.py:19-86`; the exposure `:89-119`;
  - the plans `notebooks/03_hyperparameter_tuning.py:475-512`; the transformers `:528-704`;
  - $z$ `transforms.py:61-68`; centering `:71-78`; the square `:81-101`; $D/2$ and $/0.10$
    `:147-164`; the SES center `:200-220`; the saturation `:223-238`, `:306-362`; one-hot
    `:241-286`;
  - the products `transformer.py:79-109`; fitting on the fit rows `modeling/base.py:71-86`.
- **Each motivation's source** (`docs/FEATURE_TRANSFORMATIONS.md`):
  - the 3-room reference §2;
  - units near one SD §1;
  - z-scores §4.5;
  - SES² §3.1–§3.2, §4.2;
  - $D/2$ and the saturation §4.1;
  - the shares' common unit §4.3;
  - one-hot §4.6;
  - `n_apartments` §3.3, §4.4;
  - the interactions §6.1–§6.3, §8.5.4.
  - The household-size candidate: S2's analysis.
- **`check_s2.py`** (output `check_s2.out`). It ran five times, once per text version: after the
  first draft, the per-feature table, the bullets, the subsections, and the review's fixes. The
  final run's output:
  - 0: the benchmark built as notebook 03 builds it (1,523 buildings, split 913 / 305 / 305);
  - 1: notebook 03's two declaration cells rebuilt by AST and called (12 names; the two
    daycare-saturation candidates equal);
  - 2: each declaration fitted on the training part, with its columns and SDs;
  - 3: the base transformations against the fitted matrices, numerically;
  - 4: the families' lists, each candidate's fitted difference recomputed, and the planned
    candidate;
  - 5: every stated number;
  - 6: an invalid exposure raises; the Poisson GLM and NB2 without the exposure, and the logistic
    model, do not react to tripled size;
  - 7: 0 implementation-detail hits;
  - 8: sections 1–2 and 4–7 unchanged against `HEAD`.
  - 0 problems.
- **Review (independent, Fable 5.2; its script `review_s2/verify.py`):** no error; 15 points, each
  reproduced against its numbers.
  - Applied (13):
    - "base" numeric columns near one SD (the candidates are not rescaled);
    - the exposure only when switched on;
    - "and neighborhood values" in the proportionality;
    - the 6-room exclusion (34% against under 1% for every other size);
    - the linear models without the exposure know no size;
    - the tree classifier receives `n_apartments`;
    - no daycares in 7% of the buildings;
    - the log link, and why not 1.7 ($H_j \ge 1.8$);
    - one form for the local statistics;
    - the candidate's zero at $\bar D = 2.98$;
    - "household size itself bends with SES";
    - the dangling participle;
    - the cut "finite and positive" (and $E_b$, $\mu$ removed).
  - Partly applied (2):
    - the ≈ in $D_j/2 \approx (D_j - 0)/\hat\sigma_D$ is the user's own form, so it is kept;
    - the 0.84 correlation of the daycare products with the shares and the notation half-sentences
      are dropped as detail.
- **Next (P15):** the rerun's planning session (Fable 5.2, from `main`); then S3a.

### AS1 (2026-11-30, Opus 5.5; plan review Fable 5.2)
`docs/NEXT_PHASE_PLAN.md`'s AS1: section 2 rewritten for the simulator after steps 5–7, from the
lists of realism plan 14.10, 15.10, 16.10 and 17.1. Two choices of the user: the entry is here
(Q12), and AS1 also corrects section 1's apartment count, which `check_s1c.py` checks.
- **Measured first** (`.mlflow-check/summary/as1_numbers.py`, run once, `.out`), on the merged
  code:
  - seed 42: 150 neighborhoods, 1,523 buildings, **61,578 apartments** (was 61,450), split
    913 / 305 / 305; `project_type` between `school_status` and `3_rooms`, 16 columns;
  - large draws: mean household size 3.176; urban renewal 64.4% (20,000 neighborhoods); on 1,000
    neighborhoods the split 27.4 / 38.1 / 34.6 and the features' share of a building total's
    variance 0.830;
  - 2.4's gap: 0.05% overall, at most 0.40% for one building (was 0.09% and 0.66%).
- **Section 2, what changed:**
  - the opening: the project type in the building bullet and its effect in the apartment bullet;
    three hidden neighborhood values, no own room mix; the hidden values reach the children
    through the project type and the room counts;
  - 2.1: the reference household size 3.18, the mean; $0.18\,(S_j^2 - 1)$ and why; daycares 1.07
    and $(H_j - 3.18)$; school weights 0.585 / 0.185 / 0.230;
  - 2.2: the hidden plan $\kappa_j$ (SD 3.0); the project type $Y_b$ with 17.1's formula (1.2,
    +1.0 per decade, +1.0 existing school, −2.0 planned) and "about 64%"; the tower odds
    $-1.6 + 0.7\,S_j - 1.0\,\mathbb 1\{Y_b = \text{renewal}\} + \rho_j$ (17%); size larger "in
    new areas"; $\tilde H_j$ on 3.18, "4.5 adds only 0.18"; the Dirichlet layer removed;
  - 2.3: $L_j$ on 1.48; $u_b$, $w_j$ SDs 0.18 / 0.14; $\log\mu_i$ with −0.81, rooms
    0.43 / 0.76 / 0.89 and $+0.20$ for a new area (a "Project type" bullet: 18% fewer in
    renewal); the doubling and crowding numbers recomputed; "no building-size term" at a given
    neighborhood and project type (both places); $v_b$ SD 0.15; $-0.30$ for a new area in the
    score; reference shares 0.186 / 0.371 / 0.443; the new area's odds 0.53;
  - 2.4: $x_b$ with the project type; $\bar\eta_{br}$, $\bar\theta_{br}$ per building (the
    project type varies inside a neighborhood); 1.026; the gap; "the features explain about 83%";
  - 2.5: the `project_type` row. Section 1: 61,578.
  - Symbols: $Y_b$ (not $U_b$, beside $u_b$), $\kappa_j$.
- **`check_s1c.py`:** the new formulas and keys (90 of 90 covered); the removed keys gone; the
  3.0, 2.59 and SD literals read the config; the new-area term in the term lists; claims added:
  the mean household size, the renewal share, size in new areas, a third of buildings in a new
  area, the explained share; part 8 groups by building and rooms (by neighborhood it fails now:
  spreads 0.20 / 0.30 inside a cell, found by the Fable review). Ruff and py_compile clean.
  - **Run 1** (`check_s1c_run1.out`): one problem, a bug in the check: `0.15 / 0.20 == 0.75` is
    False in floating point. Fixed with `math.isclose`; the user chose one more run.
  - **Run 2** (`check_s1c.out`): 0 mismatches, 0 problems in every part.
- **The Fable plan review** (before approval): sound; the grouping of part 8 and 2.4, the second
  "no building-size term", the opening's bullets, $\rho_j$'s wording, the $U_b$ clash, the 2.59
  literal and the missing new-area term in the check's term lists: all taken.
- **For AS2** (section 3 against the data after steps 5–7, with `check_s2.py`):
  - 3.1 (`:510`): "missing in 34% of all buildings": the Dirichlet layer is gone (about 21% on a
    large draw, 15.2); re-measure;
  - 3.2's opening (`:517`): the trees take school status as **three** indicators and the project
    type as two (one-hot with every level, R43); the linear models drop the references (none,
    urban renewal);
  - a "Project type" subsection beside "School status": one-hot, reference urban renewal; it has
    a direct effect on the count and on the split (2.3);
  - the fitted numbers, all from the old data: SES −0.06 / 0.82 (`:527`), household size
    3.16 / 0.60 (`:535`), median age 30.7 / 5.6 (`:545`), $\hat\sigma_D = 1.93$ (`:549`),
    $\bar D = 2.98$ (`:552`), the 6-room share's SD 0.53 (`:564`), 7% with no daycares (`:594`);
  - "Number of apartments" (`:571`): "at fixed room shares and neighborhood values" needs "and
    project type".
  - Not found: "nine features" and "why subtract 3" are not in sections 3–7.
- **Other mismatch:** realism plan 15.10's "16 → 17 columns" is off by one: the dataset has 16.
- Not run: the test suite (no file under `src/` or `notebooks/` changed).

### AS2 (2026-12-01, Sonnet 5.5; plan and its Fable 5.2 review in an earlier session)
`docs/NEXT_PHASE_PLAN.md`'s AS2: section 3 for the data after steps 5–7 (AS1's list). Section 1
needed nothing more (AS1 corrected its apartment count); it and the P15 candidate's text are
untouched.
- **Section 3, changed** (old → new, seed 42: 1,523 buildings, 61,578 apartments, 913 training
  rows):
  - 3.1: buildings with no 6 rooms 34% → 20% (whole table); other sizes still under 1%;
  - 3.2's opening: the trees take school status and project type one-hot, every level kept (three
    and two indicators); the linear models drop one reference level of each ("The linear models
    are penalized" is now "They are penalized");
  - daycares: $\hat\sigma_D$ 1.93 → 1.92 (2 is still within 5%);
  - a "Project type" subsection after "School status": reference urban renewal; a direct effect on
    the count and on the split (2.3);
  - the 6-room share's scaled SD 0.53 → 0.43 (still the smallest: 0.85, 0.80, 0.43);
  - "Number of apartments": "at fixed room shares, neighborhood values and project type";
  - **not on AS1's list:** "Interactions" said only the shares differ between the buildings of a
    neighborhood; the project type does too. It gets no product: its effect in the simulator is
    direct.
- **Unchanged:** SES −0.06 / 0.82, household size 3.16 / 0.60, median age 30.7 / 5.6,
  $\bar D = 2.98$, no daycares 7% (training), the minimum household size 1.8.
- **`check_s2.py`:** the new sentences; indicator columns checked against (column, level) for
  both model kinds; the interaction sentence; a new claim, that the base linear columns differing
  within a neighborhood are the three shares and `project_type_new_area`; the eighth-daycare
  check now records a problem when it fails. S2's output kept as `check_s2_s2.out`.
- **Static:** `py_compile` clean. `ruff` reports 21 findings on lines this task did not edit
  (import order, unused `noqa`, `re.M`, one unused import, `exec`, three single-element slices),
  none on the new code; left as they are.
- **Check, one run** (`check_s2.out`): 0 problems in every part.
- Not run: the test suite (no file under `src/` or `notebooks/` changed).

### The rerun, after PR-B's merge (2026-12-01, Sonnet 5.5; plan, script and result checked by Fable 5.2)
The last part of `docs/NEXT_PHASE_PLAN.md`'s B2 (its record is that plan's §9). PR #37 is merged
and `main` is merged in (`a91e0e0`).
- **§3:** the results' store is the new one (24 tuning runs at `367bece`; no best runs' run or
  final run before C5); 1,529 → 1,523; the two notebook line ranges. §4's "Results" is marked
  superseded.
- **`check_s2.py`** (git-ignored): two checks expected the candidate to be undeclared (the count
  GLMs' candidate list and "planned, not yet declared"). The user chose to update them before the
  run. The list has the seventh name, and the new check tests notebook 03's own
  `count__log_excess_household`: `glm_base`'s columns, with only household size changed, to
  z(log(H − 1)). The old version is `.mlflow-check/rerun/b2_check_s2_before.py`.
- **One run** (`.mlflow-check/rerun/b2_check_s2.out`): 0 problems in every part.
  `PROJECT_SUMMARY.md` is unchanged. Not run: the test suite (no code or test file changed).
- Next: S3a and S3b can run; `NEXT_PHASE_PLAN.md`'s C1a on `feat/inspection-total-views`.

### F1, the result figures (2026-12-02, Sonnet 5.5; plan, script and result checked by Fable 5.2)
`docs/NEXT_PHASE_PLAN.md`'s F1, on `docs/project-summary` after PR-C (main `2e5b0d3` merged in).
Dataless check: 0 files.
- **Script** `.mlflow-check/summary/f1/f1_figures.py` (git-ignored; output `f1_figures.out`).
  Inputs: the final run's tables (`f1b7b2aa…`, test) and C's validation CSVs (`c1b/bias.csv`,
  `c1c/size_groups_predicted.csv`, `c2a/noise_parts.csv`); `truth_check.csv` is not read (Q16).
  Static: ruff and mypy clean. Fable's script review found no blocking bug; folded in: the chosen
  building is asserted, the size-group ranges are a caption, the floor's values sit above the caps.
  Run three times: the second moved the size-group caption (it overlapped the x label); the third
  followed Fable's review of the PNGs (no plotted value wrong): size_groups retitled "absolute
  error (RMSE, children)" with n and a note that the axis starts above 0, "true count" for
  "truth", the waterfall named "a building with the median total error", its labels on a white
  ground, the background rate described as the training background's mean. Not changed
  (for C6/C7): the test's largest quarter (23.4) rests on few buildings (three of 76 carry 45%
  of its squared error); the relative error (wMAPE) falls with size (0.26 → 0.22 on test); blue
  means "independent cohorts" except in the waterfall, where it lowers the prediction.
- **PNGs in `docs/figures/`** (50–100 KB each): `bias.png` (cohorts + total, both models, 95%
  interval; validation and test panels, shared axis); `size_groups.png` (the total's RMSE by
  quarter of the predicted total; validation and test; the largest quarter's ranges in the
  caption); `floor.png` (validation total RMSE against counting-only 5.73 / 5.73 and with
  household noise 7.53 / 7.21; model 10.70 / 10.62); `waterfall_typical.png` (test, independent
  cohorts, per apartment, ten bars); `importance.png` (test, composite RMSE increase when shuffled,
  ± SD of 10 shuffles; the SHAP panel was dropped).
- **The typical building** (rule: `n_apartments` in the middle half, 26–43, and |total error|
  closest to the median, 5.31; independent cohorts): **B_001179**, 34 apartments, true 16,
  predicted 21.3 (total times probability 20.4); cohorts predicted / true 4.0 / 4, 7.3 / 2,
  10.1 / 10. Base 0.930 children per apartment, prediction 0.627; base + bars matches within 1e-5.
  The elementary count is far off, which the building's title shows; no tie-break rule was added.
- **Dropped after the PNGs were shown (the user's decision):** `floor.png` is deleted; the floor
  goes into C7's text as a range (counting only 5.7, with household noise 7.5 (5.6–9.3), the
  models' 10.7; validation; estimated from the residuals, so the unavoidable part is bounded, not
  located). The script still draws it; delete `floor_figure()` before any rerun. Four PNGs remain.
- Next: C6 (Opus 5.5).

### C6, section 6 (2026-12-02, Opus 5.5; plan, drafts, scripts reviewed by Fable 5.2)
`docs/NEXT_PHASE_PLAN.md`'s C6 (S6a + S6b), on this branch. Dataless check: 0 files.
- **Section 6 written**, five subsections: 6.1 the 24 runs and the two best runs' tuned values;
  6.2 scores, bias (`bias.png`) and the paired difference; 6.3 by predicted size
  (`size_groups.png`), feature bins and the five worst; 6.4 permutation importance
  (`importance.png`) and SHAP per cohort; 6.5 the waterfall (`waterfall_typical.png`) with the note
  of `MODEL_INSPECTION.md` §5 and C3a's numbers. Every number names validation or test;
  descriptive only; observable only (Q16); no code names or run ids (P11).
- **Per cohort first (the user's decision, mid-task):** the first draft followed C5/F1 and showed
  only the composite and the total. The user: per cohort "is what we care about". Every table now
  has the three cohorts, the composite as the summary row, the total as one extra row
  (scores, differences, size quarters, the worst five's cells). Findings the total hid: on test the
  largest RMSE is elementary's (6.34 / 6.40); kindergarten has the largest wMAPE on both parts and
  is under-predicted in every test quarter; the only RMSE difference excluding 0 is kindergarten's
  on validation (−0.198 [−0.377, −0.016]), not on test; the log loss favours total times
  probability in every cohort.
- **`size_groups.png` redrawn** (`.mlflow-check/summary/f1/f1_figures.py`): a 2 × 4 grid,
  validation and test × the three cohorts and the total, each column its own scale.
  `floor_figure()` deleted, as F1's entry asked. One run (`f1_figures_c6.out`); the other three
  PNGs byte-identical (md5); 195 KB. The old script is kept as `f1_figures_before_c6.py`.
- **Scripts** (`.mlflow-check/summary/c6/`): `c6_rows.py` formats every table row from the store
  copy (`c5/mlflow_copy.db`, read-only), the best-runs and final runs' tables and C's CSVs;
  `check_c6.py` asserts each row is in the section, rebuilds every prose number, compares the two
  sets both ways, and tests the prose's claims. The extremes CSVs are read with their observable
  columns only. ruff and py_compile clean. **One run** (`check_c6.out`): 0 rows missing, 0
  numbers missing or unexpected, 0 claims failing.
- **Reviews (Fable 5.2), each finding reproduced before it was fixed:**
  - the plan: best buildings and feature bins missing; the test total's bias interval excludes 0;
    `n_apartments` is last on test only; the 45% is one model's; cut to five subsections;
  - the first draft (every number reproduced, none wrong): the check's regex on a wrapped
    "section 3.2" and on "holds 0"; bias by bins missing; "mid-sized" unsupported;
  - the per-cohort draft: the feature bins' RMSE is not monotone within the cohorts (e.g. high
    school by apartments 3.0, 4.7, 4.5, 4.4, 8.3), only the total's is; now "higher in the top bin
    than in the bottom one", the total bin by bin, both checked; "within 0.20–0.30" and "within
    −1.5 to +1.8" were false at the rounding (the wMAPE clause dropped, "about"); the five-per-leaf
    bound is total times probability's only; the worst five's school and project-type clause and
    the best five sentence dropped (no contrast against the 67% / 59% base rates).
  - Also found while writing: "the models differ most for high school" was wrong (household size
    differs more in absolute terms); now "several times more" for median age and project type,
    checked as a ratio of at least 3.
- **Not changed, for C7 or C8:** the waterfall's x label says "training background rows"; on test
  the background is 50 training and validation buildings (the text says so).
- Not run: the test suite (no file under `src/` or `notebooks/` changed).
- Next: C7 (Fable 5.2).

### C7, section 7 (2026-12-02, Fable 5.2; plan and script checked by Fable 5.2, draft reviewed by Opus 5.5)
`docs/NEXT_PHASE_PLAN.md`'s C7 (S7a + S7b), on this branch. Dataless check: 0 files.
- **Section 7 written**, four subsections: 7.1 which model when; 7.2 why the models fail (error
  against counting noise per cohort, the total's three parts and the floor as a range, size,
  validation against test, two open questions); 7.3 why `n_apartments` ranks low (what the methods
  hold fixed, the SHAP base, the arms table); 7.4 four future steps, each with its finding. Per
  cohort first; every number names validation or test; no code names or run ids (P11).
- **The user's answers (dialog):** simulator truth in two labelled "possible only in simulation"
  paragraphs, one closing 7.2 and one closing 7.3 (Q16); four future steps (Model 3, a split by
  neighborhood with the random-split caveat, importance moving the feature and the exposure
  together, `n_apartments` as the exposure only).
- **Dropped from S7a/S7b's lists:** cost (not measured); reconciliation (in both models the total
  is the cohorts' sum); distributional metrics (no finding); the total's bias as its own step (it
  is the open question on the test under-prediction; only repeated splits would answer it).
- **Check** (`.mlflow-check/summary/c7/check_c7.py`, git-ignored, in the form of `check_c6.py`):
  the two tables' rows rebuilt from `c2a/poisson_reference.csv` and `c3b/arms.csv`; every prose
  number rebuilt from C's CSVs and outputs and `rerun/b2_split_*`, or checked to be a number of
  section 6; the claims tested (intervals excluding 0, orderings, overlaps). Truth is read only for
  the two labelled paragraphs. ruff and py_compile clean. **One run** (`check_c7.out`): 227
  numbers, 0 missing, 0 unexpected, 0 problems.
- **Reviews, each finding reproduced before it was fixed:**
  - the plan (Fable 5.2): "all 24 runs" was 12; the agreement numbers are C2a's, not section 6's;
    "the exposure matters more than the model", the 19% spread as a prediction, a ranking of the
    cohorts' building parts and "the arms show no loss" were stronger than their numbers; "a point
    prediction cannot remove it" used the simulator's truth outside a labelled paragraph;
  - the script before its run (Fable 5.2): the table header's "95" would have been reported as
    unexpected; otherwise no mismatch;
  - the draft (Opus 5.5; every number reproduced, none wrong): "the low-end over-prediction is
    mostly the draw" did not follow from the overall bias (now "at least some"); "either role
    alone recovers it" holds for the RMSE only, and the deviance per cohort excludes 0 for
    elementary and high school in independent cohorts only; the size paragraph stated the curve's
    assumption as a fact; high school goes against "larger on test"; "at the top of the range"
    is "near the top" (the features-only value is not a strict floor); per-cohort numbers added
    for SHAP, the no-size arm and the log loss; the cohorts' building coefficients given as
    spreads (34% / 31%, 22% / 22%, 29% / 29%); added: the low end's standardised error excludes
    0, children per apartment per part, the floor over redraws;
  - the fixes (Fable 5.2): of the 5 split statistics outside the band, 4 are on validation and
    one on test (now said); the sign of the standardised error explained.
- **Not taken:** a relative size for the log-loss difference (no log-loss level in section 6).
- **For C8:** C6's note stands (the waterfall's x label says "training background rows"; on test
  the background is training and validation buildings). Sections 4 and 5 are still empty: 7.1
  refers to 3.1 and 3.2 for the exposure, and 7.4 to 4.4 for Model 3.
- Not run: the test suite (no file under `src/`, `tests/` or `notebooks/` changed).
- Next: D1 (Opus 5.5).

### D1, the stakeholder deck's content (2026-12-02, Opus 5.5; script and text reviewed by Fable 5.2)
`docs/NEXT_PHASE_PLAN.md`'s D1, on this branch. Dataless check: 0 files.
- **`docs/STAKEHOLDER_DECK.md` written:** per slide a title stating the takeaway, at most four
  bullets, the figure (or none) and a speaker note; three word formulas (a project's count, a
  building's count, a cohort's count, each with "equals"); no symbols, no code. Per cohort first,
  the composite named "the error over the three cohorts", the total one extra line; every result
  says validation or test; where one model is named it is total times probability, the best by
  validation. Sections 4 and 5 are empty: the models (slide 8) and the protocol (slide 9) are
  described from `INDEPENDENT_COHORT_MODELS.md`, `TOTAL_TIMES_PROBABILITY_MODEL.md`,
  `HYPERPARAMETER_TUNING.md` and notebook 03's settings (100 trials, 5 folds).
- **16 slides, not 13 (the user's instruction, mid-task):** concise, informative and clear; the
  slide count is not to be limited at the cost of clarity. The outline's slides 10–12 each held two
  points and two figures and became six: 10 the test scores per cohort; 11 the error against chance
  (the range of section 7.2 from the data alone, and one bullet labelled "possible only in
  simulation", Q16); 12 size (`size_groups.png`); 13 bias (`bias.png`); 14 importance
  (`importance.png`); 15 one building (`waterfall_typical.png`); 16 section 7.4's four steps with
  the random-split caveat (Q5).
- **The motivation (the user, mid-task):** test whether detailed building-level information
  improves the prediction, so that building predictions add up to a project (a block of
  buildings); part of the data is not available yet, hence a realistic simulation with
  environment factors. Slides 1–3 carry it. It is the project's motivation, not a measured result:
  slide 16 stays as section 7.4 (the user's answer). "Project" is a block of buildings, distinct
  from the project type (slide 1's note).
- **The user's answers (dialog):** the EDA figures D2 draws are **`eda_overview.png`** (slide 5:
  each cohort's count per building, and the apartments per building), **`eda_drivers.png`**
  (slide 6: children per apartment, one panel per cohort and one for the total, by household size,
  the share of large apartments and the project type) and **`eda_relations.png`** (slide 7: how
  strongly each pair of features moves together); `bias.png` sits on its own slide after size, not
  on the scores slide; slide 4's three-box diagram (neighborhood, building, apartment) is drawn as
  slide shapes in D3, no PNG.
- **For D2:** slides 6–7's bullets are readings that follow section 2; D2 confirms each against its
  figure and rewrites a bullet the data contradict. Fable flagged three to look at: slide 6's "in
  every cohort" (large households hold younger children, so check the high-school panel), slide
  6's title order, and slide 7's project-type bullet. No EDA number is in the deck yet.
- **Check** (`.mlflow-check/summary/d1/check_d1.py`, git-ignored): the form (16 slides in order,
  1–4 bullets, a figure line and a note each, at most four "equals", an allowlist of characters,
  no signed number); every number of a slide is a number of the summary sections it draws on
  (references and headings removed, signs dropped); slide 9's "100 settings" and "5-fold" against
  notebook 03; every bullet of the results slides 10–16 says validation or test; kindergarten,
  elementary, high school, total in that order; each PNG on its slide. ruff and py_compile clean.
  **One run** (`check_d1.out`): 16 slides, 3 word formulas, 97 numbers, 0 problems.
- **Reviews (Fable 5.2), each finding checked before it was folded in:**
  - the script before its run: the protocol check was vacuous (100 and 5 are in section 6 by
    coincidence; now an explicit phrase check); section references and headings counted as numbers;
    a blocklist of symbols missed signs (now an allowlist); the label check matched "tested";
    "total times probability" read as the total; a crash in place of a report on a missing slide;
    exit code 0 on failure;
  - the text: every number on slides 10–16 reproduced, none wrong. Blocking: slide 6's note said
    the models reach the data's order (by permutation the second is median age; now "also put
    household size first"). Also: slide 14's "ranks last" is a test result; "all under-predicted"
    holds for the totals only (high school in one building is over-predicted); "the best tested
    once" (both were); "as hard as real data" was stronger than section 2; the simulation bullet
    needs "from its features"; project type and school status defined on slide 2; slide 14's second
    driver is per cohort (SHAP), while the figure's second bar is median age (said in the note);
    slide 4's simulator statements now say "in the simulator" and "by construction";
  - the applied edits (Fable 5.2, a final read): no problem; its one polish, slide 14's three
    numbers named by cohort, was folded in after the check's run (words only, no number changed).
- Not run: the test suite (no file under `src/`, `tests/` or `notebooks/` changed).
- Next: D2 (Sonnet 5.5), after the user approves this content.

### D2, the deck's three EDA figures (2026-12-02, Sonnet 5.5; script, PNGs and bullets reviewed by Fable 5.2)
`docs/NEXT_PHASE_PLAN.md`'s D2, on this branch. Dataless check: 0 files.
- **Script** `.mlflow-check/summary/f1/f1_figures.py` (git-ignored; `... f1_figures.py eda` draws only the new
  figures, no argument keeps the four result figures; output `f1_eda.out`): the seed-42 benchmark built as
  notebook 03 builds it (150 neighborhoods, 1,523 buildings, 61,578 apartments, both asserted).
  **`eda_overview.png`** (80 KB): each cohort's count per building and the apartments per building, medians
  marked. **`eda_drivers.png`** (263 KB): children per apartment, a column per cohort and the total, a row per
  household size (quarters), share of large apartments (quarters) and project type; value labels, one scale
  for the three cohorts in a row, the total on its own. **`eda_relations.png`** (190 KB): rank correlation
  of nine features over the buildings (the existing/planned school cell blank). The four result PNGs are
  byte-identical (md5 before and after).
- **Bullets the data contradicted, rewritten:** slide 5 (median 32 apartments, the largest tenth 80 or more,
  not "30 and a tower three times as many"; shares 28/38/34%, not 27/38/35; urban renewal 63%, not 64%);
  slide 6 (children per apartment rise with household size in every cohort, true; the share of large
  apartments shows no steady rise, since it moves with SES, where households are smaller, so the "larger
  apartments hold more children" bullet was replaced; new-area buildings hold more kindergarten and
  elementary children per apartment but fewer in high school, 0.26 against 0.31, so "more and younger" became
  numbers by cohort; title no longer "apartment size ... matter"); slide 7 (daycares barely follow SES, 0.03,
  they follow age and household size; schools: existing and planned both sit in younger, larger-household
  neighborhoods; project type: 61% new area where a school is planned against 32%, almost unrelated to SES
  and median age). Slide 6's note says apartment size is mixed up with the neighborhood across buildings.
- **check_d1.py** (git-ignored): `FIGURE_NUMBERS` (the EDA numbers per slide, from `f1_eda.out`) joins the
  allowed numbers; the three EDA PNGs must now exist. Run twice, on the changed text (D1's run was on the old
  text; the second after the review's wording fixes): 16 slides, 0 problems.
- **Reviews (Fable 5.2), each finding checked:** the script before its run (histogram bins comb, quarter
  labels' left edge, project-type split and "rises" prints added, mixed-up legend and labels, usage guard;
  all folded in); the PNGs and bullets after (relations legend wrongly read -1 as "together"; schools,
  project-type and daycare bullets said more than the numbers; two blank cells; one scale for cohorts; value
  labels; all folded in, the figures redrawn once, numbers unchanged).
- Not run: the test suite (no file under `src/`, `tests/` or `notebooks/` changed).
- Next: D3 (Sonnet 5.5), after the user looks at the PNGs.

### D3, the deck's figures and the handoff to Claude Desktop (2026-12-02, Sonnet 5.5, then Fable 5.2; done 2026-12-10)
`docs/NEXT_PHASE_PLAN.md`'s D3, on this branch. Dataless check: 0 files.
- **First build rejected (the user).** A pptxgenjs script (`.mlflow-check/summary/d3.nosync/`) wrote a
  16-slide .pptx that pasted the markdown's sentences as bullets; its text check passed, but Keynote
  refused scripted export, so it was never rendered here. The user: "really bad". **Route changed to
  D3's second option:** the user builds the deck in Claude Desktop (Opus) from a prompt given in the
  chat, attaching `STAKEHOLDER_DECK.md`, the figures and the rejected draft (the example to avoid).
  The standard in the prompt: looks good, informative, concise, every element meaningful; on-slide
  wording may be condensed (numbers exact, full sentences in the notes).
- **Figures reviewed (Fable 5.2), the user's request.** Kept: `eda_overview.png`, `bias.png`. Not fit
  for stakeholders: `eda_drivers.png` (12 panels on one slide), `size_groups.png` ("RMSE", axes above
  0, two near-identical lines in 8 panels), `importance.png` and `waterfall_typical.png` (code names,
  a building ID, "background rate", values per apartment).
- **Deck versions drawn**, script `.mlflow-check/summary/d3/deck_figures.py` (git-ignored; reuses
  `f1/f1_figures.py`; output `deck_figures.out`; ruff clean; run twice, the second after label
  overlaps seen in the PNGs). The summary's four figures are untouched (`PROJECT_SUMMARY.md` uses
  them). New in `docs/figures/`: `deck_drivers_household.png`, `deck_drivers_large_apartments.png`,
  `deck_drivers_project_type.png` (one row of `eda_drivers.png` each, same numbers);
  `deck_relations.png` (each pair once, no diagonal); `deck_size_groups.png` (the best model only,
  four panels, validation and test lines, axes from 0, "error"); `deck_importance.png` (the best
  model, plain labels, values on the bars); `deck_waterfall.png` (in children: average 31.6 for 34
  apartments, pushes -7.9, -2.6, -1.8, +1.1, ..., predicted 21.3, true 16; plain labels, no ID).
  Deleted: `eda_drivers.png`, `eda_relations.png` (deck-only, replaced).
- **`STAKEHOLDER_DECK.md` now has 18 slides:** slide 6 became slides 6-8, one per driver (household
  size, large apartments, project type), with the old bullets' numbers and two read from the figure
  (the total's 0.42 to 1.30; 0.78 to 0.91); later slides moved up by two, cross-references updated;
  the figure lines name the deck PNGs; slide 17 says the figure is in children and quotes 7.9 and
  31.6. `check_d1.py` (16 slides, old file names) was not rerun.
- **After the user's questions on the figures (dialog answers):** the driver figures name the ages
  per panel, carry an x-axis title ("the buildings in four equal groups") and show the large-apartment
  share in percent; `deck_importance.png` shows both models (household size 3.31 and 3.99);
  `deck_waterfall.png` and `deck_size_groups.png` name their model, total times probability, the
  deck's best. The waterfall keeps the summary's building (34 apartments) under that model: average
  31.9, household size -9.8, predicted 20.4 (cohorts 3.4 / 7.5 / 9.5), true 16; its error 4.4 against
  a test median of 5.2. Slides 16-17 of the markdown follow (the summary's 6.5 keeps the independent
  cohorts waterfall). Third run of the script.
- **After the user's notes on the Desktop deck (`docs/stakeholder_deck2.pptx`, 25 slides, built from
  the 18-slide text):** six more deck figures and a 22-slide text. New PNGs:
  `deck_schools_households.png`, `deck_schools_project_type.png` (old slide 9's school bullets, now
  slides 10-11); `deck_scores.png` (test, both models' average miss per cohort and the total, 95%
  intervals; slide 14, which replaces the unclear "models differ within chance" slide; the paired
  differences' intervals all hold 0); `deck_chance.png` (chance alone against the best model,
  validation; slide 15); `deck_best_possible.png` (adds the simulator's best possible error per
  cohort, 4.57 / 4.70 / 5.33, from the summary's section 7; slide 16, the one labelled simulation
  check); `deck_worst_buildings.png` (test, each building's miss against its apartments, the five
  worst marked; slide 18). Text: slide 13 names the best model (4.91 against 4.99, validation);
  slide 14's note defines the two measures, average miss and error; slides 15-16 separate "how much
  is chance" from "whose error is the rest"; slide 18 gives the references (41.9 apartments over the
  test part, 133 children the largest on validation); slide 22 names the third model. Script run
  five times in all (label overlaps).
- Open: the .pptx from Claude Desktop replaces `docs/stakeholder_deck.pptx` (the rejected draft,
  untracked); then a number check of its slides against the markdown, and the removal of
  `.mlflow-check/summary/d3.nosync/`.
- Next: C8a (Sonnet 5.5), after the deck is accepted.
- **The data slide, the user's notes on `age_group_prediction_per_building.pptx` (2026-12-06).**
  Slide 5 became two descriptive slides: apartments per building (`deck_apartments.png`: median 32,
  8 in 10 buildings 21 to 80, largest 160) and children per building by cohort
  (`deck_children.png`: shares 28/38/34% of 52,344 children; medians 7, 10, 9, total 27, 8 in 10
  buildings 10 to 67). The urban-renewal and split tiles are gone; the split sentence moved to the
  validation slide's note. `STAKEHOLDER_DECK.md` now has 23 slides (6-22 moved up by one). Script
  reviewed by Fable before its one run; the other 13 `deck_*.png` are byte-identical. The 10th to
  90th percentile band holds 81-86% of the buildings (ties), worded "8 in 10". The user places the
  two slides in Claude Desktop.

#### D3 handoff (2026-12-07, updated at the end of the 2026-12-08 session): figure and slide corrections

**State.** The user gives corrections and asks questions slide by slide. Done on 2026-12-06:
deck slide 5 (five figures) and deck slide 7 (one combined correlation figure). Done on
2026-12-07: deck slide 10's diagram and text (proposed), bullets on the split (proposed) and a
new test table, `deck_test_table.png` (drawn, bullets proposed). Done on 2026-12-08: the
feature-importance slides (deck slides 18 and 20: `deck_importance.png` redrawn, a new
`deck_waterfall_cohorts.png`) and deck slide 15 (`deck_size_groups.png` redrawn, a new
`deck_size_groups_relative.png`); their text is proposed, not accepted. Next: the user
continues with questions and notes from the slide they name (deck slides 6, 8, 9, 12-14, 16,
17, 19 and 21 are untouched since the first drawing). Nothing of D3 is committed. The session
of 2026-12-08 ran in plan mode: each note got a short plan, a dialog question where the choice
was the user's, then the change. The answers of 2026-12-07's open items were not given yet (the
user stopped the dialog that asked them).

**The three things that must agree.**
- The deck the user presents: `docs/age_group_prediction_per_building.pptx` (21 slides, the user's
  own edits on slides 1-4; untracked). It cannot be rendered here (no LibreOffice, python-pptx or
  Keynote export); read its text with `unzip -p <deck> ppt/slides/slideN.xml`. Slides are changed
  in Claude Desktop (Opus) from a short prompt, or by the user by hand.
- The deck's text: `docs/STAKEHOLDER_DECK.md` (23 slides; the source of every number).
- The figures: `docs/figures/deck_*.png` (21), all drawn by
  `.mlflow-check/summary/d3/deck_figures.py` (git-ignored), which reuses
  `.mlflow-check/summary/f1/f1_figures.py` (data: `benchmark_buildings()`, and
  `benchmark_stages().apartments_with_cohorts` for the apartments; style; `save`).
  Printed numbers: `.mlflow-check/summary/d3/slide5.out`, `slide7.out`, `test_table.out`,
  `importance.out` (permutation importance and the SHAP building), `size_groups.out`.
  `eda_overview.png`, `bias.png` and the summary's own figures come from the f1 script and are
  used by `PROJECT_SUMMARY.md`: do not change them for the deck; draw a `deck_` version instead.

**Deck slide -> markdown slide -> figure -> function in `deck_figures.py`.**

| Deck | Markdown | Figure | Function |
|---|---|---|---|
| 5 (three figures) | 5 | `deck_apartments.png` | `apartments_figure` |
| | 6 | `deck_children.png` (the three cohorts) | `children_figure` |
| | 6 | `deck_total_children.png` | `total_children_figure` |
| | none yet | `deck_children_per_apartment.png` | `apartment_children_figure` |
| | none yet | `deck_exposure.png` | `exposure_figure` |
| 6 | 7-9 | `deck_drivers_household.png`, `deck_drivers_large_apartments.png`, `deck_drivers_project_type.png` | `driver_figures` |
| 7 | 10 | `deck_relations.png` (numeric features and children per building) | `relations_figure` |
| | none yet | `deck_drivers_school_status.png` | `driver_figures` |
| 8, 9 | 11, 12 | `deck_schools_households.png`, `deck_schools_project_type.png` | `school_figures` |
| 10, 11 | 13, 14 | none | |
| 12 | 15 | `deck_scores.png` | `scores_figure` |
| no slide yet | none yet | `deck_test_table.png` (test, three metrics, the difference row) | `test_table_figure` |
| 13 | 16 | `deck_chance.png` | `chance_figure` |
| 14 | 17 | `deck_best_possible.png` | `chance_figure` |
| 15 | 18 | `deck_size_groups_combined.png` (RMSE over wMAPE, one figure; the two separate figures `deck_size_groups.png`, `deck_size_groups_relative.png` are kept) | `size_groups_combined_figure` |
| 16 | 19 | `deck_worst_buildings.png` | `worst_buildings_figure` |
| 17 | 20 | `bias.png` | `f1.bias_figure` (summary's) |
| 18, 19 | 21 | `deck_importance.png` (the three cohorts together) | `importance_figure` |
| 20 | 22 | `deck_waterfall_cohorts.png` (proposed; `deck_waterfall.png`, `waterfall_figure`, is the old one) | `waterfall_cohorts_figure` |
| 21 | 23 | none | |

The deck column is read from the slide titles; confirm it against the .pptx before relying on it.

**One correction, start to end.**
1. Restate the correction in one or two lines; a real choice goes in the question dialog.
2. Change the figure's function (and the slide's text in the markdown if the point changes).
   `ruff check` and `ruff format --check` on the script.
3. Draw only that figure, once: `~/.venvs/age-group-prediction/bin/python -c` with
   `sys.path` set to the d3 folder, `import deck_figures as d`, then the one function
   (`d.f1.benchmark_buildings()` for those that take `buildings`). Look at the PNG before
   reporting; fix overlaps and unreadable labels first.
4. Numbers on a slide come from the script's printed output, never by hand.
5. Give the user: the PNG, the slide's new text, and a short Claude Desktop prompt for that slide.

**What the user asked for so far (apply to the remaining figures unless told otherwise).**
- A short title that says what the figure shows, not a conclusion; on slide 5 no figure title
  at all (the slide carries it). Ask before removing titles elsewhere.
- No "8 in 10"; the spread is the median (solid line) and the 2.5% and 97.5% percentiles (dashed
  lines), named in a legend inside the plot.
- A value label must not be mistaken for an interval's end: with an interval, the value goes
  inside the bar and the interval is named in a legend.
- Font 14 for the redrawn figures (`plt.rc_context({"font.size": 14})` in `main()` and in the
  one-figure run); two figures for one slide get the same size and style.
- Correlations: Spearman, per building, features and targets in one figure with a visible
  separation; a categorical feature as one yes/no indicator per category.
- When the user is unsure between forms, draw the candidates as drafts in a git-ignored folder
  under `.mlflow-check/summary/d3/`, show them, and ask in the question dialog.
- From 2026-12-08: concise figure titles that name the content, not a sentence ("Permutation
  Importance", "RMSE by building size, total times probability"); the user took "test" out of
  these titles, so the slide's bullets must say validation or test; an axis label is one line
  and names the score; a building is named by its ID; line plots preferred to bars for the
  size groups; x labels are real ranges (apartments), not "smallest ... largest"; a figure
  that repeats one finding per cohort is dropped rather than shown.
- Simulator questions: answer from `configs/simulation.yml` and `src/student_simulator/`; a
  simulator change is the user's decision (so far: keep it, state the assumption).

**Slide text given in the chat, not yet in the markdown (write it once the user accepts it).**
- Deck slide 5 (markdown slides 5-6; numbers from `slide5.out`):
  - Apartments: 61,578 in 1,523 buildings. A typical building has 32; 95% of the buildings
    have 17 to 115; the largest has 160.
  - Children (ages 3-18): 52,344 in all. A typical building has 27; 95% of the buildings have
    4 to 112; the largest has 240.
  - By cohort: about 28% kindergarten (ages 3-6), 38% elementary (7-12), 34% high school
    (13-18). Per building: median 7 / 10 / 9; 95% ranges 0 to 36, 1 to 42, 1 to 35.
  - Per apartment: 52% of the apartments have no children aged 3-18, 27% have one, 21% two or
    more (average 0.85; "5 or more" is 1.7%; the simulator caps at 10). Not zero-inflated.
  - Exposure: children per apartment are about the same in small and large buildings (0.91 /
    0.86 / 0.94 / 0.78 by quarter of size; 95% intervals 0.81-1.01, 0.77-0.97, 0.83-1.05,
    0.69-0.87), so the models predict children per apartment times the apartments.
- Deck slide 7 (markdown slide 10; numbers from `slide7.out`, per building):
  - Household size (0.59) and the number of apartments (0.56) relate most to a building's
    children; median age next, in the opposite direction (-0.49).
  - Neighborhood features move together: older neighborhoods have smaller households (-0.78)
    and higher socioeconomic status (0.57).
  - School status and project type matter mainly for the young: new-area project 0.37 with
    kindergarten, -0.02 with high school; no school is negative in every cohort (-0.28 to -0.12).
  - School groups: 56% existing, 26% none, 18% planned. Existing school rises from kindergarten
    (0.04) to high school (0.19); planned school is the opposite (0.27, -0.11).
  - Note: the share of large apartments is negative (-0.20) although larger apartments hold
    more children (0.57 in a 3-room apartment, 1.16 in a 5-room one): such buildings are smaller
    (-0.25) and sit in neighborhoods with smaller households.

- Deck slide 10 (markdown slide 13, "Two ways to model the three cohorts"; no figure):
  - Diagram, accepted in the question dialog: the left panel loses its arrow and its boxed
    total; the three cohort boxes end it. Captions: left "Each cohort's count. The total: the
    three added up", right "The cohorts always add up to the total".
  - Two bullets, the user's choice of content, the wording proposed:
    "Why it is valid: children per apartment are about the same in small and large buildings
    (0.78 to 0.94 by quarter of size, slide 5), so a building's count grows in proportion to its
    apartments" and "Why it is easier: the number of apartments is known, so the model only has
    to learn the children per apartment of each building, not also how the count grows with the
    building's size" (shorter form: "the size's effect is given, not learned; the 913 buildings
    go to learning what differs between buildings"). The user has not chosen between the two
    forms of the second bullet.
  - Footer proposed: "24 versions in all: each model tried with methods from regressions to
    boosted trees, with and without this step".
  - Agreed in the discussion: the word "exposure" stays off the slide; no claim that the step
    improves predictions (for the best models the size as an ordinary input scores about the
    same, on validation and on test); "the average" is avoided, because the children per
    apartment are predicted per building from its room mix and the other features.
- The split (a bullet or two, the user has not said on which slide; markdown slide 14 already
  has the counts):
  - "Random split of the 1,523 buildings: 913 training (60%), 305 validation (20%), 305 test
    (20%)"
  - "The models learn on training, are chosen on validation and are scored once on test, so the
    final scores come from buildings that played no part in any choice"
  - Not "no leakage" without a qualifier: the split is over buildings, so one neighborhood's
    buildings are in every part; optional bullet "The split is over buildings, not
    neighborhoods: the scores hold for new buildings in neighborhoods the model has seen".
- The test table (a new slide, proposed place: after markdown slide 15; numbers from
  `d3/deck_test_table.csv`):
  - Title: "Test scores of the two models, per cohort and for the total".
  - "The two models score about the same on the 305 test buildings: the interval of every
    difference includes zero, in every cohort and for the total (test)"
  - "The misses are about 35% of the children for kindergarten, 28% to 29% for elementary and
    high school, and 23% for the total (test)"
  - "Both models under-predict on test: by about 1.0 to 1.1 children per building for
    kindergarten and about 2 for the total; for elementary and high school the interval
    includes zero"
  - Note: each value with its 95% interval in brackets (1,000 resamples of whole
    neighborhoods); RMSE weighs large misses more than the average miss of the previous slide;
    wMAPE is the sum of the misses as a percent of the children; bias is predicted minus
    actual; the difference is total times probability minus independent cohorts, a negative
    one in RMSE or wMAPE favors total times probability.
  - Per-metric bullets asked by the user (what it is, how to read the table's score, its
    problems), the best model's scores on test:
    - RMSE: the size of a miss per building where large misses count more; 5.70 for
      kindergarten is roughly 6 children per building with the large misses weighted, the
      plain average miss is 3.76; a few large buildings can drive it, it grows with the count
      (13.91 for the total is not worse than 5.70), it has no direction.
    - wMAPE: all the misses as a percent of all the children; 34.5 for kindergarten is about
      35 off for every 100 children, 23 for the total because the cohorts' misses partly
      cancel inside a building; it describes the buildings together, a small building's
      percent is far larger, large buildings weigh more, it has no direction; a percent per
      building cannot be computed where a cohort has no children.
    - Bias: the average of predicted minus actual; -1.04 for kindergarten is about 1 child too
      few per building, -2.01 about 2 for the total; opposite misses cancel, an average can
      hide a bias in one group, the direction is not established where the interval includes
      zero; a bias does not cancel when buildings are added up to a project; it appears on
      test but not on validation (markdown slide 20).

- Feature importance, deck slide 18 (markdown slide 21), proposed 2026-12-08, not accepted
  (numbers from `importance.out` and `test_importance.csv`):
  - Title: "Household size drives the predictions most". Figure: `deck_importance.png`.
  - "What it is: one feature is shuffled between the test buildings, so it no longer says
    anything about the building, and the model predicts again. The rise in the error is that
    feature's importance"
  - "The score: RMSE, the typical miss in children per building over the three cohorts, where
    large misses count more. The models were tuned and chosen to make it as small as possible"
  - "How to read it: a large rise means the model relies on the feature; a rise near 0 means
    the model does not need it, given the other features"
  - "Household size: the RMSE rises by 3.99 children per building in total times probability
    and by 3.31 in independent cohorts, at least four times any other feature (test)"
  - Note: mean of 10 shuffles; RMSE without a shuffle 5.74 / 5.76 (test, from markdown slide
    15); median age (0.67 / 0.74) and project type (0.64 / 0.63) too close to rank; school
    status 0.29 / 0.34; the other five below 0.12; the number of apartments is not shown: it
    is also each building's scale, and shuffling leaves the scale in place.
- The SHAP building, deck slide 20 (markdown slide 22), proposed 2026-12-08, not accepted; the
  user said the figure "looks good":
  - Title: "Building B_000944: the same features move the cohorts in different directions".
    Figure: `deck_waterfall_cohorts.png`.
  - "Test building B_000944: 36 apartments, urban renewal, a planned school. Predicted
    13.7 / 14.2 / 8.7 children against 14 / 14 / 7 true (total times probability, test)"
  - "The planned school raises kindergarten by 2.2 children and lowers high school by 2.6; for
    elementary it changes nothing (+0.1)"
  - "The young neighborhood (median age 24.1) and the 7 daycares nearby do the same: up for
    kindergarten (+2.2, +1.2), down for high school (-0.9, -1.2)"
  - "Household size (3.57) raises all three cohorts, by 1.0 to 1.5 children"
  - Note: a SHAP value is one feature's push on this building's prediction, in children; each
    panel starts from the average for 36 apartments (8.7 / 12.9 / 12.2); urban renewal lowers
    kindergarten by 1.7 and raises high school by 0.4; one building, picked because it is
    predicted well in every cohort, not a typical case. Alternative building `B_001107`
    (33 apartments, 23.5 / 23.4 / 13.8 against 24 / 22 / 14), larger pushes, less typical.
- Error by building size, deck slide 15 (markdown slide 18), proposed 2026-12-08, not accepted
  (numbers from `size_groups.out`; the quarters are by apartments: 14-26, 27-32, 33-43, 44-160):
  - Title: "Larger buildings: larger errors, about the same relative error". Figures:
    `deck_size_groups.png`, `deck_size_groups_relative.png`.
  - "The test buildings in four quarters by number of apartments, total times probability"
  - "RMSE grows from the smallest to the largest quarter: kindergarten 3.4 to 8.7, elementary
    3.6 to 10.3, high school 3.2 to 7.2 children per building; the total 7.4 to 22.3 (test)"
  - "wMAPE, the misses as a percent of the children, changes much less: kindergarten 39% to
    32%, elementary 33% to 25%, high school 30% to 25% (test)"
  - "For the total it stays at 22% to 25% in every quarter (test)"
  - Note: what RMSE and wMAPE are; a larger building has more children, so its miss in
    children is larger, as a share about the same; the quarters hold 83, 73, 74, 75 buildings.
    The old note's "three of each quarter's 76 buildings" sentence is dropped.

**Still open for D3's close** (superseded by "D3 close" below, 2026-12-10).
- 2026-12-08: the user's acceptance of the three texts above (feature importance, the SHAP
  building, error by building size) and whether the two importance slides replace deck slides
  18 and 20 (assumed; slide 19 stays); then markdown slides 18, 21, 22. The deck now groups
  the size errors by apartments while `PROJECT_SUMMARY.md` section 6 groups by predicted
  children: tell the user again at the close, the summary is not changed. `brctl download`
  did not bring down the 226 dataless files under `.mlflow-check/mlartifacts`; they are
  fetched when read, which was enough.
- 2026-12-07: the user's acceptance of the three texts above (deck slide 10, the split, the test
  table and its per-metric bullets) and the place of the split bullets and of the test table;
  then the markdown (slides 13, 14 and a new slide after 15, which renumbers the later ones)
  and the table row above.
- 2026-12-07: `find ... -flags +dataless` gave 233 files under src, notebooks, data, configs and
  `.mlflow-check/mlartifacts` before the scores run (it completed); download them
  (`brctl download`) before the next run.
- Markdown slides 5, 6 and 10: bullets, figure lines and notes still describe the old figures
  (slide 10 already has the school-assumption sentence; slide 23 its new bullet).
- `deck_total_children.png` keeps its title, the other slide 5 figures have none: ask.
- The new figures have no slide yet in the .pptx (`deck_total_children`,
  `deck_children_per_apartment`, `deck_exposure`, `deck_drivers_school_status`); the user places
  them, then a Claude Desktop prompt per changed slide if asked.
- `ruff format --check` flags older lines of `f1_figures.py` (not touched; `ruff check` passes).
- The final .pptx checked against the markdown (numbers, validation/test labels);
  `.mlflow-check/summary/d3.nosync/` (the rejected scripted deck) deleted with the user's OK;
  `docs/stakeholder_deck.pptx` and `docs/stakeholder_deck2.pptx` are old drafts; `check_d1.py`
  expects 16 slides and was not updated; then the commit and the C8a prompt (Sonnet 5.5).

**Corrections (one line each).**
- 2026-12-06, deck slide 5: three separate figures (apartments; the three cohorts on one scale;
  total children, new `deck_total_children.png`); the "8 in 10" band replaced by a solid median
  line and dashed lines at the 2.5% and 97.5% percentiles, named in a legend above each plot;
  cohort shares in the bullet only; three bullets given in the chat. Open: markdown slides 5-6
  still say "8 in 10" until the user accepts the bullets.
- 2026-12-06, deck slide 5: a fourth figure, `deck_children_per_apartment.png` (share of
  apartments with 0, 1, ..., 5 or more children aged 3-18; 52% have none). Not zero-inflated:
  the simulator draws a negative binomial with no extra-zeros process. `f1.benchmark_stages()`
  split out of `benchmark_buildings()` to reach the apartments (same buildings).
  Replaced the same day, at the user's ask, by `deck_exposure.png`: the children per
  apartment by quarter of the buildings by size (0.91 / 0.86 / 0.94 / 0.78), one panel, with
  95% intervals from resampling whole neighborhoods; it motivates modelling with exposure.
  The per-apartment bar chart was removed, then restored at the user's ask: both stay.
  Exposure figure: a short descriptive title, the values inside the bars.
- 2026-12-06, deck slide 5: figure titles removed from `deck_apartments`, `deck_children`,
  `deck_children_per_apartment` and `deck_exposure` (the slide carries the title); the median
  and 95% legend moved inside the histograms; the per-apartment chart restyled like the
  exposure figure. `deck_total_children` keeps its title (not asked).
- 2026-12-06, deck slide 7: the correlation figure keeps the six numeric features (Spearman,
  named in the title); two new grids of the four targets against those features, children
  per apartment and per building, for the user to choose; categorical features go to bar
  charts by group, with a new `deck_drivers_school_status.png`.
- 2026-12-06, deck slide 7, second round: the three correlation figures replaced by one
  combined triangle per target form (features, then the children, separated by lines, with
  the targets' correlations with each other); `deck_relations_categorical.png` added at the
  user's ask: the correlation ratio on ranks (0 to 1) of school status and project type with
  each target. Cramér's V was not used: the targets are numbers, not categories.
- 2026-12-06, deck slide 7, third round: per building only, at the user's ask (the
  per-apartment figures deleted; the combined triangle is `deck_relations.png` again);
  `deck_relations_categorical.png` now shows Spearman with a yes/no indicator per category
  (no / planned / existing school, new-area project), which gives a direction and the same
  scale as the numeric features; the correlation ratio is dropped.
- 2026-12-06, deck slide 7, fourth round: the yes/no indicators moved into `deck_relations.png`
  (six numeric features, four indicators, four targets, one triangle);
  `deck_relations_categorical.png` deleted; the school-with-school cells are blank (negative
  by construction); urban renewal is left out as the mirror of new-area.
- 2026-12-06, simulator question from slide 7: an existing school has no elementary-specific
  effect (`existing_school_coef` 0.10 on the count of every cohort, no term in the cohort
  split, which runs on one younger-to-older score). The user decided to keep the simulator and
  state the assumption: one sentence in markdown slide 10's note, one bullet on slide 23.
- 2026-12-07, deck slide 10 (markdown slide 13), no figure: the left panel's arrow and boxed
  total removed, so the three cohorts end it; the total is a caption in both panels. Bullets on
  why the models predict children per apartment given in the chat (0.78 to 0.94 by quarter of
  size; with the step 4.91 to 5.11, without it 4.96 to 7.51, validation), the footer reworded
  to "with and without this step". Open: the user's acceptance, then markdown slide 13.
- 2026-12-07, a new slide, the test table: `deck_test_table.png` (`test_table_figure`), RMSE,
  wMAPE and bias per cohort and for the total on test, rows by metric: total times probability,
  independent cohorts, and their paired difference (the best model minus independent cohorts),
  each value with its 95% interval in brackets; from the final run's `test_scores.csv` and
  `test_difference.csv`; no title or note inside the image, at the user's ask. Values in
  `d3/deck_test_table.csv`. A first version also showed each model tuned without the exposure
  (runs `af6c2b37` and `ccf6f63a`, refitted on train + validation and scored on test by
  `d3/test_scores_without_exposure.py`, no choice made from them); the user dropped those
  rows, and the scores stay in `d3/` unused. Open: the slide's place, its bullets' acceptance,
  then the markdown.
- 2026-12-08, deck slides 18 and 20 (markdown slides 21-22), three feature-importance slides at
  the user's ask: `deck_importance_cohorts.png` (new; permutation importance on test per cohort,
  both models), `deck_importance.png` (redrawn; the three cohorts together) and
  `deck_waterfall_cohorts.png` (new; test building `B_000944`, total times probability, one
  panel per cohort). The per-cohort values are read from the final run's stored figures
  (`artifacts/figures/test_permutation_<model>_<cohort>.html`; the composite equals
  `test_importance.csv`); nothing refitted or scored again. The user's decisions: test; no
  uncertainty mark (10 shuffles are not a bootstrap; a bootstrap needs a second scoring of the
  test part); the number of apartments left out of both figures, with a footnote (only the
  feature is shuffled, the scale keeps the true size). The building: predicted well in every
  cohort (13.7 / 14.2 / 8.7 against 14 / 14 / 7), chosen among the 56 test buildings within
  the median miss in all three cohorts. Numbers in `d3/importance.out`. Open: the "+0.0" label
  of "the other five features" (kindergarten panel), the user's acceptance of the three slides'
  text and their place (assumed: they replace deck slides 18 and 20; slide 19 stays), then the
  markdown. The dataless files under `.mlflow-check/mlartifacts` did not download with
  `brctl download`; they are fetched when read.
- 2026-12-08, second round, the user's notes: the per-cohort permutation figure is dropped
  (`deck_importance_cohorts.png` deleted with its code; it repeats "household size first" per
  cohort); `deck_importance.png` is titled "Permutation importance, test set", its x label names
  the score (the rise in the RMSE over the three cohorts, children per building), from
  `test_importance.csv`, without the number of apartments and without a footnote;
  `deck_waterfall_cohorts.png` is titled with the building's ID ("Building B_000944 (test set,
  36 apartments): SHAP values per cohort, total times probability"), the "+0.0" label fixed.
  Open: the user's acceptance of the two slides' text, then markdown slides 21-22.
- 2026-12-08, third round, the user's notes: `deck_importance.png` is titled "Permutation
  Importance" and its x label is "rise in RMSE over the three cohorts (children per building)";
  neither figure says "test" any more, so the slides' bullets must; `deck_waterfall_cohorts.png`'s
  title is "Building B_000944 (36 apartments, 35 children): SHAP values per cohort, total times
  probability" (35 is the true total).
- 2026-12-08, deck slide 15 (markdown slide 18): test only, and the relative error now has a
  figure. `deck_size_groups.png` (RMSE) and a new `deck_size_groups_relative.png` (wMAPE, in
  percent), same layout: total times probability, four panels, bars by quarter of the test
  buildings by predicted count, values on the bars; from the final run's
  `test_size_groups.csv`, nothing scored again. Numbers in `d3/size_groups.out`. wMAPE from
  the smallest to the largest quarter: 53% to 31%, 43% to 25%, 37% to 25%, total 26% to 21%.
  Neither figure says "test": the slide's text must. Open: the user's acceptance of the text
  (title proposed: "Buildings with more children: larger errors, smaller relative error",
  because the quarters are by predicted children, not by apartments), then markdown slide 18.
- 2026-12-08, deck slide 15, second round: back to line plots at the user's ask (the bars are
  gone); the three cohorts are three lines in one panel, in the cohort colours, the total in a
  narrower panel beside it; each line's first and last value is written beside it. Same two
  files, same numbers (`d3/size_groups.out`).
- 2026-12-08, deck slide 15, third round, the user's choice in the dialog: the quarters are now
  by the number of apartments (14-26, 27-32, 33-43, 44-160; 83 / 73 / 74 / 75 test buildings),
  the ranges are the x labels; RMSE and wMAPE recomputed per quarter from the final run's
  `test_buildings.csv` (stored predictions, no model run; the same formulas over all test
  buildings reproduce `test_scores.csv`, asserted). RMSE 3.4 to 8.7, 3.6 to 10.3, 3.2 to 7.2,
  total 7.4 to 22.3; wMAPE 39/41/32/32%, 33/33/29/25%, 30/32/33/25%, total 24/25/23/22%. The
  relative error falls less than by predicted children (the summary's grouping, section 6):
  the slide's claim becomes "larger errors, about the same relative error" and its numbers
  differ from the summary's. Titles "RMSE / wMAPE by building size, total times probability".
  Open: the text's acceptance, then markdown slide 18 (its note's "three of each quarter's 76
  buildings" sentence belongs to the old grouping and must go).
- 2026-12-09, deck slide 15, fourth round, at the user's ask: one figure for the slide,
  `deck_size_groups_combined.png` (`size_groups_combined_figure`; 2 x 2, 12.1 x 4.3 inches,
  dpi 200, no figure title): RMSE in the top row, wMAPE in the bottom row, the three cohorts on
  the left, the total on the right, every point labelled, all text 14 pt. Same numbers as the
  third round (`size_groups_table`, shared with the two separate figures, which are kept);
  unrounded in `d3/size_groups_combined.csv`, printed in `d3/size_groups_combined.out`. The
  figure says "test buildings" in its x label but not the model: the slide's text must. Also
  checked from the final run's `test_difference.csv` (no new run): the high-school bias
  difference, total times probability minus independent cohorts, is -0.181312 with the 95%
  interval -0.379249 to +0.00406523, so the upper bound is above 0. Open: the text's
  acceptance, as before.

#### D3 close (2026-12-10)
- The user finished the deck in Claude Desktop and keeps it outside the repo. At the user's
  decision: `docs/STAKEHOLDER_DECK.md` removed (its uncommitted slide edits dropped; the last
  committed text is in git history), the three .pptx files and `docs/figures/old/` deleted from
  disk, `docs/figures/deck_*.png` git-ignored (redrawn by
  `.mlflow-check/summary/d3/deck_figures.py`). The summary's seven committed figures, which had
  been moved out of `docs/figures/`, restored unchanged. The open items above, the proposed
  slide texts and the .pptx check are void with the deck's files.
- Kept in mind for the summary: the deck grouped the size errors by apartments; section 6 groups
  them by predicted children and is not changed.
- Order decided (the user, 2026-12-10): S3a, S3b, S4a, S4b, then C8a (the link check runs once,
  on the finished document), then C8b. S3a and S3b (all of section 4, Models 1 and 2) run in
  one Opus 5.5 session, with a stop for the user's review and commit after each.

### S3a, sections 4's opening, 4.1 and 4.2 (2026-12-10, Opus 5.5; plan check, script check and review Fable 5.2)
Dataless check: 0 files. The models as the final run used them: since the tuning runs (`367bece`)
only comments changed in `modeling/` and `hyperparameter_tuning/`.
- **The Fable 5.2 plan check** (read-only). It confirmed the plan. Applied:
  - LightGBM's Poisson Hessian carries $e^{0.7}$, so the text does not name it;
  - the GLM objective shown with its normalization;
  - $\delta$ for NB2's overdispersion ($\phi$ is 2.3's size);
  - no $r_b$ (it clashes with the room index $r$);
  - the Gaussian in the labelled form;
  - tolerances for the check;
  - the opening under "## 4. Models" written in S3a, motivating the exposure.
- **Section 4 written:**
  - the opening: the two models named as section 6 names them; $x_b$ and the generic count $C_b$;
  - 4.1: the mean with and without the exposure; the Poisson rate/offset identity and the shared
    start; the GLM's penalty in per-building units ($\alpha\bar A$); the Gaussian weighted rate as
    $\mathcal N(\mu = A_b f_b,\ \sigma^2 = \sigma_0^2 A_b)$; the floor; NB2's offset, objective and
    overdispersion;
  - 4.2: the formula, the shared family, exposure and hyperparameters, a feature set per cohort, a
    table of the four families (link, loss, variance, penalty), and the trade-off.
- **Each formula's code:**
  - the mean with the exposure: the rate fit `count_model.py:113-115` and the prediction `:139-140`;
    without it `:109-110`, `:135-136`;
  - NB2's exposure `count_model.py:111-112`, `:137-138`; the offset `negative_binomial.py:121-126`;
    the L1 penalty with the intercept free `:131-145`; the prediction `:155-169`;
  - the floor `count_model.py:147-148`, `notebooks/03_hyperparameter_tuning.py:889`, given to every
    count model at `builders.py:58`, `:139`;
  - the families: `components.py:134-158` (LightGBM `objective` "poisson" / "regression" `:140`,
    `PoissonRegressor` `:154`, NB2 `:156`); the searched values `params.py:22-51`,
    `search_spaces.py:57-109`;
  - the GLM objective's normalization: scikit-learn 1.9.0, `sklearn/linear_model/_glm/glm.py`
    (the objective `1/(2*sum(s)) * sum(s * deviance) + alpha/2 * ||w||^2`, the intercept
    unpenalized);
  - Model 1: `independent_cohorts.py:83-120`; `builders.py:48-62`, the shared hyperparameters
    `:91-92` and the per-cohort feature set `:109-113`; the 8 runs
    `notebooks/03_hyperparameter_tuning.py:1208-1258` (`share_hyperparams=True`,
    `share_feature_transformer=False`).
- **The Fable 5.2 check of the script, before its run.** No crash and no false pass. Applied: exact
  Newton solutions on both sides of part 1 (scikit-learn's `newton-cholesky`, Newton steps after
  scipy's L-BFGS-B); a tree-by-tree split comparison in part 2; a tautological Gaussian check
  dropped; "about 40" checked as within 2.5. Ruff and py_compile clean.
- **`check_s3a.py`** (`.mlflow-check/summary/s3/`, on a copy of the store `s3/mlflow_copy.db`),
  **one run** (`check_s3a.out`), **0 problems**:
  - 0: 1,523 buildings, 913 / 305 / 305, config hash `8695d635…`; Model 1's 8 tuning runs;
  - 1: the Poisson GLM with the exposure (the rebuilt run, tuned $\alpha = 0.008793$, 16 / 11 / 10
    columns), validation, largest difference, relative:
    - unpenalized, the rate form against statsmodels' offset form: 1.5e-13 / 7.1e-15 / 3.5e-15;
    - at the tuned $\alpha$, the rate form against the offset form at $\alpha\bar A$
      ($\bar A = 40.513$): 9.8e-15 / 8.5e-16 / 1.5e-9;
    - at $\alpha$ unscaled: 0.24 / 0.099 / 0.15 (the units differ);
    - the code's own fit (default tolerance) is 0.024 / 0.0013 / 0.0031 from the exact optimum
      (0.15 children at most): solver precision, not the form;
  - 2: LightGBM Poisson, Model 1's best run (`2d7a0556…`): the rate form against the count with
    the offset as the initial score: the same splits in every tree, largest relative difference
    1.5e-8 / 1.1e-8 / 1.2e-8 (float32 labels); the rate form's start equals
    $\log(\sum C / \sum A)$ within 7e-9;
  - 3: the 8 runs are four families × the exposure on and off, each with the hyperparameters once
    (shared) and a feature set per cohort; the floor is the machine epsilon in every run;
  - 4: $\bar A$ 40.51, the floor, the Poisson and squared-error displays numerically;
  - 5: no implementation detail; only `n_apartments` in backticks;
  - 6: sections 1–3 and everything from 4.3 on unchanged.
- **The independent review (Fable 5.2), after the check's run.** No wrong formula; 20 points. The
  numeric ones were reproduced before they were fixed:
  - F1, without the shared start the offset form's trees differ: from 0 the predictions differ by
    40% (synthetic, 100 trees), with the constant by 1.5e-8. The start is now part of the argument.
  - F3, "$\delta = 1/\phi$" read as $\delta \approx 1/3$: the apartments' own term over 40
    apartments is 0.008, the hidden effects' $e^{0.18^2+0.14^2} - 1 = 0.053$; the
    maximum-likelihood $\delta$ for the total is 0.074 (`INDEPENDENT_COHORT_MODELS.md` §2.3).
    Rewritten.
  - F2, from LightGBM's leaf formula: only the L2 penalty and the split gain divide by the Hessian
    sum. L1 thresholds the gradient sum, in children either way. Narrowed.
  - Applied as wording:
    - the GLM table cell no longer repeats the penalty;
    - $\alpha\bar A$ shown as the per-building objective, next to the form without the exposure
      (the separate sentence after the table removed);
    - "the factor $1/\sigma_0^2$";
    - the floor named as the machine epsilon;
    - $f$, not the score, is the children per apartment, and the display has no hats;
    - NB2 takes $A_b$ "as the log offset", and $\ell_{\mathrm{NB2}}$ is named;
    - the table has a variance column (the families' motivation) and a short penalty cell;
    - "the direct approach"; the trade-off with its gain and its link to 2.3's draw order;
    - $s \to \sigma_0$ ($s_{br}$ are the shares);
    - "overdispersion" for $\delta$;
    - $x_b$ named as 2.4's features after 3.2;
    - $y_b \to C_b$ (beside $Y_b$);
    - $k$ not redefined;
    - the restatements of 2.4, 3.2 and section 5 cut.
  - Not taken: separate symbols for the GLM's L2 and NB2's L1 strength (the penalty column names
    each).
  - These are wording changes after the one run. The one new number (0.05) is reproduced above.
    The section still has only insertions against `HEAD`, and its prose has no code name (grep).
- Not run: the test suite (no file under `src/` or `notebooks/` changed).
- Next: S3b in this session, after the user's commit.
