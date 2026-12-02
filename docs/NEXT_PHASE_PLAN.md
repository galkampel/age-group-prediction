# Next phase plan: simulator realism, the rerun, failure analysis, stakeholder deck

Approved by the user on 2026-11-28. Committed on branch `docs/next-phase-plan` (from `main`) and
merged to `main` by its own small PR; `main` is then merged into `docs/project-summary`.
The planning session implemented nothing and ran no notebook.

## 0. Context

The project predicts children per building (total and three cohorts) on simulated Israeli
buildings. Three things are open, and they depend on each other:

- **The simulator** (steps 1–4 merged, PRs #29–#32) still has one driver, SES, behind almost every
  feature, and several choices the user questions (household size, room mix, the apartment draws).
- **The results** in `.mlflow-check/mlflow.db` (26 runs at `da6afc9`) are on the old data
  (1,529 buildings) and are superseded; the summary's sections 4–7 are empty.
- **No failure analysis and no stakeholder deck exist.**

The simulator changes the data, so the order is fixed: **A** realism steps → **B** one rerun →
**C** failure analysis (ends with the single test look) → **D** the deck. The user's three-task list
is the scope; the rerun (B) links tasks 1 and 2.

State at planning (2026-11-28): `docs/project-summary` at `d60e0d9`; `main` at `81c8cc5`.
`docs/PROJECT_SUMMARY.md` and `docs/PROJECT_SUMMARY_PLAN.md` exist only on `docs/project-summary`.
Many files are iCloud-offloaded, including 32 under `src/age_group_prediction` and
`configs/simulation.yml`.

## 1. Decisions

| # | Decision | Source |
|---|---|---|
| Q1 | Order A → B → C → D; all realism steps before the single rerun. | constraint |
| Q2 | Realism analyses: **four verdict tables decided together** (exogenous variables, household size, room mix, apartments); the user decides keep or step per topic. Decided changes are grouped into **at most three steps in draw order** (neighborhood, building, apartment), one PR each from `main`, each with a Fable consult (R2, R10). | user, 2026-11-28 |
| Q3 | Each step's detailed plan goes in `docs/SIMULATOR_REALISM_PLAN.md` as §14, §15, §16, in the form of §11–§13. This document holds the order, the topics and the record. | simplification |
| Q4 | The summary (section 2, and the data numbers of sections 1 and 3) is updated **once, after the last step**. | user |
| Q5 | The rerun keeps the **random 60/20/20 split**. No grouped view; the random-split caveat goes in section 7.4 and on the deck's limits slide. | user |
| Q6 | P15 as decided: `z(log(H − 1))` is a swap candidate for `z(H)` in the count GLMs, declared identically in notebooks 02, 03 and 04. Notebook 02 is edited, not rerun: D40 and D42 stand. | P15 |
| Q7 | **The test part is evaluated once, at the end of C** (C5). | user |
| Q8 | The failure analysis runs on **validation**, models fitted on train, as git-ignored scripts (P4). The views the user keeps are added to notebook 04 **before** the test click (replaces S9). The best-runs run and the final run are both logged at C5, at one commit. | user + review |
| Q9 | Views of the **total** (row sum) are added to notebook 04 in any case: today no metric, beeswarm or permutation figure covers it. | user's list |
| Q10 | The deck: content first in `docs/STAKEHOLDER_DECK.md`; converted to **.pptx** only when the content is approved. At most four word formulas, no symbols, no code. | user |
| Q11 | One set of PNGs in `docs/figures/` (matplotlib, P9) serves the summary and the deck. | simplification |
| Q12 | Accepted simplifications: fewer rerun checks; merged analysis specs; one independent review per part. Record: sub-tasks on `main`'s line record in this plan's §9; sub-tasks on `docs/project-summary` record in `PROJECT_SUMMARY_PLAN.md` §9 (two branches appending to one section would conflict at every merge). | user + review |
| Q13 | **Models: Fable 5.2 only for the complex sub-tasks** (realism verdicts, each step's design consult, the noise floor, section 7, the final review). Opus 5.5 for implementation and analysis; Sonnet 5.5 for mechanical work. Each sub-task names its model and has one stop the user can verify. | user, 2026-11-28 |
| Q14 | The rerun is **two PRs**: PR-B (the candidate, after B2's check) and PR-C (notebook 04's views and the test look). `check_store.py` applies `git_commit == HEAD` per stage, so `tuning` is checked at B1's commit and `best_runs final` at C4's. | review |
| Q15 | Everything runs inside the project in git-ignored folders with `~/.venvs/age-group-prediction/bin/python`; each check runs once, static checks before long runs; the user commits and pushes; commit and PR texts carry no Co-Authored-By or "Generated with" line; every choice goes in the question dialog, recommendation first. | workflow rules |
| Q16 | **The failure analysis uses only what an analyst of real data can see**: the features, the true counts, the predictions and `neighborhood_id`. No hidden effect, simulator coefficient or config value enters an analysis or a conclusion. The simulator's truth appears only in one separate check per analysis, labelled "possible only in simulation", which validates the method. Replaces C2a's oracle and merges C2b into C2a. | user, 2026-12-02 |

## 2. What was simplified against the existing plans

1. Four analysis sessions (P13) → the topics are measured once and decided together (Q2).
2. Section 2 edited after every step → once (Q4).
3. After the rerun: `check_store.py` and the `MLFLOW_RUNS.md` §9 recipe only. Dropped: the skip
   re-clicks, the UI look, the separate review of recorded numbers.
4. No best-runs run in B2, so nothing is deleted and re-logged later: opening notebook 04 without
   a click already reads the store, runs its guard and shows validation scores with intervals.
5. S5a + S5b share one validation table; S5c shrinks to the three arms; S5d extends
   `review_s2_candidates/analysis.py:oracle()`; S6a + S6b → C6; S7a + S7b → C7.
6. S9 disappears (Q8). S5e's PNGs and the deck's figures are one script, one folder (Q11).

## 3. Part A: simulator realism

### 3.1 How it runs

- **A0.1** measures the four topics on the current simulator; **A0.2** adds the Israel column, the
  effect on the benchmark, the recorded decisions each change would reopen, and a recommended
  verdict; the four decisions go in one question dialog; decided changes are assigned to steps 5–7.
- **Steps 5–7** (only those decided), each on its own branch from `main`, in §11–§13's form, five
  sub-tasks: `x.0` plan + Fable consult → `x.1` model, config, unit tests → `x.2` intercept and
  level on 31 seeds (R24), the validation statistics tests → `x.3` fixtures, pins, full suite, docs
  → `x.4` independent review with a mutation check, PR text. A later step's `x.0` re-measures its
  topic on the simulator as it then stands.
- **AS1, AS2**: the summary update (Q4), after the last step, before B. Before that, `main` is
  merged into `docs/project-summary` after each step's PR (`PROJECT_SUMMARY_PLAN.md` P13). AS1
  starts from each step's list of the summary text it moved ("Docs that wait for the summary
  update": realism plan 14.10, and 15's and 16's records), then rereads sections 2 and 3 of
  `docs/PROJECT_SUMMARY.md` against the config.

Files a step changes (as steps 2–4): `configs/simulation.yml`,
`src/student_simulator/{config,neighborhood,building,features,outcomes}.py`, the component's unit
tests, a `tests/validation/test_<component>_statistics.py`, the ranges in
`tests/validation/helpers.py`, the EDA fixture, the three notebook characterization pins.

### 3.2 The four topics, with the preliminary read

From the code and recorded draws; A0.1 measures them. Starting points, not decisions.

**T1. Exogenous variables (step 5, neighborhood).**
- SES enters five draws directly (median age +3.5, household size −0.20·S + 0.18·S², daycares
  +0.35, tower log-odds +0.7, room tilt +0.35) and the rest indirectly. Independent draws exist only
  as noise: median-age noise (SD 4.5), household noise (SD 0.30), the hidden tower propensity
  (SD 1.0) and texture (SD 0.25).
- Share explained by SES: median age about 37% (already mostly its own); household size about 76%
  from SES and median age together (the heavily dependent one).
- Candidate drivers: (1) **SES**, kept; (2) **neighborhood newness**: would drive median age,
  planned school and tower propensity together, replacing three separate noises (lead 12.7.3);
  (3) **family orientation** (religious/traditional vs secular-urban): would drive household size
  and median age and replace most of the SES and SES² terms (lead 13.7.4).
- SES terms that could go: daycares, towers. To keep: room size, part of median age.
- **Recorded decisions these would reopen** (A0.2 names them per row): R3 (draw order), R5 (SES in
  daycares), R13 (SES in the tower odds, the user's own relation), R7 (the U-shape comes through
  household size). A driver independent of SES also moves step 1's calibrated targets: household
  size 4.88 in the lowest SES bin and corr(SES, median age) +0.6 to +0.75; in Israel family
  orientation and low SES are largely the same areas, so the driver would need a negative relation
  with SES or it loses that target.
- To decide: are new drivers **observed columns** (new features: the schema, preprocessing,
  notebooks and SHAP cost all change) or **hidden** (features become less SES-dependent, nothing
  downstream changes). Starting recommendation: hidden, entering only through observed features.

**T2. Household size (step 5).**
- *Is SES² significant?* In the generator its SD is 0.23, about 14% of the variance of H (the
  linear SES path about 43%, median-age noise about 19%, own noise about 24%). The shape is not a
  symmetric U: mean H by SES bin runs 4.88 → 2.77 (lowest at S = 1.14) → 3.01. It steepens the low
  end and gives a small rise at the top. For the models, an SES² feature gained only under the
  random split.
- *Why subtract 3?* 3.0 is the household size of the **reference neighborhood** (SES 0, median age
  31), not the mean; the mean is 3.18 because the squared term adds 0.18·E[S²]. Subtracting the
  reference only moves intercepts (daycares, school weights, the room tilt, the cohort score, and
  the count's log((H − 1.7)/(3.0 − 1.7))); R8 requires one reference neighborhood for all models.
- Options: keep and say so in the summary (recommended start); or centre the squared term
  (S² − 1). The second is **not free**: the SES-0 neighborhood would then have 2.82, the mean falls
  to 3.00, below step 1's target of 3.1–3.3, unless the baseline moves to 3.18 and every reference
  and intercept with it.
- If T1 adopts family orientation the squared term is its stand-in; decide T1 first.

**T3. Room mix (step 6, building).**
- *Towers have more small apartments*: already in, through −0.32·log(A/30): a 90-apartment tower
  gets −0.35, one SD of SES in the other direction.
- *Texture and high SES → large apartments*: already in (+0.35·S; the size term is zero at 30).
- *Low SES, texture, high median age → renewal moves families to larger apartments*: new, and it
  runs against R16 and R21 (large poor households are crowded). Renewal is already modelled as
  towers in older areas (`tower_median_age_coef` 0.3), and towers get smaller apartments. Lead
  12.7.4 found no age effect at fixed SES. Confidence in the proposed effect: low.
- *Examples of tilts*: A0.1 prints the four shares for extreme but sensible cases (S = −2, H = 5,
  30 apartments; S = +2, 30; S = +2, a 90-apartment tower; S = −1, a 120-apartment tower).
- *Dirichlet-multinomial or multinomial?* Room shares are observed features, so this is not target
  noise. A 4-room share's SD: multinomial only 0.090 at 30 apartments and 0.052 at 90; with
  concentration 30, 0.125 and 0.102. The layer gives a building a mix of its own (a developer picks
  a mix) and keeps the shares from being a near-function of the neighborhood, which is T1's
  concern. The value 30 was inherited, never calibrated. A0.1 measures, at 10, 30, 100 and ∞: the
  share SDs and the R² of each share on the neighborhood features. Starting verdict: keep the
  layer; the value follows the measurement.

**T4. Apartments (step 7).**
- *Too much randomness?* The cohort multinomial is the minimum: each child has one age and
  "probability × N" is not an integer; real data has more (siblings' ages are linked). The count is
  where it matters. A0.1 prints the noise budget of building sums on the current simulator:
  features, neighborhood effect (SD 0.20), building effect (0.25), the NB2 draw (φ = 3), the cohort
  draw, the cohort effect (0.20). (The recorded 0.40 / 0.23 relative RMSE and 35% are from before
  steps 3–4 and are stale.) Options: raise φ or shrink the hidden effects; both were out of scope
  under R18, the user's question reopens them.
- *A building-type factor?* The type is hidden (R12); leads 12.7.2 and 13.7.1 and R30 left it out.
  If wanted it enters through the observed `n_apartments` (a log-size term). Reality is ambiguous.
  It would make `n_apartments` informative beyond exposure (today γ = −0.025), which bears on
  section 7.3.

## 4. Part B: the rerun

**B1 (branch `feat/rerun-candidate` from `main`, after the last step).**
- The candidate, as built in `.mlflow-check/summary/check_s2.py:274-276`:
  `Plan(name="log_excess_household", transforms=(CenterByReferencePoint(reference_point=1.0), Log(),
  Standardize()))` on `avg_household_size`, added to `_glm_count_candidates`
  (`notebooks/03_hyperparameter_tuning.py:676-685`; plans at `:475-512`), copied identically to 02
  and 04. Pins: `test_hyperparameter_tuning_notebook.py:948-1063` (02 = 03),
  `test_model_inspection_notebook.py:217-279` (03 = 04, as cell text).
- Check that the minimum of H stays above 1.0 after steps 5–7.
- Search-space notes fitted to old data (`search_spaces.py:103-104, 116-118`,
  `HYPERPARAMETER_TUNING.md:427-435`, `negative_binomial.py:20-23`) are not re-measured before the
  run; B2 checks that no best value sits on a range edge and the notes are updated after it.
- Notebook settings and `check_store.py` do not change. ruff, mypy (`--cache-dir` in the
  scratchpad), the affected tests once.

**B2 (the user clicks).** Pre-checks: no offloaded file under
`src tests notebooks configs checks studies`; clean tree; notebooks restored from HEAD before one
that logs is opened (the `git_dirty` trap); `studies/` holds no folder for the new config hash.
Store: move `.mlflow-check/mlflow.db` and `.mlflow-check/mlartifacts/` into
`.mlflow-check/backup_da6afc9/` (the db stores absolute artifact paths, so the backup is readable
by MLflow only if moved back); `summary/`, `realism/`, `e/` stay; `.env` unchanged. Never
`rm -rf .mlflow-check`.
1. Notebook 03: both Tune buttons (8 + 16 runs).
2. Notebook 04: open only, **no click**: the guard passes; record the best runs and their
   validation scores with intervals.
3. `check_store.py` on a copy, stage `tuning`; the §9 recipe. Each once, before any commit.
4. The range-edge check. Tag B1's commit (`rerun-tuning`) so the runs' `git_commit` survives the
   squash. Then PR-B; merge `main` into `docs/project-summary`; there: point
   `PROJECT_SUMMARY_PLAN.md` §3 at the new store, re-run `check_s2.py` (the candidate is now
   declared), then S3a and S3b can run.

## 5. Part C: failure analysis

Branch `feat/inspection-total-views` from `main` after PR-B. Scripts and CSVs in
`.mlflow-check/summary/c*/`. On validation, models fitted on train.

- **C1a. The validation table.** Rebuild both best models by notebook 04's path (`read_tuning_run`,
  `rebuild_best_run`, as `.mlflow-check/e/recipe_s9.py`); one row per validation building: features,
  true and predicted counts (three cohorts, total, both models), joined with the hidden effects
  (`SimulationResult.building_effects`, `.neighborhood_effects`). Check: scores equal the two best
  tuning runs' `scores.csv` exactly.
- **C1b. Distributions and bias.** Per cohort and total, for train, validation and test: mean, SD,
  quantiles, maximum, zero share, children per apartment (labels only; no model touches test).
  Bias mean(predicted − true) per cohort and total, both models, with neighborhood-bootstrap
  intervals (`BootstrapEvaluator`, `scoring.py`).
- **C1c. Size groups and ranges.** Four groups by the true value, per cohort and total: RMSE, MAE,
  bias, wMAPE, and true vs predicted minimum, maximum and quantiles. Grouping by the true value
  always shows under-prediction at the top (regression to the mean), so the same table is also
  grouped by the **predicted** value. Plus error by `n_apartments` quintile, household-size and
  median-age bins; the best and worst five buildings per model and what they share.
- **C2a. The noise in the errors, from the residuals (S5d; Q16; C2b merged in).** Observable inputs
  only. The squared error of a count grows with the predicted count as `a·ŷ + b·ŷ²`: counting noise
  (`ŷ`), extra household noise (`(a − 1)·ŷ`), and what the whole building shares (`b·ŷ²`: unseen
  factors or model error). Estimated on validation with neighborhood-bootstrap intervals: the error
  against pure counting noise; how far the two models' errors agree; `a`, `b` and the three parts of
  the total's squared error; the floor as a range; the part two buildings of one neighborhood share;
  and where the error is larger than expected (standardised residuals by feature segment). Then one
  labelled truth check in its own script: the simulator's expected counts given the features only
  (coefficients from the simulator's own functions, the cap at 10 exact, checked by redrawing) and
  its true `a`, `b` beside the estimates.
- **C3a. SHAP answers and coverage.** Written answer with numbers: the waterfall's "mean
  prediction" is the building's `n_apartments` × one fixed background rate per cohort
  (`inspection/shap_values.py:140-155`) when the best run uses the exposure, so it changes per
  building by design; all nine features are drawn, nothing is folded into an "other" bar; what the
  base absorbs is the exposure role of `n_apartments`. Coverage table: figure type × (total, three
  cohorts) × (validation, test) × (logged, menu only).
- **C3b. Waterfall prototype and the three arms.** A waterfall with a **fixed base** plus one
  "building size" bar, beside a children-per-apartment version; the three arms of `n_apartments`
  on validation. Then the **C-stop dialog**: which views go into notebook 04 (the total's metrics,
  beeswarm and permutation are in by Q9), and whether a finding calls for a model change before the
  test look (default none; a re-tune first deletes the affected study files and their MLflow runs,
  because the study cache does not detect code changes).
- **C4a. The total in notebook 04.** Only in 04's own cells after the read: the copied cells,
  `METRICS`, `COHORTS` and `compute_metrics`' existing outputs stay identical, or the guard refuses
  the B2 store. Acceptance: a script run of 04 without a click passes the read cell on the B2 store.
- **C4b. The chosen views, `check_store.py` counts, review.** Counts (54 metrics, 18/33 figures,
  3/7 tables) updated; tests; static checks. The user commits.
- **C5. The test look (the user clicks).** Clean tree, notebooks from HEAD. "Inspect the best
  runs", then "Evaluate on the test part", once. `check_store.py` on a copy, stages
  `best_runs final`, before any commit. Test scores into §9. No model, setting or selection change
  after this. PR-C; merge `main` into `docs/project-summary`; S4a and S4b can run.
- **F1. Result figures** (before C6): PNGs from C's CSVs and the final run's tables.
- **C6. Summary section 6** (S6a + S6b specs). Every number marked validation or test. Beside the
  first waterfall, the note of `MODEL_INSPECTION.md` §5: the "mean prediction" differs per building
  because it is the building's `n_apartments` × one background rate per cohort (C3a's numbers).
- **C7. Summary section 7** (S7a + S7b specs): which model when; why they fail (error against the
  estimated floor of C2a, size; Q16); why `n_apartments` ranks low; future steps (Model 3, a split by
  neighborhood with the random-split caveat, importance moving feature and exposure together).
- **C8a, C8b.** Links and render; the whole-document review and the summary's PR (after the deck).

For the deck: the bias chart, the size-group chart, model against the estimated floor (C2a), one waterfall, the
importance bar.

## 6. Part D: the stakeholder deck

On `docs/project-summary`, after C7.

- **D1.** `docs/STAKEHOLDER_DECK.md`: per slide a title stating the takeaway, at most four bullets,
  the figure's file name, a speaker note. The user reviews and approves the content.
- **D2.** EDA figures from the benchmark dataset, added to `.mlflow-check/summary/figures.py`
  (notebook 01 is not rerun); each PNG under 300 KB.
- **D3.** The approved markdown → `docs/stakeholder_deck.pptx` with the pptx skill (or the user
  converts the same markdown in Claude Desktop). Review: each results number against the summary,
  each EDA number against `figures.py`'s output, validation and test labelled.

Outline (13 slides): 1 title · 2 the question: how many children, of which school age, will live
in a building · 3 why simulated data: no fine-grained real counts; a simulator calibrated to Israel
gives a known truth · 4 how a building is generated, one picture · 5 the data at a glance · 6 EDA:
what moves the number of children · 7 EDA: how the features relate · 8 two models in words: "each
cohort on its own" and "total × cohort share" · 9 how we chose and tested · 10 results: the best
model's error in children per building, against the best possible · 11 where it fails: by size and
cohort, over- or under-estimation · 12 what drives a prediction · 13 limits and next steps.

## 7. What happens to `docs/PROJECT_SUMMARY_PLAN.md`

- Stay, with their prompts: **S3a, S3b** (after PR-B is merged in), **S4a, S4b** (after C5).
- Replaced here: S5a–S5d → C1a–C3b; S5e → F1, D2; S6a–S6b → C6; S7a–S7b → C7; S8a–S8b → C8a–C8b;
  S9 → C4a–C4b. The "306" in S5b is void.
- Note at the top of its §6, added on `docs/project-summary` after P0's merge: "S5a–S9 are
  replaced by `docs/NEXT_PHASE_PLAN.md` (2026-11-28). S3a–S4b stay here and run after that plan's
  B2 and C5; this section's §9 also records that plan's sub-tasks done on this branch."
- `docs/SIMULATOR_REALISM_PLAN.md` §7 (on `main`, in P0): the row "5 | The reruns" becomes steps
  5–7 plus the rerun, pointing here; R9 and P15 named.

## 8. Sub-tasks: one stop each, the model, how the user verifies

| Id | What | Model | Branch | The user verifies |
|---|---|---|---|---|
| P0 | Commit this plan and the realism-plan pointer; PR; merge `main` into `docs/project-summary`; add the summary-plan note there | user | `docs/next-phase-plan` | the two notes read right |
| A0.1 | Measure T1–T4 (scripts `.mlflow-check/realism/a0_*.py`) | Opus 5.5 | `main`, nothing tracked | four output files; the tilt examples |
| A0.2 | Verdict tables, the four decisions, steps assigned | **Fable 5.2** | `main`; the §9 entry is carried to the first decided branch | the tables; the dialog |
| x.0 | Step plan + design consult (x = 5, 6, 7) | **Fable 5.2** | `feat/realistic-…` | the plan section |
| x.1 | Model, config, unit tests | Opus 5.5 | same | the diff; unit tests pass |
| x.2 | Calibration on 31 seeds, validation statistics tests | Opus 5.5 | same | the calibration table |
| x.3 | Fixtures, pins, full suite, docs | Sonnet 5.5 | same | suite result |
| x.4 | Independent review with a mutation check; PR text | Opus 5.5 | same | findings; the PR |
| AS1 | Summary section 2 + `check_s1c.py` entries, from each step's list of the summary text it moved (§3.1) | Opus 5.5 | `docs/project-summary` | `check_s1c.py` green |
| AS2 | Sections 1 and 3 numbers + `check_s2.py` | Sonnet 5.5 | same | `check_s2.py` green |
| B1 | The candidate in 02/03/04; review by an Opus subagent | Opus 5.5 | `feat/rerun-candidate` | the diff; pin tests pass |
| B2 | The run and its checks; PR-B | user clicks; Sonnet 5.5 | same | `check_store.py` 0 failures; scores |
| C1a | The validation table | Opus 5.5 | `feat/inspection-total-views` | scores equal `scores.csv` |
| C1b | Distributions, bias | Sonnet 5.5 | same | two tables |
| C1c | Size groups, ranges, bins, best/worst | Sonnet 5.5 | same | the tables; groups sum to n |
| C2a | The noise in the errors (C2b merged in) | **Fable 5.2** | same | the noise-parts table, the chart; the labelled truth check |
| C3a | SHAP answers, coverage table | Opus 5.5 | same | base ÷ `n_apartments` constant |
| C3b | Waterfall prototype, three arms; the C-stop dialog | Opus 5.5 | same | two figures; the dialog |
| C4a | The total in notebook 04 | Opus 5.5 | same | 04 reads the B2 store, no click |
| C4b | Chosen views, `check_store.py` counts; review by an Opus subagent | Opus 5.5 | same | tests pass; findings |
| C5 | The test look; PR-C | user clicks; Sonnet 5.5 | same | `check_store.py` 0 failures |
| F1 | Result figures | Sonnet 5.5 | `docs/project-summary` | the PNGs |
| C6 | Summary section 6 | Opus 5.5 | same | numbers against the CSVs |
| C7 | Summary section 7; review by an Opus subagent | **Fable 5.2** | same | each claim cites a number |
| D1 | Deck content in markdown | Opus 5.5 | same | the markdown |
| D2 | EDA figures | Sonnet 5.5 | same | the PNGs |
| D3 | The .pptx; review by an Opus subagent | Sonnet 5.5 | same | the file opens; numbers match |
| C8a | Links, render | Sonnet 5.5 | same | zero broken links |
| C8b | Whole-document review; the summary's PR | **Fable 5.2** | same | findings; the PR |

At each stop the session prints: what was done, the commit message in a code block, the next
sub-task's prompt in one code block with its model, and at a PR the title, body, squash text, branch
deletion and the commands for the next branch.

### Session prompts

Opening (every session; joined with the sub-task text into one block):

```
Read docs/NEXT_PHASE_PLAN.md (§1 decisions, §8 sub-tasks, §9 record) and the files your sub-task
names. First: find src tests notebooks configs checks docs -flags +dataless | wc -l ; if not 0,
tell me and wait. Rules: run only inside the project, scripts and outputs in git-ignored folders
(.mlflow-check/...), with ~/.venvs/age-group-prediction/bin/python; static checks before long
runs; each check runs once; do not commit or push: give me the commit message in a code block with
no Co-Authored-By line; every choice for me goes in the question dialog, recommendation first. Do
exactly one sub-task, add its entry to the record, then stop and print the next sub-task's prompt
in one code block with its model. Follow best practices and do not overcomplicate: the simplest
code that does the job, a flow and code that are easy to read and follow (clear names, short
functions, no clever tricks, no unneeded layers or options).
```

A0.1 (Opus 5.5):

```
Sub-task A0.1. On main. Read configs/simulation.yml, src/student_simulator/, this plan's §3.2, and
section 2 of the summary with: git show docs/project-summary:docs/PROJECT_SUMMARY.md . Write and
run scripts .mlflow-check/realism/a0_t1.py … a0_t4.py on the current simulator (large draws, as
.mlflow-check/summary/s1c2_analysis_2_3.py does). Measure only; no verdicts, no simulator change.
T1: each feature's R² on SES and the feature correlation matrix. T2: the variance of household
size by component, mean H by SES bin, the mean against the reference 3.0. T3: the four room shares
for the tilt examples in §3.2; at Dirichlet concentration 10, 30, 100 and none: each share's SD at
30 and 90 apartments and its R² on the neighborhood features. T4: the noise budget of building
totals and cohort counts by component; children per apartment by building type and size at fixed
features. Print one table per topic to a0_tK.out and show them to me. The record entry is not
written by this sub-task (nothing tracked changes); A0.2 writes it.
```

Later prompts are printed by the session before them; step `x.0`–`x.4` prompts follow
`SIMULATOR_REALISM_PLAN.md` §13.9.

## 9. Record

- **Planning (2026-11-28, Fable 5.2).** Three explorations; the user's decisions Q2, Q4, Q5, Q7,
  Q10, Q12, Q13 and the plan's location. Independent review (Fable 5.2): 20 findings, each
  reproduced against the files, all folded in: the commit rule is per stage (Q14); no best-runs run
  in B2; C4 must keep the read path identical; C1a compares with `scores.csv`; the study-cache
  pre-check; the summary files are not on `main`; two record sections; the two-PR rerun; scoped
  offload checks; AS split with `check_s2.py`; the SES² share 14%; the cost of centring S²; the
  recorded decisions T1 and T3 reopen; stale noise numbers; `oracle()`'s hard-coded coefficients;
  the deck's EDA numbers checked against the figure script.
- **A0.1 (2026-11-29, Opus 5.5).** Four scripts, `.mlflow-check/realism/a0_t1.py` … `a0_t4.py`,
  outputs `a0_t1.out` … `a0_t4.out`; measures only.
  - T1 (200,000 neighborhoods; 50,188 buildings): R² on SES: median age 0.37, household size 0.43
    (0.57 with S², 0.76 with S² and median age), daycares 0.04, school dummies at most 0.013,
    `n_apartments` 0.04, room shares 0.10 / 0.00 / 0.07 / 0.05. Correlations: SES–age +0.61,
    SES–household −0.65, age–household −0.74.
  - T2: variance of household size: linear SES path 43.5%, SES² 14.5%, median-age noise 19.0%, own
    noise 23.7%. Mean by SES bin 4.87 → 2.77 (lowest at S = 1.14) → 3.01. Mean 3.176 against the
    reference 3.0; 42% of neighborhoods below 3.0.
  - T3: mean rooms of the tilt examples 3.79–4.31. SD of the 4-room share at 30 / 90 apartments:
    0.125 / 0.102 at concentration 30, 0.090 / 0.052 with no Dirichlet layer (the layer is 48% / 74%
    of the variance). R² of the 3-room share on the neighborhood features: 0.06 (10), 0.105 (30),
    0.16 (100), 0.19 (none).
  - T4 (1,000 neighborhoods, 10,050 buildings): the features explain 70.7% of the building total's
    variance. Of the noise: building effect 48%, neighborhood effect 30%, the NB2 draw 20%. Noise
    per building 0.40 of the expected count (0.23 with the effects known); cohorts 0.59 / 0.48 /
    0.52. Observed over expected: texture 0.990, tower 0.986.
- **A0.2 (2026-11-29, Fable 5.2).** Four verdict tables (question, measured, Israel from memory with
  confidence, effect on the benchmark, decisions reopened, verdict). The recommendation was keep on
  all four; the user decided otherwise in three rounds of the dialog:
  - **T1:** one observed building column, **project type** (urban renewal or new area), drawn from
    median age, the planned school and a hidden neighborhood plan, with no SES term. Renewal keeps
    the texture and holds fewer, older children; a new area has more towers and young families.
    Drawn in step 6, effects in step 7. Reopens R12, R13, R14, R18, R30. Not taken: decoupling
    daycares and towers from SES (the relations make sense; both are 96% independent already),
    building age (all the buildings are new), neighborhood age (related to SES), price-capped share,
    distance to school, parks. The column also enters the modeling side (preprocessing, notebooks
    01–04, tests, docs): 6.0 scopes it.
  - **T2:** the household-size reference becomes the mean, 3.18. Step 5. Reopens R8, R19, R24, R26
    and the school reference shares. 5.0 decides between an exact re-solve (data unchanged, round
    values lost) and round values with a recalibration.
  - **T3:** step 6 reduces the random layer of the room mix: 6.0 measures Dirichlet off against a
    higher concentration and removes the layer unless it proves essential.
  - **T4:** step 7 lowers the noise: smaller hidden effects and the project-type terms; φ stays
    (the overdispersion is 6% of the noise). Target: features explain 80–85% of the building
    total's variance. Reopens R18, R24.
  - **Steps:** 5 the reference (`feat/realistic-reference`, plan §14), 6 project type and the room
    mix (§15), 7 children and noise (§16).
- **5.0 (2026-11-29, Fable 5.2).** Step 5's plan is `docs/SIMULATOR_REALISM_PLAN.md` §14, decisions
  R31–R35; its record is 14.10. No simulator change.
  - **The generator:** baseline 3.18 with the squared SES term centred on `ses_mean`² + `ses_sd`²
    from the config; computed level first, household size is bit-identical and R8 holds.
  - **Every use of 3.0** (daycares, school shares, the room tilt, the count's log term, crowding,
    the cohort score, the two transforms, the cross-check) is in 14.1 with its exact re-solve; the
    modeling side and the notebooks hold none.
  - **The user's choices** (two dialogs): the rounded re-solve (intercept −0.74, room effects
    0.43 / 0.76 / 0.89, daycare 1.07, school shares 0.585 / 0.185 / 0.230); cohort shares
    0.222 / 0.384 / 0.394; room base shares unchanged.
  - **Measured** (`.mlflow-check/realism/s5_resolve.py`, `s5_rounded.py`): the exact re-solve
    equals today's data on 4 draws; rounded, the 31-seed mean is 0.874 (today 0.879), the split
    26.9 / 38.2 / 34.9, each seed a new population.
  - **The Fable consult:** algebra, identity and figures confirmed; eight findings taken (two
    anchor tests with the old literals, a paired check before the level in 5.2 with no automatic
    re-centring, the cohort shares, missed test locations, the sub-task order).
  - Next: 5.1 (Opus 5.5).
- **5.1 (2026-11-29, Opus 5.5).** The centred draw (R32's order) with the exact values reproduces
  `main`'s data on 4 draws: 16 of 16 hashes, against `s5_resolve.out` and `main`'s code
  (`s5_identity.py`). Then the rounded config (14.4), the two anchor tests, the mean test
  3.15–3.21 and the moved tests.
  - Results: the unit suite and `test_neighborhood_statistics.py` gave 1432 passed and 1 failed.
    The failure was a test 14.5 missed: it replaced the text `none: 0.25`, which is gone. After
    the fix, `test_config.py` gave 45 passed.
  - No new static findings.
  - The review (mutations on copies) found no bugs; its three nits are fixed or recorded.
  - Next: 5.2 (Opus 5.5). Record: realism plan 14.10.
- **5.2 (2026-11-29, Opus 5.5; design check Fable 5.2).** All of 14.3's rules pass
  (`s5_level.py`).
  - Paired, rounded against exact: mean −0.27%, split +0.08 / 0.00 / −0.08 points on seeds
    42 / 7 / 11. The daycare rate (−0.40%) and the school probabilities are printed as evidence.
  - 31 seeds: mean 0.874, split 26.9 / 38.2 / 34.9, which reproduce `s5_rounded.out` exactly.
  - The canonical ranges equal 14.2's.
  - `tests/validation/`: 57 passed.
  - The opening above now asks for simple, easy-to-follow code and flow (the user).
  - Next: 5.3 (Sonnet 5.5).
- **5.3 (2026-11-29, Sonnet 5.5).** The EDA fixture is regenerated (5 fields changed, all
  explained; `main`'s code reproduces the old one). One notebook pin moved: rows at seed 7,
  1564 → 1561. Full suite: 1548 passed, 1 skipped, 1 xfailed.
  `SIMPLIFIED_MODEL_PLAN.md` and `docs/README.md` follow step 5; the docs that wait for the
  reruns and the summary are listed in realism plan 14.10.
  - Next: 5.4 (Opus 5.5).
- **5.4 (2026-11-29, Opus 5.5).** The independent review found no defect in the model, the
  config or the tests. 14.1's exact values and 14.5's quoted numbers recompute.
  - Mutation check (`s5_review_check.py`, 117 tests per copy): every mutation of 14.8's list
    fails at least one test. The cohort shares fail only the literal test, as expected.
  - Fixed: the formatting of two new test lines; the draw's docstring; this plan's status
    header.
  - Also fixed: `SIMPLIFIED_MODEL_PLAN.md` Step 4 had a direct SES² term of 0.05, stale since
    step 1. The non-linear SES effect comes through household size (children per apartment by
    SES bin 1.71 → 0.70 → 0.86), as the summary says.
  - §3.1 and AS1's row now say that `main` is merged into `docs/project-summary` after each step
    (P13), and that AS1 starts from each step's list of the summary text it moved (the user).
  - The PR text is printed in the chat. Next: merge step 5, then merge `main` into
    `docs/project-summary`, then 6.0 (Fable 5.2) on `feat/realistic-project-type`. Record:
    realism plan 14.10.
- **6.0 (2026-11-29, Fable 5.2).** Step 6's plan is `docs/SIMULATOR_REALISM_PLAN.md` §15, decisions
  R36–R42; its record is 15.10. No simulator change. Step 5 is marked merged (PR #34, `575ba0e`).
  - **The project type:** an observed building column, `urban_renewal` or `new_area`, drawn per
    building from median age (+1.0 per decade), a planned school (−2.0) and a hidden neighborhood
    plan (SD 3.0), with no SES term. 65% urban renewal; SES explains 0.5% of it.
  - **The tower odds** read SES and the project type (−1.0 for renewal); the median-age and
    planned-school terms go. Towers 21% in new areas, 11% in renewal, 14.6% overall.
  - **The room mix:** the Dirichlet layer is removed. Measured: not essential (the level and the
    split do not move; the shares stay far from a function of the neighborhood).
  - **The user's choices** (two dialogs): most buildings are renewal, 65%; the mild age slope; no
    planned-school hint in the tower odds; the intercept stays −0.74 and step 7 re-centres; the
    notebooks follow in step 6 (6.3b), the old `ModelingSchema` stack is not extended.
  - **Measured** (`.mlflow-check/realism/s6_room_mix.py`, `s6_project_type.py`, `s6_level.py`):
    the 31-seed mean is 0.881 (step 5: 0.874; paired +0.007, SE 0.005), the split
    27.0 / 38.1 / 35.0, the building counts equal on every seed.
  - **The modeling side:** `FeatureTransformer` drops an undeclared column silently, so notebooks
    02–04 need a second one-hot plan in each of 12 feature variants; `src` needs nothing.
  - **The Fable consult:** ten findings; all taken except its 30% share and steeper age slope,
    which the user decided otherwise.
  - Reopened: R12, R13, R14 (reworded). R18 and R30 wait for step 7.
  - Next: 6.1 (Opus 5.5).
- **6.1 (2026-11-29, Opus 5.5; review Fable 5.2).** The project type, the tower odds on SES and the
  project type, and the plain multinomial are in the code. The config and the unit and config tests
  follow 15.4 and 15.5. The simulator reproduces 15.2's observable rows exactly; the building
  counts at seeds 42 and 7 equal `main`'s. The one-type test's bound stays at 30% (18.4% with no
  plan). `tests/unit`: 1427 passed. The review found no bugs; its findings are fixed or recorded.
  - Next: 6.2 (Opus 5.5). Record: realism plan 15.10.
- **6.2 (2026-11-29, Opus 5.5).** The level with the code equals 15.2: mean 0.8811, split
  26.96 / 38.06 / 34.98, paired +0.0071 (SE 0.0049) against step 5 redrawn with `main`'s code. The
  canonical config at seed 42 has mean 0.819 and zero share 0.525. All of 15.3's rules pass, with
  no re-centring.
  - 15.5's five validation tests are written, with margins measured under the mutations (renewal
    by age at least 8 points; a tower gap of at least 3 points per SES tercile). Two old tower tests
    are gone. `tests/validation/`: 60 passed.
  - Next: 6.3a (Sonnet 5.5). Record: realism plan 15.10.
- **6.3a (2026-11-30, Sonnet 5.5; plan review Fable 5.2).** The EDA fixture is regenerated: 8
  fields changed, 44 did not, after `main`'s code reproduced the old one. The notebook pins did
  not move. Full suite: 1556 passed, 1 skipped, 1 xfailed. No notebook test waits for 6.3b: they
  cannot see the undeclared column. `SIMPLIFIED_MODEL_PLAN.md` follows 15.1 and 15.4;
  `PARAMETER_REFERENCE.md` has two short notes. The removed fields remain only in plan records.
  - Next: 6.3b (Opus 5.5). Record: realism plan 15.10.
- **6.3b (2026-11-30, Opus 5.5; plan review Fable 5.2).** `project_type` is declared on the modeling
  side: a second `OneHot` plan (reference `urban_renewal`) in all 12 feature variants of 02, 03
  and 04; notebook 01 shows it, with the analysis of what it relates to (every correlation within
  ±0.12) and the sentence on step 7.
  - A guard test now catches a variant that leaves a column out. On one-type rows the GLM fit
    gives the dummy a coefficient of 0, with no error.
  - The three docs follow. Pins: 58 passed. Full suite: 1557 passed, 1 skipped, 1 xfailed.
  - Decided after 6.3b (the user): one `OneHot` over both categoricals with an optional
    `drop` (R43), the trees keeping every level; Fable 5.2 reviewed the design.
  - Next: 6.3c (Opus 5.5), then 6.4. Record: realism plan 15.10.
- **6.3c (2026-11-30, Opus 5.5; design and code reviews Fable 5.2).** One `OneHot` encodes both
  categoricals: a mapping of columns to levels, the first the reference, and `drop` (R43).
  - The trees keep every level; the linear variants drop the reference, so their matrices are
    unchanged. `Plan.check_columns` refuses a one-hot plan applied to other columns or in
    another order; a pin checks drop per family.
  - Fable found no bugs; its findings are taken. Full suite: 1564 passed, 1 skipped, 1 xfailed.
  - Part B must delete the LightGBM studies of the current config hash before the rerun.
  - Next: 6.4 (Opus 5.5). Record: realism plan 15.10.
- **6.4 (2026-11-30, Opus 5.5; plan review Fable 5.2).** The independent review found no defect in
  the model, the config, the tests or the notebooks.
  - Mutation check (`s6_4_review_check.py`, 15 mutations plus two controls): every mutation of
    15.8's list fails its intended test; no gap. The order swap in the notebooks is refused when
    04's fixture fits the models.
  - Fixed: a long docstring line (`pipeline.py`), a stale comment (`building.py`), the README row,
    the plan's status header and R43 in two places.
  - The PR text is printed in the chat. Next: the PR, then merge `main` into
    `docs/project-summary`, then 7.0 (Fable 5.2). Record: realism plan 15.10.

- **7.0 (2026-11-30, Fable 5.2).** Step 7's plan is `docs/SIMULATOR_REALISM_PLAN.md` §16, decisions
  R44–R49; its record is 16.10. No simulator change. Step 6 is marked merged (PR #35, `2ebd412`).
  - **T4 re-measured after step 6:** the features explain 72.3% of the building total's variance
    (A0.1: 70.7%); the noise is 48% building effect, 31% neighborhood effect, 19% the NB2 draw.
  - **The project type's effects:** a main effect on one dummy, a new area, in both outcome
    stages: +0.20 on the log count (renewal holds 18% fewer children) and −0.30 on the cohort
    score. Renewal 0.81 children per apartment and 22 / 37 / 41; a new area 1.05 and
    33 / 39 / 28.
  - **Less noise:** the hidden SDs 0.18 / 0.14 (count) and 0.15 (cohort), each about 0.7 of
    today's; φ stays. The features explain 82.7% of the total and 78 / 78 / 70% of the cohorts.
  - **Re-centred:** intercept −0.81, reference shares 0.186 / 0.371 / 0.443. On 31 seeds the
    mean is 0.871 and the split 27.0 / 38.0 / 35.0.
  - **The user's choices** (two dialogs): the four values above; the new-area indicator; the SD
    pair and the school terms left to the session (0.18 / 0.14 kept; no school term changes).
  - **Measured** (`.mlflow-check/realism/s7_budget.py`, `s7_level.py`, each run once).
  - **The Fable consult** agreed on the budget, the form, the cohort term and the cohort SD; its
    count term (+0.25) and SD pair (0.20 / 0.10) were not taken. A Fable plan review: ten
    findings, all taken.
  - Reopened: R18, R30, and the values of R26 and R35. R36 and R40 are fulfilled.
  - Next: 7.1 (Opus 5.5). Record: realism plan 16.10.

- **7.1 (2026-11-30, Opus 5.5; review Fable 5.2): stopped before the code.** 16.3's count
  anchor, −0.94, left out the crowding term at household size 3.0; the code gives −0.96
  (−0.959). The plan is fixed (16.3 and the 7.1 prompt); no model value and no code changed.
  Next: 7.1 again (Opus 5.5). Record: realism plan 16.10.

- **7.1 (2026-11-30, Opus 5.5; review Fable 5.2): done.** The config follows 16.4. `join_context`
  carries `project_type`, and both outcome stages get the design column `new_area` (+0.20 on the
  count, −0.30 on the score). The unit and config tests of 16.5 are in, with the anchor at −0.96.
  On seed 42 (1,000 neighborhoods) the code equals `s7_level.out` to four decimals. `tests/unit`:
  1438 passed. The review found nothing that must be fixed; every mutation of 16.5 fails a test.
  Next: 7.2 (Opus 5.5). Record: realism plan 16.10.

- **7.2 (2026-11-30, Opus 5.5): done.** On the 31 benchmark seeds the code's per-seed table
  equals `s7_level.out`'s line for line. The canonical config at seed 42 gives 0.806 / 0.522,
  with recovery 0.113: no re-centring. 16.5's four validation tests are in, with the
  building-size guard inside each project type and `new_area` in the recovery's `expected`.
  `tests/validation/`: 65 passed. Next: 7.3 (Sonnet 5.5). Record: realism plan 16.10.

- **7.3 (2026-11-30, Sonnet 5.5): done.** The EDA fixture is regenerated (5 fields changed; the
  pins did not move), and the docs and notebook 01's text give the project type's direct
  effects. Full suite: 1574 passed, 1 skipped, 1 xfailed. Added at the user's ask: 7.3b, their
  own run of notebook 01 before 7.4. Next: 7.3b, then 7.4 (Opus 5.5). Record: realism plan
  16.10.

- **7.3b (2026-11-30): a decision during the user's run of notebook 01.** The simulator
  changes now: renewal becomes more likely where a school exists (reopens R37), before 7.4.
  Next: 7.3c, the plan (Fable 5.2). Record: realism plan 16.10.

- **7.3c (2026-11-30, Fable 5.2): done.** Measured first: on a large draw renewal is 68.5% where
  a school exists and 70.7% where none (a 2-point gap; seed 42's 11 is seed noise, SD 6 at the
  notebook's size). Decided: an existing-school term of +1.0 in the renewal odds, the intercept
  1.8 → 1.2 (R50); no re-centring of the children (R51). Planned as realism plan §17, with
  7.3d (Opus 5.5), 7.3e (Sonnet 5.5) and 7.3f (the user) before 7.4. Next: 7.3d. Record:
  realism plan 16.10.

- **7.3d (2026-11-30, Opus 5.5; reviews Opus 5.5 and Fable 5.2): done.** The existing-school
  term (+1.0) and the intercept 1.2 are in the config and `_sample_project_type`. On the 31
  benchmark seeds the code's per-seed table equals `s7_3c_level.out`'s line for line (mean 0.8737, split
  26.97 / 37.98 / 35.05); the canonical config at seed 42 gives 0.798 / 0.527, recovery 0.093:
  no re-centring. 17.5's five test changes are in. `tests/unit`: 1438 passed;
  `tests/validation`: 66 passed. Two reviews (Opus 5.5; Fable 5.2 at the user's ask) found
  nothing to fix; two stale test comments were corrected; a lead for 7.4 (the replay test is
  blind to the new term). Next: 7.3e (Sonnet 5.5). Record: realism plan 17.9.

- **7.3e (2026-11-30, Sonnet 5.5; plan review Fable 5.2): done.** The EDA fixture is
  regenerated (5 fields, all from 7.3d; the pins unchanged); notebook 01's project-type cell
  shows both school tables and the single-type share (40% of 122 neighborhoods); the gap's
  SD over the 31 seeds is 6.38 points; two docs updated. Full suite: 1575 passed, 1 skipped,
  1 xfailed. Next: 7.3f (the user), then 7.4 (Opus 5.5). Record: realism plan 17.9.

- **7.3f (2026-11-30, the user): done.** Notebook 01 run in edit mode: all fine, the notebook
  unchanged. Next: 7.4 (Opus 5.5). Record: realism plan 17.9.

- **7.4 (2026-11-30, Opus 5.5; plan review Fable 5.2): done.** No defect in the model or the
  config. Fixed: five stale docstring numbers (now 17.2's, measured from the code), notebook 01's
  sentence on the correlations (elementary excluded), a key check in the recovery's `expected`
  dict, `docs/README.md`'s row. Mutation check: every row fails its intended test but the
  recorded gap (the cohort SD). The user re-reads notebook 01's project-type cell before the PR.
  Next: step 7's PR, then merge `main` into `docs/project-summary`, then AS1. Record: realism
  plan 16.10.

- **B1 (2026-12-01, planned and implemented on Sonnet 5.5; plan review Fable 5.2, change review
  Opus): done.** On `feat/rerun-candidate`. `count__log_excess_household`, `z(log(H − 1))` in place
  of `z(H)`, is the seventh and last count-GLM candidate in notebooks 02, 03 and 04, from existing
  transforms (no `src` change); `FEATURE_TRANSFORMATIONS.md` §4.5 has a short note (the user).
  - **Minimum H:** 1.8 over the 1,523 buildings of seed 42, the config floor; the validator rejects
    a floor of 1 or below. On the same data the candidate equals `z(log(H − 1))` on train and the
    other columns equal `glm_base`'s (`.mlflow-check/rerun/b1_check.py`).
  - mypy passes; ruff's findings on the three notebooks are those of `HEAD`. The three notebook
    test files: 66 passed.
  - The review found nothing blocking. Its three prose findings are fixed; the declaration stays
    before the §6.2 block (a nit).
  - For B2: `check_s2.py`'s "planned, not yet declared" check is expected to fail when it is re-run.
  - Next: B2 (the user clicks; Sonnet 5.5).

- **B2 (2026-12-01, the user clicks; Sonnet 5.5; checks verified by Fable 5.2): done.** 24 new
  tuning runs in `.mlflow-check/mlflow.db` at B1's commit `367bece` (`git_dirty` false; config
  hash `8695d635`, 1,523 buildings, 913 / 305 / 305). Scripts and outputs: `.mlflow-check/rerun/b2_*`.
  - **Before the clicks:** the old store is in `.mlflow-check/backup_da6afc9/`. The old studies,
    `studies/retired/` and the `data=dd15b240` folder, are deleted (the user; the 24 journals of
    the old results are also artifacts in the old store, the retired set has no copy). Pre-checks
    passed: no offloaded file, a clean tree, no `studies/` folder for the new hash.
  - **Run times:** the 8 studies 3.0 min in total (longest 0.8), the 16 studies 11.0 (1.2).
  - **The split** (the user's ask, before tuning; labels only). Of 60 statistics, 5 fall outside
    the 95% band of 10,000 random splits of the same sizes. Test's kindergarten mean is 10.89
    (train 9.31, validation 8.89; 99.6th percentile). Of the 15 buildings with a total above 150,
    9 are in train, 6 in test and none in validation (largest totals 198 / 133 / 240). The share
    above the table's 90th percentile of the total is 11.0 / 5.9 / 11.5%. No sign of a split bug.
    **Kept** (the user): the random split, seed 42. To state with the results: validation tests no
    very large building, so test errors are likely to be larger (not measured; C1b, 7.4).
  - **Notebook 03** has one new display-only cell under the split (the user): each cohort's and the
    total's distribution per part. It is not in `367bece`. The notebook tests of 03 and 04 pass
    (59).
  - **Checks:** `check_store.py`, stage `tuning`: 0 failures. The §9 recipe: the best tuning run
    rebuilt exactly; the best-runs and final runs do not exist yet. Notebook 04 without a click:
    its guard passed.
  - **Best runs, validation, composite (95% interval over neighborhoods):**

    | Model | Best run | RMSE | MAE |
    |---|---|---|---|
    | independent cohorts | `lgbm_poisson`, exposure (`2d7a055611c142e7903ef6162276aafd`) | 4.989 (4.384–5.608) | 3.462 (3.119–3.844) |
    | total × probability | `lgbm_poisson` + `logistic`, exposure (`aba4c8b3ebc749398e22d33fc35dc1ff`) | 4.913 (4.329–5.505) | 3.406 (3.070–3.776) |

    RMSE per cohort (kindergarten / elementary / high school): 4.774 / 4.891 / 5.289 and
    4.576 / 4.836 / 5.298. The paired difference comes at C5.
  - **Range edges:** of 206 numeric best values, 22 are on a bound: `num_leaves` 4 (17 of 20,
    both best runs), `min_child_samples` 5 (4, one in Model 2's best total), `n_estimators` 200
    (1). 20 more are within 5% of a bound, none in a best run. The six tuned NB2 dispersions are
    0.011–0.023, three of them within 5% of the bound 0.01 (no NB2 run is a best run). Measured
    on train (5-fold CV RMSE, each run's other values kept, which favours the tuned value):
    - `num_leaves` 3 against 4: −0.32% to +1.28% (best runs +0.20%, +0.08%); 2: −0.33% to
      +9.28% (best runs +3.72%, +1.83%). **Accepted** (the user): the range stays 4–32.
    - `min_child_samples` 1 against 5: Model 2's best −0.02% (3: +0.30%); the two runs without
      the exposure gain 0.5% and 1.0% at 1; the classifier moves by at most 0.05%. The range stays.
  - **The old range notes, re-measured** (the user): `HYPERPARAMETER_TUNING.md` §4 (the method is
    there), the comments in `search_spaces.py` and `negative_binomial.py`, a paragraph in
    `INDEPENDENT_COHORT_MODELS.md` §2.3. What changed: `min_child_samples` no longer favours low
    values; the NB2 dispersions fell (0.12–0.18 → 0.07–0.09); a penalty of 1 no longer zeroes
    every coefficient; isotonic still fails (1 of 913 in one of 8 settings). No range changed.
    Not re-measured: the clause on whole studies against the old space (dropped: that space is
    not in the code), the seed-to-seed range, the SLSQP comparison. After the comment edits: ruff
    and mypy pass, the two modules' unit tests pass (49).
  - **To do by the user:** tag `367bece` as `rerun-tuning` before the squash merge. Next: PR-B,
    merge `main` into `docs/project-summary` (§4 B2.4), then C1a (Opus 5.5).

- **C1a (2026-12-01, Opus 5.5; plan, script and result reviewed by Fable 5.2): done.** On
  `feat/inspection-total-views`. `.mlflow-check/summary/c1a/c1a_validation_table.py` runs
  notebook 04 with no click, with `MLFLOW_TRACKING_URI` pointed at a copy of the store
  (`c1a/mlflow_copy.db`). So the read cell rebuilds both best runs (`read_tuning_run`,
  `rebuild_best_run`, refit on train), its guard `check_best_run` does not raise, and nothing
  predicts the test part.
  - **The table:** `validation_table.csv` has 305 rows, one per validation building, and 27
    columns. These are the ids, the 10 model features, the true counts (three cohorts and the
    total), both models' predicted counts, and the hidden effects `building_total_count_effect`,
    `building_cohort_effect` and `neighborhood_total_count_effect`. No value is missing.
  - **Check:** the scores computed from the CSV as read back equal each best run's validation
    rows of `scores.csv` exactly (24 per model). The composite RMSE and MAE are 4.989348 and
    3.462284 for `2d7a0556…`, and 4.912521 and 3.405754 for `aba4c8b3…`, as in B2.
  - Next: C1b (Sonnet 5.5).

- **C1b (2026-12-01, Sonnet 5.5; script reviewed by Fable 5.2 before its run): done.** On
  `feat/inspection-total-views`. `.mlflow-check/summary/c1b/c1b_tables.py` runs notebook 04 with no
  click on a copy of the store (`c1b/mlflow_copy.db`, the artifacts the real `mlartifacts`), and writes
  `distributions.csv` (12 rows: train, val, test × three cohorts and the total) and `bias.csv` (8 rows:
  two models × three cohorts and the total). `BootstrapEvaluator` is in `inspection/bootstrap.py`; the
  script uses notebook 04's `bootstrap_evaluator` (1000 resamples, seed 42, groups `neighborhood_id`).
  - **Checks (all pass):** each cohort's point bias equals the `bias` score in that best run's validation
    rows of `scores.csv` exactly; the total's bias equals the sum of the cohorts'; the cohorts'
    bootstrap statistics equal the `bias` rows of the notebook's `best_runs_val_scores_df` exactly;
    part sizes 913 / 305 / 305. (The first run stopped at the last, added check, on a column name,
    before any CSV was written; it was fixed and the script run again.)
  - **Distributions:** children per apartment (total) is 0.842 train, 0.838 val, 0.883 test; the mean
    total is 34.1 / 32.4 / 37.0, the maximum 198 / 133 / 240. Test is the heaviest part (SD 31.7 against
    27.5 train), so its errors are likely larger than validation's.
  - **Bias on validation** (predicted − true; 95% interval): independent cohorts, kindergarten −0.30
    (−0.87, 0.25), elementary +0.26 (−0.34, 0.80), high school +0.43 (−0.19, 1.03), total +0.39
    (−0.86, 1.67); total times probability, −0.23 (−0.78, 0.28), +0.31 (−0.26, 0.83), +0.37 (−0.29,
    0.92), total +0.44 (−0.77, 1.59). Every interval contains 0: no bias is distinguishable from zero.
  - **Fable 5.2 review of the result:** the biases and the validation distribution rows recomputed
    from `validation_table.csv` match exactly; the total's bias is the sum of the cohorts' (to 1e-16).
    Quantiles such as q90 = 19.6 are pandas' linear interpolation of integer counts. The total rows'
    intervals have no external reference (the notebook's table has cohort rows only).
  - Next: C1c (Sonnet 5.5).

- **C1c (2026-12-01, Sonnet 5.5; script reviewed by Fable 5.2 before its run, result after): done.** On
  `feat/inspection-total-views`. `.mlflow-check/summary/c1c/c1c_tables.py` runs notebook 04 with no click on a
  copy of the store (`c1c/mlflow_copy.db`; it needs `MLFLOW_EXPERIMENT_NAME` and
  `AGE_GROUP_MLFLOW_ARTIFACT_LOCATION` from `.env` as well as the URI; the first start stopped on the unset
  name before any computation) and writes `size_groups_true.csv`, `size_groups_predicted.csv`,
  `feature_bins.csv`, `extreme_buildings.csv`, `extreme_summary.csv`. Groups are equal-count (77/76/76/76;
  quintiles 61), ties at a border split by row order, so neighbouring groups share border values.
  - **Checks (all pass):** the groups of every table sum to 305 per model, cohort and feature; the overall
    scores (three cohorts and the composite; RMSE, MAE, bias, wMAPE) equal each best run's validation rows of
    `scores.csv` (tolerance 1e-9).
  - **By the true value (total, independent cohorts / total times probability):** bias +4.63 / +4.53 in the
    smallest quarter, −5.22 / −5.02 in the largest; RMSE 5.8 → 17.0 in both; wMAPE 0.48 → 0.21. Kindergarten:
    +1.98 → −4.20 (wMAPE 1.37 → 0.29). The same pattern in every cohort: regression to the mean.
  - **By the predicted value:** total bias +1.72, −0.47, −1.74, +2.02 (independent) and +1.85, −0.47, −1.69,
    +2.07; no monotone trend. Not zero in the lowest quarter (≈ 3.7 standard errors, about 15% of that group's
    mean total of 11.5); the top quarter's +2.0 is within its standard error (≈ 1.8).
  - **Feature bins (total):** RMSE grows with size, 6.0 (14–24 apartments) → 15.9 (44–160), wMAPE flat
    0.20–0.30; by household size 6.3 → 13.5 and by median age 13.7 (18–27) → 6.7 (34–45), the younger buildings
    having more children. wMAPE is 0.21–0.27 in every bin.
  - **Best and worst five:** the worst five are the same buildings in both models (B_000722, B_001512,
    B_000027, B_000735, B_000864; errors −46.6 to +42.4), mean 82 apartments and 94 children against 39 and 32 for
    all; 4 of 5 are `urban_renewal` and 4 of 5 have an existing school; the hidden effects are small
    (largest: B_000864's building cohort effect −0.49 with 153 apartments, over-predicted by 35–42). The best five
    are mid-sized (mean 25–35 apartments) and arbitrary (the 6th best is 0.29 against the 5th's 0.28).
  - **Fable 5.2 review of the result:** all five CSVs recomputed from `validation_table.csv` with plain
    pandas, equal (difference 0, the summary 7e-15); the true-value pattern is regression to the mean, not a
    defect by itself.
  - Next: C2a (Fable 5.2).

- **C2a (2026-12-02, Fable 5.2; plan, both scripts and the results reviewed by Fable 5.2 subagents):
  done; C2b merged in.** On `feat/inspection-total-views`. The first plan (an oracle from the true
  hidden effects) was rejected by the user and replaced under Q16. Folder `.mlflow-check/summary/c2a/`.
  - **Script 1, observable only** (`c2a_noise_from_residuals.py`; inputs: C1a's validation table
    without its three effect columns; no simulator). With e = y − ŷ, the squared error is read as
    `a·ŷ + b·ŷ²` (counting noise ŷ, extra household noise (a − 1)·ŷ, a part shared by the whole
    building b·ŷ²: unseen factors or model error). a and b: least squares of e²/ŷ on [1, ŷ], the
    total only; cohorts: a = 1 assumed. Intervals: 1000 resamples of neighborhoods, seed 42.
    Outputs: `poisson_reference.csv`, `noise_parts.csv`, `cohort_shared_variance.csv`,
    `variance_function.csv` and `.png`, `excess_by_segment.csv`. Checks: the 8 RMSEs equal C1c's
    size-group table; every segmentation sums to 305.
  - **What the data alone shows** (independent cohorts / total times probability; 95% interval):
    - Total RMSE 10.70 / 10.62 against 5.73 for pure counting noise; the squared error is 3.5 / 3.4
      times the Poisson one (2.7–4.3). Cohorts 1.9–2.7 / 1.9–2.4.
    - The error is not specific to a model: residual correlation 0.989 (total); the models' squared
      difference is 2.2% of the squared error (3–5% per cohort). Both use the same features, so this
      says nothing about signal both miss.
    - A building-level part exists: b = 0.037 (0.015–0.062) / 0.039 (0.018–0.065), a spread of about
      19% between a building and its prediction. a = 1.73 (1.00–2.49) / 1.58 (0.85–2.37) is poorly
      measured; a and b trade off.
    - Parts of the total's squared error: counting 29% (23–37), extra household 21% (0–45), shared by
      the building 50% (24–73); the other model 29 / 17 / 54.
    - **The floor is a range, not a number:** total RMSE 5.73 (counting only), 7.5 (5.6–9.3) / 7.2
      (5.2–9.1) with household noise, up to the models' 10.7. The data cannot say how much of the
      building's part is unseen factors and how much model error.
    - The neighborhood's part is not measurable: s_n = 0.007 (−0.004, 0.019) / 0.004 (−0.006, 0.015)
      on 311 pairs; the interval holds zero and also up to half of b.
    - Cohorts (a = 1): b is 0.11 / 0.10 kindergarten, 0.05 elementary, 0.085 high school, against
      0.05 for the total on the same footing: kindergarten and high school vary more than the total.
    - Segments (44 intervals per model, about 2 outside by chance; 7 outside in both models, in
      overlapping segments): no segment has more spread than expected. Both models over-predict at
      the low end by about a third of a standard deviation (lowest quarter of the prediction,
      smallest households, no school, oldest neighborhoods), and the spread there is below the
      fitted curve (lowest tenth: squared error 8.9 against counting noise 9.1). The data alone
      cannot tell a model bias from this draw.
    - The conclusions as drafted before script 2 ran are in `conclusions_before_truth.md`; the
      result review found three of them stronger than their intervals (the neighborhood part "is
      building-specific", the low-end over-prediction "is reducible", cohorts against the total's
      fitted b). The wording above is the corrected one.
  - **Script 2, possible only in simulation** (`c2a_truth_check.py`; validates the method). The
    expected counts given the features only: linear parts from `compute_log_mu`, `compute_theta`
    and `cohort_probabilities`, the cap at 10 exact (it removes 0.048% of the expected total), the
    hidden effects averaged out by quadrature with the config's SDs; no coefficient typed.
    - Identity check: the simulator's features, room shares, counts and effects equal the table.
    - Redraw check (2000 redraws, the simulator's own samplers): RMS(redraw mean − expected) for the
      total 1.04, 0.54, 0.27 at R = 125, 500, 2000; |z| > 2 in 3.3–7.9% of buildings (buildings of a
      neighborhood share an effect within a redraw); drift z between −0.42 and 0.12.
    - **The true features-only floor on this draw:** composite RMSE 4.879, total 10.552. The models
      are 2.3% / 0.7% above it (composite) and 1.4% / 0.7% (total). Over redraws the floor is 5.07
      (4.58–5.73) composite and 11.62 (10.01–13.74) total: this validation draw is a quiet one.
    - So the truth sits at the top of script 1's range: nearly all of the building's part is unseen
      factors. Estimates against truth: a 1.73 / 1.58 against 1.39; b 0.037 / 0.039 against 0.053;
      household floor 7.5 / 7.2 against 6.84; counting floor 5.73 against 5.80; building share
      50% / 54% against 38% / 34% removed by the true effects. All inside their intervals.
    - **Missed:** s_n. The truth, 0.0198 (37% of b), lies above both intervals. The pair estimator
      gives 0.003 even around the true expected counts on this draw: 311 pairs are too few and the
      bootstrap interval is too narrow.
    - The low-end over-prediction is mostly the draw: the true expected counts over-predict the same
      segments (z −0.22 to −0.31 against the models' −0.21 to −0.39; total bias +1.27 against +0.39
      and +0.44). The models' own part is +0.1 to +0.6 children, not distinguishable from zero.
    - The features-only floor is not a strict floor under the random split: the models' deviations
      from the true expected counts correlate with the hidden neighborhood effect (0.17 / 0.24;
      the reviewer's reading, not tested further).
  - **Run note:** script 2 ran twice. The first run went out before the review's fixes were applied
    (a failed patch step in a chained command); its output is kept as
    `c2a_truth_check_run1_before_fix.out`. Identity, cap, redraw and floor lines are identical in
    both; only three truth rows of the comparison changed.
  - **For C7 and the deck:** from the data alone, "about 29% of the squared error is counting noise
    and the floor lies between 5.7 and the models' 10.7 (total RMSE)". "The models are within about
    2% of the best possible" is a simulation-only statement and must be labelled so (Q16).
  - **Added at the user's ask (2026-12-02):** the explanation of why a waterfall's "mean prediction"
    differs per building is now a note in `docs/MODEL_INSPECTION.md` §5 (from reading
    `shap_values.py`; C3a confirms it with numbers), and C6 carries it into the summary's section 6.
    The summary itself is on `docs/project-summary` and is written at C6.
  - Next: C3a (Opus 5.5).

- **C3a (2026-12-02, run on Fable 5.2; plan, script and result reviewed by Fable 5.2 subagents):
  done.** On `feat/inspection-total-views`. `.mlflow-check/summary/c3a/c3a_shap_base.py` runs
  notebook 04 with no click on a copy of the store (`c3a/mlflow_copy.db`) and calls `ShapExplainer`
  as the notebook's own cell does: the notebook's 100 validation rows against its 50 training
  background rows, both best runs (both `lgbm_poisson` with the exposure), fitted on train. Outputs:
  `base_rate.csv`, `base_absorbs.csv`, `worked_buildings.csv`, `coverage.md`. Only observable
  inputs (Q16); no simulator truth is used, so there is no "possible only in simulation" check.
  Nothing predicts the test part.
  - **Why the waterfall's "mean prediction" differs per building.** It is the building's
    `n_apartments` × one background rate per cohort. The rate is the mean prediction per apartment
    over the 50 background rows:

    | Children per apartment | kindergarten | elementary | high school | total |
    |---|---|---|---|---|
    | independent cohorts | 0.2340 | 0.3334 | 0.3119 | 0.8793 |
    | total times probability | 0.2351 | 0.3408 | 0.3146 | 0.8905 |

    On all 100 explained rows the SHAP base ÷ `n_apartments` equals this rate (minimum = maximum,
    relative spread below 1e-9), per model and cohort. So the total's base runs from 12.3 children
    (14 apartments) to 102.9 (117 apartments), 12.5 to 104.2 for the other model. Base + bars
    equals the prediction (largest difference below 1e-6). For the other validation buildings
    (up to 160 apartments) the script checks the smallest and the largest size by direct prediction;
    in between it follows from the code: the prediction is the rate × the exposure
    (`count_model.py:139-140`) and every synthetic row is predicted at the building's own exposure
    (`shap_values.py:122-124`).
  - **Ten bars, not nine, and no "other" bar.** `X` has ten columns: nine features and
    `n_apartments`, which is also the exposure. The notebook's `waterfall_figure` draws ten bars,
    one per column, for each cohort and the total, both models (checked on one building; the
    function has no folding code). This plan's "nine features" (§5 C3a) should read ten columns.
  - **What the base absorbs: the exposure role of `n_apartments`.** Of the differences between
    buildings' predicted totals, 61% come from size × the constant rate (the base) and 39% from the
    bars, in both models (cohorts: kindergarten 42% / 40%, elementary 59% / 60%, high school
    61% / 58%). The base moves the total by 11.8 / 12.0 children on average (mean distance from
    its mean). The largest bar, `avg_household_size`, moves it by 7.8 / 8.9; the `n_apartments`
    bar by 0.11 / 0.16, rank 9 / 8 of 10 (rank 8 to 10 in every cohort). So the size effect in the
    base is about 105 / 75 times the `n_apartments` bar and, on average, larger than the largest bar: `n_apartments` ranks
    low in SHAP because its main effect is not in a bar.
  - **Three buildings (total, independent cohorts):** 14 apartments, base 12.3, bars −2.7,
    predicted 9.6 (true 13); 32 apartments, base 28.1, bars −1.6, predicted 26.6 (true 15); 117
    apartments, base 102.9, bars −85.1, predicted 17.8 (true 11). In the last one the waterfall
    starts at 103 and the bars take back 85: most of what the bars show there is the size
    being undone, not the building being explained. C3b's fixed-base waterfall addresses this.
  - The note in `docs/MODEL_INSPECTION.md` §5 holds as written; it is unchanged.
  - **Coverage** (`c3a/coverage.md`, read from notebook 04, with line references). "Logged" = an
    MLflow figure (the best-runs run on validation, the final run on test); "menu" = shown in the
    notebook only. The composite is a metric averaged over the cohorts, not the total.

    | Figure | Val: total | Val: composite | Val: each cohort | Test: total | Test: composite | Test: each cohort |
    |---|---|---|---|---|---|---|
    | Forest | none | logged | logged | none | logged | logged |
    | Ridge | none | logged | logged | none | logged | logged |
    | Permutation importance | none | logged | logged | none | logged | logged |
    | SHAP beeswarm | none | none | logged | none | none | logged |
    | SHAP waterfall | none | none | none | logged (5 worst); menu (best or worst k) | none | menu |
    | Counts histogram | none | none | none | logged | none | menu |
    | Counts scatter | none | none | none | logged | none | menu |
    | Cohort-shares bars | none | none | none | none | none | logged (all); menu (one neighborhood) |

    Forest and ridge are logged for RMSE only (the other five metrics: menu). The total has no
    forest, ridge, permutation or beeswarm figure on either part (Q9), and validation has no
    waterfall or counts figure. Logged counts 18 and 33, as `check_store.py` expects; the figure
    names equal those of the best-runs and final runs in `.mlflow-check/e/first_eval/` (older
    data, same file-name code).
  - Next: C3b (Opus 5.5).

- **C3b (2026-12-02, Opus 5.5; plan, script and result reviewed by Fable 5.2 subagents): done; the
  C-stop decided.** On `feat/inspection-total-views`. `.mlflow-check/summary/c3b/c3b_waterfalls_and_arms.py`
  runs notebook 04 with no click on a copy of the store (`c3b/mlflow_copy.db`), both best runs
  fitted on train, validation only. Outputs: `waterfalls.html`, `waterfall_buildings.csv`,
  `arms.csv`. Only observable inputs (Q16); no simulator truth, so no "possible only in
  simulation" check. Nothing predicts the test part.
  - **Two waterfall prototypes** (the notebook's 100 SHAP rows, 50 training background rows):
    (1) a fixed base, an average-size building (44.5 apartments, the background's mean) at the
    background rate: 39.16 / 39.66 children for every building, then a "building size (more
    apartments, same rate)" bar, rate × (n − 44.5), next to "n_apartments (effect on the rate)",
    then the other nine bars; (2) children per apartment: `ShapExplainer` without an exposure,
    from the background rate (0.879 / 0.890) to prediction ÷ `n_apartments`. Checked on all 100
    rows and four counts: each sums to its prediction (1e-6), and the count's bars are
    `n_apartments` × the rate's bars (to 1e-6) (the SHAP of a count at a fixed exposure is linear in it).
  - **The three buildings (total, independent cohorts; total times probability in brackets):** B_000407 (117
    apartments, true 11): fixed base 39.2, size bar +63.7, `n_apartments` bar −0.65, other nine
    −84.4, predicted 17.8; per apartment 0.879 → 0.152 (0.139). B_001054 (14): size bar −26.9,
    per apartment 0.879 → 0.686. B_000512 (32): size bar −11.0, 0.879 → 0.830. The fixed base keeps
    large opposing bars for a big building, because the size is priced at the average rate and the
    other bars at the building's own size; the per-apartment version puts every building on one
    scale.
  - **The arms of `n_apartments`** (best runs' hyperparameters, refit on train; paired differences
    against "both", neighborhood bootstrap over the 133 validation neighborhoods, 1000 replicates,
    95% interval). Composite RMSE, both = 4.989 / 4.913 (total 10.70 / 10.62, equal to C2a):
    - The feature, given the exposure (exposure only − both): +0.014 (−0.016, 0.049) / −0.013
      (−0.040, 0.017); total +0.008 / −0.052, intervals hold 0. No RMSE gain; in total times
      probability exposure only is slightly better on MAE and wMAPE (composite MAE −0.019
      (−0.035, −0.001), total MAE −0.071 (−0.132, −0.005); 7 of its 25 intervals exclude 0, all
      correlated, none in independent cohorts).
    - The exposure, given the feature (feature only − both, untuned refit): RMSE +0.20 (−0.03,
      0.47) / −0.004 (−0.16, 0.14), but deviance excludes 0 in both models and MAE in
      independent cohorts only: composite deviance +0.166
      (0.074, 0.281) / +0.080 (0.008, 0.156), total MAE +0.50 (0.10, 0.94) / +0.28 (−0.07, 0.65).
      The tuned no-exposure studies score 5.117 / 4.961 (no paired interval; in total times
      probability the untuned refit, 4.909, beats it).
    - Neither role: composite RMSE +2.09 / +1.94, total RMSE 17.96 / 17.61 against 10.70 / 10.62.
    - So: size is essential in some role; either role alone recovers almost all of the RMSE gain,
      and the exposure is still better on deviance (both models) and MAE (independent cohorts). Given the exposure, the feature role
      adds nothing measurable, consistent with its small SHAP bar (C3a: rank 8–10). One split, one
      seed, 305 buildings; "exposure only" has no tuned counterpart.
  - **The C-stop dialog (the user's answers):**
    - Views into notebook 04, beside Q9's total metrics, beeswarm and permutation: **bias with
      intervals** per cohort and total (C1b), **size groups by the predicted value** (C1c), and the
      **per-apartment waterfall** replacing the count waterfall, on **validation and test** (test:
      the five worst, as logged today). Not added: the error against counting noise (C2a), the
      fixed-base waterfall, the arms table (a section 7 finding). The user's rule: show only what
      adds to the understanding. Validation, because every decision is made there; test once, as
      the report.
    - Model change before the test look: the user's rule, "only if consistently better and
      explainable". Asked twice: the first question said "one interval among about 50", which the
      result review corrected (7 of total times probability's 25 exposure-only intervals exclude 0,
      none of independent cohorts'); asked again with the corrected numbers. Exposure only is
      slightly better in total times probability (MAE −0.56% composite, −0.93% total; RMSE −0.013,
      interval holding 0), not in independent cohorts (RMSE +0.014). Untuned, under 1%, on the
      validation part that picked the hyperparameters, one model only. **No change**; the best runs
      stand. "n_apartments as the exposure only" goes to section 7 as a finding and a future step.
  - Next: C4a (Opus 5.5); C4b adds the chosen views.

- **C4a (2026-12-02, Opus 5.5; plan, diff and script reviewed by Fable 5.2 subagents): the total
  in notebook 04 (Q9).** On `feat/inspection-total-views`. The total (the cohorts' row sum) is one
  more "cohort", `total`, in 04's own cells after the read; the copied cells, `METRICS`, `COHORTS`
  and the read's `compute_metrics` outputs are unchanged, so the guard still accepts the B2 store.
  The section 5 intro, 04's own markdown before the read, names the total too.
  - One new cell: `TOTAL_METRICS` (the five count metrics; no log loss, which scores the split
    into cohorts), `total_of` and `score_total` (the score and its neighborhood bootstrap, one
    seed, so the replicates pair with the cohorts'). The validation and test cells append the
    total's rows to the scores and the replicates; the tables, the paired difference, the forest
    and the ridge carry them (a cohort has a row only for the metrics it is scored on). The
    permutation importance gets `importance_metrics["total"]` (the selection metric on the row
    sums); the beeswarm draws the cohorts' SHAP values summed for `total`. The tables',
    permutation and beeswarm menus offer the total; the defaults are unchanged. The test reading
    and waterfall menus keep the cohorts and the composite (C4b's views).
  - The user's choice (dialog): the total goes into the tables and figures only; the logged
    metrics stay the composite's 54.
  - Logged at C5's click, after C4a: 54 / 54 metrics and 3 / 7 tables as before, the score tables
    58 rows (were 48) and the difference tables 29 (were 24), **22 / 37 figures** (were 18 / 33:
    per part and model a total permutation figure and a total beeswarm). `checks/check_store.py`
    (l.168-169) and `docs/MLFLOW_RUNS.md` (l.161, 638, 641) still say 18 / 33: C4b updates them,
    with its own views. The waterfall still names the total "composite" (C4b replaces it).
  - Checks, each once: ruff (no new finding; the 14 in untouched cells are at `HEAD` too); the
    notebook's tests, 34 passed (new: the total's scores and pairing, `build_dataset_figures`'
    22 paths, the ridge without a metric, the total beeswarm, the menus).
    `.mlflow-check/summary/c4a/c4a_read_check.py` on a copy of the store (`c4a/mlflow_copy.db`,
    the 24 tuning runs), no click: the read passes; the total's validation RMSE 10.6971 /
    10.6249 with intervals (9.2146, 12.0948) / (9.1677, 11.9954), equal to C3b's `.out`; the total's bias
    equals the cohorts' summed on every replicate; `importance_metrics["total"]` equals the table's
    RMSE exactly; one real permutation of the total runs on validation; the paired difference of
    the total, RMSE −0.072 (−0.389, 0.254), holds 0; the copy still holds only the 24 tuning runs.
    Nothing predicts the test part. Only observable inputs (Q16); no simulator truth.
  - Next: C4b (Opus 5.5).

- **C4b (2026-12-02, Opus 5.5; plan and script reviewed by Fable 5.2, the diff by Opus 5.5, the
  results checked by Fable 5.2): the C-stop's views in notebook 04.** On
  `feat/inspection-total-views`. Only 04's own cells after the read (and the section 5 intro);
  the copied cells, `METRICS`, `COHORTS` and the read's outputs are unchanged.
  - The user's answers (dialog): **"composite" names only the composite metric** (over the three
    cohorts' cells), **"total" the row-sum count**, everywhere; the waterfall is **per apartment
    for every cohort and the total**, the buildings ranked on the count it explains; logged: the
    size groups in both runs and the test's 5 worst waterfalls (per apartment, ranked on the
    total); the validation waterfall and the bias tables are shown only (the bias and its
    interval are in the logged score tables).
  - One definitions cell: `build_bias_table` (reads the bias rows of the cohorts and the total
    from a scores table, never recomputes), `build_size_groups_table` (4 equal-count groups by
    the predicted count, ties by row order, as C1c; n, `pred_min`, `pred_max`, RMSE, MAE, bias,
    wMAPE), `score_buildings` (each building on its own cells: cohorts, composite, total; it
    replaces the test reading's inline loop). The validation scoring cell also returns
    `best_runs_val_predictions`.
  - Validation, no click: `best_runs_val_bias_df`, `best_runs_val_size_groups_df`, the menus
    `best_runs_waterfall_cohort` and `best_runs_waterfall_buildings` (the 100 explained rows,
    worst first by `selection_metric`); after the click, `best_runs_waterfall_figures`. Test,
    after its click: `test_bias_df`, `test_size_groups_df`.
  - `waterfall_figure` per apartment: values, base, prediction and truth ÷ the building's
    exposure (`n_apartments`); with the exposure the base is the background rate, the same for
    every building (C3a). Menus renamed: the waterfalls' and the count figures' "composite"
    (the total) is "total"; the reading table offers the total too (`test_building_scores`
    gains its rows; the reading shows `total_true`, `total_predicted`). The final run ranks its
    5 worst on the total.
  - Logged at C5's click: **54 / 54 metrics, 4 / 8 tables** (+ `best_runs_val_size_groups`,
    `test_size_groups`), **22 / 37 figures**. `checks/check_store.py` expects these and each
    size-groups table by name; `docs/MLFLOW_RUNS.md` (counts, table and figure lists) and
    `docs/MODEL_INSPECTION.md` §5 (the waterfall per apartment) updated.
  - Checks: ruff check, 14 findings, all in untouched cells, as at `HEAD` (C4a's 14); ruff
    format, the one hunk in new code fixed, the others exist at `HEAD` (the format diff was
    viewed a second time, its first output having been cut). The notebook's tests
    (`tests/characterization/test_model_inspection_notebook.py`), 37 passed; run again after
    the review's fixes, 37 passed (new: the bias table, the size groups, `score_buildings`, the
    per-apartment waterfall, the logged tables and the total's ranking, the validation menu's
    worst building, the total's bias against the row sums).
  - `.mlflow-check/summary/c4b/c4b_read_check.py` on a copy of the store
    (`c4b/mlflow_copy.db`), no click, once: the read passes; nothing behind a button ran;
    `best_runs_val_bias_df` equals C1b's `bias.csv` and `best_runs_val_size_groups_df` equals
    C1c's `size_groups_predicted.csv` (largest difference 0 on every column); B_000407's
    per-apartment waterfall equals C3b's version 2 within 1e-6 (total 0.8793 − 0.7272 = 0.1521 /
    0.8905 − 0.7519 = 0.1386; kindergarten 0.0318 / 0.0300), and base ÷ `n_apartments` is one
    rate on all 100 rows; the menu's worst kindergarten building is B_000895 (|error| 23.40 /
    23.29); the copy holds only the 24 tuning runs. The script built its own SHAP explanation
    and called `waterfall_figure`: the function is checked, the click cell is not. Only
    observable inputs (Q16); no simulator truth. Nothing predicts the test part: the test views
    are checked by unit tests on synthetic data only.
  - The review's points not taken (outside C4b's views): one ranking helper for the three
    places that rank buildings; the menus offering "total" are labelled "Cohort" (C4a's too);
    the test selection's scores table has no total row.
  - Next: C5 (the user clicks; Sonnet 5.5).
- **C5, the test look (2026-12-02; the user clicked, once; Sonnet 5.5).**
  - Done at HEAD 3681b14 (tree clean, `git_dirty` false on both runs). "Logged the best runs' run:
    54 metrics, 4 tables, 22 figures." then "Logged the final run: 54 metrics, 8 tables, 37
    figures." Run ids: best runs' run `5d300d28b23642d3a1532339c2472a3d`, final run
    `f1b7b2aab52d4b1e824296fe1e3fb9ea`. No model, setting or selection changed (Q7).
  - `checks/check_store.py` on `.mlflow-check/summary/c5/mlflow_copy.db`, stages `best_runs final`,
    once: **FAILURES: 0** (`c5/check_store.out`). The numbers below are `c5/c5_numbers.py`'s output
    (`c5/c5_numbers.out`; the script was reviewed by Fable before its one run); observable inputs
    only (Q16). Notation: independent cohorts (IC) / total times probability (TP); [95% interval].
  - Environment: `.venv` is offloaded to iCloud (15,030 dataless files) and hangs `uv run`; the
    notebook ran from a fresh env `.mlflow-check/venv-nb.nosync` (`UV_PROJECT_ENVIRONMENT=...`).
    Marimo 0.24.0 there rewrote notebook 04 (version line, return lists, wrapping; no logic) after
    the clicks; restored to HEAD. Figure browser (read-only): `c5/browse_figures.py`.
  - **Composite RMSE:** validation 4.989 / 4.913; **test 5.759 [4.795, 6.735] / 5.740 [4.742,
    6.769]**. Composite MAE: validation 3.462 / 3.406; test 3.806 / 3.762. Composite wMAPE:
    validation 0.320 / 0.315; test 0.308 / 0.305.
  - **Total RMSE:** validation 10.697 [9.215, 12.095] / 10.625 [9.168, 11.995]; **test 13.787
    [10.777, 16.804] / 13.910 [10.756, 17.032]**. Total MAE: validation 7.654 / 7.623; test 8.593 /
    8.556. Total wMAPE: validation 0.236 / 0.235; test 0.232 / 0.231. The test RMSE is larger than
    validation (the intervals overlap); the test wMAPE is not (on test, the group RMSE rises 4.7 → 23.4 with the predicted total while the group wMAPE stays 0.21–0.26).
  - **Bias:** test composite −0.620 [−1.302, −0.029] / −0.670 [−1.402, −0.096] (validation +0.129 /
    +0.148, intervals contain 0); test total −1.860 [−3.907, −0.087] / −2.009 [−4.205, −0.288]
    (validation +0.386 / +0.444, intervals contain 0). On test the models under-predict, and the
    composite and total intervals exclude 0 (validation: they did not).
  - **Paired difference TP − IC** (negative favours TP), composite: test RMSE −0.019 [−0.104, 0.068]
    (validation −0.077 [−0.184, 0.022]); test Poisson deviance −0.036 [−0.086, 0.014] (validation
    −0.079 [−0.135, −0.030]); test log loss −0.00180 [−0.00309, −0.00051] (validation −0.00251
    [−0.00449, −0.00077]). Total: test RMSE +0.123 [−0.181, 0.418] (validation −0.072 [−0.389,
    0.254]); test MAE −0.037 [−0.225, 0.140]. Of the composite and total rows, only the composite
    log loss excludes 0 on both parts; the RMSEs do not: the two models are not told apart by RMSE
    on the test part either.
  - **Size groups of the total** (4 equal-count groups by the predicted total; test, IC / TP):
    RMSE 4.715 / 4.770, 7.338 / 8.133, 11.736 / 11.380, **23.424 / 23.617**; bias −0.265 / −0.297,
    −1.089 / −1.841, −1.696 / −0.728, **−4.412 / −5.191**; wMAPE 0.256 / 0.257, 0.244 / 0.246, 0.240
    / 0.247, 0.219 / 0.213. Validation largest group: RMSE 15.632 / 15.698, bias +2.017 / +2.065
    (first groups 4.538 / 4.525). The largest-predicted-total group (predicted 43–185 IC / 43–179 TP)
    carries the test RMSE and its bias turns negative; the test wMAPE stays 0.21–0.26 on every group.
  - **The five worst test buildings** (by |total error|, the final run's ranking; the same five for
    both models, in the same order): B_000721 (N_070, 160 apartments, true 240, predicted 154.2 /
    149.1), B_001094 (N_108, 81, true 173, 90.8 / 91.7), B_000197 (N_021, 88, true 172, 104.3 /
    100.2), B_001513 (N_149, 134, true 187, 131.5 / 134.1), B_000963 (N_096, 39, true 120, 72.5 /
    72.5). All five are under-predicted (errors −85.8 … −47.5 IC; −90.9 … −47.5 TP); they average
    100.4 apartments.
  - Not changed after the look: notebooks, models, settings, selections (Q7). The waterfall title
    with the counts, and a typical building for the deck's one waterfall, go to F1/C6.
  - Next: F1 (Sonnet 5.5, on `docs/project-summary` after PR-C).

## 10. Verification

- A steps: each validation test fails under its own mutation; the full suite passes; calibration
  ranges hold on 31 seeds. AS: `check_s1c.py` and `check_s2.py` green.
- B: `check_store.py` 0 failures for `tuning`; the §9 recipe exact; no best value on a range edge
  (or the edge is recorded and judged).
- C: C1a's scores equal `scores.csv` exactly; every grouping sums to the validation count; C2a's
  RMSEs equal C1c's and its truth check's redraw mean converges; C4a's script run passes the read; C5: `check_store.py` 0 failures for
  `best_runs final`.
- D: every results number found in the summary, every EDA number in the figure script's output; the
  .pptx opens and each figure renders.
