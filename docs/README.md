# Documentation

An index of the project's documents and what each one is authoritative for. If
implementation details conflict, the model specification controls behavior.

## Current Status

- **Simulator:** the simplified model is implemented and calibrated. The
  complexity roadmap in its Section 9 is specified but deferred.
- **Modeling (the stack still in use: `models/`, `experiment/`, `tracking/`):** the
  rebuild's Gates 1–9 were completed and accepted on 2026-09-15. The canonical
  final run is complete: the Bayesian conditional model was selected, with the
  other two families logged as comparators. The historical records below hold
  the full evidence.
- **In progress:**
  - the scikit-learn-style re-implementation of the models in `modeling/`
    (Models A and B done; see the [plan](MODEL_REIMPLEMENTATION_PLAN.md));
  - the multi-cohort models: Model A's cohorts combined in one object (done in
    PR #10, merged), then Model B rebuilt as `IndependentTotalProbabilityModel`
    (PR #11; see the [plan](MULTI_COHORT_MODELS_PLAN.md)) and rebuilt again on
    library estimators as `TotalTimesProbabilityModel`, without torch (PR #13;
    see the [plan](TOTAL_TIMES_PROBABILITY_MODEL_PLAN.md));
  - the `hyperparameter_tuning` package, rebuilt from the experiment notebook's
    tuning section (then section 5 of `02_experiments.py`; now
    `03_hyperparameter_tuning.py`, which imports it, with `02_objective_eda.py`)
    (PR #17; the [user guide](HYPERPARAMETER_TUNING.md);
    decisions in the [plan](NOTEBOOK_TUNING_PLAN.md));
  - the `splitting` package (built and tested, not yet wired);
  - the `inspection` package is complete (PRs #14 and C; the
    [user guide](MODEL_INSPECTION.md); decisions in the
    [bootstrap plan](MODEL_INSPECTION_PLAN.md) and the
    [importance plan](FEATURE_IMPORTANCE_PLAN.md));
  - the tuning notebook's MLflow runs are complete: 24 tuning runs, the best
    runs' run and a guarded final run, each behind a button (the
    [user guide](MLFLOW_RUNS.md); decisions in the [plan](MLFLOW_RUNS_PLAN.md)).

## Simulator

| Document | Authority |
|---|---|
| [Simplified model specification](SIMPLIFIED_MODEL_PLAN.md) | Canonical behavior, formulas, tables, observability rules, and Section 9 complexity roadmap |

## User Guides

| Document | Authority |
|---|---|
| [Modeling guide](MODELING_GUIDE.md) | User guide to the simulator-to-model pipeline, public APIs, configuration, evidence, and invariants |
| [MLflow experiments guide](MLFLOW_EXPERIMENTS_GUIDE.md) | The old stack's `tracking` package (not used by the tuning notebook): scratch tracking, run layout, metrics, search, final-run semantics, and model loading |
| [Hyperparameter tuning](HYPERPARAMETER_TUNING.md) | User guide to the `hyperparameter_tuning` package: the params records, components and search spaces per family, the two composites built from a trial's draws (the sharing flags), `CrossValidationTuner` (parallel folds, one named tune method per model), aggregation, the refit from `best_params` and the run record, reproducibility, hazards; a worked example on both rebuilt models run as written |
| [Model inspection](MODEL_INSPECTION.md) | User guide to the `inspection` package: the bootstrap interval of a metric (rows or whole neighborhoods), permutation importance per raw column (held-out and training rows, per component), SHAP values of the rate or the count (exact or permutation, codes for string columns, the plots), hazards; the worked example on both rebuilt models run as written |
| [MLflow runs](MLFLOW_RUNS.md) | The tuning notebook's MLflow runs: the 24 + 1 + 1 runs, each logged by the click that produces it, the scratch store and its refusals, the UI, what each run kind holds and its metric names, the skip and the final run's guard, comparing the tuning runs, rebuilding a model from a run (run and exact) |

## Model And Component References

| Document | Authority |
|---|---|
| [Independent cohort models](INDEPENDENT_COHORT_MODELS.md) | Model 1, rebuilt in `modeling`: `CountModel` (any regressor; the exposure as a weighted rate, with the derivation, or passed raw to an estimator that takes it; `NegativeBinomialRegressor`, statsmodels' NB2) and `IndependentCohortModels`, each component with its formula, derivation and motivation; API, data flow, errors |
| [Total times probability model](TOTAL_TIMES_PROBABILITY_MODEL.md) | Model 2, rebuilt in `modeling`: a `CountModel` total times `CohortProbabilityModel` (any scikit-learn classifier on the children as categorical rows; bagging under replication; calibration inside the model) in `TotalTimesProbabilityModel`, each component with its formula, derivation and motivation; API, data flow, errors, the smoke run |
| [Direct cohort model](DIRECT_COHORT_MODEL.md) | Model A, the original `models/direct_cohort.py` (§1–§10): per-cohort LightGBM families, tuning, marginal scoring, bootstrap uncertainty, persistence; §0 points at the rebuilt model |
| [Independent total and probability model](INDEPENDENT_TOTAL_PROBABILITY_MODEL.md) | Model B, the original `models/independent_total_probability.py` (§1–§12): NB2/Poisson total, grouped multinomial composition, gated calibration, joint scoring, bootstrap uncertainty; §0 points at the rebuilt model |
| [Bayesian conditional model overview](BAYESIAN_CONDITIONAL_MODEL_OVERVIEW.md) | Model C in brief: statistical model, fitting and diagnostics, prediction, selection, persistence, configuration |
| [Bayesian NB2 + Dirichlet-Multinomial guide](BAYESIAN_CONDITIONAL_MODEL.md) | Model C: selection and comparison, persistence, configuration, metadata, and a technical explanation of the model's statistics, Pyro syntax, tensor shapes, estimator/component/inference ownership, prediction, diagnostics, and runtime workarounds |
| [Feature transformations](FEATURE_TRANSFORMATIONS.md) | Which transformation each feature gets in each model and why; the per-model declarations built with the `feature_engineering` package |
| [Feature engineering](FEATURE_ENGINEERING.md) | Feature specs, validation rules, fitted transformations, output columns, per-model use, and candidate forms of the current `fitted_features.py` |
| [Data and splitting](DATA_AND_SPLITTING.md) | Modeling table and schema, known-neighborhood outer split, write-once split manifest and replay, training-only folds, partition checks, the canonical lockbox |
| [Splitting](SPLITTING.md) | The `splitting` package that replaces the above: three split methods each pairing a train/test split with its cross-validator, per-group-size coverage, how to choose a method, hazards |
| [Evaluation and metrics](EVALUATION_AND_METRICS.md) | Prediction contract, metric protocol and capabilities, metric formulas, canonical metric sets, likelihood comparability, neighborhood-cluster bootstrap |
| [Cross-validation and selection](CROSS_VALIDATION_AND_SELECTION.md) | Candidate registry, cross-validation runner, fold artifacts and reload checks, permutation importance, within-approach selection, selection freeze, cross-family rule, seeds and provenance |
| [Final evaluation](FINAL_EVALUATION.md) | Pretest-freeze verification, guarded full-training refit, attempt fingerprint, one-time lockbox evaluation, tracked-run guards, final evidence, pyfunc serving contract |
| [Module reference](MODULE_REFERENCE.md) | One entry per source module: responsibility, main public API, internal dependencies, and where to read more |
| [Known code issues (TODO)](TODO.md) | Open correctness, robustness, comment, and test-gap items, plus one deferred analysis item |

## Active Plans

| Document | Authority |
|---|---|
| [Model re-implementation plan](MODEL_REIMPLEMENTATION_PLAN.md) | Decisions and step-by-step record for the scikit-learn-style `modeling` package |
| [Multi-cohort models plan](MULTI_COHORT_MODELS_PLAN.md) | Decisions, steps and evidence for `IndependentCohortModels` (Model A's cohorts in one object; PR #10) and the rebuilt Model B in `modeling` (PR #11), with the smoke run comparing them |
| [Total times probability model plan](TOTAL_TIMES_PROBABILITY_MODEL_PLAN.md) | Model B rebuilt again on library estimators (PR #13): `CountModel` with NB2 as `NegativeBinomialRegressor`, `CohortProbabilityModel` on any classifier with calibration inside, `TotalTimesProbabilityModel`; decisions P1–P15, measured evidence, the sub-task records and the smoke run |
| [Direct cohort generalization plan](DIRECT_COHORT_GENERALIZATION_PLAN.md) | Any regressor in `DirectCohortModel` (the exposure as a weighted rate, with the derivation), the `feature_transformer` inside each model in place of `ModelPipeline`, and the tuning evaluator on the raw table |
| [Experiment notebook plan](EXPERIMENT_NOTEBOOK_PLAN.md) | The MLflow experiment notebook and the work before it, as four PRs: the tuning study (A), the three-way split and the cohort count metric (B), feature importance (C), the notebook with the data and MLflow (D); decisions E1–E12, sub-tasks with done-when lists. PRs A–C done; in D the tuning was re-planned and done (the notebook tuning plan), then the MLflow runs, the comparison (in the MLflow UI) and the guarded final run were built by the MLflow runs plan (2026-11-15); E11's final run on the real studies is the user's to start |
| [Experiment notebook handoff](EXPERIMENT_NOTEBOOK_HANDOFF.md) | Where the notebook stands after the tuning rebuild (2026-10-29): what exists, the state and checks with the 24 regression baselines and the 400-trial results, the decisions D1–D26 in brief with the dataclass-vs-TypedDict table, how to work, open items, and the prompt for the next items (MLflow runs, the comparison table, E11's final evaluation) |
| [MLflow runs plan](MLFLOW_RUNS_PLAN.md) | Complete (2026-11-15; §8 2026-11-16): how the tuning notebook's results become 26 MLflow runs, each logged by the click that produces it (§8 replaced the three logging buttons); decisions 1–17, the probe's findings (M0), the sub-tasks M1–M7 as built with their checks, where each logged item goes |
| [MLflow runs reviews](MLFLOW_RUNS_REVIEW.md) | The two reviews of the MLflow logging (before M6: F1–F10; before M7: G1–G3) with the user's decisions |
| [Notebook tuning plan](NOTEBOOK_TUNING_PLAN.md) | The tuning re-implemented in the experiment notebook with plain Optuna, then moved into the new `hyperparameter_tuning` package: decisions D1–D26 with their measured evidence, the sub-tasks T1–T5, the checks and the 24 regression baselines |
| [Notebook metrics, loop and EDA plan](NOTEBOOK_METRICS_LOOP_EDA_PLAN.md) | The experiment notebook's three PRs: the six metrics in `scoring` (PR #18), the runs in loops scored on every metric with Model 2 by coordinate descent (PR #20), and the objective EDA with each run's best model and its bootstrap intervals (PR 3); decisions M1–M14, the sub-task records |
| [Notebook cache and evaluation plan](NOTEBOOK_CACHE_EVALUATION_PLAN.md) | After PR 3: the tuning budget and the study cache (PR 4), the bootstrap replicates and RMSE as the comparison metric (PR 5), the notebook split in two (PR 6), SHAP per cohort and the test evaluation (PR 7); decisions D31–D39, sub-tasks with their checks and commits |
| [Notebook component redesign plan](NOTEBOOK_COMPONENT_REDESIGN_PLAN.md) | The history of D23–D24 (components holding the transformer, the builders named after the models, the sharing flags); its code blocks are superseded by the package |
| [T4 handoff](NOTEBOOK_T4_HANDOFF.md) | The old package deleted (T4a), the new one built and imported by the notebook (T4b), the docs (T5): each sub-task's steps, result and commit, the checks and the 24 baselines |
| [Model inspection plan](MODEL_INSPECTION_PLAN.md) | Implemented (PR #14): decisions I1–I2, I7, I12–I13 and the test record of `BootstrapEvaluator`; the user guide is above |
| [Simulator white-box plan](SIMULATOR_WHITE_BOX_PLAN.md) | The `student_simulator` refactor: components constructed outside and handed in, `simulate()` whose body is the flow, a `SimulationResult` with the dataset and the latent effects per owner; Stops 1–3 done, Stop 4 (docs) and a cleanup stop remain |
| [Simulator realism plan](SIMULATOR_REALISM_PLAN.md) | The simulator calibrated to Israel, step by step: step 1, the neighborhoods (median age on SES, household size a reverse-J in SES, daycares on demand, school status on household size and age), with decisions R1–R10, the sub-tasks N0–N4 and their record; step 2, the buildings and the room mix (two hidden building types, right-skewed sizes alike within a neighborhood, apartment size rising with SES and falling with building size), with decisions R11–R17, the sub-tasks B0–B4 and their record; step 3, the children per apartment and the building-size scales (expected children proportional to household size minus 1.7, a crowding interaction between rooms and household size, a cap of 10, buildings more alike within a neighborhood), with decisions R18–R24, the sub-tasks C0–C5 and their record; step 4, the cohort split (shares of about 27 / 38 / 35%, a planned-school term, the room-age bonus dropped), planned and implemented in §13, with decisions R25–R30 and the sub-tasks K0–K3; step 5, the household-size reference at the mean (3.18), with the constants solved at it re-solved and rounded, planned and implemented in §14, with decisions R31–R35 and the sub-tasks 5.0–5.4; step 6, the observed building column `project_type` (urban renewal or a new area), the tower odds on SES and the project type, the room mix without its Dirichlet layer, and one `OneHot` over the categoricals on the modeling side, planned and implemented in §15, with decisions R36–R43 and the sub-tasks 6.0–6.4; step 7, the project type's direct effects on the children (more and younger children in a new area), smaller hidden effects, and urban renewal likelier where a school exists, planned and implemented in §16 and §17, with decisions R44–R51 and the sub-tasks 7.0–7.4 |
| [Feature importance plan](FEATURE_IMPORTANCE_PLAN.md) | Implemented (PR C): decisions I3–I6, I8–I11 with their measured evidence (shap's maskers, exact vs permutation, the row-wise exposure) and the test records of `PermutationImportance` and `ShapExplainer`; the user guide is above |

## Extensions Beyond The Simplified Model (Not Implemented)

These documents contain unique future-stage material: time, projects, building
types, population dynamics, and the software and validation boundaries for
them. They are not implementation specifications for the current simulator.

1. [Problem definition](PROBLEM_DEFINITION.md) defines the eventual
   building-level target and temporal boundary.
2. [Data generation plan](DATA_GENERATION_PLAN.md) contains the full causal
   process with time, proxies, exposure, environment, and decomposition.
3. [Parameter reference](PARAMETER_REFERENCE.md) explains full-model
   parameters, units, and unresolved choices.
4. [Advanced implementation plan](IMPLEMENTATION_PLAN.md) proposes future
   provider, schema, pipeline, and validation architecture. Its
   [review gates](IMPLEMENTATION_PLAN.md#19-review-gates-before-coding) apply
   only when their corresponding complexity stage is reached.

Files under [`legacy/`](legacy/) preserve the original assumptions and
derivations. They may conflict with the current simplified model and must not
be used as implementation specifications:

- [Original data-generation guide](legacy/DATA_GENERATION_GUIDE.md)
- [Original English source specification](legacy/specification_source_en.md)

## Historical Records

The acceptance records of the current modeling stack. The code in `models/`,
`experiment/` and `tracking/` still cites them, so they are removed together
with that code.

| Document | Authority |
|---|---|
| [Modeling rebuild and experiment tracking plan](MODELING_REBUILD_PLAN.md) | Implementation and acceptance record for shared model contracts, three model families, evaluation, strict test isolation, MLflow, and Gate 9 cleanup |
| [Gate validation findings](GATE_VALIDATION_FINDINGS.md) | Independent validation record: per-gate verdicts, findings, withdrawn findings, remediation, and the Gate 8 canonical run record |
| [Gate 9 independent validation report](GATE_9_INDEPENDENT_VALIDATION_REPORT.md) | Post-completion audit verdict, findings, remediation, command ledger, and protected-evidence comparison |
