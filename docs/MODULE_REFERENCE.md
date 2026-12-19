# Module Reference

One entry per Python module in `src/`: what it owns, its main public API, what
it depends on inside the project, and where to read more. Names come from the
code as of 2026-10-31 (`scoring`, `hyperparameter_tuning`, `inspection`, `modeling/base.py`), 2026-10-08 (the rest of the `modeling` package) and 2026-09-30 (the rest). A module's own docstring, when present, is the most
detailed and current description.

Modules or names starting with `_` are internal: they can change without
notice. Import public names from a package root (`age_group_prediction`,
`age_group_prediction.models`, `age_group_prediction.modeling`,
`age_group_prediction.inspection`,
`age_group_prediction.hyperparameter_tuning`,
`age_group_prediction.experiment`,
`age_group_prediction.tracking`, `student_simulator`).

## How The Packages Fit Together

```mermaid
flowchart LR
    SIM[student_simulator] -->|building DataFrame| FOUND
    subgraph AGP[age_group_prediction]
        FOUND[foundations: config, table, splits, features, results, metrics, evaluation]
        MODELS[models]
        EXP[experiment]
        TRACK[tracking - optional MLflow]
        FOUND --> MODELS
        FOUND --> EXP
        MODELS --> EXP
        EXP --> TRACK
    end
```

- `student_simulator` never imports `age_group_prediction`.
- `experiment/` and `models/` never import MLflow; only `tracking/` does.
- `tracking/` adapts finished experiment evidence and holds no statistical
  logic.

## `student_simulator` — Synthetic Population

Specification: [SIMPLIFIED_MODEL_PLAN.md](SIMPLIFIED_MODEL_PLAN.md). These
modules have no module docstrings; their classes and functions do.

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public package surface (29 names) | Re-exports the classes and functions below | All modules below |
| `config.py` | Strict, immutable generation settings loaded from `configs/simulation.yml`, overridden with `Config.with_overrides` (validated, unlike `model_copy`); the test-only thresholds' `ValidationSettings` | `load_simulation_config`, `Config`, `SimulationSettings`, `NeighborhoodSettings`, `BuildingSettings`, `RoomMixSettings`, `TotalChildrenSettings`, `CohortSettings`, `TransformSettings`, `ValidationSettings`, `ConfigError` | — |
| `features.py` | Shared feature transforms used by generation | `scale_household_size`, `log_household_size_excess`, `scale_median_age`, `center_rooms`, `daycare_saturation`, `normalize_positive_weights`, `stable_row_normalize`, `expected_room_probabilities` | — |
| `neighborhood.py` | One row of public context per neighborhood | `NeighborhoodSimulator.generate(n_neighborhoods, rng)` | `config` |
| `building.py` | Buildings per neighborhood with apartment room composition | `BuildingSimulator.generate(neighborhoods, rng)` | `config`, `features` |
| `apartment.py` | Apartment rows, context joins, and long cohort views | `ApartmentSimulator.generate`, `.with_context`, `.to_cohort_long` | `config` |
| `outcomes.py` | Apartment child totals (NB2) and their three-cohort split | `TotalChildrenSimulator`, `CohortCompositionSimulator` | `config`, `features` |
| `pipeline.py` | One full run with a shared RNG; final building table | `StudentPopulationSimulator(config).run(rng)`, `.last_result`, `SimulationResult` | `neighborhood`, `building`, `apartment`, `outcomes`, `config` |

## `age_group_prediction` — Foundations

Workflow guide: [MODELING_GUIDE.md](MODELING_GUIDE.md). The package root
re-exports 101 public names from these modules and `models`/`experiment`; it
does not import `tracking`.

| Module | Responsibility | Main public API | Depends on | Read more |
|---|---|---|---|---|
| `modeling_config.py` | Typed, immutable schema, column constants, feature specs, and all model/evaluation/tuning configs with invariant checks | `ModelingSchema`, `DEFAULT_MODELING_SCHEMA`, `FeatureSpec`, `CategoricalFeatureSpec`, `OuterSplitConfig`, `FoldConfig`, `RandomnessConfig`, `DEFAULT_OUTER_SPLIT_CONFIG`, `DEFAULT_FOLD_CONFIG`, `PredictionConfig`, `PredictionValidationConfig`, `EvaluationConfig`, `OptunaTuningConfig`, `DirectCohortConfig`, `IndependentTotalProbabilityConfig`, `BayesianConditionalConfig`, `NUTSProfileConfig`, `DEFAULT_*_FEATURE_SPEC`, column constants | — | Guide §2, §5 |
| `experiment_config.py` | Load `configs/modeling.toml` into one `ExperimentConfig` (unknown keys refused) | `load_experiment_config`, `ExperimentConfig` | `modeling_config` | Guide intro |
| `dataset_builder.py` | Build and validate the canonical modeling table, including room shares | `build_modeling_table` | `modeling_config` | [Data and splitting](DATA_AND_SPLITTING.md#2-the-modeling-table); guide §2 |
| `data_splitting.py` | Known-neighborhood outer split, write-once manifest, replay, training-only folds | `split_known_neighborhood_buildings`, `SplitManifest`, `DataSplit`, `persist_split_manifest`, `load_split_manifest`, `replay_split_manifest`, `make_validation_folds`, `FoldPlan`, `ValidationFold`, `SeedSource` | `hashing`, `modeling_config` | [Data and splitting](DATA_AND_SPLITTING.md); guide §3-4 |
| `splitting/splitters.py` | The three split methods; each pairs a train/test split with its cross-validator. Replaces `data_splitting.py`, not yet wired | `Splitter`, `Method` | `splitting.stratified` | [Splitting](SPLITTING.md) |
| `splitting/stratified.py` | The two splitters scikit-learn does not provide: split within every group, keeping each on both sides | `StratifiedHoldout`, `StratifiedFolds` | — (numpy, scikit-learn only) | [Splitting §4](SPLITTING.md#4-what-stratified_by_group-guarantees) |
| `utils.py` | Helpers shared across packages: table type aliases, the modeling dataset (one table's row-aligned inputs), positional row selection, and the checks that pair `y_true` with `y_pred`: `check_paired_arrays` (finite float arrays of one shape, else `ValueError`), `check_paired_draws` (the same for draws, the draws first: `(n_draws, *y_true.shape)`) and `column_position` (a DataFrame column's position by name; an array raises `TypeError`, a missing name pandas' `KeyError`) | `take_rows`, `check_paired_arrays`, `check_paired_draws`, `column_position`, `AgeGroupDataset`, `DesignMatrix`, `Target`, `Groups`, `Exposure` | — | — |
| `scoring.py` | A named scoring function of `(y_true, y_pred)` with its direction, and the metric functions; shared by `modeling`, `inspection`, `hyperparameter_tuning` and the notebook, which build their metrics from it. Every function of predictions takes `(y_true, y_pred, *, cohort=None)`: finite values, of one shape, paired by position (a NaN or an infinity raises `ValueError`). The count metrics score the cohort matrix `(n_samples, n_cohorts)` or a single target `(n_samples,)` and pool every cell: `mean_poisson_deviance_loss`, `mean_absolute_error_loss`, `root_mean_squared_error_loss`, `wmape_loss` (`Σ\|ŷ − y\| / Σ\|y\|`) and `mean_bias_error` (signed). `multinomial_log_loss` scores cohort probabilities against cohort counts (at least two cohorts), per child (rows of `y_pred` normalized by their sum, so predicted counts score as proportions). With `cohort`, a column name of `y_true`, a count metric scores that column and the log loss the cohort against the rest of its sample (`[n_k, Σn − n_k]`). The draw metrics score a Bayesian model's draws, `(y_true, y_draws, *, cohort=None)` with the draws first, `(n_draws, *y_true.shape)`, pooled over every cell or one cohort: `crps_loss` (the fair estimator, by scoringrules' `crps_ensemble`), `interval_coverage` and `mean_interval_width` (the interval from `np.quantile` between `lower_quantile=0.025` and `upper_quantile=0.975`, by default the 95% central one, bounds included). `Metric.__call__` passes `cohort` on only when given, so a two-argument function still works. `compute_metrics(y_true, y_pred, metrics, cohorts="composite")` scores every metric (a column, by name) for each cohort asked for (a row): a column of `y_true`, scored alone, or `"composite"`, the whole matrix. A model is scored by calling the metric: the models have no `evaluate`. Not the root-level `Metric` protocol from `metrics.py` | `Metric`, `Direction`, `compute_metrics`, `multinomial_log_loss`, `mean_poisson_deviance_loss`, `mean_absolute_error_loss`, `root_mean_squared_error_loss`, `wmape_loss`, `mean_bias_error`, `crps_loss`, `interval_coverage`, `mean_interval_width` (no metric constants: each client builds its own) | `utils` (numpy, pandas, scikit-learn, scoringrules) | [Independent cohort models §4](INDEPENDENT_COHORT_MODELS.md#4-api) |
| `hashing.py` | Stable content hashes for tables and column schemas | `table_hash`, `column_schema_hash` | — | [Data and splitting §4](DATA_AND_SPLITTING.md#4-splitmanifest); guide §14 |
| `fitted_features.py` | Fold-fitted scaling, splines, schema-driven one-hot encoding, exposure offset, and state export. Was `feature_engineering.py`; the models still use it, and it is slated for removal | `FittedFeatureTransformer` | `modeling_config`, `state_bundle` | [Feature engineering](FEATURE_ENGINEERING.md); guide §5 |
| `feature_engineering/transforms.py` | The vocabulary of typed transformations, each a frozen model carrying only its own parameters | `Standardize`, `Center`, `CenterByReferencePoint`, `Quadratic`, `Log`, `Log1p`, `DomainScale`, `DomainMinMax`, `RelativeSaturation`, `Log1pRatioScaler`, `OneHot`, `Transform` | — (pydantic, pandas, numpy, scikit-learn only) | [Feature transformations §8](FEATURE_TRANSFORMATIONS.md) |
| `feature_engineering/transformer.py` | Declaring a design matrix and fitting it: named plans (treatments) applied to the columns listed beside them, and products of transformed columns; `to_dict()` gives the declaration as plain JSON data (each plan's dump with its columns, the interactions, the remainder). The exposure is the model's, not declared here | `Plan`, `Interaction`, `FeatureTransformer` | — (pydantic, pandas, numpy, scikit-learn only) | [Feature transformations §8](FEATURE_TRANSFORMATIONS.md) |
| `preprocessing.py` | Row-wise preprocessing that learns nothing: count columns to shares, with an optional omitted reference; the exposure column as floats, rejected unless strictly positive and finite | `ShareTransformer`, `ExposureTransformer` | — (numpy, pandas, scikit-learn only) | [Feature transformations §8.0](FEATURE_TRANSFORMATIONS.md#80-shared-column-groups) |
| `inspection/bootstrap.py` | The bootstrap replicates of every `Metric` and cohort named per call, from a fitted model's predictions on an evaluation set (`evaluate(y_true, y_pred, groups=None, *, metrics, cohorts="composite")`; the caller predicts once, and computes the mean, SD and percentile interval): one frame row per replicate, one column per (cohort, metric), each replicate scored by `scoring.compute_metrics`; resamples rows or whole groups (at least two) with replacement, no refit; a non-finite replicate raises | `BootstrapEvaluator` | `_config`, `scoring`, `utils` (numpy, pandas, pydantic, scikit-learn) | [Model inspection §3](MODEL_INSPECTION.md#3-the-bootstrap) |
| `inspection/permutation.py` | Permutation importance per raw input column of a fitted model: the metric's drop when a column is shuffled, averaged over repeats, positive meaning the column helps; built on scikit-learn's `permutation_importance` with a scorer that keeps the exposure paired | `PermutationImportance` | `_config`, `modeling`, `scoring`, `utils` (scikit-learn, pydantic) | [Model inspection §4](MODEL_INSPECTION.md#4-permutation-importance) |
| `inspection/shap_values.py` | Shapley values of `predict(X, exposure)` per raw column (the rate without an exposure, the count with one), rows explained one at a time, exact or permutation method, non-numeric columns through an `OrdinalEncoder`, cohort output names set, `n_jobs` over rows | `ShapExplainer`, `Method` | `_config`, `modeling`, `utils` (shap, joblib, scikit-learn, pydantic) | [Model inspection §5](MODEL_INSPECTION.md#5-shap) |
| `results.py` | Validated, model-independent prediction and evaluation contracts | `PredictionResult`, `EvaluationResult`, `ParametricDistributionSpec` | `modeling_config` | [Evaluation and metrics §1](EVALUATION_AND_METRICS.md#1-the-prediction-contract); guide §6 |
| `metrics.py` | Metric protocol and classes: point, likelihood, composition, reconciliation, interval, and PIT metrics; capability checks | `Metric`, `MetricResult`, `MeanAbsoluteError`, `RootMeanSquaredError`, `MeanBias`, `R2`, `MeanPoissonDeviance`, `ParametricPredictiveNegativeLogLikelihood`, `PointwisePredictiveNegativeLogLikelihood`, `JointPredictiveNegativeLogLikelihood`, `CompositionLogLoss`, `CompositionBrierScore`, `ReconciliationError`, `IntervalCoverage`, `MeanIntervalWidth`, `WeightedIntervalScore`, `PredictiveNegativeLogLikelihood` and `RandomizedPIT` (abstract bases), `ParametricRandomizedPIT`, `DrawsRandomizedPIT`, `default_metric_set`, `available_prediction_capabilities` | `distributions`, `results`, `modeling_config` | [Evaluation and metrics](EVALUATION_AND_METRICS.md); guide §7; plan §9 |
| `evaluation.py` | Evaluate fixed predictions and neighborhood-cluster bootstrap intervals; never fits models | `evaluate_predictions`, `neighborhood_cluster_bootstrap`, `BootstrapEvaluationResult`, `MissingCapabilityPolicy` | `metrics`, `resampling`, `results`, `modeling_config` | [Evaluation and metrics §6-7](EVALUATION_AND_METRICS.md#7-neighborhood-cluster-bootstrap); guide §7 |
| `distributions.py` | NB2 parameter mappings, pointwise log mass (log density for Normal), draws, multinomial and Dirichlet-multinomial prefix log masses | `nb2_scipy_parameters`, `nb2_torch_parameters`, `pointwise_log_probability`, `draw_outcomes`, `dirichlet_multinomial_prefix_log_masses`, `multinomial_prefix_log_masses` | — | [Bayesian guide](BAYESIAN_CONDITIONAL_MODEL.md#pointwise-posterior-log-probabilities) |
| `predictive.py` | Central prediction intervals from predictive draws, shared by all models | `central_prediction_intervals` | — | — |
| `resampling.py` | Neighborhood-cluster row-index resampling for bootstraps | `NeighborhoodClusterResampler` | — | [Evaluation and metrics §7](EVALUATION_AND_METRICS.md#7-neighborhood-cluster-bootstrap) |
| `tuning.py` | Deterministic Optuna studies over completed trials | `run_optuna_study`, `TuningResult`, `TrialRecord` | `modeling_config` | — |
| `state_bundle.py` | JSON state-bundle format and checks shared by all models | `STATE_BUNDLE_FORMAT`, `check_bundle_header`, `verify_training_frame`, `restore_config`, `restore_feature_spec`, `dependency_versions` | `hashing`, `modeling_config` | Guide §13; README "Saving And Reloading" |

## `age_group_prediction.modeling` — Rebuilt Models (Not Yet Wired)

These are scikit-learn-style models that replace `models/` and
`modeling_config`: settings in the constructor, and `fit(X, y, exposure=None)` /
`predict(X, exposure=None)`. A leaf model (`CountModel`,
`CohortProbabilityModel`) takes the raw table when given a
`feature_transformer`, otherwise a design matrix; `IndependentCohortModels` and
`TotalTimesProbabilityModel` take the raw table and pass it to their models. No
torch: scikit-learn, LightGBM and statsmodels estimators only. Nothing in `experiment/` or
`tracking/` calls them yet; the old `models/` is deleted once all three models
are rebuilt. Plans: [MODEL_REIMPLEMENTATION_PLAN.md](MODEL_REIMPLEMENTATION_PLAN.md),
[MULTI_COHORT_MODELS_PLAN.md](MULTI_COHORT_MODELS_PLAN.md),
[TOTAL_TIMES_PROBABILITY_MODEL_PLAN.md](TOTAL_TIMES_PROBABILITY_MODEL_PLAN.md).

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public surface of the rebuilt models | `BaseAgeGroupModel`, `CalibrationMethod`, `Classifier`, `CohortModels`, `CohortProbabilityModel`, `CountModel`, `ExposureRegressor`, `IndependentCohortModels`, `NegativeBinomialRegressor`, `Regressor`, `ReplicationMethod`, `TotalTimesProbabilityModel` | `base`, `cohort_probability`, `count_model`, `independent_cohorts`, `negative_binomial`, `total_times_probability` |
| `base.py` | The shared contract: abstract `fit` and `predict` (one target or one per cohort); a caller scores the predictions with `scoring`; `get_params`/`set_params`/`clone` come from scikit-learn's `BaseEstimator`. The exposure rule for a model with an offset (`_check_exposure`: required, one-dimensional, `X`'s length; ignored when unused). The `feature_transformer` logic of the leaf models (`_fit_features`: a fitted copy and the design matrix; `_transform_features`: new rows through that copy) | `BaseAgeGroupModel` | `feature_engineering` (top level) |
| `count_model.py` | **Model A, and Model 2's total.** Any scikit-learn-style regressor (`estimator`, required) for one count column (a cohort's or the total); the optional exposure applied by the estimator's `fit` signature (`has_fit_parameter`): an estimator taking `exposure` (`ExposureRegressor`, e.g. `NegativeBinomialRegressor`) gets the raw exposure at fit and predict; one taking `sample_weight` (`Regressor`) gets the weighted per-apartment rate (`y / exposure`, `sample_weight=exposure`, the Poisson offset model exactly); neither raises `TypeError`; optional `feature_transformer` | `CountModel`, `Regressor`, `ExposureRegressor` | `base`, `feature_engineering` |
| `negative_binomial.py` | **NB2 as a scikit-learn regressor** around statsmodels' `NegativeBinomial(loglike_method="nb2", exposure=…)`: `log μ = log(exposure) + b + Xβ`, `Var = μ(1 + αμ)`, α by maximum likelihood; BFGS (the preliminary fit too), `add_constant(has_constant="add")`, no Hessian; statsmodels' `ConvergenceWarning` silenced and non-convergence raised as `RuntimeError`; `fit(X, y, exposure=None)`, `predict(X, exposure=None)` = `exposure · exp(b + Xβ)`; fitted `intercept_`, `coef_`, `dispersion_`; one setting, `max_iter=500`; unpenalized | `NegativeBinomialRegressor` | statsmodels, scikit-learn |
| `cohort_probability.py` | **Model 2, cohort probabilities.** Any scikit-learn multi-class classifier (`estimator`, required: `fit(X, y, sample_weight=None)`, `predict_proba`) fitted on the children as categorical rows built inside `fit` (`multinomial_to_categorical`): `replication_method="weighted"`, one row per (sample, cohort) with a child weighted by its count, or `"per_child"`, one row per child, no `sample_weight`; labels are the cohort positions (`classes_` = `0 … K−1` in `y`'s order); optional calibration, `calibration_method` (`temperature`, `sigmoid`, `isotonic`; `None` default) as `CalibratedClassifierCV(ensemble=False)` on `calibration_cv` (5) round-robin folds of samples made before the rows; the feature transformer fitted on the samples; `fit` raises for `X`/`y` of different lengths and for a cohort with no child; `predict` returns a DataFrame with `y`'s columns and raises if a row does not sum to 1; an exposure is ignored | `CohortProbabilityModel`, `Classifier`, `ReplicationMethod`, `CalibrationMethod` | `base`, `feature_engineering`, `utils`; scikit-learn |
| `independent_cohorts.py` | **Model 1.** One independent model per cohort (any `BaseAgeGroupModel`, usually a `CountModel` with its own `feature_transformer`), fitted on its column of `y`; every cohort gets the same exposure; predicts a DataFrame, one column per cohort | `IndependentCohortModels`, `CohortModels` | `base` |
| `total_times_probability.py` | **Model 2.** The predicted total times the predicted cohort probabilities: `total_model` (a `BaseAgeGroupModel`, fitted on the row sum of `y`) and `probability_model` (a `CohortProbabilityModel`, on `y`), each with its own `feature_transformer`, cloned in `fit`, the same exposure to both (the probability model ignores it), the fitted state set only once both succeeded; predicts `probabilities * total[:, None]`, a DataFrame with `y`'s columns and `X`'s index, each row summing to the predicted total. Nested `set_params` names reach both | `TotalTimesProbabilityModel` | `base`, `cohort_probability` |

Model descriptions: Model 1, [INDEPENDENT_COHORT_MODELS.md](INDEPENDENT_COHORT_MODELS.md) (`CountModel`, `NegativeBinomialRegressor`, `IndependentCohortModels`); Model 2, [TOTAL_TIMES_PROBABILITY_MODEL.md](TOTAL_TIMES_PROBABILITY_MODEL.md).

## `age_group_prediction.hyperparameter_tuning` — Tuning The Rebuilt Models

Plain Optuna over the two `modeling` composites, rebuilt from the experiment notebook's
tuning section (then section 5 of `02_experiments.py`; now `03_hyperparameter_tuning.py`
and `02_objective_eda.py`, which import it): a trial draws each component's choices, the components are
complete records, and the composite is built from them with constructor calls; a
`CrossValidationTuner` runs one study per call. The candidate transformers, metrics,
run settings, loops and tables stay in the notebook, which also fits, predicts and scores
the best models (`scoring.compute_metrics`). Guide:
[HYPERPARAMETER_TUNING.md](HYPERPARAMETER_TUNING.md); decisions:
[NOTEBOOK_TUNING_PLAN.md](NOTEBOOK_TUNING_PLAN.md) (D21, D25, D26) and
[NOTEBOOK_METRICS_LOOP_EDA_PLAN.md](NOTEBOOK_METRICS_LOOP_EDA_PLAN.md) (2.3a, 2.4).

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public surface of the tuning package | the names below | the six modules |
| `params.py` | An estimator family's searched hyperparameters as frozen, keyword-only records whose fields are the estimator's keywords (a typo raises when built) | `LGBMParams`, `PoissonGLMParams`, `NB2Params`, `LogisticParams`, `EstimatorParams` | — |
| `components.py` | One part of a composite as a complete record (name, family, the transformer object, the estimator params; the exposure or the calibration): set from a trial's draws or read back from `best_params` (`from_params`: the entries under `<name>__` and `shared__`, a missing one a `KeyError`); `make_estimator` adds the family's fixed settings; `to_dict` the plain record | `CountComponent`, `ProbabilityComponent`, `Component`, `CountFamily`, `ProbabilityFamily` | `params`, `modeling`, `feature_engineering` (LightGBM, scikit-learn) |
| `search_spaces.py` | Every Optuna call for one component: its family's hyperparameters, the transformer's name from the injected candidates, the calibration from `CALIBRATION_METHODS` (no isotonic), sampled under `<name>__<parameter>`; reads nothing back | `CountSearchSpace`, `ProbabilitySearchSpace`, `ComponentSearchSpace` | `params`, `components`, `modeling` (optuna) |
| `builders.py` | The components a trial draws for each composite (the independent cohorts model's two sharing flags, drawn once under `shared__`) or for one named component (`suggest_count_component`, `suggest_probability_component`, with `from_params`'s arguments; Model 2's joint draw calls the two), and each composite built from components (`y_min`, `random_state`; Model 2's replication fixed at `"weighted"`) | `suggest_independent_cohorts_components`, `suggest_total_times_probability_components`, `suggest_count_component`, `suggest_probability_component`, `build_independent_cohorts_model`, `build_total_times_probability_model` | `components`, `search_spaces`, `modeling`, `feature_engineering` (optuna) |
| `cross_validation.py` | The study's design in a frozen dataclass (`cv`, `objective_metric`, `n_trials`, `n_startup_trials`, `aggregator`, `n_jobs`, `recorded_metrics`): `cross_validate` (each metric's cross-validated score from `score_fold`'s fold predictions, by name) with the folds in `n_jobs` processes (the same scores as one after another), `score_trial` (each score stored on the trial as a user attribute, the objective's returned), one named tune method per composite whose objective draws, builds and scores, and one per Model 2 component with the other fixed (`tune_total_component`, `tune_probability_component`: coordinate descent); `TPESampler(seed, n_startup_trials)`, `catch=(RuntimeError,)` | `CrossValidationTuner` | `builders`, `components`, `aggregation`, `modeling`, `scoring`, `utils`, `feature_engineering` (optuna, joblib, scikit-learn) |
| `aggregation.py` | How a trial's fold scores become its value: the mean (the default), the size-weighted mean, the weighted mean plus `z` corrected standard errors; Nadeau–Bengio's corrected SE | `Mean`, `WeightedMean`, `UpperBound`, `Aggregator`, `corrected_std_error` | `_config` (numpy, pydantic) |

## `age_group_prediction.models` — Model Families

Being replaced by `modeling` (above). Model descriptions: [DIRECT_COHORT_MODEL.md](DIRECT_COHORT_MODEL.md),
[INDEPENDENT_TOTAL_PROBABILITY_MODEL.md](INDEPENDENT_TOTAL_PROBABILITY_MODEL.md),
[BAYESIAN_CONDITIONAL_MODEL_OVERVIEW.md](BAYESIAN_CONDITIONAL_MODEL_OVERVIEW.md),
and the full [BAYESIAN_CONDITIONAL_MODEL.md](BAYESIAN_CONDITIONAL_MODEL.md);
overview: guide §6. `models/__init__.py` imports the LightGBM model before the
torch model to avoid a native-runtime crash when reloading boosters.

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public model surface | `BaseAgeGroupModel`, `DirectCohortModel`, `IndependentTotalProbabilityModel`, `BayesianConditionalModel`, `PredictionResult`, `EvaluationResult`, `ParametricDistributionSpec` | `base`, the three models, `results` |
| `base.py` | Shared lifecycle: `fit`/`predict`/`evaluate`, fitted preprocessing, training hashes, metadata, state bundles | `BaseAgeGroupModel` (`fit`, `predict`, `evaluate`, `to_state_bundle`, `from_state_bundle`, `configuration_record`) | `fitted_features`, `evaluation`, `metrics`, `results`, `hashing`, `state_bundle` |
| `direct_cohort.py` | **Model A.** One tuned LightGBM regressor per cohort (Normal, Poisson, or NB2 family); marginal log probabilities; bootstrap-refit draws | `DirectCohortModel` | `base`, `tuning`, `distributions`, `resampling`, `predictive`, `data_splitting` |
| `independent_total_probability.py` | **Model B.** NB2 (or Poisson) total plus grouped multinomial age probabilities with evidence-gated temperature calibration; sequential-joint log probabilities; bootstrap refits | `IndependentTotalProbabilityModel` | `base`, `count_regression`, `grouped_multinomial`, `probability_calibration`, `fold_scoring`, `tuning`, `distributions`, `resampling` |
| `count_regression.py` | Internal: Poisson/NB2 total regression fit, mean prediction, state | — | `modeling_config` |
| `grouped_multinomial.py` | Internal: weighted grouped multinomial rows (no child expansion), fit, logits, state | — | `modeling_config` |
| `probability_calibration.py` | Internal: composition loss kernels and temperature calibration | — | `metrics`, `modeling_config` |
| `fold_scoring.py` | Internal: held-out fold losses used during Model B tuning | — | `count_regression`, `grouped_multinomial`, `probability_calibration`, `fitted_features`, `distributions` |
| `bayesian_conditional.py` | **Model C (Bayesian).** Hierarchical NB2 total plus Dirichlet-multinomial composition: lifecycle, diagnostic policy, exactly reconciled posterior prediction | `BayesianConditionalModel` | `base`, `bayesian_components`, `bayesian_inference`, `distributions`, `predictive` |
| `bayesian_components.py` | Pyro total and composition model definitions; prior-predictive simulation | `PriorPredictiveSummary` | `modeling_config` |
| `bayesian_inference.py` | Sequential NUTS execution, sampler instrumentation, convergence diagnostics | `evaluate_stage_diagnostics` | `modeling_config` |

Bayesian deep dive: [BAYESIAN_CONDITIONAL_MODEL.md](BAYESIAN_CONDITIONAL_MODEL.md).

## `age_group_prediction.experiment` — Cross-Validation And Selection

MLflow-free workflow from fixed folds to the one-time final evaluation. Guide
§8-12. Component documents:
[cross-validation and selection](CROSS_VALIDATION_AND_SELECTION.md),
[final evaluation](FINAL_EVALUATION.md), and, for `partitions.py`,
[data and splitting](DATA_AND_SPLITTING.md#7-partition-checks-before-modeling).

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public experiment surface (31 names) | See the entries below | All public modules below |
| `contracts.py` | Immutable declarations of candidates, metrics references, and selection policies | `CandidateDefinition`, `SelectionPolicy`, `SelectionCriterion`, `MetricReference`, `FeatureBlock`, `PermutationImportanceSpec`, `FoldIdentity` | `models.base`, `metrics` |
| `candidates.py` | Ordered, predeclared candidate feature specifications | `enumerate_feature_specs`, `FeatureSpecCandidate` | `modeling_config` |
| `candidate_registry.py` | The canonical candidates (`direct-poisson`, `independent-nb2`, `bayesian-reduced`), policies, and CV/final-refit factories | `build_canonical_candidate_registry`, `CandidateRegistry` | the three models, `contracts`, `policies`, `candidates`, `experiment_config` |
| `policies.py` | Approach-specific selection policies | `direct_cohort_selection_policy`, `sequential_joint_selection_policy` | `contracts`, `metrics` |
| `partitions.py` | Validate that folds contain only outer-training rows; alignment and coverage checks | `validate_experiment_partitions` | `data_splitting`, `contracts`, `results` |
| `runner.py` | Fit, predict, and evaluate every candidate on fixed folds; select; freeze | `run_cross_model_validation` | `partitions`, `evidence`, `selection`, `aggregation`, `importance`, `artifacts`, `seeds`, `models.base` |
| `evidence.py` | Fold, selection, freeze, provenance, and CV result records; one-way freeze transitions | `CrossValidationExperimentResult`, `SelectionFreeze`, `FrozenApproachSelection`, `FoldRunEvidence`, `ExperimentProvenance` | `artifacts`, `contracts`, `final_selection` (type hints only), `evaluation`, `hashing`, `state_bundle` |
| `selection.py` | Internal: within-approach selection and likelihood-comparability checks | — | `contracts`, `evidence` |
| `aggregation.py` | Internal: fold-metric aggregation, bootstrap evidence, importance summaries | — | `modeling_config` |
| `importance.py` | Internal: validation-only repeated permutation importance | — | `contracts`, `evidence`, `partitions`, `seeds` |
| `seeds.py` | Internal: purpose-scoped child seeds from one master seed | — | — |
| `artifacts.py` | Capture each fold's state bundle and prove it reloads exactly | `capture_fold_artifact`, `FoldArtifactEvidence`, `ReloadCheck` | `models.base`, `results` |
| `final_selection.py` | Deterministic cross-family decision from CV evidence only | `select_cross_family_winner`, `CrossFamilySelection`, `CrossFamilySelectionRule` | `contracts`, `evidence` |
| `final_evaluation.py` | Full-training refit and one-time lockbox evaluation building blocks; pretest-freeze verification and attempt fingerprint | `refit_frozen_approach_winners`, `evaluate_frozen_models_on_lockbox`, `verify_pretest_freeze`, `final_attempt_fingerprint`, `FinalEvaluationResult` | `evidence`, `final_selection`, `partitions`, `artifacts`, `seeds`, `data_splitting`, `models.base` |

Operational callers should not call `final_evaluation` functions directly; use
the guarded `tracking.run_final_evaluation`. `capture_fold_artifact`,
`verify_pretest_freeze`, and `final_attempt_fingerprint` are public in their
modules but not re-exported from `age_group_prediction.experiment`; import them
from the module path.

## `age_group_prediction.tracking` — Optional MLflow Adapter

Requires `uv sync --group tracking`. Guide:
[MLFLOW_EXPERIMENTS_GUIDE.md](MLFLOW_EXPERIMENTS_GUIDE.md). The package
docstring describes the run layout in detail. The final path is described in
[FINAL_EVALUATION.md](FINAL_EVALUATION.md). `AgeGroupPyfuncModel` and
`prediction_to_frame` are imported from
`age_group_prediction.tracking.pyfunc_model`, not the package root. The tuning
notebook's MLflow runs do not use this package: they are logged from its own cells
([MLFLOW_RUNS.md](MLFLOW_RUNS.md)).

| Module | Responsibility | Main public API | Depends on |
|---|---|---|---|
| `__init__.py` | Public tracking surface (16 names) | See the entries below | `settings`, `runs`, `evidence`, `final` |
| `settings.py` | Resolve tracking URI, experiment name, and artifact location from the environment | `resolve_tracking_settings`, `TrackingSettings`, `DEFAULT_TRACKING_URI`, `DEFAULT_EXPERIMENT_NAME`, `ARTIFACT_LOCATION_ENV` | — |
| `runs.py` | Run lifecycle: caller context, comparison and final parents, failure endings, experiment-location refusal, duplicate/retry guards | `TrackingContext`, `tracked_comparison`, `tracked_final_evaluation`, `ComparisonRunHandle`, `FinalRunHandle`, `EVIDENCE_COMPLETE_TAG`, `FINAL_RUN_ROLE` | `settings`, `_files` |
| `evidence.py` | Log a finished CV comparison: preflight checks, parent evidence, children | `log_experiment_result`, `log_cross_validation_experiment` | `runs`, `candidates`, `experiment` |
| `candidates.py` | Internal: one nested child run per candidate | — | `runs`, `experiment` |
| `final.py` | The single guarded final path and its logging | `run_final_evaluation`, `log_final_evaluation_result` | `runs`, `experiment.final_evaluation`, `candidates` |
| `pyfunc_model.py` | Models-from-code pyfunc that serves a refit from its state bundle | `AgeGroupPyfuncModel`, `prediction_to_frame` | the three models, `state_bundle`, `results` |
| `_files.py`, `_metadata.py` | Internal: param/JSON/CSV writers and metadata readers | — | — |

## Other Code Locations

| Location | Role | Read more |
|---|---|---|
| `notebooks/01_eda.py` | EDA client | [README](../README.md#run-the-modeling-notebook) (opened the same way as the modeling notebook) |
| `notebooks/02_objective_eda.py` | The objective EDA: data, split, feature variants (described), the tuner's candidate objectives compared (rebuilt stack only) | [README](../README.md#run-the-modeling-notebook); [cache plan](NOTEBOOK_CACHE_EVALUATION_PLAN.md) |
| `notebooks/03_hyperparameter_tuning.py` | The tuning notebook: the same setup, then the 24 studies (model × family × exposure), each logged to MLflow as a tuning run behind its model's button (rebuilt stack only) | [README](../README.md#run-the-modeling-notebook); [notebook plan](EXPERIMENT_NOTEBOOK_PLAN.md); [MLflow runs](MLFLOW_RUNS.md) |
| `notebooks/04_model_inspection.py` | The inspection notebook: reads the 24 tuning runs from MLflow (stops unless all are there), rebuilds and checks each model's best run, then the validation bootstrap, permutation importance and SHAP, the one test evaluation, and the best runs' run and the final run logged behind two buttons (rebuilt stack only) | [README](../README.md#run-the-modeling-notebook); [MLflow runs](MLFLOW_RUNS.md) |
| `configs/simulation.yml`, `configs/modeling.toml` | Simulator and modeling/experiment settings | Guide §1 and intro |
| `tests/unit`, `tests/validation`, `tests/characterization` | Focused contracts; recovery and real-model checks; simulator and notebook behavior | README "Run The Tests" |
