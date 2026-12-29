# Model 3 plan: a Bayesian NB2 total × Dirichlet-multinomial split

**Approved by the user on 2026-12-12**, after two planning sessions (2026-12-11 and
2026-12-12). Branch `feat/bayesian-dm-model`, from `main`. The planning changed nothing under
`src/`, `tests/` or `notebooks/`; its probes are git-ignored scripts in `.mlflow-check/model3/`.
§1 holds the decisions, §3 the model, §5 the sub-tasks, §7 where the plan stands, §8 the code design.
On 2026-12-18 the user moved Model 3 from NUTS to SVI (PyroModule + LightningModule + Optuna):
§9 holds the new design and the sub-tasks V0–V15, and where they differ §9 supersedes §8 and §5's
sub-tasks C11–C15, D, E and F.
On 2026-12-27 the user made the composite a Pyro model trained and used through its `forward`, in two
forms: §10 holds the design and the sub-tasks T0–T6 and W0–W8, in M166's order, and where they
differ §10 supersedes §9.

## 0. Context

The project predicts three cohort counts per building (kindergarten, elementary, high school).
Two models exist behind one wrapper, `BaseAgeGroupModel`: independent cohorts (Model 1) and total
times probability (Model 2). Model 3 is the third and last: a Bayesian model in Pyro and PyTorch,
with a Dirichlet-multinomial (DM) split of the building's children into cohorts.

**The user's request (2026-12-11).** The same wrapper as the other models; variations such as
hierarchical neighborhood effects; how to tune it; which features; the same metrics, with RMSE
choosing the best model, and Bayesian equivalents where they exist.

**What a DM does and does not do.** A DM only splits a known total, so Model 3 also needs a model
of the total. The starting proposal is the earlier code's likelihood: an NB2 total with the
log-exposure offset, times a DM split (the summary's section 4.4).

**State at planning.** `main` at `2e5b0d3`. 1,523 buildings in 150 neighborhoods, split at random
over buildings into 913 train / 305 validation / 305 test. Best validation composite RMSE: Model 1
4.989, Model 2 4.913. Pyro 1.9.1 and torch 2.14.0 are dependencies; the live stack (`modeling/`,
`hyperparameter_tuning/`, `inspection/`, `scoring.py`) has no Pyro code.

**What the read-only review found** (code wins over the handoff):

- `neighborhood_id` reaches neither `fit` nor X: notebook 03 drops it from X (line 181) and
  `fit` / `predict` take only the exposure.
- The CV folds are a 5-fold `KFold` over buildings (03:342), not grouped by neighborhood.
- Notebook 04 rebuilds each best run and requires its logged scores bit for bit
  (`check_best_run`, 04:1110-1158), so Model 3's fit must be deterministic in the notebook kernel.
- Exact SHAP explains 100 validation rows and all 305 test rows, each with 2^10 coalitions × 50
  background rows (04:2092, 3157), so `predict` must be cheap and deterministic.
- The contract test finds a model only if `modeling/__init__.py` imports it, and requires a refit
  to equal a fresh fit exactly (`tests/unit/test_modeling_contract.py:172-188`).
- `tests/unit/test_rng_convention.py` tests only the simulator. Nothing guards against
  `pyro.set_rng_seed`, which sets torch's, numpy's and `random`'s global state.
- LightGBM must be imported before torch on macOS, and that order lives in the old stack
  (`models/__init__.py:6-13`).
- Among Model 2's 16 runs, the linear totals with the exposure are close to the best run: Poisson
  GLM 4.926 and NB2 4.938 against LightGBM's 4.913 (validation composite RMSE, logistic split).
  All four linear totals with the exposure chose `count__log_excess_household`.
- The old Bayesian code reproduced same-seed results to 15 digits on this machine (one thread,
  float64, chains in sequence). Its full setting, 4 chains × (1000 + 1000), took 6.7 minutes on
  192 buildings; its reduced setting, 2 × (150 + 150), did not converge (R-hat 1.086).

## 1. Decisions

| # | Decision | Source |
|---|---|---|
| M1 | **Two simplifications of notebook 04 come first**, as one notebook-only sub-task with behavior unchanged for Models 1 and 2: one model table replaces the two `if/elif` blocks, `N_TUNING_RUNS`, `MODEL_COLORS` and the hard-coded name tuples (Z1); the paired difference takes a reference model and compares every other model with it (Z2). Model 3's code under `src/` does not depend on it. Not done: merging 03's two tuning loops (Z3). | user, 2026-12-11 |
| M2 | **Every decision is the user's, asked before it is made and justified.** In planning: the concept in plain words with a number from this data, then the question dialog. In implementation: a sub-task that meets a choice the plan did not settle stops and asks; it does not pick. | user, 2026-12-11 |
| M3 | **The model is built from simple to complex, one addition per step.** The first step is the smallest model that runs end to end; each later step adds one thing (for example a neighborhood effect on the total), explains what it adds and why, and shows its effect on the diagnostics and the validation scores per cohort before the next step starts. A step that does not earn its place is dropped. | user, 2026-12-11 |
| M4 | *The models refined by M116.* **Each sub-task names who plans and who implements**: Fable 5.2 plans and designs (and reviews the complex parts), Opus 5.5 implements, Sonnet 5.5 does the mechanical work. The code and its documentation explain the model well enough to follow without this plan. | user, 2026-12-11 |
| M5 | **Model 3 is tuned over a set of variations, ordered from simple to complex**: the exposure setting, the neighborhood level of each half, and the feature sets. Each variation is motivated and its effect estimated before it is fitted; all are compared on validation and the best one is tested once at the end. Refines M3: the steps are candidates of one comparison, not gates passed one by one. | user, 2026-12-12, round 1 |
| M6 | **The user runs and validates the variations in a notebook** (which one: M28). | user, 2026-12-12, round 1 |
| M7 | **Both ways of fitting are valid and both are tried**: one joint NUTS run, and two separate runs (total, split). The training totals are observed, and the likelihood is NB2(total) × DM(counts given the total) with no shared parameter, so both target the same posterior; prediction treats the unknown total jointly either way. How they are compared: M24. | user, 2026-12-12, round 1 |
| M8 | *For the total alone each exposure setting is a study of its own (M140).* *Refined by M67: "no exposure" is a trial's choice.* **The exposure variation is two settings**: the exposure on, and the size coefficient: the exposure stays and the centered log(apartments) is added as a feature with a coefficient $\theta$, so the size's full coefficient is $1 + \theta$ and "proportional to size" is $\theta = 0$, which its posterior interval tests. Plain "off" is not fitted: Model 2's Poisson GLM and NB2 totals scored 7.43–7.51 without the exposure (the summary's section 7.1, validation composite RMSE). | user, 2026-12-12, round 1 |
| M9 | **The neighborhood enters the split at three levels**: ignored, fixed effects, hierarchical. P2 found no neighborhood share in the split's errors; the user includes the levels to check that inside the model. | user, 2026-12-12, round 1 |
| M10 | **Further variations are listed, not decided now**; each is decided at a later stop, on the simpler variations' results: slopes that vary by neighborhood (possible only for the building-level features: project type, room shares, size); one learned prior scale shared by the coefficients (how the planner read the user's "global-level" hierarchy; the user may mean something else); heavy-tailed neighborhood effects; one neighborhood effect shared by both halves (it needs the joint fit, so choosing it reopens M51); Poisson and multinomial as simpler likelihoods; group-level features built from the id column; one spread shared by the split's two free cohorts in place of one each (M55). | user, 2026-12-12, round 1 |
| M11 | **The fixed-effects level is a free adjustment per neighborhood with the features kept**: the same intercepts as the hierarchical level, with a wide fixed spread in place of a learned one, so the two levels share their code. A neighborhood absent from training gets no adjustment, in the mean and in an interval alike (an adjustment drawn from the wide spread would be absurd). A known cost: with free adjustments, the five neighborhood-level features' coefficients are estimated far less precisely, since the adjustments can take over their job. Not chosen: 150 indicator columns in place of the five neighborhood-level features. | user, 2026-12-12, round 1 |
| M12 | **The total has the same three neighborhood levels, and each half chooses its own**: 9 combinations (for example a hierarchical total with a split that ignores neighborhoods). For an intercept the three levels are the whole range: spread 0, learned, wide. | user, 2026-12-12, round 1 |
| M13 | **The plan and the model's documentation write every variation as LaTeX equations, each component explained and motivated** (§3). | user, 2026-12-12 |
| M14 | **The neighborhood id reaches Model 3 as a group column of X**: Model 3's X keeps `neighborhood_id`, a constructor setting names the column, and it never enters the design matrix as a number (`FeatureTransformer` drops unlisted columns, `remainder="drop"`). The mixed-model convention (lme4, brms, Bambi). No change to `BaseAgeGroupModel`, Models 1 and 2, `cross_validation.py`, `permutation.py` or `shap_values.py`. Consequences: a second table in the notebooks; the neighborhood gets its own importance; exact SHAP would evaluate 2^11 coalitions. Not chosen: a `groups` argument on `fit` and `predict`. | user, 2026-12-12, round 2 |
| M15 | *Replaced by M54.* **A neighborhood absent from training gets the average over neighborhoods under the hierarchical level**: the total's mean is multiplied by $e^{\sigma_u^2/2}$ per posterior draw (exact); the split, which has no closed form, gets no adjustment; an interval draws one new adjustment per posterior draw. `predict` stays deterministic. | user, 2026-12-12, round 2 |
| M16 | **Priors come from the training rows where they can, and are weak and explained where they cannot** (table in §3). The centers are computed inside `fit` from the rows it receives. The earlier code's priors are not used. Caveat: a data-based center uses the data twice; only centers are taken and every width stays weak. The user confirms the table at A1. | user, 2026-12-12, round 3 |
| M17 | *Refined at V8 by M103: s is the default of the setting `fixed_effects_scale`.* **The fixed-effects spread is $s = 1$**: about 8 times the 12% spread P2 measured on training, so a neighborhood is free in practice and a one-building neighborhood still gets a finite estimate. | user's rule, 2026-12-12, round 3 |
| M18 | *Rerun at T3 for what is tuned, at the ends of the range of β's prior width (§10.6).* *Done at V11 (M107): the prior-check section of `notebooks/03b_bayesian_model.py` (after the data and the split); it reruns when V13's ranges change the widths.* **The prior predictive check runs once and is shown in the notebook**: the model draws from its priors; the notebook shows the simulated children per apartment and cohort shares. Nothing runs inside `fit`. | user, 2026-12-12, round 3 |
| M19 | *Refined at V8 by M103: the refit doubles the fixed-effects s too.* **Prior sensitivity: the best variation is refitted once with every prior twice as wide**, and its validation scores per cohort and main parameters are reported beside the original. Never used to choose. | user, 2026-12-12, round 3 |
| M20 | *Replaced by M62.* **Every fit runs 4 chains of 500 warmup + 500 draws**, float64, one torch thread, one seed per chain. `fit` seeds torch only and restores its state and thread count, so the caller's random state is untouched (`pyro.set_rng_seed` is not used). | user, 2026-12-12, round 4 |
| M21 | *Replaced by M62.* **Chains in parallel are preferred if possible, and decided after a probe** (A3: the code change, the speed-up, bit-for-bit equality). Until then: chains in sequence, which P1 proved. Decided at A3: M36. | user, 2026-12-12, round 4 |
| M22 | *Replaced by M62.* **A fit that misses a diagnostic limit is recorded, marked, and cannot win**: `fit` always finishes and stores its worst R-hat, smallest effective sample size and divergences; a variation with R-hat above 1.01, effective sample size below 400, or any divergence is marked in the comparison table and cannot be the best model. | user, 2026-12-12, round 4 |
| M23 | *Replaced by M67.* **The best variation is chosen on validation**: each is fitted once on the 913 training buildings and scored on the 305 validation buildings; the best composite RMSE among the unmarked ones wins. No Optuna study and no CV: the priors are fixed, so there is no numeric setting to search. A prediction is a total times a split, so each half is in effect chosen among its own few candidates (6 totals and 3 splits per feature set). Close scores are told apart by the paired bootstrap intervals (the interval of the difference between two models' scores, over resampled neighborhoods); with 305 buildings a narrow win may be chance, and the table says so. | user, 2026-12-12, round 5 |
| M24 | **Joint against separate is settled first, on a small subset** (A2; the planner's choice of subset: no neighborhoods, and hierarchical on both halves). Expected: the same scores and parameters up to sampling noise (M7), so the probe mainly measures time and code. If one way dominates (faster, the paired interval of the score difference holds 0, the parameters agree within Monte Carlo error), only that way is built in `src/` and fits every variation. Otherwise the user decides on the numbers. | user, 2026-12-12, round 5 |
| M25 | **Features: 2–5 sensible candidate sets per half, Model 2's best among them; the exact shortlist is decided later, on results** (D3). The start: `count__log_excess_household` and `probability__room_share_x_daycare`. A new interaction or transformation is used if it improves the predictions; a clearly inferior naive set may be skipped. Proposed additions: `glm_base` as the reference; `count__room_share_x_ses`; `probability__room_share_x_median_age`. | user, 2026-12-12, round 6 |
| M26 | *Refined by M68: CRPS chooses.* **Model 3 reports the existing metrics unchanged (RMSE chooses) and four Bayesian measures on validation, per cohort and for the total, reported only**: the 95% predictive interval's coverage and mean width; a posterior predictive check figure; CRPS; the log predictive density. | user, 2026-12-12, round 7 |
| M27 | *Replaced by M142 and M168.* **No PIT histogram**: the four measures of M26 are enough. | user, 2026-12-12, round 7 |
| M28 | *Since M139 the total alone has a notebook of its own, `03c_bayesian_total_model.py`.* **A dedicated notebook holds everything specific to Model 3** and logs each variation as an MLflow run; notebook 04 reads Model 3's best run for the shared views and the test look. | user, 2026-12-12, round 8 |
| M29 | **Notebook 04 refits Model 3's best variation and requires its logged scores bit for bit**, as for Models 1 and 2. No saved posterior draws. | user, 2026-12-12, round 8 |
| M30 | **Permutation importance and SHAP for Model 3 are decided after a cost measurement** (E1). | user, 2026-12-12, round 8 |
| M31 | **Every model is validated by a recovery test** (the user's rule, "best practices to validate each model", applied by the planner): counts simulated from the model's own equations with known parameters; each true value must lie inside its 95% posterior interval. Six cases (each half at each neighborhood level) on one shared simulation helper, the size coefficient recovered in the total's; marked `slow`. Each case is written in the sub-task that builds its model, so an error shows at once. Pass rule: M48. | user's rule, 2026-12-12, round 9 |
| M32 | *Replaced by M62.* **Unit tests run real NUTS with tiny settings** (about 100 rows, 1 chain of 20 + 20); no mocked sampler. They check behavior, not accuracy. The chain count and lengths are constructor settings. | user, 2026-12-12, round 9 |
| M33 | **The code is written in sub-tasks small enough for the user to follow each one.** Each adds one readable piece with its unit tests, ends at a stop, and shows the user the code it wrote with a short explanation. The split matters for the code; documentation sub-tasks may be larger. | user, 2026-12-12 |
| M34 | **The old stack is deleted in a separate PR after Model 3 is merged**, with its own short plan. Model 3 imports nothing from it. | user, 2026-12-12, round 10 |
| M35 | **The separate fits are used for all the tuning, and both ways are implemented in Python** (the second half replaced by M51: the joint fit left `src/`). A2 (§6): separate is faster in both variations (the joint run is 17% and 28% slower), every validation score's paired interval holds 0, and the parameters agree up to sampling error in practice (one block of the split exceeded the 3-error rule in one variation, at most 0.14 of a posterior standard deviation). Replaces M24's "only that way is built": the joint fit is kept as a second way, for which B0 proposes a thin composition of the two halves' model functions. The verdict's rules, set in the dialog before the run: the separate time is the sum of its two runs in sequence with a gap under 10% a tie; all five score rows must hold 0; every main parameter within 3 Monte Carlo errors. | user, 2026-12-13, A2 |
| M36 | *Replaced by M62.* **A fit runs its chains in parallel with joblib, one process per chain**, each seeded as in sequence (the first seed plus the chain's number). A3 (§6): the draws equal the sequential fit's bit for bit, and the fit is about 3.8 times faster with 4 chains, for about 5 added lines. Settles M21. Not chosen: Pyro's own `num_chains` (equal draws too, but 32–48% slower here, two workarounds, and it waits forever on a worker that died); chains in sequence. | user, 2026-12-13, A3 |
| M37 | **LightGBM is imported before torch inside `src/`, at the Model 3 module that imports torch, and a test guards it.** A3 (§6): a fresh process that imports torch first crashes in a LightGBM fit. The import sits on the line above torch's with a comment; one test in a fresh process imports the package and fits a LightGBM model, so deleting the old stack (M34), which holds the rule today, cannot remove the protection. B0 names the file. Not chosen: the package's top `__init__.py`; the notebooks and documents only. | user, 2026-12-13, A3 |
| M38 | **The Bayesian total works with and without an exposure**, by a `use_exposure` setting as `CountModel` has. Off: no offset, and the intercept's prior center is the log of the mean count per row (M16's rule with every exposure 1). The size coefficient needs the exposure: asking for it without one raises (*Re-decided at V7's stop by M101:* Model 3 checks it). M8 is unchanged: the tuned variations all have the exposure. The contract examples run without one, so the contract test's tests are unchanged; only three examples are added. | user, 2026-12-13, B0 |
| M39 | *Replaced by M63.* **Model 3 is a new class, `BayesianTotalTimesProbabilityModel`, a `BaseAgeGroupModel` built like `TotalTimesProbabilityModel` and not inheriting from it.** The two share about 10 lines (fit each half on a copy, multiply the predictions); inheriting would force the name `probability_model`, a widened annotation in the parent and casts for the draw methods. `TotalTimesProbabilityModel` is not changed. Replaces Part B's starting point. | user, 2026-12-13, B0 |
| M40 | *Replaced by M62.* **The chain settings live in one sampler object, `NutsSampler`**, passed to each half as `estimator=` is passed to `CountModel`. The number of processes is not a setting: one process per chain (M36); a one-chain fit runs in the calling process. Not chosen: an `n_jobs` field; four fields on each model. | user, 2026-12-13, B0 |
| M41 | **Model 3's code is a subpackage, `modeling/bayesian/`, whose `__init__.py` begins with `import lightgbm`** (M37): Python runs it before any module of the subpackage, so one line covers every module and every joblib worker. Two tests: the first import statement of that file is `import lightgbm`; and a fresh process imports the package and fits one LightGBM model. The second cannot fail while the old stack, which holds the same rule, is imported by the package root; it becomes the guard after M34. Not chosen: flat modules, each repeating the line. | user, 2026-12-13, B0 |
| M42 | *Replaced by M62 (prior draws are one function, V11).* **Draws from the priors come from a second sampler, `PriorSampler`**: a model fitted with it holds parameter draws from the priors, and the same count-draw methods give prior datasets (M18). As brms's `sample_prior = "only"`. Not chosen: a dedicated method per model. | user, 2026-12-13, B0 |
| M43 | *Replaced by M66.* **The noise prior's center, 3, is a fixed, documented constant.** The training value by moments is 2.85, 0.1 prior widths away, and the prior covers a noise of 0.004–0.5. Not chosen: computing it in `fit` (no residuals exist before the fit); a constructor setting. | user, 2026-12-13, B0 |
| M44 | *Replaced by M66.* **No setting for the prior widths in PR 1.** How M19's refit widens the priors is decided at D4. | user, 2026-12-13, B0 |
| M45 | *Replaced by M51.* **Model 3 chooses its fit by a named mode**: `fit_method`, `"separate"` (the default, M35) or `"joint"`, and `joint_sampler` for the joint run; `fit` raises when the two disagree. The joint fit is thin: each half exposes `prepare` and `set_fitted`, and the joint run calls the two halves' Pyro functions in one trace. | user, 2026-12-13, B0 |
| M46 | *Replaced by M53.* **The neighborhood logic of both halves lives in one small class, `Neighborhoods`**: the level, the ids seen at fit, and every per-level branch. Not chosen: a shared parent class of the halves; the logic repeated in each half. | user, 2026-12-13, B0 |
| M47 | *Since M131 the chain is one `forward`, in torch.* **A draw of counts is two steps, each in its own part**: the total draws totals, the split splits given totals, and Model 3's `sample_counts` chains them. | user, 2026-12-13, B0 |
| M48 | *Its pass rule is re-decided at V11b (M62, M89).* **A recovery test passes by two rules** (refines M31, whose intervals stay 95%). Each coefficient and single parameter: the true value within 3 posterior standard deviations of the posterior mean. The neighborhood adjustments: at least 90% inside their 95% intervals. A correct model's 95% interval misses the truth 5% of the time, so "each inside" would fail a correct model: about 46% of the time with 12 coefficients, almost always with 150 adjustments. Under M48 a correct model fails about 3% of the time; a wrong sign or a missing term is tens of standard deviations away. Not chosen: M31 as written. | user, 2026-12-13, B0 |
| M49 | **Torch is set once, when `modeling/bayesian` is imported, to one thread and float64; only the seed is set per chain.** What can be set once is set once. One thread is also a crash guard: LightGBM, sklearn and torch each load their own OpenMP, and with LightGBM first any torch operation on several threads crashes or hangs (C1's record). `SeededTorch` seeds the CPU generator and puts the caller's random state back; nothing else. Refines M20: a fit no longer puts back the caller's thread count and default type, and nothing usable is lost (several threads crash). Probe C1b: torch work runs before and after LightGBM fits; LightGBM gained nothing from threads at 200,000 rows, so whether torch's setting reaches LightGBM stays open and does not matter at 913 rows. Not chosen: a block per computation; the setting in the notebooks. | user, 2026-12-13, C1 |
| M50 | **The total's building terms are a `pyro.plate`, not one event**: `with pyro.plate("total_buildings", n)` around the NB2 likelihood, in place of A2's `.to_event(1)`. The log density is the same sum; the plate says that the buildings are independent given the parameters, gives one log-probability per building (C14) and checks the site's shape. Fable 5.2 checked the installed Pyro 1.9.1 and found the plate preferred, with no downside here. The plate is named by its half (`total_buildings`; the split's will be `probability_buildings`), because two plates with one name in one trace raise, as in A2's joint script (the user, 2026-12-14; the joint fit left `src/`, M51). When to use a plate and when an event: §8.9. | user, 2026-12-14, C2 |
| M51 | *Reversed by M131: one fit through `forward`.* **Model 3 fits its two halves separately only; the joint fit is not in `src/`.** Each half's `fit` is self-contained, as the other models' are: it checks, builds the inputs, samples and sets its fitted state in one method. A joint fit would need each half to expose a step that builds its inputs and one that stores the draws (M45's `prepare` and `set_fitted`); Fable 5.2 found no way around them that is not the same two methods under another name, or a trick. The joint fit is not needed: the same posterior (M7, no shared parameter; A2: every score's paired interval held 0), 17–28% slower (A2), unused by the tuning (M35), and already written in A2's script. Model 3's `fit` is then two lines, as Model 2's. The prior check (M18) fits each half with its own `PriorSampler`, their `random_state` values apart. Replaces M45 and M35's "both ways are implemented". | user, 2026-12-14, C3 |
| M52 | **The size coefficient θ is kept for now, and may be dropped at D3.** Given the features, the training data put θ at −0.005 (95% interval by neighborhood −0.06 to +0.05): no significant effect, about 0.07 of a child on a typical prediction, and its own uncertainty may cost the total's RMSE about +0.03 to +0.05. At D3 the total is fitted with θ at each neighborhood level (ignored, fixed effects, hierarchical); if θ's 95% interval holds 0 at every level, the session proposes removing θ (the variation and the code), by best practice and without overcomplicating, and the user decides at that stop. The term stays centered on the training mean of log(apartments). M8 is unchanged until then. | user, 2026-12-15, C5 |
| M53 | *Replaced by M75.* **The neighborhood effect is a component, `NeighborhoodEffect`, passed to a half as `neighborhood_effect=`**, as the sampler and the feature transformer are; `None` means neighborhoods are ignored. It has its own `fit` (the neighborhoods seen) and `predict_draws` (each building's effect per draw, draws first), `get_neighborhood_indices` (each building's neighborhood index) and one Pyro method for both steps, `pyro_effects`, which returns each building's effect; the step's model adds it (C6's fourth pass, the user's choice). Its `step` setting (`"total"` or `"probability"`, in the constructor, the user's choice) names the parameters; the model checks that it matches its own step. The halves take the id column from X and drop it (M14); the component sees only the ids. Fable 5.2 verified the design and its Pyro form in Pyro 1.9.1. Not chosen: C6's first version, a frozen record with a level field and static per-level methods (§6, C6). | user, 2026-12-15, C6 |
| M54 | *Re-decided at V7 by M99.* **A neighborhood not seen at fit is handled by the component's setting `unseen_neighborhoods`**: `"error"` (the default) raises and names the ids, so a mistyped or recoded id cannot silently get an effect; `"zero"` gives no effect; `"drawn"` gives, per posterior draw, the effect of one seen neighborhood picked at random, each equally likely (brms's `"uncertainty"`), shared by the buildings of one unseen neighborhood. Each unseen neighborhood has its own random stream, keyed by its id from the component's `random_state` (`int \| None = None`, sklearn's convention; an integer makes `predict_draws` reproducible), so a building's effect does not depend on the buildings predicted with it. No validation or test building is in an unseen neighborhood (§2.2). Not chosen: a new neighborhood drawn from $\mathcal N(0, \sigma^2)$ (brms's `"gaussian"`; nearly the same here); $e^{\sigma^2/2}$ in `predict_draws` (exact for the total only, about +0.7% at $\sigma \approx 0.12$). | user, 2026-12-16, C6 |
| M55 | *Refined at V9 by M104: σ_v one event of shape (2,) in `NeighborhoodEffect(..., effects_per_neighborhood=2)`.* **The split's spread is one per free cohort for now**: $\sigma_v$ of shape (2,), as brms gives a categorical model and as A2 ran. One shared spread is in M10's list, to be compared at D3. | user, 2026-12-15, C6 |
| M56 | *Since M146 the Bayesian step is named "concentration".* **Model 3's second step is named "probability", as in Model 2** (`TotalTimesProbabilityModel`, `probability_model`, `CohortProbabilityModel`): `BayesianCohortProbabilityModel` in `probability.py` with `ProbabilityInputs`, `BayesianTotalTimesProbabilityModel` with the setting `probability_model`, parameters and plates `probability_*`. "Split" stays in prose and in the method `split_totals` (a verb); A2's scripts keep their old names. The neighborhood module is named after its class, `neighborhood_effect.py`. | user, 2026-12-16, C6 |
| M57 | *Refined at V8 by M103: the level setting kept; s a constructor setting, not a module constant.* **The fixed-effects level is the setting `level` of `NeighborhoodEffect`**: `"hierarchical"` (the default, σ learned) or `"fixed_effects"` (σ the module constant `FIXED_EFFECTS_SCALE = 1.0`, M17; no σ site, $u_j = z_j \sim \mathcal N(0, 1^2)$). The two levels share every other line; the total needs no change. At 6 buildings a neighborhood keeps about 0.985 of what its buildings show, against about 0.49 under a learned σ ≈ 0.12. Not chosen: `level` without a default; a switch `learn_scale`. | user, 2026-12-16, C8 |
| M58 | *Refined at V8 by M103: raised when the effect is built (no fit), the setting now `handle_unseen_neighborhoods`.* **At the fixed-effects level `unseen_neighborhoods="drawn"` raises at fit**; `"error"` (the default) and `"zero"` (M11's "no adjustment") are allowed. Unpooled effects carry their estimation noise: one draw's values spread about $\sqrt{0.12^2 + 0.12^2 + 0.12^2} \approx 0.21$ across neighborhoods, against the real 0.12, so a borrowed effect would give an unseen neighborhood too wide an interval. Not chosen: "drawn" at both levels, documented. | user, 2026-12-16, C8 |
| M59 | *Replaced by M62.* **`NutsSampler` gains `full_mass: bool = False` (Pyro's name), and every fixed-effects fit passes `full_mass=True`**, with the usual 500 + 500 (M20 unchanged). At the fixed-effects level the intercept and the six neighborhood-level coefficients trade off against the free effects, along directions only the priors pin. Pyro's default diagonal mass matrix then barely moves along them: in C8's recovery case the worst R-hat was 1.108 and the smallest ESS 31. Probe C8 (`c8_dense_mass_probe.py`, one run): a dense mass matrix met every limit (worst R-hat 1.0067 on the dispersion, ESS 1,550, 0 divergences, 162 s against 101 s) with the same recovery results; with 1500 warmup steps, 1.0006 and 2,503 in 189 s. On the hierarchical fit it was 5 times slower (575 s against 111 s) and missed R-hat (σ_u 1.0116), since a fixed matrix cannot follow the funnel of a learned spread: so a setting, not the default. Not chosen: the model switching the sampler by itself; 1500 warmup steps for fixed effects. The user keeps the fixed-effects level in any case. | user, 2026-12-16, C8 |
| M60 | *Refined by M96 (a position, once the model takes tensors).* **The probability step's reference cohort is elementary, named by a required setting `reference_cohort`** (no default: the reference is part of the model and must not depend on y's column order). Elementary is the largest cohort (38.3%) and the middle of the lifecycle, so kindergarten and high school read as younger and older contrasts against it: in A2's fit, converted, median age −0.15 / +0.14, new area +0.27 / −0.31, planned school +0.20 / −0.34. Predictions are practically unchanged: any reference gives the same set of shares, and only the weak prior's contrasts move. `fit` puts the reference's column last inside the fit only, so `pyro_model` appends its 0 score last; `predict` returns y's columns in y's order. High school had been the reference only because it was y's last column. Not chosen: the last column by default; high school. | user, 2026-12-16, C9 |
| M61 | *Replaced by M62.* **The probability step's fixed-effects fits use 1,500 warmup steps with the dense mass matrix**: `NutsSampler(full_mass=True, n_warmup=1500)`; the total's keep 500 (refines M59). NUTS learns the dense matrix from the warmup's last window, 200 draws at 500 steps (Pyro 1.9.1's windows 75 \| 25, 50, 100, 200 \| 50) and 1,000 at 1,500; the split's fixed-effects fit has 327 parameters (149 neighborhoods × 2 free cohorts + 29), the total's 161. Probe C10 (`c10_dense_warmup_probe.py`, one run, on the recovery case's data): 500 steps met every limit but at worst R-hat 1.0066 (ESS 1,497, 1,255 s); 1,500 steps 1.0018 (ESS 1,534, 1,399 s, 11% more), the same recovery. Not chosen: 500 steps, a thin margin before 1.01 from a covariance of rank at most 199. | user, 2026-12-16, C10 |
| M62 | **SVI replaces NUTS, and the NUTS code is removed.** Replaces M20–M22, M32, M36, M40, M42, M59, M61. A2's saved NUTS draws (`.mlflow-check/model3/a2_draws_*.npz`) are read once, in the probe V2, as a labelled reference. | user, 2026-12-18 |
| M63 | *Reversed in part by M131: the composite is a `PyroModule` with one fit; still no sklearn wrapper, still draws out.* **Two Pyro models and a thin combiner, no sklearn wrapper.** `BayesianTotalModel` and `BayesianCohortProbabilityModel` are `PyroModule`s, each trained on its own (they share no parameter) by one generic `LightningModule`. `BayesianTotalTimesProbabilityModel` has no training: it chains the two fitted steps' draws. Outputs are draws: totals `(n_draws, n_rows)`, counts `(n_draws, n_rows, n_cohorts)`; the caller averages for a point estimate. Replaces M39 and the wrappers of §8.4–§8.6. Not chosen: a joint `PyroModule` (its joint guide would learn about 100,000 covariances that are zero by construction); one module for both steps. | user, 2026-12-18 |
| M64 | *Refined by M118: the caller passes the loss; `Trace_ELBO` stays the usual one.* **The loss is `Trace_ELBO`.** Checked in Pyro 1.9.1: `TraceMeanField_ELBO` is silently wrong with every autoguide on a constrained site (the HalfNormal spread; off by 1.5 in the check); `RenyiELBO` and `TraceGraph_ELBO` have no `differentiable_loss`, so they raise in the Lightning pattern. | user, 2026-12-18 |
| M65 | *Settled at V11b.1 by M127: this guide is the default, the linked blocks, then the second option, removed by M135.* *Refined by M118: the caller builds the guide.* **The guide starts as `AutoMultivariateNormal`.** V2 fits it and `AutoNormal` beside A2's NUTS draws; `AutoNormal` is kept only if it is as good and faster. A hand-written guide only if the built-in ones fail. | user, 2026-12-18 |
| M66 | *Refined at V8 by M103: the effect's `fixed_effects_scale` is one of them.* **The priors are constructor records, not module constants**: `TotalPriors`, `ProbabilityPriors` (frozen dataclasses, today's widths as defaults) and the neighborhood effect's `scale_prior_width`. Replaces M43, M44. | user, 2026-12-18 |
| M67 | *Refined by M140 for the total alone: one study per exposure setting; a trial draws the feature set and one prior width.* *Refined by M80 (the rate) and M127 (the guide): neither is a trial's choice.* **Optuna tunes each neighborhood family in its own study** (ignored, fixed effects, hierarchical), through search-space classes in the spirit of `ComponentSearchSpace`: every range is a field, set where the class is built (the notebook; not chosen: a JSON file and its loader). A trial chooses: exposure (none / exposure / exposure + size coefficient), the prior widths, the feature transformer, the learning rate, and the guide if V2 keeps more than one. Replaces M23; refines M8 ("no exposure" is now a trial's choice). | user, 2026-12-18 |
| M68 | **CRPS chooses the best Bayesian model**: pooled over all building × cohort cells, by the same 5-fold CV as Models 1 and 2; reported per cohort. Reported only: the log predictive density, the 95% interval's coverage and width. RMSE, WMAPE and bias, from the mean of the draws, compare the winner with Models 1 and 2. | user, 2026-12-18 |
| M69 | **Non-linear terms are later steps, simplest first**, each kept only if it improves CRPS: interaction columns, then a spline on one or two features, a neural layer last. | user, 2026-12-18 |
| M70 | *Refined by M94 and M111: the full batch is the default; minibatches by `SVISettings.batch_size`.* **Full-batch training**: 913 rows are one batch. Not chosen: minibatches. | user, 2026-12-18 |
| M71 | *Re-decided at V11a (§6): kept, in `bayesian/__init__.py` beside the thread and dtype lines, with the fresh-process guard's assert.* **`pyro.settings.set(module_local_params=True)` is set once in `modeling/bayesian/__init__.py`**, beside the thread and dtype settings (M49); it must precede any module's construction. The old stack has no `PyroModule` or `pyro.param`, so it is not affected. | user, 2026-12-18 |
| M72 | *Refined by M86 (torch's `fork_rng` in place of `SeededTorch`; set aside, re-decided at V11a).* **A fit seeds torch's CPU generator only** (`SeededTorch`, kept): SVI draws from nothing else (checked). The same seed gives the same fit (M29); V2 measures it. | user, 2026-12-18 |
| M73 | *For the total alone a cut fit raises, so its trial fails (§10.6).* **A training run has a large maximum of steps and stops when the training loss stops improving** (Lightning's `EarlyStopping` on a running mean of the loss per row, since a single step's loss is noisy and the best single value would be the luckiest draw; the window, patience and smallest improvement come from V2, which also shows held-out CRPS along the steps). A run that reaches the maximum is marked and cannot win a study; the step count is not searched. Best practice for SVI: the training loss measures how close the guide is to the posterior, and the priors do the regularizing, so running to convergence does not overfit as it does for a network trained by maximum likelihood. Held-out data is used one level up, where the 5-fold CV chooses the prior widths. Not chosen: stopping on a validation loss (it stops before the posterior is reached, and each fold would need a third split). | user, 2026-12-18 |
| M74 | **The optimizer is Adam.** AdamW differs only by its weight decay, which would shrink the guide's means toward 0 a second time, outside the model; at weight decay 0 the two are the same. V2 compares a constant with a decaying learning rate. | user, 2026-12-18 |
| M75 | **The neighborhood effect is a `PyroModule`, a sub-module of each step's model**: `forward(neighborhood_indices)` samples σ and z and returns each building's `u = σ z`. Turning ids into indices 0 … J − 1 is preprocessing, outside the class (*re-decided at V7 by M100: the effect's method*). Replaces M53's sklearn component; M54's rule for unseen neighborhoods is re-decided at V7. | user, 2026-12-18 |
| M76 | *For the total since M139: a subclass of `CrossValidationTuner` that overrides `score_fold` (§10.6).* **Model 3 has its own tuning path** (it scores draws, which `CrossValidationTuner.score_fold` cannot); for notebook 04 a few lines in PR 2 turn draws into the mean prediction, so RMSE, WMAPE, bias, SHAP and permutation importance run. | user, 2026-12-18 |
| M77 | **CRPS comes from scoringrules' `crps_ensemble(…, m_axis=0, estimator="pwm")`**, a new dependency (`scoringrules>=0.12,<1`; it adds only `array-api-compat` and changes no installed package). `"pwm"` is the fair estimator (the spread term over the m(m − 1) ordered pairs of distinct draws) computed from the sorted draws; its `"fair"` option gives the same number but holds every pair in memory (about 660 MB for 300 draws of 305 × 3 cells). Not chosen: Pyro's `crps_empirical` (the plain estimator, spread over m², and torch in `scoring.py`); our own loop (it re-implements the library). | user, 2026-12-19, V1 |
| M78 | **The draw metrics are numpy and take `y_draws`, the draws first, `(n_draws, *y_true.shape)`**, in place of `y_pred`, with `cohort=` as the other metrics; `Metric` and `compute_metrics` pass them on by position. The interval runs from the draws' `lower_quantile` to their `upper_quantile` (keyword arguments, defaults 0.025 and 0.975: the 95% central interval, the user's request at V1's review) by `np.quantile`'s default (linear between neighbouring draws, the same as Pyro's `pi`), a count on a bound inside; fractional bounds are fine. Not chosen: torch in `scoring.py` (§9.2's `sample()` returns numpy, and `scoring.py`, shared with Models 1 and 2, must not load torch before LightGBM, M37); bounds rounded out to draws. | user, 2026-12-19, V1 |
| M79 | *Done at V11b.1 (M126, M127).* *Probe moved to V11b (M89).* **V3–V6 use `AutoMultivariateNormal`; a structured guide is probed at V7, and the guide is decided there.** V2 (§6): its parameter SDs are 0.97 of NUTS's at the median against 0.46 for `AutoNormal`, at the same validation CRPS (2.377 against 2.379) and nearly the same seconds; `AutoNormal` is dropped. Its weak spots are hierarchical: about 27,000–55,000 guide parameters, still improving at 10,000 steps, and σ's SD at 0.62–0.65 of NUTS's. The structured guide (full covariance among the main parameters, an independent Normal per neighborhood effect, from `AutoGuideList`) equals the multivariate guide until the neighborhood effect exists, so it is probed when V7 builds that module. The user had expected a custom guide in V2; it was not tested there. Refines M65. | user, 2026-12-19, V2 |
| M80 | *Refined by M119: both rates are `SVISettings` fields with these defaults, still not searched.* **The learning rate is fixed: Adam at 0.01, halved by `ReduceLROnPlateau` after 5 flat epochs, down to 0.001; Optuna does not search it.** V2: rates 0.003–0.03 with a decaying schedule end at the same loss within 0.002 per building and the same CRPS within the noise between seeds (about 0.004), so a searched rate would be chosen by chance; 0.1 diverged. A constant rate is worse (means shifted by up to 0.9 NUTS SDs, 2–7 times more noise between seeds). The plateau scheduler needs no step count in advance, so it pairs with early stopping; the exponential one gave the same posterior within 0.01. Refines M67 (the rate leaves the trial's choices) and M74. | user, 2026-12-19, V2 |
| M81 | *At most 20,000 steps since M129.* *Probe moved to V11b (M89).* **Reduce, then stop: an epoch is the full batch 100 times; `EarlyStopping` on Lightning's epoch mean of the loss per building, patience 10 epochs, smallest improvement 0.001; at most 10,000 steps.** The stopping patience is twice the scheduler's (M80), else a fit stops before its rate ever drops. 0.001 is above the noise of a 100-step mean (0.0001–0.0007); with 0.0001 the hierarchical multivariate fits never stopped. Replayed on V2's losses the rule stops at about 3,500–6,800 steps, so M73's flag (a fit at the maximum cannot win) stays. Epochs of 100: 4.5 ms per step against 6.0 with one step per epoch, and no list or running mean in our code. They are constructor settings; the noise between seeds at these stops is measured in V7's guide probe. Refines M73; replaces §9.2's running mean in `training_step`. | user, 2026-12-19, V2 |
| M82 | *In one `Predictive` call since M135.* **A fit returns 1,000 draws.** V2: the noise of the split's composite CRPS is 0.002 at 1,000 draws (0.003 at 500, 0.008 at 100) and the total's 0.007–0.020, against a prior-width effect of 0.002–0.010; drawing takes 0.6 s. | user, 2026-12-19, V2 |
| M83 | *Refined by M118: the caller sets the start and `init_scale`; the usual values are these.* *Probe moved to V11b (M89).* **The guide starts at the prior mean (`init_to_mean`), `init_scale` 0.1; not searched.** V2: every start ends at the same loss within 0.002 (flat at 1,000–2,100 steps from the mean, 800–2,300 from the median), so the results do not justify one over the other; the mean draws nothing, so every seed and fold starts at the same point (the user's rule: the mean unless the median is justified). With `AutoNormal` on a plated site the start needs a `.clone()` (§6), which matters if V7 chooses the structured guide. | user, 2026-12-19, V2 |
| M84 | *For the total alone set by M140: 100 trials.* *Probe moved to V11b (M89).* **The number of trials per study is set at V14**, on a real trial's seconds (5 folds, the guide of V7, M81's rule). V2's estimate: 30–75 s per trial in sequence. V2 also found that halving or doubling every prior width moves validation CRPS by about as much as a new seed does, so a large study would mostly search noise. | user, 2026-12-19, V2 |
| M85 | *`"drawn"` works with `parallel=True` since W6.* *`parallel=True` returns at W6, with neighborhoods only (M135).* *Split by M89: the broadcast rule below stays in force for V4–V9 and is testable now: prior draws from `Predictive(model, num_samples=n)` fed back through `Predictive(model, posterior_samples=prior_draws)` reach the model with the size-1 dimension, as a guide's do (in Pyro 1.9.1, without a guide or given draws the dimension is added only to the output, so a model written with `@` would pass); `sample` and the guide's draws are set aside, re-decided at V11a.* **Draws come from Pyro's standard flow, `Predictive(model, guide=guide, num_samples=n_draws)`, and `sample` returns Pyro's own dict of tensors**: every site, draws first, a parameter outside every plate with a size-1 dimension (a scalar is `(n_draws, 1)`), a site in the rows' plate `(n_draws, n_rows, …)`; the same call for training rows and new rows (the inputs without the observed values). It needs model code that accepts a leading size-1 dimension on each parameter: `(features * coefficients).sum(-1)`, not `features @ coefficients`; `effects[..., index]`, not `effects[index]` (a rule for V4–V9). Checked in Pyro 1.9.1 (V3, §6): on a 913-row Poisson model with 5 neighborhood effects, written that way, 1,000 draws in 0.69 s, new rows `(1000, 7)`, the per-row rate equal to the formula; written with `@`, it fails as V2 found. Not chosen: the guide called once per draw and `Predictive` given those draws (the "After V2" note's way; works, 0.9 s, but two steps where Pyro has one); parameter draws only, each step computing its rows itself (the equations twice); our own replay loop (re-implements `Predictive`); `parallel=True` (about 7 GB on the small model; stopped). | user, 2026-12-20, V3 |
| M86 | *Replaced for the draws by M137: the caller seeds them; kept for `fit_svi`.* *Re-decided at V11a by M112: kept, for `fit_svi` and `sample_draws`; torch's seed is now drawn from `rng` (M124).* **A fit and its draws are seeded by `torch.random.fork_rng(devices=[])` and `torch.manual_seed(random_state)`**: torch's own context manager puts the caller's torch state back on exit; numpy and `random` are never touched (SVI draws only from torch). Checked: the same seed gives the same draws, the caller's three states unchanged. `SeededTorch` stays in `sampling.py` for NUTS until V6 deletes both. Not chosen: `pyro.set_rng_seed` (Pyro's script idiom, which reseeds the whole process's torch, numpy and `random`; inside a library `fit` it would silently reseed the notebook); `torch.manual_seed` alone (changes the caller's torch state); no seed (notebook 04's refit would not reproduce, M29). Refines M72. | user, 2026-12-20, V3 |
| M87 | *Replaced at V11a by M112: the record `SVISettings`; the class is gone (M109).* **`StochasticVariationalInference` has six settings**: `steps_per_epoch=100`, `patience=10` epochs, `min_improvement=0.001` per row, `max_steps=10_000` (M81), `n_draws=1_000` (M82; tests use 20), `random_state=0` (one per CV fold). Fixed in `inference.py`: Adam at 0.01, `ReduceLROnPlateau(factor=0.5, patience=patience // 2, threshold=min_improvement, threshold_mode="abs", min_lr=0.001)` (M80), `AutoMultivariateNormal(init_loc_fn=init_to_mean, init_scale=0.1)` (M79, M83): decided and not searched, so no field. The halving waits half the stopping patience, so M81's "stop patience twice the halving's" holds at any patience. The halving and the stop call an epoch flat by the same 0.001 per row (the user's choice after the plan's review): with torch's default relative threshold (about 0.00015 at a loss of 1.5 per row) the review's test fit stopped with its rate halved once (0.01 → 0.005), never reaching 0.001; V2 had run with the default. Not chosen: the halving fixed at 5 epochs; every number a setting (11 fields). | user, 2026-12-20, V3 |
| M88 | *Re-decided at V11a by M109: `SVIFit` gives the guide, the loss per step and the stop flag (M122); no logger.* **A fit keeps `predictive_` (holding the model and the trained guide), `losses_` (each training step's loss per row, for a convergence plot) and `stopped_early_`**; no Lightning logger. The notebook logs the curve of a run it keeps into that run's MLflow record. Not chosen: Lightning's `MLflowLogger` (one MLflow run per fit, about 500 per study, written to the one sqlite store, five fold processes at once; per step up to 10,000 writes per fit, a training step being 2.2–4.5 ms); a `CSVLogger` (files per fit). | user, 2026-12-20, V3 |
| M89 | **Model 3's classes come first; the training code waits.** V4–V11 build the PyroModules with `forward` and test them without a fit (the log density against scipy, a prior width changes it, the shapes of prior draws). As in Pyro's Lightning example, the model, data, guide, loss and optimizer are made outside and `trainer.fit` is called. V3's `inference.py` (a `LightningModule` and a `StochasticVariationalInference` wrapper with `fit` and `sample`) and its 11 tests are parked in the git-ignored `.mlflow-check/model3/v3_parked/`, together with M71's line and its guard. V11a re-decides them, and the user chooses the form of the fit then: a class in src, a function in src, or none (then the tests carry their own small fit helper). The tuning path (V14) runs folds in joblib workers, which must import the fit from src. V11b gathers the recovery cases of V4–V9 and the structured-guide probe. Not chosen: the wrapper now (it rebuilds the sklearn layer M63 removed, before anything uses it). | user, 2026-12-20, V3 |
| M90 | *The class is `SVITrainingPlan` since M161.* **Names for V11a: `SVILightningModule` and `negative_elbo_per_building`.** PEP 8 writes acronyms in capitals, as Pyro does (`SVI`, `NUTS`, `ELBOModule`); `NutsSampler` leaves at V6. The logged loss is the negative ELBO of the full batch divided by the number of rows, and a row of Model 3 is one building. Not chosen: `SviLightningModule`, `loss_per_row`, `mean_negative_elbo` (general, but it does not say per what). | user, 2026-12-20, V3 |
| M91 | **The caller transforms the features and makes the tensors; the model takes them ready.** `BayesianTotalModel`'s only helper is the static `intercept_center(totals, exposure=None)` (*Re-decided at V7's stop by M102:* it moved to `model.py` at V10, M105), β0's prior center from the training rows, log(Σ C_b / Σ A_b) (−0.17 on training; without an exposure the log of the mean total). The tensors (X, log A_b or zeros without an exposure, the totals) are made where the data is prepared (the complete model at V10, the training code at V11a); `forward` checks their shapes (*Re-decided at V7's stop by M101:* Model 3 checks them once, where it makes the tensors). The center is the model's own argument, `BayesianTotalModel(n_features, intercept_prior_center, priors)`; `TotalPriors` holds only the numbers that come from no data, all defaulted, so a trial builds it without the data (M67). A data-based center with a weak width is best practice (brms and rstanarm center the intercept's default prior on the data; M16). Not chosen: a fitted preparer class with `fit` / `transform` (a wrapper before any caller exists, as V3's); a static `to_tensors` on the model (first built, then moved out at the user's review: the model keeps only its equations, as in Pyro's examples); the center as a field of `TotalPriors`. | user, 2026-12-20, V4 |
| M92 | *Refined by M131: in the composite the sites are prefixed, `total/coefficients`, `probability/coefficients`.* **Plain site names: `intercept`, `coefficients`, `log_inverse_dispersion`, the plate `buildings`, the observed site `total`; the design matrix is `X`** (sklearn's and the project's name), while `totals` keeps its name (in the probability step the totals are an input and the counts are observed, so `y` would change meaning). The `total_` prefix served one trace holding both steps (A2's joint script), gone with M51; each step's draws are their own dict (M63). The priors are sampled with `pyro.sample` inside `forward`, as in Pyro's Lightning example, not as `PyroSample` attributes (which mypy reads as `PyroSample`, so each would need a `type: ignore`); V5's optional θ is then an `if`. Refines M50's plate name. | user, 2026-12-20, V4 |
| M93 | **The total's recovery cases left with the old tests; V11b restores them** from `tests/unit/test_modeling_bayesian_total.py` at commit 8465726 (the true values β0 −0.41, the 10 β, δ 0.058, θ −0.10, σ_u 0.12, the real total's feature transformer, the three cases). Not chosen: moving them into `bayesian_simulation.py`, unused until V11b. | user, 2026-12-20, V4 |
| M94 | *Refined by M111: `fit_svi` always passes `n_buildings`, on the full batch too.* **The total trains on minibatches as well as on the full batch, through `forward`'s argument `n_buildings`** (all the training buildings, passed only in training on a batch): `pyro.plate("buildings", size=n_buildings, subsample_size=len(X))` counts the batch's likelihood N/B times and the priors once, so each step is an unbiased estimate of the full-data ELBO, $\log p(\theta) + \tfrac{N}{B}\sum_{b\in\text{batch}}\log p(C_b\mid\theta)$, and SVI reaches the same posterior; unscaled, a batch of 100 of 913 would count as the whole data and widen the posterior SDs about √9.13 ≈ 3 times. None (the default, and at prediction) makes the rows all the data; `n_buildings` below the rows raises (*Re-decided at V7's stop by M101:* no check; Pyro raises its own error). Checked in Pyro 1.9.1: 100 rows of 913 give exactly 9.13 × their likelihood. Full batch stays the default (M70: 913 rows, about 4 ms a step; the exact data term converges faster and stops more steadily). The plate also draws random row indices the model does not use (the batch is chosen by the DataLoader). Not chosen: N in the constructor, as Pyro's Lightning example (prediction on more rows than N fails: "subsample_size does not match len(subsample), 1000 vs 913"); the plate choosing the rows from the full data (Pyro's tutorial form; no epochs, and Lightning's DataLoader redundant); minibatches later at V11a. | user, 2026-12-20, V4 |
| M95 | *Its check is dropped by M138 and M144: the notebook that makes the tensors must give θ an exposure column.* **θ is on when the total is given its center: one optional argument, `BayesianTotalModel(..., log_exposure_center=None)`**. None means no θ site; a number means θ is on, its term θ (log A_b − the number). The caller computes the center in one line from the training rows (*Re-decided at V7's stop by M102:* that line lives in `model.py`, still without a helper), `float(np.log(train_exposure).mean())` (3.571 on the 913 training buildings, about 35.5 apartments), as it computes β0's (M91); the model stores it, so new rows are centered on the training mean, never on their own. θ's prior width is `TotalPriors.size_coefficient_width` (0.5). θ needs the exposure (M38): `forward` raises when the center is set and `log_exposure` is all 0, the "no exposure" input, since θ would multiply a constant and trade off with β0 silently (*Re-decided at V7's stop by M101:* Model 3 checks it). The known edge: rows of 1-apartment buildings only (log 1 = 0) raise too; training buildings have at least 13. Not chosen: a switch `size_coefficient: bool` beside the center (on with the center left at 0, the term is centered on a 1-apartment building and β0 trades off with θ); a static helper for the mean (one line); no check in the model (nothing would guard until V10/V11a; *chosen at V7's stop by M101*, the check in Model 3). | user, 2026-12-20, V5 |
| M96 | **The reference cohort is a position: `BayesianCohortProbabilityModel(..., reference_index)`, required**, the reference's position among the count columns (elementary: 1 in y's order kindergarten, elementary, high school; the caller writes `cohorts.index("n_elementary")`). The model puts the logit 0 at that position, so the counts go in and the shares come out in y's own order and nothing is reordered. A position outside the columns raises (slicing would take 3 of 3 as the last and −1 as the second, silently). Refines M60: the model takes tensors without column names, so the name became a position. Not chosen: the caller putting the reference last (every caller reorders in and back out, and a forgotten reorder makes high school the reference silently); the cohort names and the reference's name as two arguments. | user, 2026-12-20, V6 |
| M97 | **The intercepts' prior centers come as the total's (M91)**: the static `intercept_centers(cohort_counts, reference_index)` returns log(n_k / n_ref) for the free cohorts in the columns' order (−0.34 kindergarten, −0.11 high school on training) and raises when a cohort has no child (a center of log 0); the caller passes them as the constructor's `intercept_prior_centers`, whose length gives the number of free cohorts (*Re-decided at V7's stop by M102:* the static helper moved to `model.py` at V10, M105). Not chosen: the numpy lines written by each caller; a field of `ProbabilityPriors` (its numbers come from no data, M91). | user, 2026-12-20, V6 |
| M98 | *Replaced by M131: the step returns ξ p_b and has no count or `shares` site.* **Without counts, `forward` draws no counts and exposes the shares**: `forward(X, cohort_counts=None, n_buildings=None)` always records `pyro.deterministic("shares", shares, event_dim=1)` in the buildings' plate (no term in the density) and returns the shares; the observed `cohort_counts` site only when counts are given. `Predictive` then gives `shares` (n_draws, n_rows, n_cohorts); V10 splits drawn totals with numpy. Pyro 1.9.1's `DirichletMultinomial.sample()` raises when the totals differ per row ("Inhomogeneous total count not supported by `sample`"), as ours do. Fed back through `posterior_samples`, the draws must leave `shares` out: with it in, `Predictive` returns an empty dict and raises nothing. Not chosen: the shares only as the return value, read through Pyro's special `_RETURN` site; counts drawn inside Pyro (torch's `Multinomial` also takes one total for all rows). | user, 2026-12-20, V6 |
| M99 | *Refined at V8 by M103: `"zero"` arrived, at both levels. Refined at V9 by M104: with one effect per free cohort the donor gives its whole row.* **An unseen neighborhood follows the effect's setting `handle_unseen_neighborhoods`: `"error"` (the default) or `"drawn"`; `"zero"` arrives with the fixed-effects level at V8 (M58).** `"drawn"` is M54's rule (per draw, the effect of one seen neighborhood picked at random, each equally likely, shared by the unseen neighborhood's buildings), now a Pyro site: per unseen neighborhood a `Categorical` over the J seen ones, `unseen_neighborhood_donors`, in a plate `unseen_neighborhoods`, each with probability 1/J (`probs=torch.ones(J) / J`). Over D draws the picks are a Multinomial(D, 1/J) over the seen neighborhoods. Uniform because the model treats the effects as one population whatever a neighborhood's size, and as brms's default `"uncertainty"` does (`sample(seq_len(nlevels), NROW(rdraws), TRUE)` in `R/prepare_predictions.R`, no `prob`); checked by Fable 5.2 at the stop (2026-12-22). The guide never has it (it exists only for rows with an unseen neighborhood, so never in training), so `Predictive` draws a fresh pick per draw. M54's random stream per id does not carry over: in Pyro's flow every draw, the totals' too, comes from one torch stream. `"error"` raises in `forward` and names the rows (the module sees only indices): the rule lives in one place, as brms's `allow_new_levels = FALSE` raises in `posterior_predict`. A negative index always raises, so torch never reads −1 as the last neighborhood. The setting is named `handle_unseen_neighborhoods` (the user's choice at the stop, 2026-12-22, after sklearn's `handle_unknown` in `OneHotEncoder`): `unseen_neighborhoods` reads as a list of neighborhoods, and that name stays with the plate, which is one. CV folds meet 1–2 such neighborhoods (1–4 of about 183 buildings); validation and test none. Not chosen: a new effect from $\mathcal N(0, \sigma_u^2)$ (brms's `"gaussian"`); no effect; a donor weighted by its training buildings (that targets the neighborhood of a random training building, not a new neighborhood, and favours the less-shrunk effects of the large ones); the error raised by the id-to-index method with the ids named (the rule given twice). | user, 2026-12-21, V7 |
| M100 | *Refined by M176: the map is `NeighborhoodIndexTransformer`, outside the effect, which takes J.* **The effect holds the seen ids: `NeighborhoodEffect(training_neighborhood_ids, …)` stores `seen_neighborhood_ids = pd.Index(training_neighborhood_ids).unique()`, and its method `create_neighborhood_indices(neighborhood_ids)` turns ids into indices; σ_u's prior width is the constructor's `scale_prior_width=0.5` (M66).** The constructor takes the training rows' ids, duplicates allowed, and keeps each once in order of first appearance (J = 149 on training); `n_neighborhoods` is a property, `len(seen_neighborhood_ids)`. A seen id gets its position 0 … J − 1; the unseen ids get J, J + 1, … in order of first appearance, one number per neighborhood, shared by its rows; a missing id is one unseen neighborhood of its own (`use_na_sentinel=False`: the default −1 would make it J − 1). `pd.Index`, not `np.asarray`, on both sides: `None` and `NaN` together are one missing id (for ids of one type, as real ids are strings; mixed object ids keep them apart), and a list's `NaN` does not become the string `'nan'`. One stored list replaces J and a separate argument, so the two cannot disagree (the user's change at the stop, 2026-12-22). Not chosen: the static `neighborhood_indices(seen_ids, ids)` with duplicates raising (the first version); a `pd.Series` of the ids (a lookup needs an Index); a module function; pandas at each caller; the width in `TotalPriors` (the probability step would need its own copy at V9, and a total without the effect an unused field). | user, 2026-12-21, V7 |
| M101 | *Refined by M131 (the composite's `forward` checks the feature widths) and M144 (the notebook makes the tensors).* **The steps' `forward` (total, probability) checks no input; Model 3 checks the data once, in the one method that turns its frames into tensors for both the fit and prediction (V10, V11a); `n_buildings` stays a `forward` argument.** Without the checks (Pyro 1.9.1, n = 6): X with one column (6, 1), or one row (3,), gives a finite ELBO, silently, in training too; a per-building input as an (n, 1) column raises in training ("invalid log_prob shape") but at prediction gives totals of (4, 6, 6), and a single value, (1,) or (1, 3) counts pass silently. These two data checks are shared by the steps, so they go up, once. The others need a misuse Model 3, building each call itself, cannot make, or Pyro catches them: θ without an exposure (no exposure, no center); the indices without the effect (ignored; the effect without indices now fails loudly at its `< 0`, where the old `and ... is not None` form fitted without the effect silently); `n_buildings` below the rows (Pyro: "subsample_size does not match len(subsample)"). The fit calls each step directly (the halves fit separately, M35, M51, and so do V14's workers), so the check is in that shared method, not in `sample_counts` alone; a check is written only where its tensor-making does not guarantee the shape (`torch.tensor(frame["apartments"].to_numpy())` is always (n,)). The settings' checks stay (`reference_index`'s range, a cohort without a child), and so do the neighborhood effect's own rule (M99) and its negative-index check. `n_buildings` describes the call: 913 in training, the rows at prediction. Not chosen: a `check_inputs` method in each step (the same checks twice); `n_buildings` in the constructor (a validation loss on 183 rows would count each row 913/183 ≈ 5 times). | user, 2026-12-22, V7 |
| M102 | *Re-decided at V11's redesign (M108): module functions beside each step.* **The data-based prior centers are computed in `model.py`, not on the steps; the steps' constructors keep them as separate numbers, with no grouping object.** β0's center (`intercept_center`, −0.17 on training), θ's center (one line, `float(np.log(exposure).mean())`, 3.571, no helper) and the probability step's centers (`intercept_centers`, −0.34 and −0.11) are static or class methods in `model.py`, beside Model 3's frames-to-tensors method (M101), not instance state: the steps need the centers before they exist, and V14's workers fit one step at a time. They are called wherever the steps are built from training rows, in the same pass that makes the checked tensors, so the fit (V11a) and tuning (V14: each fold's centers from its own training rows, following the trial's exposure choice, M67) share one path, and prediction only reads the stored centers; M63's "no training in Model 3" and V11a's open form are kept by not naming a Model 3 fit. The helpers and their 4 tests move at V10 (until then they stay on the steps, so the formulas stay tested). No grouping: β0's center is a prior's location, θ's a centering constant that is also θ's switch (None means no θ), which a record would hide; the probability step has one tuple; `TotalPriors` stays free of data (M67). The user's question at the stop, 2026-12-22, both recommendations taken; an independent Fable 5.2 check, asked neutrally, reached the same verdicts (brms and rstanarm pass centers as plain data apart from the priors, by its knowledge, not checked against their sources). Weighed: one "training statistics" record per step would make saving and loading one object (V10 or V11a revisit it if saving needs it); the probability step's formula log(n_k / n_ref) is tied to `reference_index` and the link, which a static on the step keeps beside the equation (the docstring in `model.py` points to §3's equation, and the tests move with the formula). Not chosen: moving the helpers out now (untested until V10); keeping them on the steps; a `TotalCenters` record; the centers inside `TotalPriors`. | user, 2026-12-22, V7 |
| M103 | **The fixed-effects level is the effect's setting `level` (`"hierarchical"`, the default, or `"fixed_effects"`), and s its own setting `fixed_effects_scale: float = 1.0`**: $u_j = s\,z_j$, no σ site, `fixed_effects_scale` used only at that level and `scale_prior_width` only at the hierarchical one (the docstring says so). s is a prior width (M66), so M19's refit doubles it (at 6 buildings a neighborhood then keeps about 0.996 of its buildings' signal instead of 0.985); Optuna never searches it, since choosing s by score would choose the shrinkage, the hierarchical level's job. `handle_unseen_neighborhoods` gains `"zero"` (no effect, at both levels, M11); `"drawn"` at the fixed level raises in the constructor (M58, no fit any more). The constructor checks the level's and the rule's spelling once, so `forward` branches with `if … else` and does not check them again. `fixed_effects_scale` is deliberately unchecked: its only other value is the refit's 2.0, a negative s is the same model (z is symmetric), and only 0 would make the level "ignored" silently. The z site keeps its name at both levels, so guides, fed-back draws and V11b's code are shared. An independent Fable 5.2 check, asked neutrally, gave both verdicts. Not chosen: the spread's value as the switch (`fixed_scale: float \| None`, as θ's center; that fits θ because its center comes from data and has no default); two classes; s written as 1.0 in `forward` (the user's question; the refit could not reach it); s shared with `scale_prior_width` (one name with two meanings, and a forgotten 1.0 would silently give s = 0.5, so a 6-building neighborhood would keep 0.94 instead of 0.985); M57's module constant (contradicts M66). | user, 2026-12-22, V8 |
| M104 | *`"drawn"` works with `parallel=True` since W6.* **The probability step's neighborhood effect is the same class with one more setting, `NeighborhoodEffect(..., effects_per_neighborhood: int = 1)`, and the effect always gives each building a row of its k effects, (n, k); under `"drawn"` an unseen neighborhood borrows one seen neighborhood's whole row.** σ is one event of shape (k,), each HalfNormal(width) (M55), z (J, k) in the neighborhoods' plate with an event of k: §3's $v_{j,k} = \sigma_{v,k} z_{j,k}$, or $s\,z_{j,k}$ at fixed effects. The probability step passes its free cohorts (2) and adds the (n, 2) rows to its free logits outside the buildings' plate; the total uses the default 1 and takes its one column, `[..., 0]`, so its σ_u and z draws carry a trailing 1, (D, 1, 1) and (D, J, 1), and its log density is unchanged. Each step's constructor checks its effect's count once (M103): the total 1 (with 2 it would use the first column silently), the probability step its free cohorts (with 1 one effect would spread over both cohorts silently; 3 would raise in `+`); the effect does not check it (the steps know what they need). One donor per unseen neighborhood, (U,), shared by its cohorts, as brms's `get_new_rdraws` under `"uncertainty"` ("selected levels need to be the same for all varying effects to correctly take their correlations into account"; fetched by Fable 5.2): a neighborhood's two effects are log-odds against the same reference, so their posterior is correlated, and independent donors would build a neighborhood that never existed. `"zero"` gives a row of zeros, `"error"` depends on the indices only; `"drawn"` at the fixed level still raises (M58). As the total's, `"drawn"` with unseen rows fails under `Predictive(parallel=True)` (unused, M85). Independent Fable 5.2 checks, asked neutrally, gave each verdict. Not chosen: `int \| None = None` with None the total's (n,) and an integer a row (the first version, numpy's `size=None`: 1 gave (n, 1), which surprised the user at the review, and the class carried two shape forms, a flag, an `expand(())` no-op and an unsqueeze/squeeze pair); 1 meaning the (n,) form and k ≥ 2 a row (a step with one free cohort would get (n,) against (n, 1) logits); a second class (it repeats the constructor, the id-to-index method and the rules for two sampling lines; M103 refused two classes for the level); one instance per cohort with a site-name prefix (doubled names, no shared donor); the class unchanged inside a `free_cohorts` plate (`"drawn"` raises on new rows, and every site of the step gains a dimension, shares (n_draws, 1, n_rows, 3)); one donor per cohort; the names `n_effects` (reads as all 298) and `n_free_cohorts` (ties a general class to the split). | user, 2026-12-22, V9 |
| M105 | *Replaced by M131: composites whose `forward` trains and predicts.* *Replaced in part by M106 at the user's review (V10's second round): `use_exposure` and the `exposure=` argument (now `exposure_column`), `create_step_inputs(X, y, exposure)` and its data checks (now one step's tensors, one width check), the constructor's width checks, the normalized gammas (now Pyro's `Dirichlet`), `sample_counts` (now `sample_draws`); the rest stands.* **Model 3, `BayesianTotalTimesProbabilityModel` in `model.py`, holds the two steps, one fitted feature transformer per step, `use_exposure` and `neighborhood_column="neighborhood_id"`, and draws counts by Pyro's standard flow inside `sample_counts`.** `create_step_inputs(X, y=None, exposure=None)` returns `(total_inputs, probability_inputs)`, dicts keyed by each step's `forward` arguments (the totals y's row sums; an absent piece left out; no `n_buildings`); it checks the data once (the exposure given when used and one value per row, y (n_rows, K)) and turns the ids into indices by each step's own effect (M100). The constructor checks the settings once: each transformer's width against its step's `n_features`, θ only with `use_exposure`. `sample_counts(X, exposure=None, *, n_draws=1_000, random_state)` calls `Predictive(step, num_samples=n_draws)(**inputs)` once per step on the rows it predicts (the priors until V11a, which adds the guides as arguments or on the class), inside `torch.random.fork_rng(devices=[])` seeded by `random_state`, then splits each draw's totals in numpy: a Dirichlet of ξ p_b as normalized gammas (numpy's `dirichlet` takes a 1-D α only), then `Generator.multinomial` (a total per row, M98), returning counts (n_draws, n_rows, K). `random_state` is a required int: a seedless fork restores the same state, so every call would repeat its totals; a default would make independent calls share their noise. A passed exposure under `use_exposure=False` is ignored, as `CountModel` (the plan review's change; a missing one under `True` raises). The class holds no cohort names and no reference (the step holds `reference_index`); it is a plain class, sampling nothing itself. Two independent Fable 5.2 checks, asked neutrally; the second, after the user asked whether the draws belong in Pyro's `Predictive` "outside" and what the best practice is, found Pyro's one call per step on the predicted rows (M85's form) best, placed inside, where the rows, the draw count and the seed are fixed together. Not chosen: the caller passing parameter draws that Model 3 feeds back (a site left in makes `Predictive` return `{}` silently; donors reused); the caller running both `Predictive` calls and Model 3 only splitting (nothing checks both used the same rows, and torch's seed is left to the caller); a numpy `Generator` (torch's seed would advance it); one shared transformer (the halves have different features); no exposure flag (`exposure=None` on a total built with one gives a 35-apartment building 0.84 children instead of about 29, silently); `to_tensors` (V4's old name), named tuples. | user, 2026-12-22, V10 |
| M106 | *Replaced by M131 and M144: the notebook makes the tensors, `Predictive` draws from the composite.* *(3)–(4) partly reversed by M110: `create_step_inputs` gives `log_exposure` and, with y, the targets.* **The class at the user's review (V10's second round): the exposure a column of X, one step's tensors per call, no targets, a real Dirichlet, and the steps' draws returned.** (1) The name stays `BayesianTotalTimesProbabilityModel` (the DM is only the split), and "Model 3" leaves src and tests (19 mentions in 8 files): the class name, or "the Bayesian total-times-probability model". (2) `exposure_column: str \| None = "n_apartments"`, like `neighborhood_column`: `create_log_exposure(X)` reads it through the existing `ExposureTransformer` (one float per row; a 0 or NaN raises) and returns log A_b, (n_rows,); None gives zeros, every building as 1 apartment. It replaces `use_exposure` and `exposure=`, and with them the "given when used" and (n, 1) checks. `n_apartments` may be a feature, the exposure, both or neither: two independent settings (the transformer's columns; `exposure_column`); a dropped column with `exposure_column` set raises pandas' `KeyError`. Unlike `CountModel`'s `exposure=` argument, said in the class docstring. (3) `create_step_inputs(step: Literal["total", "probability"], X)` makes one step's `{"X"[, "neighborhood_indices"]}` (`if/elif/raise`), its indices from that step's own effect (M100); the caller adds `log_exposure=` for the total. Its one check, written where the tensor is made: the transformed X's width against the step's `n_features` (M101); the constructor keeps only θ's check, now "θ needs an `exposure_column`". (4) The targets leave the class: the totals (y's row sums) and the counts are V11a's training code, two lines; `sample_draws` never uses y. The y-shape check goes: Pyro 1.9.1 raises by itself on counts a cohort short ("right-most size of value must match event_shape"), a row short, and totals a row short; `n_cohorts` goes with it (the step fixes K in its constructor). (5) A real Dirichlet, as Pyro's `DirichletMultinomial.sample` (`self._dirichlet.sample()`, then `Multinomial`): `dist.Dirichlet(ξ p_b).sample()` on the batched α, (n_draws, n_rows, K), inside the seeded `fork_rng`; then numpy's `Generator.multinomial(totals, drawn_shares)` (a total per row, M98), its shares float64 (M49). The normalized numpy gammas gave 220 of 2,000 rows as NaN at α = 0.001; torch's Dirichlet none. (6) `sample_draws(X, *, n_draws=1_000, random_state)` replaces `sample_counts` and returns `TotalTimesProbabilityDraws(cohort_counts, total_draws, probability_draws)`, a NamedTuple: the counts (n_draws, n_rows, K) and each step's `Predictive` dict by site (its parameters with Pyro's size-1 dimension, and `total` (n_draws, n_rows) or `shares` (n_draws, n_rows, K); `unseen_neighborhood_donors` under "drawn" with unseen rows), all under one seed, so the counts match exactly those totals and shares; nothing stored on the class. Names: `total_draws`, `probability_draws` (the user's `probability_sites` note), `drawn_shares` (the Dirichlet draw, against the expected `shares`), `cohort_counts`. Kept: the static `intercept_center` and `intercept_centers`, unchanged (the caller passes `X["n_apartments"]`; *module functions since M108*). Three neutral Fable 5.2 checks (the name, the exposure's place, the exposure's roles). *At the stop (the user asked whether the inputs miss the targets and `n_buildings`; both recommendations taken):* `create_step_inputs` stays without them, as prediction calls `forward` with all three at None; the targets wait for their training caller (whether the method takes an optional `y` is decided at V11a), and `n_buildings` is passed by the training step on each batch call, since `plate`'s `size` is "size of the collection being subsampled" (Pyro 1.9.1's docstring), known to whoever owns the dataset, and the method, given 128 rows, cannot tell a batch of the 913 from 128 new buildings. Not chosen: one `create_step_inputs` for both steps with y (the first round); the exposure as an argument with `use_exposure`; the steps' draws stored on the class; a check for a share underflowing to exactly 0 (a logit gap above about 745, unreachable under these priors). | user, 2026-12-22, V10 |
| M107 | *The two settings return at W4b's neighborhoods step (M166).* *Since W2 by `Predictive(model)` on the composite; its two neighborhood settings return at W6 (§10.4).* **The prior predictive check (M18) is a section of the Bayesian model's own marimo notebook (after the data and the split), `notebooks/03b_bayesian_model.py`, started now; V11 adds nothing to src.** V10's `sample_draws` already draws from the priors: an independent Fable 5.2 check found it an exact prior predictive draw in Pyro 1.9.1's `pyro/infer/predictive.py` (no guide and no `posterior_samples`: `_predictive_sequential` reruns `poutine.condition(model, {})` once per draw, l. 57–60, 199, 265; `shares` is a `Delta` observation node; the donor site exists only for unseen rows, none in training). What was missing is the check on the src classes: A1 ran on a stand-in with high school as the reference, and the "no exposure" choice (M67) was never prior-checked. Best practice (Gelman et al. 2020, Gabry et al. 2019): on the real model and the real covariates before the first fit, rerun when the priors change (V13's ranges will). The notebook (M28) loads and splits the data as 03 (X keeps `neighborhood_id`, M14), fits the two transformers M25 starts from on the 913 training buildings, builds the model per setting and calls `sample_draws` with 1,000 draws for five settings: each neighborhood level on both steps with the exposure, θ and "no exposure" with neighborhoods ignored (the steps share no parameter, so no 3 × 3 cross; the user left the coverage to best practice, Fable's proposal). It shows tables, training beside the priors, per cohort first (children per apartment, the share among buildings with a child, the citywide share, buildings with no child of the cohort; then the total's rate, by size for θ, children per building, % above 3 per apartment, zero-child buildings; δ, ξ, σ_u, σ_v), and one plotly figure (the three neighborhood levels, each cohort's share and the rate, training densities over the pooled prior draws). Named 03b: it runs before 04, which reads its best run (M28), and nothing is renamed. Its characterization test comes with PR 2, when the notebook is complete. Three neutral Fable 5.2 checks (what V11 adds; where the check lives and what it covers; tables or figures, and the name). Not chosen: a throwaway script in `.mlflow-check/model3/` (the user: "does it need a dedicated script?"; the check would be written twice); a src summary function (no caller yet, and src returns draws while the caller builds tables, as PyMC and brms do); waiting for PR 2 (a wrong prior would look like a training problem through V11a–V14); tables only (a quantile hides the pile at 0 and 1 and the tail); `05_bayesian_model.py` (the number would not be the run order). | user, 2026-12-22, V11 |
| M108 | *(4) replaced by M144: the transformers and column names go to the notebook's code that makes the tensors; the width check is in the composite's `forward` (M131).* *(2)'s builder functions replaced by M115.* **The prior centers are three module functions beside the step that uses them; the notebook computes them once in a cell and builds each step with its own small function; each step's coefficient count is read from its fitted transformer.** The user's review of V11 (2026-12-23): the wrapper's static methods, the feature counts taken by a full `transform`, and one nested `build_model` mixing the centers, both steps and the wrapper. (1) `compute_total_intercept_center(totals, exposure=None)` and `compute_log_exposure_center(exposure)` in `total.py`, `compute_cohort_intercept_centers(cohort_counts, reference_index)` in `probability.py`, the static methods' bodies unchanged, exported from the package; `model.py` loses the two static methods and nothing else. A static method that uses nothing of its class is a plain function (the user's choice, over "modeling logic under a class"). Reverses M102's and M106's static methods. (2) The notebook: one cell computes the centers from the 913 training rows and prints them; `build_total_model(neighborhood_level, exposure_setting)` and `build_probability_model(neighborhood_level)` build the steps; the settings loop builds the wrapper. The builders stay in the notebook until the training needs them in src (V11a, V14's workers). (3) `n_features=len(transformer.feature_names_)`: nobody types the count and no transform runs to count; `n_features` stays a constructor argument and `create_step_inputs` keeps its width check (M101). (4) The wrapper keeps the two fitted transformers and the column names. The fit is once on the training rows, outside the steps (its statistics are training values); the transform is once over the table, and V11a's batches slice the tensors (a neutral Fable 5.2 check: a 128-row batch transformed equals the slice of the whole table; 3.6 ms once against 2.3 ms per batch). Not chosen: the count from the plans without a fit (a second derivation of the columns beside sklearn's); the width read from X inside `forward` (works with prior draws, minibatch SVI and prediction on Pyro 1.9.1, but a one-column X then passes silently with posterior draws, the hole M101's check closes); builders in src now (the neutral check's pick, for V14's workers; no caller yet); the transformer inside a step (pandas on every SVI step); a tensors-only wrapper (six loose pieces in the notebook and every worker); one `prior_centers.py` module. | user, 2026-12-23, V11 |
| M109 | *`inputs` is the training dataset since M159.* *Refined by M118 (`loss_fn` in place of `model`) and M124 (`rng` in place of `random_state`).* **A fit is a function in src, `fit_svi(model, inputs, settings=DEFAULT_SVI_SETTINGS, *, random_state) -> SVIFit`, in `inference.py` beside `SVILightningModule`; `SVIFit(guide, negative_elbo_per_building, stopped_early)` is a NamedTuple.** As Pyro's Lightning example, whose only class is the LightningModule: the model, the guide, the loss and the `Trainer` are made in sequence and `trainer.fit` is called. The guide holds every trained number (each parameter is a `pyro.sample` site), so a class would keep nothing the guide does not; saving, if ever needed, is `torch.save(fit.guide.state_dict())` and `load_state_dict` into a fresh guide after one warm call (a neutral Fable 5.2 check: 3.5 KB for the total, "All keys matched", the same draws under the same seed); nothing is saved now (M29 refits). The guide pickles (72 KB), so a joblib worker can return it (V14). The user asked for the best practice, saying they prefer classes when the complexity or saving calls for one. Not chosen: an sklearn-style fitter class with `guide_`, `losses_` (V3's layer, M89); the trained LightningModule as the result (a Trainer-bound object held only to reach `.loss_fn.guide`). | user, 2026-12-23, V11a |
| M110 | *Replaced by M144: the tensors are made in the notebook first; its index check is kept.* **`create_step_inputs(step, X, y=None)` gives every `forward` argument but `n_buildings`**: the total `X`, `log_exposure` (moved in from the caller), and with y `totals` (y's row sums); the probability step `X` and with y `cohort_counts`; each `neighborhood_indices` with an effect. y's index must equal X's, or a `ValueError`: a y of the right length in another order (730 of 730 in a fold) would train silently, as Pyro raises only on a wrong length. `create_log_exposure` stays public (it is the total's piece). Partly reverses M106 (3)–(4) (the caller adding `log_exposure` and the targets). A neutral Fable 5.2 check gave the same pick. Not chosen: y with the exposure still the caller's; no y (each training caller's two lines, unchecked). | user, 2026-12-23, V11a |
| M111 | *Refined by M120: one dataloader path; the full batch's rows are shuffled, no longer in order.* **`SVISettings.batch_size: int \| None = None`; None, or any size at or above the training rows, is the full batch, every row in order, silently, bit for bit.** Pyro's own rule for `plate(size, subsample_size)` (`pyro/poutine/subsample_messenger.py:59`: at or above the size, `arange(size)`, no random draw), and torch's `DataLoader` gives one batch of all rows without a warning; only sklearn's MLP clips with a warning (checked in the installed sources at the user's ask). A smaller size: each epoch is still `steps_per_epoch` batches (`DataLoader(range(n), batch_size, sampler=RandomSampler(range(n), num_samples=steps_per_epoch × batch_size), collate_fn=` the rows of every tensor`)`), so M81's epochs keep their meaning; the training step always passes `n_buildings` = the training rows' count, which on the full batch gives the same loss as None (Fable checked: bit-equal, the same random state after); no validation step (M73). The docstring says the 0.001 threshold was chosen on the full batch: a neutral Fable check measured the 100-step epoch mean's SD at 0.0004 on the full batch and 0.0018 at 128 rows (a step 1.7–2.0 ms either way), so at 128 the halving and the stop may react to chance. The user wanted the setting configurable now. Not chosen: full batch only (Fable's pick); a warning above the rows (a fold of 730 rows would warn in every worker); raising above the rows. | user, 2026-12-23, V11a |
| M112 | *`max_steps` 20,000 since M129.* *Refined by M119: the two rates joined the record; and by M124: `rng`, optional, in place of the required `random_state`.* **The training settings are a frozen record, `SVISettings(max_steps=10_000, steps_per_epoch=100, patience=10, min_improvement=0.001, batch_size=None)` with `DEFAULT_SVI_SETTINGS`, passed as one argument as `TotalPriors` is; `random_state` is a required keyword apart.** They travel together from the notebook through the tuner and a joblib worker to the fit, and Optuna searches none of them (M67, M80, M81); `random_state` changes per fold and per step, as in `sample_draws`. Module constants in `inference.py`: Adam at 0.01, `ReduceLROnPlateau(factor=0.5, patience=patience // 2, threshold=min_improvement, threshold_mode="abs", min_lr=0.001)`, `AutoMultivariateNormal(init_loc_fn=init_to_mean, init_scale=0.1)` (decided at V2, M80, M83; the guide re-decided at V11b). The draw count left the fit (`sample_draws`' `n_draws`). Seeding `fork_rng` + `manual_seed`, M86 kept. Replaces M87 and re-decides M88 with M109. The user asked for the best practice of a record of settings; Fable's first pick was constants with `max_steps` only, its second the record. Not chosen: five keyword arguments; constants with `max_steps`. | user, 2026-12-23, V11a |
| M113 | *Replaced by M131: `Predictive(model, guide=guide)` on the composite.* *Drawn in batches since M130.* *Refined by M124: `rng` in place of `random_state`.* **`sample_draws(X, *, total_guide=None, probability_guide=None, n_draws=1_000, random_state)`; None means the priors.** `Predictive(step, guide=None)` is Pyro's prior path, so the guides pass straight through and the prior check is unchanged (the notebook rerun equals V11's output). A neutral Fable check: a guide trained on 913 rows draws for 7 new rows on both steps with a hierarchical effect. Not chosen: guides in the constructor (the class exists before the fit, since it makes the fit's tensors); waiting for V14. | user, 2026-12-23, V11a |
| M114 | *Replaced by M115: no builders.* **The notebook's builders move to src now, taking computed centers**: `build_neighborhood_effect(level, training_neighborhood_ids, effects_per_neighborhood=1)` in `neighborhood_effect.py` (None at "ignored", an unknown level raises), `build_total_model(n_features, intercept_prior_center, *, log_exposure_center=None, neighborhood_level, training_neighborhood_ids, priors=DEFAULT_TOTAL_PRIORS)` in `total.py`, `build_probability_model(n_features, intercept_prior_centers, reference_index, *, neighborhood_level, training_neighborhood_ids, priors=DEFAULT_PROBABILITY_PRIORS)` in `probability.py` (one effect per free cohort, `len(intercept_prior_centers)`); the ids are unread at "ignored". The notebook's settings loop picks the two centers from its exposure setting and calls them. Partly reverses M108 (2) ("the builders stay in the notebook until the training needs them in src"). Not chosen: waiting for V14 (a neutral Fable check's pick: the trials will vary the priors, so the signature may change); builders that take the training rows and compute the centers themselves. | user, 2026-12-23, V11a |
| M115 | **No builder functions: the caller builds the neighborhood effect and each step with their constructors.** The user's note after V11a was built (2026-12-23): "there is no reason to create a function; we can set it explicitly outside". `build_neighborhood_effect`, `build_total_model` and `build_probability_model` leave src with their tests, and the notebook's settings loop builds `NeighborhoodEffect` (or None at "ignored") and the two steps itself, with no function. Replaces M114 and M108 (2)'s notebook builders. | user, 2026-12-23, V11a |
| M116 | **From 2026-12-23 Opus 5.6 does the complex work (designs, probes' designs, verdicts) and every independent review; Fable 5.2 is no longer used**, in the prompts too. Opus 5.5 implements; Sonnet 5.5 does the mechanical work. Refines M4. | user, 2026-12-23 |
| M117 | *Refined after M119 and M120: 0 `steps_per_epoch` now raises, and a `learning_rate` of 0 (measured: nothing trains, `stopped_early=True`) joins a negative `patience` as a silent case; still no check.* **`SVISettings` does not check its values.** A check belongs where a bad value would pass silently: here a `batch_size` of 0 or less raises in torch, and 0 `steps_per_epoch`, 0 `max_steps` or a negative `min_improvement` gives `stopped_early=False`. Only a negative `patience` passes unseen (measured at −1 at the finish: 1,000 steps in place of 1,600, a loss of 1.374 in place of 1.338; after M124: 1,300 in place of 1,800, 1.352 in place of 1.338), and the values are written by hand, never searched (M112). To add if they ever come from a config file or a search. Not chosen: a `__post_init__` that rejects non-positive values. | user, 2026-12-23, V11a |
| M118 | *`inputs` is the training dataset since M159.* *M128's second guide class is removed by M135.* *Refined by M124: `rng` in place of `random_state`.* **The caller builds the guide and the loss and passes them as one object: `fit_svi(loss_fn, inputs, settings, *, random_state)`, `loss_fn = Trace_ELBO()(model, guide)`**, as in Pyro's Lightning example. The user asked how to pass a guide that is not `AutoMultivariateNormal`; V11b needs one too. An autoguide creates its parameters at its first call, inside the fit's seed, so the outer seed does not change the fit (checked). `Trace_ELBO` with any number of particles works in this form (`TraceEnum_ELBO` too, warning that nothing is enumerated); `RenyiELBO` and `TraceGraph_ELBO` raise (no `differentiable_loss`), and M64's warning on `TraceMeanField_ELBO` holds. The `Trainer` stays inside: one per fit, its early stopping watches the name our module logs. Not chosen: optional `guide=` and `loss=` arguments with today's defaults. | user, 2026-12-23, V11a |
| M119 | **`SVISettings` gains `learning_rate=0.01` and `min_learning_rate=0.001`**, in place of constants in `inference.py`: set per fit by the caller, not searched (M80). Not chosen: the learning rate alone; constants. | user, 2026-12-23, V11a |
| M120 | *Made from the caller's dataset since M159.* **One dataloader path: `DataLoader(StackDataset(**inputs), sampler=BatchSampler(RandomSampler(range(n), num_samples=steps_per_epoch × rows per batch), rows per batch), batch_size=None)`**, the full batch being a batch of all the rows. No repeated list, no `collate_fn`. Measured: batches of 5 of 20 rows gave the same results as before; the full batch sees each row once per step, in shuffled order, and ends at the same loss (1.338); about 0.4 ms more per full-batch step at 913 rows. Not chosen: two branches. | user, 2026-12-23, V11a |
| M121 | *Replaced by M122: no learning-rate history.* **`SVIFit` gains `learning_rates`, the rate each step used.** The analyses need the history per step (loss and rate), the reason the fit stopped, and the guide; the `Trainer` keeps only the last epoch's mean and is tied to the training data, so it is not returned. The user asked for the best practice and approved it with the plan. Not chosen: three fields; the trainer. | user, 2026-12-23, V11a |
| M122 | **`SVIFit` keeps no learning rates: the guide, the loss per step and `stopped_early`.** Nothing reads them; convergence is judged from the loss and the flag, and a rate per step helps only when the training settings themselves are adjusted. Replaces M121. Not chosen: keeping them. | user, 2026-12-23, V11a |
| M123 | *`max_steps` replaced by M129; the rest holds.* **`max_steps=10,000` and the `Trainer`'s settings stay.** Today's defaults on the 913 training buildings, one seed, measured before M124, so the same seed now stops elsewhere (`v11a_real_fits.out`): neighborhoods ignored stop at 3,500 steps (total) and 4,100 (probability), the hierarchical total at 6,900; the hierarchical probability step is cut at 10,000, still improving (4.600 at 7,000 steps, 4.574 at 10,000), which V11b's guide probe addresses. The maximum is a limit, not a target: more steps bring the guide nearer to the same posterior. The CPU: MPS has no float64, and in float32 one gradient of an NB2 density on 913 × 30 took 0.77 ms against the CPU's 0.16 in float64 (`v11a_cpu_mps.out`). Parallel work is one fit per process (joblib), not several processes in a fit. No Lightning logger: it would write files per fit; the notebook logs the final fits to MLflow. Not chosen: 5,000 (cuts both hierarchical fits); 20,000. | user, 2026-12-23, V11a |
| M124 | *Kept for `fit_svi`; replaced for the draws by M137.* **`fit_svi` and `sample_draws` take `rng: int \| np.random.Generator \| None = None`**, numpy's convention through `np.random.default_rng(rng)`, in place of a required `random_state`. Pyro's draws take no generator, so torch is seeded inside `fork_rng` (M86, kept) by a number drawn from `rng`; skipping the seed at None would not do, since `fork_rng` puts the state back and two fits in a row would be equal. A number repeats the result; one generator over several calls gives each its own numbers; None cannot be repeated; parallel tasks each get their own number or a child of `rng.spawn`. A seed gives other numbers than before this change. Not chosen: a required `random_state`. | user, 2026-12-23, V11a |
| M125 | **V11b is two sub-tasks: V11b.1 the guide, V11b.2 the recovery cases.** The recovery cases run with the chosen guide, and their pass rule needs the SD ratios V11b.1 measures. Not chosen: one sub-task with one review. | user, 2026-12-23, V11b.1 |
| M126 | **The guide probe compares three guides with A2's saved NUTS draws; no new NUTS run.** Full covariance (`AutoMultivariateNormal`), two blocks (`AutoGuideList`: a full covariance among the main parameters, an independent Normal per neighborhood effect), linked blocks (`AutoStructured`: the same, each effect's center moving linearly with the main parameters). Hierarchical level, 5 seeds each; a fit cut at 10,000 steps runs again up to 20,000 (the user's number; 30,000 proposed). A2's posterior is today's model: the total as it is, the probability step with high school as the reference (the log densities agree to about 3e-12, the plan review's inline check on 100 draws per step; over the draws the density's gradient averages 0 within 3.2 standard errors), so the probe uses high school there and repeats one seed with elementary. Not chosen: NUTS again with elementary (23 minutes with its chains in sequence at A2); ranking by the loss alone (it cannot say whether an SD is right). | user, 2026-12-23, V11b.1 |
| M127 | *With neighborhoods in the composite: one per step (M173).* *Its second option is gone with M135; the full covariance stays the default.* **Full covariance stays the default guide; linked blocks is a second option, a setting of a study, never searched by Optuna; two blocks is dropped.** Full covariance has the most accurate SDs (median over the main parameters 0.99 of NUTS's in the total, 0.98 in the probability step; linked 0.85 and 0.94; two blocks 0.68 and 0.93); linked blocks trains in about half the time. The guide is how a posterior is approximated, not part of the model, and the two guides' CRPS (2.380, 2.385) differ by about the SD between seeds (0.005), so a search would choose by chance. Refines M65, M67. Not chosen: the guide among a trial's choices; linked blocks trained longer first. | user, 2026-12-23, V11b.1 |
| M128 | *Removed by M135 (in git, `cbb8387`).* **`LinkedBlocksGuide(model, shared_parameter_names, init_scale=0.1)`, a subclass of Pyro's `AutoStructured` in `inference.py`**: it fills in the conditionals, the links and the start, and is used through its constructor like Pyro's guides (M115 holds: no builder). `shared_parameter_names`: the parameters shared by all buildings, so all but the neighborhood effects (named `main_sites` until the user's review). A missing or an extra name raises at the first call. Not chosen: the 10 lines in each caller (the tuner, the notebook, the recovery tests), where a forgotten link gives a weaker guide without an error. | user, 2026-12-23, V11b.1 |
| M129 | **`SVISettings.max_steps` is 20,000.** The full covariance on the probability step was cut at 10,000 in 5 of 5 seeds and stopped by itself at 10,500–12,300; a cut fit cannot win a study (M73). Replaces M123's 10,000. Not chosen: 15,000; 10,000. | user, 2026-12-23, V11b.1 |
| M130 | *Reversed by M135: no batches.* **`sample_draws` makes its draws 200 at a time** (`draw_in_batches` in `model.py`, one per step). Pyro's `Predictive` keeps every draw's record until its call ends: 1,000 draws of the 305 validation buildings with full covariance added 1.7 GB, in batches 0.6 GB. A seed gives other numbers than before when `n_draws` is above 200. Not chosen: later, with the tuning code. | user, 2026-12-23, V11b.1 |
| M131 | *Refined by M146: one class, no `sample_cohort_counts`; the probability step is the concentration step.* **The composite is a `PyroModule` whose one `forward` trains and predicts: it calls the total and the probability step and draws the cohort counts in torch; one guide, one fit.** `BayesianCompositeModel` holds the shared `forward`; each form adds only its last step, `sample_cohort_counts`. Predictions are `Predictive(model, guide=guide)`. Both steps have a site `coefficients`, which Pyro refuses in one trace, so each runs under `pyro.contrib.autoname.scope` (`total/…`, `probability/…`). The probability step returns ξ p_b. The composite's `forward` raises when a feature tensor's width is not its step's `n_features` (else one column spreads over every coefficient silently, M101). Reverses M51 and, in part, M63; replaces M98, M105, M113. Not chosen: two fits chained outside Pyro (until now). | user, 2026-12-27 |
| M132 | **The total is observed in training and drawn at prediction, by `obs=` on its site.** The user asked for the predicted total in training too, so that training is not more accurate than prediction. A Dirichlet-multinomial given another total than the counts' sum has probability 0; and P(total) × P(counts given the total) already learns the total's noise in its first factor and returns it by drawing (V11b.1's 95% intervals, with drawn totals: 0.959–0.966 of the validation counts). The expected shares never read the total. Not chosen: one NB2 per cohort around predicted total × share, whose draws do not sum to the total. | user, 2026-12-27 |
| M133 | *Refined by M146–M150: one class, a field chooses the form.* **Two forms, built and compared: hierarchical, `counts ~ DM(total, ξ p)`, and total times probability, `shares ~ Dirichlet(ξ p)`, `counts = total × shares`.** At a share of 0 the Dirichlet's log density is infinite (6% of the training buildings have a cohort without a child), so it trains on (count + 0.5) / (total + 1.5); 0.5 is a constructor argument. The constant matters (§10.3): 0.000001 moves the kindergarten share from 27% to 21%. The one childless training building is masked out of the Dirichlet. *Hierarchical* here names the total-then-cohorts form, not the neighborhood level of the same name. Not chosen: the hierarchical form alone (recommended: the best scores, no constant). | user, 2026-12-27 |
| M134 | *Built before the evidence, with the other components; its removal rule is W4b's (M166).* **One ξ first; ξ growing with the building's apartments is its own sub-task (W5), kept only if it improves the validation scores.** The user's idea: a share of 6 children is noisier than one of 85, which one ξ cannot say in the Dirichlet form. Growing with the children fits better given the true total, but with the total drawn no slope clearly beats one ξ (§10.3). Apartments are known at prediction and keep the two steps independent. | user (asked for the best practice), 2026-12-27 |
| M135 | **`draw_in_batches` and `LinkedBlocksGuide` go; neighborhoods return at W6.** `Predictive` keeps each draw's whole record, with the guide's covariance matrix in it: large with 150 neighborhoods, small without (1,000 draws of 913 rows add about 0.14 GB). At W6 the draws use Pyro's `parallel=True`, one record for all draws (about 0.3 GB with 495 parameters). `LinkedBlocksGuide` names one step's sites, so it cannot guide the composite. The user: simplify the model and the guide first, then add complexity. Reverses M130, M128. | user, 2026-12-27 |
| M136 | **`reference_index` stays required.** The prior centers are computed against the same reference, so a default in one place and another value in the other would give wrong centers without an error. The notebook sets it once. Keeps M60, M96. | user, with the plan, 2026-12-27 |
| M137 | **The caller seeds predictions with `torch.manual_seed`; `fit_svi` keeps `rng`.** Nothing of ours wraps `Predictive` any more, so nothing seeds it. Replaces M86 and M124 for the draws. | user, with the plan, 2026-12-27 |
| M138 | *Replaced by M144: no `inputs.py`; the notebook makes the tensors first.* **The tensors are made outside the model by `create_model_inputs(X, Y=None, …)` in `inputs.py`**, one dict for both forms, training and prediction. It keeps the check that Y's index equals X's (M110). The error for θ without an exposure column goes, since no object sees both; the docstring says it. Replaces `create_step_inputs` and `create_log_exposure`. | user, 2026-12-27 |
| M139 | *The order replaced by M143: the composite models are built first; the total is still the first run.* **The total runs alone first, from training to calibration, in its own notebook `notebooks/03c_bayesian_total_model.py` (T1–T5, §10.6), before the composite (W1).** The user wants to understand the process on the smaller model and see that it works; the total trains and predicts without the composite. The runs follow Models 1 and 2's: the same data, split, folds, seeds and count feature sets, a refit on the training part, MLflow logging, a bootstrap over neighborhoods. The composite's runs come later in `03b_bayesian_model.py`. | user, 2026-12-27 |
| M140 | **Three studies of 100 trials, one per exposure setting (on, off, on + θ); a trial draws the feature set and β's prior width (0.05–1, log).** The exposure is a run's setting, as in Models 1 and 2, no longer a trial's choice (refines M67 for the total). 24–28 s per trial, about 40 minutes per study. The other prior widths stay fixed: the 913 buildings decide those parameters. Exposure off is kept, though it should lose clearly. Not chosen: 30 trials (recommended: the prior width moves the score about as much as a seed does, M84); on and off only; one fit without tuning. | user, 2026-12-27 |
| M141 | *The comparison with Models 1 and 2 is T6 (M166).* **CRPS of the total is the studies' objective and picks the best run (M68); RMSE, MAE, WMAPE, bias and the Poisson deviance of the draws' mean, and the intervals' coverage and width, are recorded.** Models 1 and 2 were tuned on the composite's RMSE, so their total's scores are shown beside this one's, not ranked; the paired comparison comes at W4b. | user, with the plan, 2026-12-27 |
| M142 | *No correction is built unless T5's check asks for one (M179); how one would be made is M180.* **Calibration comes from the model first: checked after training, corrected only if a rule fixed in advance asks for it (§10.6).** δ (and ξ, σ later) is learned by the likelihood, which penalizes intervals too narrow and too wide. The check: the randomized PIT and the 50%, 80% and 95% coverage on out-of-fold draws, also by size group. Not chosen: a coverage penalty in the loss (the result is no longer a posterior); conformal intervals from the start (they need held-out data, and one correction per cohort breaks the cohorts' sum). | user, 2026-12-27 |
| M143 | *The order replaced by M151.* **The composite models are built before any run.** Order: W1, W2, W4a (code and tests), then the runs, T1–T5 (the total alone), W3 and W4b (the composites), then W5 and W6. W4 is split into its class (W4a) and the comparison (W4b). (*Replaced by M144:* W1 writes `create_total_inputs` too, so T1 is the notebook only.) The runs still start with the total alone, the smaller model, whose evaluation and calibration check the composites reuse. The cost: real data comes later, so W2 and W4a each test a short fit on a small table and predictions for new buildings. Replaces the order of M139 (T1–T5 before W1). | user, 2026-12-27 |
| M144 | *The composite's dataset is written in `src` at W7, before the notebook uses it (M166).* *What `fit_svi` receives: the dataset, M159; the total's function is in `total.py`, M160; the total's index check dropped by M155, its exposure checked by the caller's `ExposureTransformer`.* **A model's data is prepared outside the package, first in the notebook, as one prepares a dataloader for each model; the code moves into `src` once it has settled.** At W1's review the user rejected `inputs.py`. *When:* W2 makes the composite's tensors in `03b` for the prior check, and W3 adds the targets; T1 makes the total's in `03c`. *Into `src`:* the total's by T3, whose tuner prepares every fold, with a stop on where; the composite's after W3, by W4b. *What `fit_svi` receives*, a dictionary of tensors (as now) or a ready dataloader, is decided at T1, the first fit in the notebook; a dataloader would change `fit_svi` and the short-fit tests of W2 and W4a. *The code must keep:* the targets' index equal to X's (another order trains silently); an exposure column when θ is on; the exposure read through `ExposureTransformer`, which refuses 0 and NaN; float64 tensors. Replaces M138, and M143's `create_total_inputs`. | user; the timing and the kept checks with the plan, 2026-12-27 |
| M145 | *The figure is decided at W4b; the notebook's function is W7's in `src` (M166).* **In W2 the notebook makes the training tensors in one cell of plain lines; what the prior check's figure shows is decided at W6.** W2 prepares one table, the 913 training buildings, and its three settings differ only in the log exposure; W3 needs the same steps for the validation buildings and turns the lines into a function. The figure loses the two columns of the neighborhood settings and keeps its remaining one unchanged; the user postponed the choice. Open at W6: one column, one per setting, or tables only. Not chosen: a notebook function now. | user, 2026-12-27, W2 |
| M146 | **At W2's review: the step that returns ξ p_b is named "concentration", and the composite is one class, `BayesianCompositeModel`, whose `forward` ends with `return pyro.sample(...)`.** The step returns the Dirichlet's concentrations, not probabilities; those will come from the Dirichlet draw of W4a. Renamed: the module `concentration.py`, `BayesianCohortConcentrationModel`, `ConcentrationPriors`, `X_concentration`, the draws `concentration/…`. The base class with an unimplemented `sample_cohort_counts` served a second form that did not exist yet; W4a adds a field that chooses the last step, `if / elif / raise`. Decided at W4a: where the Dirichlet draw lives, in `forward` or in a module of its own that returns the probabilities. Not chosen: keeping "probability" (recommended: the coefficients move the shares); returning p and ξ apart; a base with two subclasses (`ABC` raises a metaclass conflict with `PyroModule`); the field already now, with one value. | user, 2026-12-27, W2 |
| M147 | **The Dirichlet draw is inside the composite's `forward`; the concentration step stays a module.** The concentration step holds the parameters and both forms use it. The draw has no parameter, one caller and about ten lines. It was first built as a module, `BayesianCohortProbabilityModel` (concentrations in, probabilities out), and removed at W4a's review, when the user asked whether it overcomplicated the code: a file, a test file and a passed-through argument for one `pyro.sample`. Not chosen: that module, always created or only for its form; a module from features to shares (repeats the plate); one class returning α or the shares by a setting. | user, 2026-12-27, W4a |
| M148 | **The field is `cohort_counts_form`: `"dirichlet_multinomial"` (the default) or `"total_times_probability"`.** Both values answer how the counts are made from the total. The default is the form with the better evidence so far (CRPS 3.918 against 3.928, within noise, §10.3) and leaves the callers unchanged. Not chosen: `"hierarchical"`, already a value of the neighborhood effect's `level`; no default. | user, 2026-12-27, W4a |
| M149 | **0.5 is added to every count before the shares are formed: the composite's argument `smoothing_pseudocount=0.5`, ignored by the first form, as `NeighborhoodEffect` ignores `fixed_effects_scale` at the hierarchical level.** The Jeffreys prior's constant, the best of the three measured on the kindergarten share, and better than 0.1 on the CRPS (0.000001 has no CRPS, §10.3); its weak spot is the coverage of buildings with at most 15 children (0.73). 1 was not measured: W4b may compare it. The constructor raises at 0 or below. The number added in additive (Laplace, Lidstone) smoothing is a pseudocount, hence the name; it was `added_count` until W4a's review. Not chosen: 0.1; 1; no default; the names `pseudocount` (recommended, shorter), `additive_smoothing`, and scikit-learn's `alpha` (α is the concentrations here). | user, 2026-12-27, W4a |
| M150 | **In training the site `cohort_counts` holds the real counts, in both forms.** The smoothed shares the new form trains on are at the site `probabilities`. The fit is the same either way: a deterministic site adds 0 to the log density. Not chosen: total × smoothed shares (0.4 / 2.5 / 1.1 for a building with 0 / 3 / 1). | user, 2026-12-27, W4a |
| M151 | *The order replaced by M166.* *The total's data preparation moved at T1 (M160); the composite's comes at W7 (M166).* **The order after W4a: T1, T2, W3, W4b, W5, W6, then T3, T4, T5.** The whole model is seen on real data, and its form and neighborhoods are settled, before the tuner is written and the 2-hour studies run, so the settings are chosen with the neighborhood effect in place. What moves with it: W4b compares the two forms at default settings and moves both steps' data preparation into `src` (with T3's stop on where), so T3 only uses it; the comparison with Models 1 and 2, which are tuned, moves from W4b to T5. §10.6 was written for the total without neighborhoods: T3 starts with a stop on what is tuned, the total alone or the composite, and on the guide's cost with neighborhoods. The cost: larger, slower fits in the studies, so T4's 2 hours will grow. Replaces M143's order. Not chosen: M143's order; tuning before the neighborhoods (recommended). | user, 2026-12-27, W4a |
| M152 | *Replaced by M157, as planned: a function after the written-out version.* **The total's first training is written out in the notebook, without `fit_svi`**: torch's `StackDataset` and `DataLoader`, the guide, the loss, `SVILightningModule`, `EarlyStopping`, `Trainer`, as in Pyro's Lightning example (`examples/svi_lightning.py`, 1.9.1), which has no dataset class of its own. The guide is made in the training cell: training changes it in place, so a guide from another cell would continue its old fit when only the training runs again. Whether a function replaces it is decided at T1's review. Not chosen: a dictionary passed to `fit_svi` from the start (recommended); a ready dataloader passed to it. | user, 2026-12-28, T1 |
| M153 | *The comparison is T6 (M166).* **Size groups: a row per (dataset, group), each dataset cut at its own quarters of the predicted total**, as notebook 04; a model column joins at T5. Between datasets compare WMAPE and coverage, since RMSE and widths grow with the buildings; between models all scores. Training's cuts give nearly the same validation scores (largest group's RMSE 17.2 against 16.9, on A2's draws of each building's mean). Not chosen: training's cuts; validation only. | user, 2026-12-28, T1 |
| M154 | **The figure of observed against predicted totals is on the real scale, in children**, the 95% interval a vertical bar. Not chosen: buildings ordered by prediction. | user, 2026-12-28, T1 |
| M155 | *In `total.py` since M160.* **The total's data: `create_total_children_dataset(age_group_dataset, feature_transformer)` returns a `StackDataset`** (X, log exposure, totals; the names `forward` takes), the transformer already fitted on training; in the notebook first (M144). No check that the rows of X, Y and the exposure are in the same order: they are cut from one table at the same positions (reopens M144's index check for this function). The names in the notebook are descriptive. Not chosen: dictionaries filled in a loop (T1's first round); a dataset class of ours; `TensorDataset` (tensors by position); the check kept. | user, 2026-12-28, T1 |
| M156 | *Training's dataloader is inside `fit_svi` since M157; prediction's stay in the notebook, until M164 removed them.* **The dataloaders are written out: training's gives 100 shuffled batches an epoch, prediction's one batch per dataset in the buildings' own order. A training batch is all the buildings by default, set by `SVISettings(batch_size=…)`.** Measured (`t1_batch_size.out`, 3 seeds each): 913, 256 and 128 rows add the same memory (11–12 MB); validation RMSE 10.90, 10.94, 11.07 (SD between seeds 0.03–0.09), CRPS 5.43, 5.44, 5.47; at 128 the epoch's loss varies by 0.0014 on average, above the stop rule's 0.001, and one fit of three stopped too soon, at 2,600 steps against 3,400 and 4,000. Not chosen: 256 (as good); 128. | user, 2026-12-28, T1 |
| M157 | *`fit_svi` takes the dataset itself since M159.* **The notebook's training is `fit_svi(loss_fn, train_dataset[:], svi_settings, rng=seed)`**: a `StackDataset`'s `[:]` is the dictionary of tensors `fit_svi` takes, so `src` does not change (settles M144's question). Written out first (M152), it gave the same fit bit for bit; about 45 lines became 5, and the 1,500 tuning fits in worker processes need the training in `src` anyway. The guide and the loss stay in the training cell. Not chosen: the training kept written out, the same code in two places; `fit_svi` taking a dataloader, which every caller would have to build. | user, 2026-12-28, T1 |
| M158 | **`fit_svi` stays a function, adjusted by `SVISettings`** (confirms M109). The user asked whether a class would make the early stop, the trainer and the rest adjustable: the record already sets the stop, the length, the rates and the batch size, and the caller builds the guide and the loss. A fit is one action with nothing to remember between calls. Fixed inside: the `Trainer`'s own options (no progress bar, logger or extra callbacks) and Adam; one is opened when a run first needs it. Not chosen: an optional argument passed on to the `Trainer`, which nothing uses yet; a class, `SVITrainer(settings).fit(…)`, the same settings in another place. | user, 2026-12-28, T1 |
| M159 | **`fit_svi(loss_fn, train_dataset, settings, *, rng)` takes the training dataset, a `StackDataset` of named tensors, and makes the loader from it** (`create_train_dataloader`, in `inference.py`, not exported). Pyro's Lightning example uses both: a slice of the dataset to create the guide's parameters, then a loader, which feeds `loss_fn` one batch a step. The caller passes only the dataset: the early stop counts epochs, and an ordinary loader with all 913 buildings in a batch has epochs of 1 step, so a fit would stop after about 10 flat steps in place of 1,000, without an error. Names: `module` → `training_plan` (M161), `n_rows` → `n_buildings`, `batches` → `train_dataloader`, `losses` → `negative_elbo_per_building`, `MONITOR` → `MONITORED_METRIC`. The same seed gives the same fit as before. Replaces the dictionary (M157). Not chosen: a loader from the caller; both. | user, 2026-12-28, T1 |
| M160 | *The composite's comes at W7 (M166).* **`create_total_children_dataset` is in `src`, in `total.py`**, beside `BayesianTotalModel`, whose `forward` arguments it must match: it has settled, and tuning needs it for every fold in worker processes. Earlier than M144 planned (T3, then W4b by M151); the composite's follows beside the composite, by W4b. Not chosen: `inference.py`, which trains any model; a new `dataset.py`; the notebook until the composite's is written. | user, 2026-12-28, T1 |
| M161 | **The `LightningModule` is `SVITrainingPlan`, its variable `training_plan`** (was `SVILightningModule`, `module`): Pyro's Lightning example calls it `training_plan`, and it holds the loss, the training step and the optimizer. Not chosen: `svi_lightning_model`, since "model" means the Bayesian model here; `svi_training_step`; `svi_trainer`, easily confused with Lightning's `Trainer`. | user, 2026-12-28, T1 |
| M162 | *Replaced by M164: one call.* **The notebook draws in two steps: `Predictive(guide, num_samples=1_000)()` gives the parameters' draws, and `Predictive(total_model, posterior_samples=parameter_draws)` a total per building for each**, batch by batch over an ordinary dataloader. Every batch and both datasets share the same parameter draws; the model gets only X and log_exposure, so no target has to be removed. The seed stays `torch.manual_seed`: Pyro's `sample` passes no generator, and torch's Normal and NegativeBinomial accept none. δ is called the overdispersion. Not chosen: one `Predictive(model, guide=…)` call that returns both. | user, 2026-12-28, T1 |
| M163 | *The figure replaced by M165; the separate tables stay.* **Point scores (on the mean of the draws) and distribution scores (on the draws) are separate tables, overall and by size group. The size-group tables stay by the predicted total (M153); a figure shows the mean bias with the groups by the predicted and by the true total**, each beside the bias an exactly right model would show (each draw takes the place of the true totals; mean and 95% range). Grouped by the true total even a right model is off: +4.0 in validation's smallest quarter, −6.7 in its largest. Not chosen: by the true total alone; by apartments, since buildings with the same number differ by type. | user, 2026-12-28, T1 |
| M164 | **One call a dataset draws the parameters and the totals: `Predictive(total_model, guide=guide, num_samples=1_000)(X=…, log_exposure=…)`**, Pyro's standard use, on all the dataset's buildings at once (about 0.6 s, no added memory at 913 buildings); the notebook then separates `"total"` from the parameters. The helper function and the prediction dataloaders go. Training and validation have different parameter draws, which only moves the scores by chance (validation RMSE 10.91 against 10.93, CRPS 5.43 in both). Pyro gives each parameter a buildings dimension of size 1, removed by `squeeze(1)`. Replaces M162, whose reason was one set of parameter draws for both. | user, 2026-12-28, T1 |
| M165 | **A ridge plot takes the bias figure's place: a row per size group (by the predicted total), the buildings' true totals against all their drawn totals, a mark at each mean, training left and validation right.** The bias by the true total was hard to read, since even a right model is off there. All the draws, not each building's mean, which leaves out chance and looks too narrow (validation's second group: SD 8.7 true, 7.7 drawn, 2.4 for the means). Both curves are smoothed by the same number of children. The bias stays a column of the size table; the chance range is no longer shown. Not chosen: the bias by the predicted total kept beside it; the ridge plot of the means. | user, 2026-12-28, T1 |
| M166 | *W8 builds nothing (M179).* **Every component first, then the flow. The order after T1: T2, W5, W6, W7, W8 (components in `src`, with tests), then W3, W3b, W4b, T3, T4, T5, T6 (the flow, in notebook 03b, one step a task: training, calibration, the versions compared, tuning, evaluation, the comparison with Models 1 and 2).** The user prefers whole implementations before the notebook and its checks. The composite's dataset function (W7) comes after the size option and neighborhoods, so it is written once, for every input `forward` takes. The versions (two forms, the size option, neighborhoods) are compared at default settings before the tuning, so only one or two are tuned. The cost: the size option is built before a comparison supports it, and problems of real data show later; each component keeps a short test fit. Replaces M151's order. Not chosen: the tuning code among the components, since the comparison decides what it tunes; all the versions tuned and compared only at the end. | user, 2026-12-28 |
| M167 | *Reversed by M179.* **The calibration correction is built with the components (W8), before it is known to be needed.** Its use is unchanged: only if §10.6's rule asks for it and no cause is found in the model (T5). It may stay unused: at default priors the PIT coverage was 50.1 / 79.0 / 95.3%. Not chosen: built only if the check fails (recommended). | user, 2026-12-28 |
| M168 | **The calibration figure is the PIT histogram (10 bars) and, below it, the cumulative curve minus the expected share; training left, validation right.** The histogram is easy to read, but its look depends on the number of bars; the curve needs none and has one band for all of it (the plot as in Säilynoja, Bürkner and Vehtari, 2022; the band is M170's). Overall only: with 76 buildings a bar expects 8 and chance gives 3 to 13. Not chosen: either one alone; histograms by size group. | user, 2026-12-29, T2 |
| M169 | **The calibration table holds the 50, 80 and 95% coverage read from the PIT, and the mean PIT, each with its chance range, for all buildings and by size group.** Coverage shows a wrong width, the mean PIT a shift, which coverage can miss. The interval (Winkler) score, quantile loss and WIS compare models and have no target value, so they do not say whether one model is calibrated; CRPS, in section 3, covers the comparison. Not chosen: coverage only; the interval score added. | user, 2026-12-29, T2 |
| M170 | **The range chance gives a right model comes from scipy's distributions**: binomial for coverage and the bars, Kolmogorov-Smirnov for the curve; 0.5 ± 1.96 / √(12n) for the mean PIT. They treat the buildings as independent and leave out the fit's own error; buildings of one neighborhood err together, so the mean PIT's range is somewhat too narrow (standard error over neighborhoods 0.019 on validation against 0.017, 0.014 on training against 0.010; coverage's hardly changes). T5's rule bootstraps over neighborhoods. Not chosen: ArviZ (its 1.4 test gives a p-value, not a range, and is a new dependency); simulation from the model's draws (more code). | user, 2026-12-29, T2 |
| M171 | **At W5: the concentration step's size slope follows the total's θ, and "no exposure" is `None`, as in Models 1 and 2.** (1) The slope is on when the step is given its center: `BayesianCohortConcentrationModel(..., log_exposure_center=None)`, the training rows' mean of log A_b (`compute_log_exposure_center`, 3.571); its prior width is `ConcentrationPriors.size_coefficient_width` (0.5); its site is `size_coefficient`, `concentration/size_coefficient` in the composite (the scope names the step). `log ξ_b = log ξ + slope (log A_b − center)`, `α_b = ξ_b p_b`; the expected shares do not change (M134). (2) `log_exposure: torch.Tensor | None = None` in the total's, the concentration step's and the composite's `forward`, as Models 1 and 2 take `exposure=None` (`modeling/base.py`). Without an exposure the total sets log A_b to 0 (every building 1 apartment), so its formula is unchanged; a step with a size term (θ or the slope) raises a `ValueError` when it is None: the one input check in the steps, an exception to M101 (the user: "raise when necessary"; Python would stop at `None − 3.571` too, without saying what to pass). A dataset without an exposure has no `log_exposure` tensor, so `fit_svi` and `Predictive` pass nothing. Zeros still give the same as None; notebook 03b's "no exposure" setting passes zeros until W3. An all-zero exposure with a size term still trades off with the intercept or log ξ silently: W7's dataset function guards it. Not chosen: `log_exposure` required in every step (recommended; the total's signature until now); no check, the TypeError; other names for the slope. | user, 2026-12-29, W5 |
| M172 | **At W5's review: what ξ depends on is tested later, at W3b and W4b, with the neighborhood effects in place; W5's size slope is kept as built.** The user asked when ξ should be large or small and whether apartments are the right proxy. ξ sets the floor of a building's share spread, the part no number of children averages away (at ξ = 160 the kindergarten share's SD is 11.6 points at 16 children, 6.0 at 85, 3.5 at the limit). In the counts form the number of children is already in the formula; the floor follows a building's history more than its size. An observable probe by moments (`w5d_dispersion_probe.out`, out-of-fold shares, 90% intervals over neighborhoods) found ξ about 166 overall; not rising with size (ρ = 1/(1+ξ) flat or slightly rising with the children, so siblings clustering in households is not the cause; a slope would come out negative); the clearest difference by project type, new area 100 (79–138) against urban renewal 415 (196–∞); the 5–6-room share's halves overlap. New-area buildings are larger, and part of the spread is between neighborhoods, which the probe cannot remove and W6 adds to the concentration step. The gain is modest (85 children: SD 6.5 points new area, 5.3 urban renewal, 5.9 one ξ), so it would show in calibration by type and size, not in average CRPS. Hence: W3b and W4b add the cohort counts' calibration by project type beside size; a project-type term in log ξ (`log ξ_b = log ξ + z_bᵀη`) is built only if new-area buildings come out miscalibrated. Two independent Opus 5.6 checks agreed (the explanation; the probe's script before its one run). Not chosen: a precision part with chosen columns now; project type only, now; the slope removed. | user, 2026-12-29, W5 |
| M173 | **With neighborhood effects the guide is one full covariance per step: a Pyro `AutoGuideList` of two `AutoMultivariateNormal`, one over the `total/…` parameters, one over the `concentration/…` ones; the caller builds it (M118), and the composite's docstring shows how.** With the total observed no parameter is in both likelihoods (M7), so the exact posterior has no correlation between the steps: leaving it out loses nothing. Each block is the guide V11b.1 measured against NUTS (SDs 0.99 and 0.98 of NUTS's; σ's 0.67–0.80). Measured on the whole model (`w6_guides.out`, 913 buildings, 150 neighborhoods, 494 parameters, 300 steps): 68,806 trained numbers and 9.3 ms a step, against 122,759 and 10.9 for one full covariance, 11,856 and 7.3 for the low rank, 1,934 and 6.6 with independent neighborhood effects; memory separates none of them (0.57 GB at most). A whole fit is about 100–115 s, from V11b.1's steps to stop. The rule for more components: one block per group of parameters that meet in the same likelihood; a parameter two components share puts both in one block. Every parameter is shared by the buildings, so the batch size does not change the guide's size, only the noise of a step. Not compared: converged fits of the composite with different guides (offered; the user decided without). Not chosen: one full covariance (about 54,000 links whose true value is 0); low rank (never compared with NUTS); independent effects (the total's SDs 0.68 of NUTS's). | user, 2026-12-29, W6 |
| M174 | *Refined by M176: the composite compares the two effects' J, since no effect holds ids.* **Two input errors for neighborhoods.** The composite's constructor raises when both steps' effects were built from different ids, or the same in another order: one `neighborhood_indices` serves both, and a building would read another neighborhood's effect silently. `NeighborhoodEffect.forward` raises when the indices are None, as a step with a size term does without an exposure (M171); before, Python stopped with `'<' not supported between instances of 'NoneType' and 'int'`. Not chosen: the docstring alone; Python's own error. | user, 2026-12-29, W6 |
| M175 | **Under `"drawn"` each step picks its own donor for an unseen neighborhood; within the concentration step the cohorts share one (M104).** The model has the total's effect and the shares' effects independent, so nothing it knows is lost; the cohorts' two effects are log-odds against the same reference, so theirs stay together. It concerns 1–4 of about 183 buildings a fold, none in validation or test. Not chosen: one donor for both steps (the composite would draw it and pass it to both). | user, 2026-12-29, W6 |
| M176 | **The neighborhood indices come from a fitted `NeighborhoodIndexTransformer`, outside the effect, as the features come from a fitted feature transformer; `NeighborhoodEffect(n_neighborhoods, …)` takes J alone.** At W7's stop the user asked for the dataset built before the model, with flags for the variations; with the map inside the effect (M100) a validation dataset needed a model part, read only for its map. The class, in `neighborhood_effect.py` beside the effect whose unseen rules its index format serves (`preprocessing.py` promises it learns nothing from the data): `fit(neighborhood_ids, y=None)` stores `seen_neighborhood_ids_` (`pd.Index(ids).unique()`) and `n_neighborhoods_`; `transform(ids)` gives int64 indices, 0 … J − 1 seen, J, J + 1, … one per distinct unseen neighborhood, a Series' index dropped; the body is M100's map, unchanged. `TransformerMixin` and `BaseEstimator`, as `ExposureTransformer`: `fit_transform`, and `clone` for the tuning folds; `transform` before `fit` raises `NotFittedError`. The effect raises below J = 1. M174's first check (other ids, or the same in another order) cannot happen any more, since no effect holds ids and one index vector serves both steps; the composite raises instead when the two effects have different J (the smaller would read the other's last neighborhoods as unseen, silently under `"zero"` and `"drawn"`). An independent Opus 5.6 check, asked neutrally, recommended it; the user made it its own sub-task (W6b) before W7. Refines M100 and M174. Not chosen: the effect built first and passed to the dataset function; the training ids passed and the map made inside the function (another fold's ids would point to other neighborhoods silently); sklearn's `OrdinalEncoder` (one code for every unseen id); the class in `preprocessing.py` or `feature_engineering/transforms.py`. | user, 2026-12-29, W6b |
| M177 | **W7's stop: the composite's dataset function makes no checks of its own, guards no all-zero exposure, always holds the cohort counts, and is built before the model, from flags.** (1) Checks: the rows of X, Y, the exposure and the ids are cut from one table at the same positions (as M155); `ExposureTransformer` refuses 0 and NaN; the steps raise on a missing exposure (M171) or missing indices (M174); `torch.tensor` of float data is float64; the tests pin each. (2) No guard on the exposure's spread: zeros standing for "no exposure" (M171's worry, a constant −3.571 that trades off with the intercept or log ξ) cannot come from the function, which then has no `log_exposure`; a training set of one size gives log A_b − center = 0 on every row, so the slope keeps its prior; and one size is right at prediction (one new building); the concentration step's docstring says so (closes M171's open guard). (3) For prediction the caller pops the counts: `inputs = dataset[:]; observed_counts = inputs.pop("cohort_counts")`, then `Predictive(...)(**inputs)`, as 03c picks the total's inputs by name. (4) `use_exposure` is a flag; the neighborhoods come from the fitted `NeighborhoodIndexTransformer`, or None (M176). Not chosen: an index check (the total's function would differ); a guard on a log exposure without spread (it would refuse predicting one building); a keyword leaving the counts out; the model passed to the function. | user, 2026-12-29, W7 |
| M178 | **W7's names: `create_cohort_counts_dataset(age_group_dataset, total_feature_transformer, concentration_feature_transformer, *, use_exposure=True, neighborhood_index_transformer=None)`.** Named for its target, as `create_total_children_dataset`, and as the site `cohort_counts`. `use_exposure` defaults to True: the default model has the exposure (the total's offset and θ), and only the "no exposure" version writes `use_exposure=False`. The transformer arguments name their step and their class. Not chosen: `create_composite_dataset` (named for the model, against the total's pattern); a required `use_exposure`; shorter names (`total_features` reads like the data). | user, 2026-12-29, W7 |
| M179 | **At W8: the calibration correction is not built now; it is written at T5, only if the rule asks for one and no cause is found in the model.** Reverses M167. The user asked whether a correction is needed, for the best options, and not to overcomplicate. Measured (`w8_calibration.out`): out-of-fold draws of the 913 training buildings, 5 fits of the simplest composite (Dirichlet-multinomial, no size terms, no neighborhoods) at default priors. The total's PIT coverage is 49.9 / 78.5 / 95.3% and its mean PIT 0.497: §10.6's rule leaves it. The cohorts, never checked before: kindergarten 49.0 / 80.0 / 94.9%, elementary 51.9 / 81.5 / 95.6%, high school 49.5 / 79.7 / 95.6%, mean PIT 0.494–0.506, every nominal value inside its interval over neighborhoods. Correcting these draws anyway makes the total's CRPS slightly worse (5.775 → 5.786; the change is 0.012, standard error 0.004–0.006 by map). Still open: the split alone, given each building's true total, where elementary's intervals look slightly wide (52.8 / 82.7 / 97.1%), without an interval over neighborhoods (W3b). It says nothing yet about the tuned model or the other versions: T5 applies the rule again. Not chosen: a small function in `src` now, unused on today's numbers. | user, 2026-12-29, W8 |
| M180 | **How a correction would be made at T5, if one is needed: the model first; then the total by a map of its quantile levels, the split by one factor on α.** The user asked why not both the total and the split: both, each with its own tool. (1) A cause in the model is looked for first, by cohort, size and project type. A wrong share, or an error in one group, is fixed there: with kindergarten's odds made 1.3 times too high (its share about 1.2 times), the map and the factor leave its mean PIT at 0.39 (0.387 → 0.392), and with only the largest quarter too narrow, one map takes that quarter's 80% coverage from 58% to 66% and the other buildings' from 78% to 84%. (2) The total: a draw at level u of its building's draws becomes the draw at level Q(u), Q the quantile function of the out-of-fold PIT values (`np.quantile(pit, levels)`, a draw's level being (its rank − ½) / the number of draws; then each draw takes the draw at its new rank, ties ranked at random). If 10% of the real totals fall below the draws' 2% point, that point becomes the new 10% point. A corrected draw cannot go beyond the building's lowest or highest draw. (3) The split: one factor c on α, the same for every building, learned by likelihood on the out-of-fold buildings. It repairs a split that is too sure or too unsure (α / 8: c ≈ 8, the cohorts' 80% coverage 86–89% → 79–82%), never a wrong share. Today c = 1.06, the grid point next to 1 (steps of 12%): no change. A split 8 times too sure (α × 8) moves the cohorts' coverage by about 1 point only, so that repair is weakly tested. One c for all cohorts cannot fix one cohort alone. Tried on the Dirichlet-multinomial form only. (4) Each corrected total is split again with the model's own draws: `Predictive(model, posterior_samples=…)` on the earlier draws, `total/total` replaced and `cohort_counts` left out; the cohorts then sum to the corrected total exactly (checked), in the other form up to rounding. With a factor, `DirichletMultinomial(c * alpha, totals).sample()`; `alpha` is no recorded site: `w8_methods.py` gets it by conditioning `concentration_model` on the draws. With neighborhoods, `parallel=True`. (5) What the rule is read on: the total, for the map; each cohort given the true totals, for the factor. More readings mean more false alarms, so a flag first starts the search in the model. On the split it may already flag elementary, 2–3 points too wide at each level, which c cannot fix (kindergarten and high school are at 79%): W3b reads it with intervals. Learned out-of-fold, judged on the 305 validation buildings. The map: a Beta curve, a normal curve and the observed levels tied out-of-fold on totals made too narrow, too wide and too high (CRPS within 0.005); with only the upper half too short the observed levels had the best CRPS (5.789, against 5.871 and 5.864) and mean PIT (0.500, against 0.476 and 0.483). That is one case and no standard error between the maps was computed, so the main reason is simplicity: no assumed curve. Against it: on the 305 validation buildings, with nothing spoiled, its 95% coverage falls from 94.6 to 93.0% (Beta 94.8%); its CRPS there is 5.462 against 5.471. (1), (3) and the comparison with a map per cohort were measured with the Beta map; for the largest quarter all three maps did the same. Not chosen: a map per cohort (it repairs the cohorts, a wrong share too, 0.387 → 0.492, but can spoil a good total: 80% coverage 79% → 70% with α / 8); the Beta curve (recommended first; a little less noise when nothing is wrong: 80% coverage moves by 1.1 points by chance, against 1.3); conformal intervals (they give intervals, not draws that sum; not measured). Numbers: `w8_methods.out`, the noise in `w8_calibration.out`. | user, with the plan, 2026-12-29, W8 |

## 2. Probes

Scripts and outputs in `.mlflow-check/model3/`; each was checked by an independent reviewer and run
once.

- **P1, timing and determinism** (`p1_nuts.py` → `p1.out`). NUTS on the 913 training buildings
  for the NB2 total and the DM split, each with and without a neighborhood intercept, in three
  contexts with one seed: a plain process, after a LightGBM fit, and in 5 parallel joblib workers.
- **P2, the neighborhood share of the errors** (`p2_neighborhood_share.py` → `p2.out`).
  Observable data only: the intraclass correlation of Model 2's residuals by neighborhood, the
  total and the split apart, and the validation RMSE a neighborhood ratio learned on training
  would gain.

The probes' models are stand-ins: P1's is about 60 lines of plain Pyro with placeholder priors,
P2 uses two existing Model 2 runs. Neither is Model 3's code.

### 2.1 P1: one fit takes minutes, and the same seed gives the same draws everywhere

In §2, "fixed effects" means neighborhoods ignored (features only). From M9 on, "fixed
effects" is the neighborhood level with a free adjustment per neighborhood.

2 chains in sequence, 500 warmup + 500 draws each, float64, one torch thread. Features: the
total's `count__log_excess_household`, the split's `probability__room_share_x_daycare`.

| Model | Parameters | Warmup, s per chain | Sampling, s per chain | Both chains, s | Both chains under 6 parallel processes, s | R-hat | Smallest effective sample size | Divergences |
|---|---|---|---|---|---|---|---|---|
| total, fixed effects | 12 | 7.5 | 5.9 | 27 | 33 | 1.004 | 656 | 0 |
| total + neighborhood intercept | 163 | 85.3 | 17.7 | 206 | 222 | 1.007 | 413 | 0 |
| split, fixed effects | 29 | 24.4 | 21.2 | 91 | 106 | 1.003 | 609 | 0 |
| split + neighborhood intercepts | 331 | 148.7 | 26.8 | 351 | 405 | 1.004 | 454 | 0 |

- **Determinism holds.** The draws of all four models are equal bit for bit across the plain
  process, a process that fitted LightGBM first, and 5 parallel joblib workers (24 comparisons,
  largest difference 0). Each chain was seeded with `pyro.set_rng_seed(seed + chain)`. joblib's
  workers already start with one torch thread; a plain process starts with 6 and was pinned to 1.
  Not tested: torch left at 6 threads, and a marimo kernel itself.
- **All four converge** at this length (R-hat from 2 chains is indicative only).
- **The neighborhood effect's cost is mostly warmup**: 85 of the total's 103 seconds per chain.
- **torch's own `NegativeBinomial.log_prob` works** on torch 2.14: it ran under NUTS and agrees
  with the hand-written log mass to 1.4e-13 (gradient 3.6e-14). The old stack's hand-written
  factor is no longer needed.
- **What tuning can afford.** A model with a neighborhood intercept on the total and a fixed
  split takes about 5 minutes per fit (206 + 91 s; the two halves could run in parallel). A short
  list of variants fitted once each takes minutes. One 5-fold CV of one variant takes about 5.5
  minutes with the folds in parallel. An Optuna study as Models 1 and 2 run it (100 trials × 5
  folds) would take about 9 hours per study.

### 2.2 P2: the total has a neighborhood effect, the split does not

Observable data only. Two Model 2 runs were rebuilt from the store, and both reproduce their logged
validation composite RMSE exactly: the best run (LightGBM total, 4.912521) and the best run with a
linear total (Poisson GLM, 4.926427). Intervals are 95%, over resampled neighborhoods.

**The share of the residual variance common to a neighborhood** (intraclass correlation of the
Pearson residuals; training buildings predicted out of fold, n = 913):

| Residual | Linear total | LightGBM total |
|---|---|---|
| kindergarten's share of the building's children | −0.02 [−0.05, 0.03], p = 0.77 | −0.01 [−0.05, 0.03], p = 0.71 |
| elementary's share | 0.00 [−0.04, 0.05], p = 0.47 | 0.00 [−0.04, 0.05], p = 0.47 |
| high school's share | −0.02 [−0.06, 0.03], p = 0.78 | −0.01 [−0.05, 0.03], p = 0.72 |
| the total | 0.19 [0.12, 0.25], p = 0.0005 | 0.08 [0.02, 0.13], p = 0.0005 |

The p-values are from 2,000 permutations of the neighborhood labels. On validation (n = 305, about
2 buildings per neighborhood) the total's value is 0.19 [0.05, 0.32] for the linear total and
0.11 [−0.03, 0.23] for LightGBM; the split's values hold 0.

**What a neighborhood intercept could gain** (validation RMSE; each neighborhood's ratio of true to
predicted children, shrunk toward 1 by its credibility, learned from training out-of-fold errors
only and applied as one ratio on the total):

| | Linear total: model | with ratios | change | LightGBM total: model | with ratios | change |
|---|---|---|---|---|---|---|
| kindergarten | 4.647 | 4.653 | +0.006 [−0.261, 0.256] | 4.576 | 4.593 | +0.017 [−0.053, 0.082] |
| elementary | 4.815 | 4.805 | −0.010 [−0.171, 0.182] | 4.836 | 4.833 | −0.003 [−0.066, 0.063] |
| high school | 5.294 | 4.985 | −0.309 [−0.558, −0.102] | 5.298 | 5.205 | −0.093 [−0.181, −0.012] |
| composite | 4.926 | 4.816 | −0.110 [−0.213, 0.003] | 4.913 | 4.884 | −0.029 [−0.066, 0.008] |
| total | 10.760 | 10.310 | −0.451 [−0.890, −0.013] | 10.625 | 10.508 | −0.117 [−0.264, 0.021] |

- **A neighborhood intercept belongs on the total, not on the split logits.** The split's errors
  show no neighborhood share in either model, on either part.
- **The effect's size:** a multiplicative spread of about 12% between neighborhoods for the linear
  total (6% for LightGBM), with a mean credibility of 0.47 at about 6 training buildings per
  neighborhood.
- **LightGBM already absorbs about half of it**, through the covariates that are constant within a
  neighborhood. So a linear Bayesian total has more to gain from a random intercept than Model 2.
- **The gain is plausible, not certain.** 4.816 is below Model 2's 4.913 and below the
  features-only reference 4.879, but the composite's interval touches 0, and the gain sits almost
  wholly in high school. The stand-in is conservative (the fixed effects are not re-estimated),
  and it read validation once.
- **Ratios per cohort instead of one on the total gain about the same** (composite −0.105
  [−0.212, −0.008] for the linear total), so nothing here asks for cohort-specific effects.
- **Unseen neighborhoods:** none in validation or test (0 of 133 and 0 of 131 neighborhoods), and
  1–2 per CV fold (1–4 of about 183 buildings). The model still needs a rule for them. Training
  buildings per neighborhood: min 1, median 6, max 13.

### 2.3 What the probes mean for the rounds

| Round | What the probes say |
|---|---|
| 1, structure | A ladder (M3): fixed-effects total × split first; then the neighborhood intercept on the total, the one addition with evidence. Neighborhood intercepts on the split have none and cost the most time. |
| 4, inference | One thread, float64, chains in sequence, one seed per chain: reproducible to the bit. 500 + 500 converges for all four models. |
| 5, tuning | Optuna × CV × NUTS costs about 9 hours per study; a short list of variants costs minutes. |
| 8, notebooks | 04's bit-for-bit rebuild check can hold for Model 3. |
| 10, old stack | The hand-written NB2 factor is not needed. |

## 3. The model and its variations

Building $b$ is in neighborhood $j[b]$ and has $A_b$ apartments. $C_{b,k}$ is its count in cohort
$k$, $C_b = \sum_k C_{b,k}$ its total. $x_b$ are the total's features, $w_b$ the split's.

**The total: how many children.**

$$
\log\mu_b = \log A_b + \beta_0 + x_b^\top\beta + u_{j[b]},
\qquad
C_b \sim \mathrm{NB2}(\mu_b, \delta),
\qquad
\mathrm{Var}(C_b) = \mu_b\,(1 + \delta\mu_b)
$$

- $\log A_b$, the exposure: twice the apartments, twice the expected children.
- $\beta_0 + x_b^\top\beta$: the log of children per apartment, from the features.
- $u_j$, the neighborhood's adjustment, at one of three levels (M9, M11, M12): ignored, $u_j = 0$;
  fixed effects, $u_j \sim \mathcal N(0, s^2)$ with $s = 1$; hierarchical,
  $u_j \sim \mathcal N(0, \sigma_u^2)$ with $\sigma_u$ learned, which pulls small neighborhoods
  toward 0.
- $\delta$: what a whole building shares beyond counting noise (about 0.058 by moments).
- The size coefficient (M8):
  $\log\mu_b = \log A_b + \theta\,(\log A_b - \overline{\log A}) + \beta_0 + x_b^\top\beta + u_{j[b]}$.
  The size's full coefficient is $1 + \theta$; the exposure alone is $\theta = 0$. Centering keeps
  $\beta_0$'s meaning (the rate at an average building).

**The split: which cohorts.**

$$
G_{b,k} = \gamma_{0,k} + w_b^\top\gamma_k + v_{j[b],k}\ \ (k = \mathrm{kg}, \mathrm{hs}),
\qquad
G_{b,\mathrm{el}} = 0,
\qquad
p_{b,k} = \frac{e^{G_{b,k}}}{\sum_l e^{G_{b,l}}}
$$

$$
(C_{b,\mathrm{kg}},\ C_{b,\mathrm{el}},\ C_{b,\mathrm{hs}}) \mid C_b \sim \mathrm{DM}(C_b,\ \xi\,\mathbf p_b),
\qquad
\mathrm{Var}(C_{b,k} \mid C_b) = C_b\,p_{b,k}(1 - p_{b,k})\,\frac{C_b + \xi}{1 + \xi}
$$

- $G_{b,k}$: one score per cohort; elementary is the reference, since only differences matter (M60: the largest cohort and the middle of the lifecycle; high school until C9).
- $v_{j,k}$: the neighborhood's adjustment of the shares, the same three levels as $u_j$.
- $\xi$: how closely a building follows its expected shares; a large $\xi$ is a plain multinomial.
- The size slope (M134, M171, W5): $\log\xi_b = \log\xi + \lambda\,(\log A_b - \overline{\log A})$ and
  $\alpha_b = \xi_b\,\mathbf p_b$: how closely a building follows its shares may change with its size; the
  expected shares $\mathbf p_b$ do not. $\lambda = 0$ is one $\xi$ for all; the center is θ's.

**Both halves.**
$P(\text{counts}_b) = \mathrm{NB2}(C_b;\ \beta, u, \delta) \times \mathrm{DM}(\text{counts}_b \mid C_b;\ \gamma, v, \xi)$.
No parameter is in both factors (M7).

**Prediction.** $\hat C_{b,k} = \mathbb E[\mu_b]\,\mathbb E[p_{b,k}]$ over the posterior draws. A new
neighborhood under the hierarchical total: $\mathbb E[e^{u}] = e^{\sigma_u^2/2}$ (M15).

**Priors (M16, M17), confirmed by the user at A1 (2026-12-12).** Three rows changed after the
prior predictive check (§6, A1); "5%–95%" is the prior's own range.

| Parameter | Prior | Source |
|---|---|---|
| $\beta_0$ | $\mathcal N(\log(\sum_b C_b / \sum_b A_b),\ 0.5^2)$; −0.17 on training | training: 0.84 children per apartment. Width changed from 1: a citywide rate of 0.37–1.9 (5%–95%) is what real cities show, and still about 30 times wider than the data will pin down |
| $\gamma_{0,k}$ | $\mathcal N(\log(n_k / n_{\mathrm{el}}),\ 0.5^2)$; −0.34 (kg), −0.11 (hs) | training: the children's shares 27.3 / 38.3 / 34.4%. Width changed from 1: a kindergarten share of 0.13–0.48 (0.14–0.46 against elementary, M60) |
| $\beta$, $\gamma_k$ | $\mathcal N(0, 0.25^2)$ | weak. Width changed from 0.5: with 10 and 13 features the joint spread between buildings is 0.56 and 0.77 on the log scale, against an observed spread of about 0.65 |
| $\theta$ | $\mathcal N(0, 0.5^2)$ | weak, centered on "proportional to size" |
| $\delta$ | $\log(1/\delta) \sim \mathcal N(3, 1.5^2)$ | center changed from 2 to the training value by moments (0.058; $e^{-3} = 0.05$), the width left weak: 0.004–0.5 |
| $\xi$ | $\log\xi \sim \mathcal N(3, 1.5^2)$ | weak; P1 ran with it; no training measurement to center it on |
| $\lambda$ (W5) | $\mathcal N(0, 0.5^2)$ | weak, centered on one $\xi$ for every size: doubling the apartments multiplies $\xi$ by 0.57–1.77 (5%–95%) |
| $\sigma_u$, $\sigma_v$ | $\text{HalfNormal}(0.5)$ | weak; P1 ran with it; Half-Cauchy's heavy tail slows NUTS |
| $s$ | 1 | weak: about 8 times the measured 12% |

**The variations and what to expect** (validation composite RMSE; Model 2's best is 4.913; times
are P1's doubled for 4 chains, the planner's arithmetic):

| Half | Variation | Why | Estimate | Fit time |
|---|---|---|---|---|
| total | neighborhoods ignored, exposure on | the smallest total | about 4.94 (Model 2's NB2 + logistic run: 4.938) | 1 min |
| total | the size coefficient | tests "proportional to size" | about the same | 1 min |
| total | hierarchical | 19% of the total's residual variance is common to a neighborhood | about 4.82 (stand-in: −0.110 [−0.213, +0.003]) | 7 min |
| total | fixed effects | what the pooling is worth | worse than hierarchical, and likely no better than ignoring neighborhoods: at a credibility of 0.47 a raw neighborhood mean holds about 1.1 times as much chance as signal | 7 min, assumed |
| split | neighborhoods ignored | the smallest split | like Model 2's logistic split | 3 min |
| split | hierarchical | the user's check of P2 | no gain: the split's neighborhood share is −0.02 to 0.00 | 12 min |
| split | fixed effects | the same check, unpooled | no gain, possibly a loss | 12 min, assumed |

"Assumed": P1 timed only the hierarchical form; the size coefficient's time is assumed too. Six
total fits (3 levels × 2 exposure settings) and three split fits per feature set take about 55
minutes separately; every pair of a total and a split is then a product of two fits. The split's
two neighborhood levels are 24 of those minutes, for an effect P2 measured at 0: at D3 the planner
proposes to fit them on one feature set only.

Terms: *by moments* = estimated from the residuals' variance, without fitting a model;
*credibility* = the weight a neighborhood's own data gets against the overall mean (0 none, 1
all); *stand-in* = P2's shortcut, a ratio per neighborhood applied to Model 2's predictions;
*CRPS* = a score in children for a whole predicted distribution, equal to the MAE for a single
number; *log predictive density* = the log of the probability the model gave to the counts that
occurred.

## 4. Parts

One branch, `feat/bayesian-dm-model`, and two PRs: **PR 1** (Parts Z, A, B, C: the notebook 04
simplification, the probes' records, the model and its tests) and **PR 2** (Parts D, E, F: the
notebooks, the run, the test look, the documents), from a second branch after PR 1 merges.

- **Part Z, notebook 04's simplifications (M1).** One sub-task, notebook only, behavior unchanged:
  04 still passes its read and rebuild cells on the current store.
- **Part A, three probes that settle open decisions.** Scripts in `.mlflow-check/model3/`, each
  checked by an independent subagent before its one run; they build on `p1_nuts.py`'s sketch and
  touch nothing under `src/`.
  - A1: simulate buildings from §3's priors alone (children per apartment, cohort shares, the
    spread between buildings and between neighborhoods). The user confirms or changes the table.
  - A2: joint against separate on two variations (M24): posterior means and intervals, validation
    scores per cohort with the paired interval, fit time. The user gets a verdict table.
  - A3: chains in parallel (M21: lines changed, speed-up, bit-for-bit equality with chains in
    sequence), and torch loaded before LightGBM (§0's macOS rule; P1 probed only LightGBM first).
- **Part B, the code design.** One section added to this plan: the files, classes, settings, fitted
  attributes and methods, each field justified or dropped, with A1–A3's results applied. Starting
  point, to be confirmed there: one model class per half in `modeling/`, each a
  `BaseAgeGroupModel` with the settings `feature_transformer`, `neighborhood_column`, the
  neighborhood level (a `Literal`), the chain settings and `random_state` (the total also the size
  coefficient switch); the existing `TotalTimesProbabilityModel` multiplies the two when fitted
  separately (it runs as it is; one annotation, `probability_model: CohortProbabilityModel`, is
  widened); the Bayesian measures in `scoring.py`. B0 must also settle: where the draws of counts
  and the draws from the priors live (the existing composite has no such method); and how the
  contract test's refit runs, since it calls `fit(X, y)` without an exposure
  (`test_modeling_contract.py:172-188`) and the Bayesian total needs one. Every open choice goes
  to the user in the question dialog. Settled in §8.
- **Part C, the code (M33).** Small sub-tasks, each one piece with its unit tests (M32) and a stop
  where the user reads the code. The list in §5 is fixed by Part B's design. Settled in §8.
- **Part D, the dedicated notebook (M28).** The prior check; the fits of all variations with their
  diagnostics; the comparison table with the Bayesian measures; MLflow logging in the layout
  `check_store.py` checks. The user clicks the run once. Then the stops on results: the feature
  shortlist (M25), M10's list, the sensitivity refit (M19).
- **Part E, notebook 04.** The cost measurement and the importance decision (M30); Model 3 in 04's
  model table with the refit check (M29); the single test look of Model 3's best variation.
- **Part F, the documents.** The model's own document with §3's equations
  (a new file, in the form of `docs/TOTAL_TIMES_PROBABILITY_MODEL.md`); the tuning and MLflow guides; the summary's
  sections 4.4 and 5–7 on `docs/project-summary`.

## 5. Sub-tasks: one stop each, who plans, who implements, how the user verifies

Plans = who writes the sub-task's design or verdict; Implements = who writes the code or runs it.
Fable 5.2 plans wherever a design or a verdict is needed (M4); a sub-task that only follows an
existing pattern is planned by its implementer, and Part C's sub-tasks follow B0's design.

| Id | What | Plans | Implements | The user verifies |
|---|---|---|---|---|
| Z1 | 04: one model table replaces the `if/elif` blocks and name tuples; the paired difference takes a reference model (M1) | Opus 5.5 | Opus 5.5 | 04 passes its read and rebuild cells; the same differences as before; the pin tests pass |
| A1 | Prior predictive probe; the prior table confirmed | Fable 5.2 | Opus 5.5 | the simulated ranges; the dialog |
| A2 | Joint against separate on two variations; the verdict | Fable 5.2 | Opus 5.5 | the verdict table; the dialog if neither dominates |
| A3 | Chains in parallel; torch before LightGBM | Fable 5.2 | Opus 5.5 | speed-up and equality; the dialog |
| B0 | The code design section, with the sub-task list C1–Cn fixed | Fable 5.2 | Fable 5.2 | the section; every field justified |
| C1 | The subpackage with its import order (M41); `SeededTorch`, `NutsDiagnostics`, `NutsSampler` (§8.2). Tests: on a one-parameter model with a known posterior: same seed, same draws; two chains in parallel equal two one-chain runs seeded *s* and *s* + 1; the caller's torch, numpy and `random` state untouched; a two-chain fit inside a joblib worker equals the same fit outside; the diagnostics on known arrays, a NaN included; the two import tests. Recovery (slow, 4 × (500 + 500)): the known posterior mean within 3 posterior standard deviations | B0 | Opus 5.5 | the code; the test names |
| C2 | The total's equations, neighborhoods ignored, with and without the exposure (M38): `TotalInputs` without its neighborhood and size fields, and `BayesianTotalModel` with its constructor (`sampler`, `feature_transformer`, `use_exposure`) and `pyro_model` only. The class is abstract until C3, so the contract test does not see it yet. Tests: the log density against scipy, both exposure settings | B0 | Opus 5.5 | the code beside §3's equation |
| C3 | The total's wrapper: a self-contained `fit` and `predict` (M51); its contract example. `sampler` is annotated `NutsSampler` until C13. Tests: the prior center from the rows, both exposure settings; a missing exposure raises; a failed run leaves the model as it was; fresh writable arrays; the full list in §6 | B0 | Opus 5.5 | the code; the contract tests pass |
| C4 | The simulation helper and the total's first recovery case (tests only). Tests: slow: $\beta_0$, $\beta$, $\delta$ by M48; the diagnostics within M22's limits | B0 | Opus 5.5 | the true values beside the posterior |
| C5 | The size coefficient (M8): the setting, `log_exposure_center`. Tests: the centering uses the training mean at `predict`; raises without the exposure. C4's case gains $\theta \ne 0$ | B0 | Opus 5.5 | the diff |
| C6 | `NeighborhoodEffect`, hierarchical (§8.3, M53–M55). Tests: the numbers, −1 for an unseen id; the Pyro parameters, plates and shapes of each half; each building's effect; the three `unseen_neighborhoods` rules | B0 | Opus 5.5 | the code |
| C7 | The hierarchical total (M14, M53, M54): the settings `neighborhood_effect` and `neighborhood_column`, the inputs' fields, `neighborhood_effect_`. Tests: the id column is not in the design matrix; an unseen neighborhood follows the component's rule. Recovery: $\sigma_u$, and the adjustments by coverage | B0 | Opus 5.5 | the diff |
| C8 | The fixed-effects level as a setting of `NeighborhoodEffect`, and the fixed-effects total (M11, M17). Tests: an unseen neighborhood gets the features' prediction. Recovery case | B0 | Opus 5.5 | the diff |
| C9 | The split, neighborhoods ignored: `ProbabilityInputs`, `BayesianCohortProbabilityModel` without `split_totals` and the neighborhood settings (§8.5); its contract example. Tests: the log density against scipy; rows sum to 1; a cohort without a child raises. Recovery: $\gamma_0$, $\gamma$, $\xi$ | B0 | Opus 5.5 | the code beside §3's equation |
| C10 | The split's two neighborhood levels. Tests: rows sum to 1 at each level; an unseen neighborhood follows the component's rule. Two recovery cases | B0 | Opus 5.5 | the diff |
| C11 | `BayesianTotalTimesProbabilityModel`: `fit` (each half separately, M51) and `predict` (§8.6); its contract example. Tests: the total is fitted on y's row sums; the prediction is the product | B0 | Opus 5.5 | the code |
| C12 | The count draws: `sample_totals`, `split_totals`, `sample_counts` (M47, M54). Tests: cohort draws sum to that draw's total; the draws' mean is near `predict`; an unseen neighborhood's draws follow the component's rule | B0 | Opus 5.5 | the code |
| C13 | `PriorSampler` (M42, M18); the `sampler` annotations widened. Tests: the draws are unchanged when the counts are permuted between rows (same sums, so same centers) and change when a center changes; the observed sites are not returned; same seed, same draws; the two halves' prior draws are not correlated in two prior fits with different seeds | B0 | Opus 5.5 | the code |
| C14 | The Bayesian measures in `scoring.py` (M26); the stop on the log predictive density (§8.8). Tests: each measure on a hand-computed example | B0 | Opus 5.5 | the dialog; the code |
| C15 | Independent review of the package (correctness, simplicity, readability); the six slow recovery cases run once more; PR 1's text | Fable 5.2 | Fable 5.2 | the findings, each reproduced; the PR |
| D1 | The notebook: data, Model 3's table, the prior check | Fable 5.2 | Opus 5.5 | the notebook opens; the prior figure |
| D2 | The variations' fits, diagnostics, comparison table, MLflow logging | Fable 5.2 | Opus 5.5 | a run on 2 variations with tiny settings |
| D3 | The run (the user clicks); the stops on results: features (M25), M10's list, θ (M52) | Fable 5.2 | user clicks; Opus 5.5 | the comparison table; the dialogs |
| D4 | The Bayesian measures, the posterior predictive figure, the sensitivity refit (M19) | Opus 5.5 | Opus 5.5 | coverage near 95% or explained |
| E1 | The time and memory of SHAP and permutation importance for Model 3 (M30; 2^11 × 50 rows × 2,000 draws is 1.6 GB per call unless chunked) | Fable 5.2 | Opus 5.5 | the timings; the dialog |
| E2 | Model 3 in 04: the refit check (M29), the shared views, `check_store.py` counts | Opus 5.5 | Opus 5.5 | 04 rebuilds Model 3 bit for bit |
| E3 | The test look (the user clicks, once) | no design needed | user clicks; Sonnet 5.5 | `check_store.py` 0 failures |
| F1 | The model's document and the guides | Opus 5.5 | Opus 5.5 | equations equal §3's |
| F2 | The summary's sections; links | Fable 5.2 | Opus 5.5; Sonnet 5.5 for links | each number cites its table |
| F3 | Independent review of the notebooks and documents; PR 2's text | Fable 5.2 | Fable 5.2 | the findings; the PR |

Each code sub-task adds only what its row names; a setting, field or attribute of §8 that belongs
to a later row is added there. B0 renumbered the code sub-tasks: what earlier records call C8
(the draws of counts), C9 (the draws from the priors), C10 (the measures) and C11 (the review)
are now C12, C13, C14 and C15.

At each stop the session prints: what was done, the code it wrote with a short explanation (Part
C), the commit message in a code block, the next sub-task's prompt in one code block with its
model, and at a PR the title, body, squash text, branch deletion and the next branch's commands.

### Session prompts

Opening (every session; joined with the sub-task text into one block):

```
Read docs/MODEL3_PLAN.md (§1 decisions, §3 the model, §5 sub-tasks, §6 record, §8 the code
design) and the files your sub-task names. First: find src tests notebooks configs checks docs .mlflow-check/model3 -type f
-flags +dataless | wc -l ; if not 0, download them with brctl download and recount before going on.
Rules: run only inside the project, scripts
and outputs in .mlflow-check/model3/, with ~/.venvs/age-group-prediction/bin/python; static checks
before long runs; each check and each probe runs once, a probe only after an independent subagent
checked its script; do not commit or push: give me the commit message in a code block with no
Co-Authored-By line. Every choice the plan did not settle is mine (M2): explain it in plain words
with a number from this data, give the best practice and the justification of each option, then
ask in the question dialog, your recommendation first, options
in plain words without ids. Design from what a real-data analyst sees, never from the simulator's
hidden truth; results per cohort first. Do exactly one sub-task, add its entry to the record, then
stop and print the next sub-task's prompt in one code block with its model. Follow best practices
and do not overcomplicate: the simplest code that does the job, easy to read and follow (clear
names, short functions, no clever tricks, no unneeded layers or options); justify every class,
field and option or drop it; write the scripts in Pyro and check library facts against the
installed Pyro 1.9.1.
```

Z1 (Opus 5.5):

```
Sub-task Z1. Read notebooks/04_model_inspection.py and tests/unit/test_model_inspection_notebook.py.
Replace the two if/elif blocks over the models, N_TUNING_RUNS, MODEL_COLORS and the hard-coded name
tuples by one model table, and make the paired difference take a reference model and compare
every other model with it (M1). Notebook only; nothing under src/. Behavior unchanged: run 04 as a
script without a click on the current store and show me that its read and rebuild cells pass and
the paired differences are the same as before; run the pin tests once. Show me the table and the
diff.
```

A1 (Fable 5.2 plans, an Opus 5.5 subagent writes the script):

```
Sub-task A1. Read §3's prior table and .mlflow-check/model3/p1_nuts.py and m3_data.py. Write
.mlflow-check/model3/a1_prior_predictive.py: with the training features and exposure, draw 1,000
parameter sets from §3's priors (each neighborhood level, the centers computed from the training
rows) and simulate counts. Print to a1.out, per level: quantiles of children per apartment, of the
cohort shares, of a building's ratio to its expected count, and of the neighborhood adjustment; the
share of simulated buildings above 3 children per apartment. Have an independent subagent check
the script, then run it once. Explain each row to me in plain words, give your verdict per prior,
and ask me in the dialog about any prior you would change. Record the confirmed table in §3.
```

C1 (Opus 5.5):

```
Sub-task C1. Read §8.1, §8.2 and §8.7, M20, M22, M32, M36, M37, M40, M41, M48, the "For B0" notes
in §6's A2 and A3 entries, and .mlflow-check/model3/a2_joint_vs_separate.py (run_one_chain,
worst_r_hat, smallest_ess) and a3_parallel_chains.py (fit_with_joblib, short_fit) as sketches.
Write src/age_group_prediction/modeling/bayesian/__init__.py (import lightgbm as its first import
statement, with the reason) and sampling.py with SeededTorch, NutsDiagnostics and NutsSampler
exactly as §8.2 describes them; export NutsSampler and NutsDiagnostics from modeling/__init__.py.
PriorSampler is C13's, not yours. Write tests/unit/test_modeling_bayesian_sampling.py on a
one-parameter Pyro model whose posterior is known in closed form: the same seed gives the same
draws; two chains in parallel equal two one-chain runs seeded s and s + 1; the caller's torch
default type, thread count and random state, and numpy's and random's state, are untouched after
a fit; a two-chain fit inside a joblib worker equals the same fit outside; the diagnostics on
arrays with a known answer, one of them with a NaN; the first import statement of
bayesian/__init__.py is import lightgbm; in a fresh process, importing
age_group_prediction.modeling.bayesian and then fitting a LightGBM model works (M37); and, marked
slow with the default 4 chains of 500 + 500, the known posterior mean lies within 3 posterior
standard deviations of the sampled mean (M48). The other tests use one chain of 20 + 20 unless
the test is about chains. Check each library fact §8.2 lists against the installed Pyro 1.9.1,
torch and joblib 1.5.3 before relying on it, and stop and ask me if one does not hold. Run ruff,
mypy (with --cache-dir in the scratchpad) and the new test file once each (the slow test
included), then tests/unit/test_modeling_contract.py once. Show me the code with a short
explanation of each class.
```

Later prompts are printed by the session before them.

## 6. Record

- **Planning, session 1 (2026-12-11, Fable 5.2).** The review (§0), M1–M4, probes P1 and P2 (§2).
- **Planning, session 2 (2026-12-12, Fable 5.2).** Ten rounds in the question dialog: M5–M34. The
  user corrected the planner twice: ids such as "T1" in the dialog were unreadable (options are now
  in plain words), and the ladder of gated steps became a set of variations compared together
  (M5). The planner corrected one assumption: the DM's total is unknown only at prediction, so the
  joint and the separate fits target the same posterior (M7). Independent review (Fable 5.2): 20
  findings, each checked against the files and folded in. The main ones: "fixed effects" meant
  two things between §2 and M9; the size coefficient is centered and added to the exposure (M8);
  the fixed-effects level's expected score and cost were understated (M11, §3); the contract
  test's refit has no exposure (B0); draws of counts come after the halves exist (C8); each
  recovery case moves into the sub-task that builds its model (M31); C4 and C7 were split.
  Confirmed by the review: every probe number, the prior centers, the factorization, the variance
  formulas, the group-column route through SHAP and permutation importance.
- **Z1 (2026-12-12, Opus 5.5).** Notebook 04 has one model table, `MODELS`: per model its
  number of tuning runs, its color, its components from a run's parameters, and its model from
  its components. Beside it is `REFERENCE_MODEL = "independent_cohorts"`. The table replaces
  `N_TUNING_RUNS`, `MODEL_COLORS`, the two `if/elif` builders and the three name tuples.
  `build_paired_difference` takes the reference model and returns one difference per other
  model, labelled `<model> - <reference>`, with its replicates as `{label: replicates}`.
  - **The user's decision:** the logged metric names stay `<dataset>/difference/<metric>/<stat>`,
    and `log_evaluation_run` refuses a run with more than one compared model. Naming several
    differences is decided at E2, together with `checks/check_store.py`.
  - **Verified on the current store:** HEAD's notebook and the new one were run as scripts
    (`.mlflow-check/model3/z1_compare.py` → `z1_compare.out`, checked by an independent
    reviewer, run once). Both read 8 + 16 tuning runs. Both rebuild runs `2d7a0556` and
    `aba4c8b3` with scores equal exactly. The validation scores, the difference rows and the
    replicates are equal exactly. The table's colors are the old ones, and the store's run count
    is unchanged. The composite differences equal the logged best-runs run's metrics; for
    example, RMSE is −0.0768 [−0.1838, +0.0217].
  - **Pin tests:** 38 passed (`tests/characterization/test_model_inspection_notebook.py`),
    including a new three-model test of the difference and the refusal.
  - **Not exercised by any run:** the cells behind the inspection and test buttons (the test
    refit, the test difference, the color call sites). They are covered only by ruff and by
    reading the diff.
  - **For E2:** `forest_figure` and `ridge_figure` color models by their position in
    `best_runs`. That order is `select_best_runs`' alphabetical one, which matches the table
    today. A Model 3 name that sorts first would break the match.
- **A1 (2026-12-12, Fable 5.2 planned, Opus 5.5 wrote the script).** The prior predictive probe:
  `.mlflow-check/model3/a1_prior_predictive.py`, in Pyro at the user's request. Per block it
  draws 1,000 datasets of the 913 training buildings from §3's priors (`Predictive`, both halves
  in one trace). Four blocks: neighborhoods ignored, fixed effects, hierarchical, and ignored
  with the size coefficient. Checked by an independent reviewer (Fable 5.2: no error in the
  priors, the sampling, the shapes or the rows).
  - **Two runs, the second at the user's choice.** `a1_planned_priors.out` holds the table as
    planned, `a1.out` the confirmed table. Between them only five prior numbers changed in the
    script; the second run was not reviewed again.
  - **The planned table was far too wide taken together** (training beside it):

    | Neighborhoods ignored | Training | Planned priors | Confirmed priors |
    |---|---|---|---|
    | buildings above 3 children per apartment | 0.2% | 22% | 8.4% |
    | children per apartment, 5%–95% of buildings | 0.21–1.80 | 0–15.7 | 0.14–3.9 |
    | citywide children per apartment, median dataset | 0.84 | 1.76 | 1.04 |
    | spread between buildings from the features alone (log scale) | 0.65 observed in all | 1.12 | 0.56 |
    | buildings with no child | 0.1% | 5.7% | 0.6% |
    | kindergarten share, 95th percentile building | 0.45 | 1.00 | 0.80 |

    Above 3 children per apartment at the other levels, confirmed priors: fixed effects 17%
    (planned 24%), hierarchical 10.5% (22%), with the size coefficient 8.7% (22%).
  - **The user's decisions (dialog, after asking for the best practice and the justification of
    each width):** the coefficients' width 0.5 → 0.25; the base levels' width 1 → 0.5; the
    building noise's center moved to the training value by moments with its width kept. A narrower
    noise width was rejected: nothing justified it. Kept: $\xi$, $\theta$, $\sigma_u$,
    $\sigma_v$, $s$.
  - **What the widths rest on.** A prior is judged on simulated outcomes, and its width against
    how precisely the data will fix the parameter: about ±0.01 for a coefficient and ±0.01–0.02
    for the base rate (the planner's calculation from the counts, not a fit), so the confirmed
    widths are 25–30 times wider. No effect on convergence is expected.
  - **The planner's calculated "about 5%" above 3 children per apartment was too low**: the rerun
    gave 8.4%. The calculation left out the building noise.
  - **Still wide by design:** the fixed-effects level (a neighborhood multiplies the rate by
    0.19–5.2, M17) and the split's shares (5% of simulated buildings have no kindergarten child
    and another 5% have 80% or more), from $\xi$'s low tail and small simulated buildings.
  - **For B0.** The noise center is the fixed number 3, not computed inside `fit` from the rows as
    the other centers are (M16). Pyro 1.9.1's `DirichletMultinomial.sample` raises on unequal
    totals; the probe draws the shares from a Dirichlet and splits the total with two Binomials
    (kindergarten of the total; elementary of the rest with `π_el / (π_el + π_hs)`), the same
    distribution, for C8 and C9. torch's Dirichlet returns near-uniform shares when every
    concentration is below about 1e-3 (needs $\xi$ six standard deviations below its center).
    `Predictive` passes the same arguments to every draw, so both halves must be in one model to
    split each draw's own totals.
  - **Reading caveats.** The citywide rows also hold the count noise and the neighborhood
    adjustments. The first and fourth blocks are not paired draws.
  - **Environment.** 161 project files had been offloaded by iCloud during the session; they
    were downloaded with `brctl download` before the run.
- **A2 (2026-12-12 to 13, Fable 5.2 planned, Opus 5.5 wrote the script).** Joint against
  separate: `.mlflow-check/model3/a2_joint_vs_separate.py` → `a2.out` (`fit` saves the draws,
  `report` reads them). Six NUTS fits of §3's model with the confirmed priors on the 913 training
  buildings, 4 chains of 500 + 500 in sequence, a different seed block per run. Checked by an
  independent reviewer before the run (Fable 5.2: the model's log density equals §3's equations
  to 1e-11, the joint model equals the two halves exactly; no error), run once.
  - **The verdict's rules, the user's, set before the run:** see M35.
  - **The verdict:**

    | Condition | Neighborhoods ignored | Hierarchical |
    |---|---|---|
    | Fit time, joint against separate (total + split) | 260 s against 223 s (59 + 164): joint 17% slower | 2,268 s against 1,773 s (392 + 1,381): joint 28% slower |
    | Paired interval of the RMSE difference holds 0 | all five rows | all five rows |
    | Main parameters within 3 Monte Carlo errors | no: 4 of 41 beyond 3 (largest 3.96), 12 beyond 2 | yes: 0 of 44 beyond 3 (largest 2.61), 2 beyond 2 |
    | Worst R-hat, joint / separate | 1.005 / 1.002 | 1.007 / 1.005 |
    | Smallest effective sample size, joint / separate | 1,067 / 1,216 | 678 / 770 |
    | Divergences | 0 / 0 | 0 / 0 |

  - **Validation RMSE, joint / separate, and joint − separate with its 95% paired interval**
    (1,000 resamples of the neighborhoods):

    | Row | Neighborhoods ignored | Hierarchical |
    |---|---|---|
    | kindergarten | 4.7197 / 4.7200, −0.0002 [−0.0035, +0.0033] | 4.7263 / 4.7291, −0.0029 [−0.0067, +0.0010] |
    | elementary | 4.9182 / 4.9174, +0.0008 [−0.0026, +0.0042] | 4.9077 / 4.9102, −0.0025 [−0.0112, +0.0069] |
    | high school | 5.3113 / 5.3046, +0.0067 [−0.0007, +0.0153] | 4.9797 / 4.9815, −0.0017 [−0.0067, +0.0037] |
    | composite | 4.9891 / 4.9866, +0.0025 [−0.0008, +0.0066] | 4.8724 / 4.8747, −0.0024 [−0.0066, +0.0023] |
    | total | 10.9670 / 10.9613, +0.0056 [−0.0028, +0.0140] | 10.5050 / 10.5169, −0.0119 [−0.0252, +0.0011] |

    The differences are of the size of the score's spread between single chains (0.001–0.015),
    against 0.077 between Models 1 and 2.
  - **The failed condition, open.** The 12 rows beyond 2 errors are one block of the split with
    neighborhoods ignored: the room-share coefficients and their daycare interactions, correlated
    at about −0.82 within a pair. The largest gap is 0.14 of a posterior standard deviation, and
    it is the same in all four chains of each way (0.018–0.021 joint against 0.022–0.024
    separate, for one coefficient). The same coefficients agree in the hierarchical variation
    (largest gap 0.05). One run cannot tell chance from a small sampler effect at 500 + 500
    draws; this was looked at after the run on the saved draws, outside the reviewed script. The
    recovery tests (M31) check each way against known values.
  - **The user's decision (M35):** the separate fits for all the tuning; both ways implemented
    in Python.
  - **Also seen, for D3's expectations (validation, one look).** Neighborhoods ignored: composite
    4.987. Hierarchical on both halves: 4.875, with high school 5.305 → 4.982 and the total
    10.96 → 10.52; Model 2's best is 4.913. $\sigma_u$ = 0.146 [0.116, 0.180]; $\sigma_v$ = 0.031
    and 0.022 with intervals that reach 0.001, as P2 found for the split.
  - **For §3's fit times.** The hierarchical split took 23 minutes, not the 12 assumed from P1
    (1,381 s against 2 × 351 s); the other three fits were at or below P1's doubled times (59,
    164, 392 s). Three split fits and six total fits per feature set are then nearer 70 minutes
    than 55.
  - **For B0.** The joint model is the two halves' model functions called in one trace. Pyro's
    `effective_sample_size` can return a negative value on very short chains (seen at 20 draws),
    which would turn a Monte Carlo error into NaN. `torch.set_num_threads(1)` must come before
    the data is loaded: the reviewer's snippet without it crashed (cause not isolated).
- **A3 (2026-12-13, Fable 5.2 planned, Opus 5.5 wrote the script).** Chains in parallel, and
  the import order: `.mlflow-check/model3/a3_parallel_chains.py` → `a3.out`. It reuses A2's
  models, data, seeds and settings by import. Checked by an independent reviewer before the run
  (Fable 5.2: the seeds, data, chain order and comparison are sound; three points applied), a
  smoke run against A2's smoke draws, then run once.
  - **What Pyro 1.9.1's own `num_chains > 1` does** (`pyro/infer/mcmc/api.py`): one spawned
    process per chain, chain *c* seeded with the caller's torch seed plus *c*, so the same seeds
    as one seed per chain. Its workers keep float64 but start with torch's default 6 threads
    (pinned with `OMP_NUM_THREADS=1` around the run), validate while sampling (the caller's
    setting does not reach them; turned off in a wrapper of the model, as in A2), and load torch
    before LightGBM. With more chains than CPUs minus one it runs them in sequence, silently.
    Its parent waits on a queue with no check that the workers live.
  - **Part 1, the hierarchical total and split, 4 chains of 500 + 500 in 4 processes:**

    | | joblib, one process per chain | Pyro's own `num_chains=4` |
    |---|---|---|
    | Draws equal to A2's, bit for bit | all 10 sites, largest difference 0 | all 10 sites, largest difference 0 |
    | Total, wall seconds (A2 in sequence: 392) | 112, 3.5 times faster | 166, 2.4 times faster |
    | Split, wall seconds (A2 in sequence: 1,381) | 192, 7.2 times faster | 253, 5.5 times faster |
    | Divergences | 0 | 0 |
    | Lines added to the sequential loop (hand count) | about 5: a worker function, one `Parallel` call | about 10: the seed, two arguments, the thread pin, the validation wrapper |

    Wall seconds hold the process start, the imports and, for joblib, each worker's own data
    load: 3.9 s and 0.6 s beyond the longest chain's own time.
  - **The split's 7.2 overstates the gain.** A2's split chains took about 350 s each; the same
    chains took about 190 s each here, four at once (the machine's state on A2's night is the
    likely cause, not isolated). Within this run, the chains' own seconds against the wall time
    give 3.8 for the total and 3.95 for the split. Pyro's own way was 48% and 32% slower than
    joblib; the cause was not isolated.
  - **Part 2, the import order, each in a fresh process** (one LightGBM fit, then one NUTS chain
    of 50 + 50 on the total with neighborhoods ignored):

    | Order | LightGBM fit | NUTS fit | Exit |
    |---|---|---|---|
    | LightGBM, then torch and Pyro | ran | ran | 0 |
    | torch and Pyro, then LightGBM | crashed | not reached | segmentation fault |

    The crash is inside the LightGBM fit, after the data loaded, in the smoke run and in the
    probe alike. The two orders' draws could not be compared: the torch-first process saved
    nothing. Indirectly: Pyro's workers loaded torch first, fitted no LightGBM model, and gave
    draws equal to A2's, so the order breaks LightGBM and not NUTS.
  - **The user's decisions:** chains in parallel with joblib (M36); the import rule in `src/`
    where torch is imported, with a test (M37).
  - **Not probed:** restoring a saved booster with torch first (the failure the old stack's
    comment names; the live stack refits and does not restore one); a marimo kernel itself.
  - **For §3's fit times.** With M36 a feature set's nine fits take about 20 minutes, not 70.
  - **For B0.** The joblib worker takes no tensor and imports the project (LightGBM) before
    torch: unpickling a tensor argument would load torch first. A worker function in a module
    under `src/` is found by its import, which M37's order then covers. Whether the number of
    processes is a setting, and what one chain does (M32's tiny tests), is B0's to propose.
- **B0 (2026-12-13, Fable 5.2).** The code design, §8, and the code sub-tasks C1–C15 (§5).
  Twelve questions in the dialog; the user's decisions are M38–M48.
  - **The user corrected the planner twice.** The Bayesian total must work with and without an
    exposure, as the other models do (M38); the planner had read M8 as "always on". And Model 3
    inherits from the existing composite only if the two share implementation: they share about
    10 lines, and the user chose a new class in the same spirit (M39).
  - **Three questions were unclear and asked again in plainer words:** the optional
    `joint_sampler` alone (the user chose the named mode, M45); where the count draws live
    (M47); and the recovery rule, which read as a change of the interval from 95% to 90% (M48).
  - **A1–A3 applied:** the noise center as a constant (M43); count draws in numpy from the
    parameter draws, so Pyro's `DirichletMultinomial.sample` is not used; the joint model as the
    two Pyro functions in one trace; workers take numpy arrays and functions found by import;
    one process per chain with joblib.
  - **Independent review** (Fable 5.2, before the user saw the section; the installed sources
    read, two short snippets run, no NUTS): 18 findings, all applied. The main ones:
    - With both samplers at the default seed the two halves would share their random numbers,
      and the prior check most of all: seeds at least `n_chains` apart, and the prior check as
      one joint prior fit (§8.6).
    - `Predictive` returns the observed sites unless told otherwise (§8.2).
    - `torch.manual_seed` also reseeds the MPS generator, which cannot be restored: the CPU
      generator is seeded directly (§8.2).
    - `torch.as_tensor` warns on the read-only arrays pandas 3 gives: `prepare` copies (§8.4).
    - A NaN R-hat could vanish in a Python `max` (§8.2).
    - "Each true value inside its 95% interval" fails a correct model by chance: asked, M48.
    - The fresh-process import test cannot fail while the old stack is imported: a static test
      was added (M41).
    - The id column under level "ignored" was undefined: removed at every level (§8.3).
    - The first total sub-task was split in two (C2, C3), and each row now says which of §8's
      fields it leaves to a later row.
  - **Confirmed by the review:** joblib's one-job and nested-backend behavior, pickling by
    name, the Pyro calls, the contract test's discovery and checks for the new classes, the
    unseen-neighborhood rules against M11 and M15, and the Dirichlet-then-multinomial draw.
  - **Found while designing:** joblib's default inside one of its own workers is threads, which
    would share torch's random state; `backend="loky"` is named and C1 tests it.
- **C1 (2026-12-13, Opus 5.5).** The subpackage `modeling/bayesian/`: its `__init__.py` begins
  with `import lightgbm` and its reason (M37, M41); `sampling.py` holds `SeededTorch`,
  `NutsDiagnostics` (with one named constructor, `from_chains`) and `NutsSampler` (`sample`,
  `run_chain`) as §8.2; `modeling/__init__.py` exports `NutsSampler` and `NutsDiagnostics`. Tests:
  `tests/unit/test_modeling_bayesian_sampling.py`, 9 tests on a normal mean with a normal prior.
  - **Library facts checked** in the installed Pyro 1.9.1, torch 2.14.0 and joblib 1.5.3: all of
    §8.2's list holds (one job runs in the calling process; a named `"loky"` starts processes
    inside a loky worker; loky sends `sys.path` to its workers; `torch.manual_seed` ends in
    `default_generator.manual_seed`). One remark of §8.2 is wrong: torch 2.14 has
    `torch.mps.get_rng_state` and `set_rng_state`, so the MPS state can be read back. The
    decision stands: seeding only the CPU generator touches nothing else that would need restoring.
  - **Found by the plan's reviewer (Fable 5.2), applied:** Pyro's `effective_sample_size` crashes
    the process (segmentation fault, 4 of 4) when LightGBM was loaded before torch and torch runs
    more than one thread, on any site with more than one element; one thread runs. So
    `NutsDiagnostics.from_chains` computes inside `SeededTorch` itself, and no caller can reach
    it with more threads. One thread is a crash guard here, not only a matter of reproducibility.
    The test module imports the project above torch and Pyro for the same reason.
  - **Verified further at the user's request** (Fable 5.2, fresh processes, 3 runs each). Three
    OpenMP copies load in one process: LightGBM's (Homebrew), sklearn's and torch's. With
    LightGBM first, any torch operation on several threads crashes, not only the ESS (a
    1500 × 1500 matrix product, an `exp` on 4 million numbers). After a multithreaded LightGBM
    fit in the same process it hangs instead. With torch first, a multithreaded LightGBM fit
    crashes. No import order lets both use several threads, and `KMP_DUPLICATE_LIB_OK` and
    `DYLD_INSERT_LIBRARIES` change nothing. One torch thread is enough.
  - **The user's questions and decisions:**
    - The sampler stays a `BaseEstimator`, so nested `set_params` names such as
      `total_model__sampler__random_state` reach it.
    - The one-thread rule lives in the code, not in the notebooks: a notebook setting protects
      neither the tests nor the scripts.
    - What can be set once is set once (M49): `bayesian/__init__.py` sets torch to one thread
      and float64 after `import lightgbm` and `import torch`. `SeededTorch` keeps only the
      per-chain seed and puts back the caller's random state. `from_chains` needs no block.
      This replaces the first version, where `SeededTorch` also set and restored the thread
      count and type, and the diagnostics borrowed it with an unused seed.
  - **Probe C1b** (`.mlflow-check/model3/c1_global_settings.py` → `c1_global_settings.out`,
    checked by an independent reviewer (Fable 5.2, three fixes applied), run once; four cases,
    each in a fresh process, 3 LightGBM fits of 200,000 × 20, 200 trees):

    | Case | Fit seconds | Torch work |
    |---|---|---|
    | LightGBM alone, default threads | 1.80, 1.89, 2.51 | — |
    | LightGBM alone, one thread | 1.82, 1.78, 1.78 | — |
    | the package, torch set once, then the fits | 1.62, 1.62, 1.61 | after: ran, 1 thread, float64 |
    | the same, torch work before and after | 1.61, 1.55, 1.51 | before and after: ran |

    Torch work: the ESS, an `exp` on 10 million numbers (OpenMP), a matrix product
    (Accelerate). Safe: no crash, no hang. Not settled: LightGBM gained nothing from threads at
    this size, so the probe cannot show whether torch's setting reaches LightGBM. At the
    project's 913 rows it cannot matter.
  - **Limit:** a caller who later changes torch's thread count or type changes them for
    one-chain fits in its own process. The real fits run 4 chains in workers, which import the
    subpackage and get the settings afresh.
  - **The user's review of `NutsSampler`, decided in the dialog:** `run_chain(pyro_model, chain,
    *model_args)`, the model's arguments last as in `sample` and `mcmc.run`. `run_chain` keeps
    returning the chain's draws and its divergences as plain data, not Pyro's `MCMC` object
    (which would carry the kernel and the model between processes). The diagnostics stay inside
    `sample`, where the chain dimension exists. Readability: the parallel results are unpacked
    with `zip`, each step of `sample` has a comment, and a sample site is called a `parameter`.
    The parameter names are read explicitly from chain 0 (every chain has the same ones), and
    the returned draws are the chains concatenated, in place of a reshape of the stacked array
    (the same values).
    The user's names in `sample`: `chains_draws` (one dict per chain), `chain_draws` (one
    chain's), `chain_draws_dict` (every parameter stacked by chain, also `from_chains`'
    parameter).
  - **Pyro's ESS goes negative on tiny chains**, as A2 saw: −4 for the four draws `[0, 1, 0, 1]`.
    It is stored as it is; M22's limits mark it.
  - **Checks, each run once:** ruff (lint passed; the formatter rewrapped five lines), mypy (30
    files, no issue), the new test file (9 passed in 18 s, the slow 4 × (500 + 500) test 5.3 s),
    `test_modeling_contract.py` (22 passed). After M49: ruff, mypy (no issue), and one run of the
    sampler tests, the old stack's torch tests (`test_bayesian_conditional.py`,
    `test_distributions.py`, which now see float64 from the import) and the contract test: 82
    passed. The caller-state test now checks the random states only; the fresh-process test
    also checks one thread and float64 after the import and runs torch work after a LightGBM
    fit.

- **C2 (2026-12-14, Opus 5.5).** `modeling/bayesian/total.py`: §3's prior numbers as four
  named constants, each with its line of the table; `TotalInputs` (`features`, `log_exposure`,
  `intercept_prior_center`, `totals`); `BayesianTotalModel` with its constructor (`sampler`,
  `feature_transformer`, `use_exposure`) and the static `pyro_model`: the NB2 total with the
  neighborhoods ignored, the exposure as an offset (zeros when off), torch's own
  `NegativeBinomial` with `total_count` $= 1/\delta$ and `logits` $= \log\mu - \log(1/\delta)$.
  Site names are A2's. Abstract until C3 and not exported, so the contract test does not see it.
  - **The user's decision (dialog):** the buildings in a plate, not A2's one event (M50), and
    an explanation of plates and events, with a coin and a building's split as the examples (§8.9). Verified at the user's request
    by Fable 5.2 in the installed Pyro 1.9.1: plate preferred, the same log density under NUTS.
    Same draws as A2 are likely but not tested.
  - **Library facts checked:** torch's NB mean `r·e^logits` and variance `mean / σ(−logits)`,
    so μ(1 + δμ); Pyro's validation is on by default and accepts integer-valued float totals;
    `log_prob_sum` covers the observed site; the plate's own site adds 0 and is not drawn.
  - **Test** (`tests/unit/test_modeling_bayesian_total.py`): the log density at fixed values
    equals §3 written with scipy (`norm`, `nbinom` with n = r, p = r/(r + μ)), with §3's
    numbers as literals, so the constants are checked too; parametrized `with_exposure`, which
    varies only the hand-built inputs (`pyro_model` has no exposure branch; `use_exposure` is
    first read in C3). The constructor is untested until C3: the class cannot be instantiated.
  - **§8.9 rewritten at the user's request:** the first version (four buildings, NB2 and DM
    code, shapes, five formulas) did not make the difference clear. The rewrite uses a coin
    flipped three times and one building's split into cohorts. Fable 5.2 checked it in Pyro
    1.9.1 (numbers, shapes, equal sums) and found the first version's claim false that two
    plates with one name may follow each other in one trace: they raise. Hence the plate's name
    `total_buildings` (M50), the user's choice; the test file was run once more after the
    rename.
  - **The user's review of `total.py`, four notes:**
    - **The priors stay named constants in the module, not a config file.** Fable 5.2's
      verdict: a prior is part of the model's definition, as the likelihood is, unlike
      `configs/simulation.yml`, which is the simulated world. Stan and the Pyro, NumPyro and
      PyMC examples write priors in the model code; brms and Bambi take them as fit arguments;
      none uses a file, which would also hide them from `get_params`, `clone` and MLflow.
    - **`TotalInputs` stays a record.** Fable 5.2's verdict: by C7 eight fields, several of them
      arrays of the same shape, pass by position through `sample(pyro_model, *model_args)`, so
      two swapped arrays would run silently; the joint model stays two lines; a named data
      object is Stan's `data` block. Made easier to read: `kw_only=True`, and `pyro_model`
      unpacks the three arrays at its top, so its body reads like §3.
    - **`to_event` on the coefficients:** β is one vector parameter, as in $x_b^\top\beta$.
    - **No exposure is zeros, said plainly** (the user's choice): every building counts as 1
      apartment, so the offset drops out.
    - Checks, each run once: ruff, mypy (31 files, no issue), the total's tests (2 passed).
  - **Checks, each run once:** ruff (lint passed; the formatter rewrapped one file), mypy (31
    files, no issue), the new test file (2 passed in 2.8 s). The formatter's wrap of one field's
    comment was then moved above the field by hand.
- **C3 (2026-12-14, Opus 5.5).** `BayesianTotalModel` is a working model: a self-contained
  `fit` and `predict` in `total.py`, and `TotalInputs.features` renamed `X`. It is exported from
  `modeling/bayesian/__init__.py` and `modeling/__init__.py`, and the contract test has its
  example. The neighborhoods (C7) and the size coefficient (C5) stay out. `sampler` is still
  annotated `NutsSampler` (C13).
  - **Two versions.**
    - The first followed §8.4 as B0 wrote it: `prepare`, `set_fitted` and a
      `TotalTrainingData` record, so that Model 3's joint fit could build the inputs and store
      the draws (M45). Its checks passed.
    - **The user's review** asked for one self-contained `fit` with only the necessary checks,
      the fitted state set explicitly in `fit`, no `TotalTrainingData`, and consistent names
      (`X`).
    - Fable 5.2's consult found that a self-contained `fit` and the joint fit cannot coexist.
      The user dropped the joint fit from `src/` (M51), and §8.1, §8.4–8.6, §8.9, M10, M50 and
      the C3, C9, C11 and C13 rows were amended.
  - **What each method does.**
    - **`fit`:**
      - checks the lengths, the exposure and that y is one-dimensional;
      - uses ones without an exposure, so both settings take one path;
      - fits the features, with `X` reassigned as the sibling models do;
      - builds `TotalInputs`, each array a fresh, writable float64 copy, with the prior center
        $\log(\sum_b C_b / \sum_b A_b)$ (the log of the mean total without an exposure);
      - samples, then sets `parameter_draws_`, `diagnostics_`, `feature_transformer_`,
        `feature_names_` and `use_exposure_` together.
    - **`predict`** is numpy only, $\mathbb E[\mu_b]$:
      - `np.exp(log_mean)` is `(n_draws, n_rows)`;
      - its mean over axis 0 is `(n_rows,)`;
      - it follows `use_exposure_`, and selects X's columns by `feature_names_`.
  - **The user's decisions (dialog):**
    - **The joint fit leaves `src/`** (M51).
    - **Only checks for what would otherwise pass silently** (base.py's rule). Fable ran each
      bad input through the real sampler without its check.
      - Kept: the exposure check, the one-dimensional y (a 100 × 1 table broadcast to 100 × 100
        terms and fitted), and `check_consistent_length`. Pyro's plate raises "Shape mismatch
        inside plate" for most mismatches, but an X of one row with 100 totals fitted silently.
      - Dropped: no child in any row. NUTS raises "cannot find valid initial params" (asked
        first in the first version, where it was kept).
      - A NaN in y is left to preprocessing.
    - **`feature_names_`**, the project's `FeatureTransformer`'s name for the same list.
    - **`predict` selects by name:** without a transformer, reordered columns had given other
      numbers silently.
    - **`predict`'s arithmetic is tested on two hand-written draws.**
  - **20 + 20 is too short to move a chain.** The reviewer saw 1 distinct draw, a NaN R-hat and
    15–20 divergences; M32 and M22 allow this. With one distinct draw the mean of μ equals μ at
    that draw, hence the hand-written draws.
  - **Tests.**
    - **`tests/unit/test_modeling_bayesian_total.py`, 14 cases:**
      - the log density against scipy (×2);
      - the prior center, with and without the exposure (×2);
      - a missing exposure raises;
      - a one-column y raises;
      - a one-row X against a longer y raises;
      - a failed run leaves a fitted model as it was;
      - fit hands the sampler the fitted features, the log exposure and the totals, and
        `predict` centers new rows on the training means;
      - the inputs are fresh, writable float64 arrays;
      - integer columns become floats;
      - predict's arithmetic, with and without the exposure, and reordered columns (×2);
      - predict follows how the model was fitted.
    - **The test double:** `_HandWrittenDrawsSampler`, a `NutsSampler` whose `sample` records
      its inputs and returns two fixed draws, stands in for NUTS where the sampling does not
      matter. One test runs real NUTS at 20 + 20: predict follows how the model was fitted,
      the only end-to-end fit with an exposure.
    - **Contract example:** 200 rows, Poisson totals, one chain of 20 + 20, no exposure (M38).
  - **Reviews (Fable 5.2):**
    - **First version:** the plan and the code reviews found no error. Applied from them: the
      predict-follows-the-fit test, the integer-columns test and the one-dimensional check.
      Each test was checked by mutation.
    - **Rework:** a design consult on the user's four points, a plan review (the silent
      one-row case, five missed places in this document, a simpler test double), and a code
      review before the checks: no bug in `src/`; 22 mutations of `total.py` run, six survived
      (what `fit` hands the sampler, the transformer fitted at `fit` used by `predict`), so one
      test was added; the double replaced real NUTS where the sampling does not matter.
  - **The plan's ids out of the code (the user, dialog).** The decision numbers (M16, M38, …)
    and section marks came out of the comments and docstrings of the bayesian subpackage and
    its two test files: each comment keeps its reason in plain words, and each module's top
    docstring keeps one link to the plan. About 30 places; Models 1 and 2 had 4.
  - **Library facts (pandas 3.0.5, sklearn 1.9.0):**
    - `np.asarray` of a frame or a Series is read-only and shares memory;
      `np.array(..., dtype=float)` gives a writable copy;
    - `check_is_fitted` sees the trailing-underscore attributes;
    - `clone` copies the nested sampler;
    - a fit and predict run clean under warnings as errors.
  - **Checks:**
    - **First version, each run once:** ruff (a first call passed the file list as one word in
      zsh and checked nothing), mypy (31 files, no issue), the total's tests (14 passed), the
      contract test (27 passed).
    - **Rework, each run once:** ruff (lint passed; the formatter rewrapped the total's test
      file), mypy (31 files, no issue), the total's tests (14 passed in 3.8 s), the contract
      test (27 passed in 4.5 s). The sampler's test file changed in comments only and was not
      rerun.
- **C4 (2026-12-14, Opus 5.5).** The simulation helper `tests/unit/bayesian_simulation.py` and the
  total's first recovery case in `test_modeling_bayesian_total.py`, marked slow. Tests only.
  - **The user's decisions (dialog):**
    - **Real buildings, simulated children** (fake-data simulation on the real predictors, the
      Bayesian workflow's practice). The user asked why buildings should be invented at all.
      `simulated_buildings` runs the project's simulator as notebook 03 does (150 neighborhoods,
      rate 9.0) and picks 913 buildings at random. Their real apartments are the exposure and the
      real total's 10 columns (`count__log_excess_household`'s plan) are the features. Only the
      totals are drawn, by `simulate_totals`, from §3's equation. No real child count is used, so
      no data set is looked at. This settled the apartments too: the user had first asked for a
      probe fitting log-normal, gamma, negative binomial and other distributions to the
      apartments by AIC; with real buildings nothing is fitted, and no probe ran.
    - **913 buildings**, the training size: the posterior is as precise as the real fit's.
    - **The true β is the training fit's** (A2's separate total on these columns, rounded to 2
      decimals).
    - **Interactions** (Model 2's room share × household size and × SES sets) are left to the
      feature shortlist at D3: in this test an interaction is one more column, with no new code
      path.
  - **Settled by consequence:** β0 = −0.41, A2's intercept for these columns (the daycare column
    and the indicators are not centered, so β0 is the rate at zero features; the simulated
    totals give 0.840 children per apartment, as training). δ = 0.058, the training value by
    moments; the true log(1/δ) = 2.847 is computed from it.
  - **The result** (one fit, 4 chains of 500 + 500, 21 s; seeds: buildings 0, totals 0, sampler 0):

    | Parameter | True | Posterior mean | Posterior SD | SDs off |
    |---|---|---|---|---|
    | intercept | −0.41 | −0.391 | 0.030 | +0.64 |
    | ses | 0.03 | 0.015 | 0.017 | −0.85 |
    | median_age | −0.06 | −0.068 | 0.019 | −0.41 |
    | avg_household_size | 0.49 | 0.463 | 0.021 | −1.30 |
    | 4_rooms_share | 0.03 | 0.008 | 0.015 | −1.42 |
    | 5_rooms_share | 0.08 | 0.072 | 0.017 | −0.46 |
    | 6_rooms_share | 0.08 | 0.065 | 0.029 | −0.53 |
    | n_daycares_500m | −0.01 | 0.001 | 0.013 | +0.86 |
    | school_status_existing | 0.10 | 0.067 | 0.029 | −1.16 |
    | school_status_planned | −0.02 | −0.056 | 0.036 | −1.02 |
    | project_type_new_area | 0.27 | 0.262 | 0.023 | −0.34 |
    | log(1/δ) | 2.847 | 2.673 | 0.073 | −2.40 |

    Diagnostics: worst R-hat 1.0016, smallest effective sample size 1,143, 0 divergences.
  - **Reading.** Every value is within 3 posterior SDs (M48) and the diagnostics meet M22's
    limits. The largest gap is the building noise, 2.4 SDs: the fit puts δ at 0.069 against the
    true 0.058, a little more noise than simulated. With 12 values, a largest gap of 2.4 or more
    happens about one time in five by chance. One seed cannot tell chance from a small
    sampler or prior effect; C15 runs every recovery case again, and the later cases (C5, C7)
    fit δ again.
  - **Reviews (Fable 5.2):** the plan (sound; five small points applied: the plain pytest call,
    β aligned by name with `pd.Series(...)[X.columns]`, log(1/δ) computed, the totals a float
    Series, clearer names), and the code before the checks (sound; the NB2 draw checked on 2
    million draws, the transformer equal to notebook 03's, the 913 rows equal to the
    notebook's city, an ignored exposure would fail by about 3.6 on the intercept). Applied:
    one line wrapped for the formatter, `_real_total_feature_transformer`'s name, the table
    printed once, a clearer β0 comment, and C3's `log_prob_sum().item()` written as `float(...)`
    (the one mypy error in the file, outside the configured scope until now). For later: when
    a second recovery case needs the truth-beside-posterior table, it moves into the helper.
  - **Checks, each run once:** ruff (lint passed, the formatter changed nothing), mypy on the two
    files (no issue), the total's tests with `-rP` (15 passed in 25 s; the recovery case 21 s).
    pytest has no `addopts`, so the slow case runs in every full-suite run.
- **C5 (2026-12-15, Opus 5.5).** The size coefficient θ in `BayesianTotalModel`: the setting
  `size_coefficient` (default `False`; `fit` raises without `use_exposure`, since θ would
  otherwise multiply zeros), `TotalInputs.log_exposure_center` (the training mean of
  log(apartments); `None` without θ, and then no θ site), the site `total_size_coefficient`
  with §3's prior N(0, 0.5²), and the fitted `log_exposure_center_`. `predict` adds θ (log A −
  the training center) per draw and follows the fitted state, not the current setting. The
  neighborhood fields of §8.4 stay for C7.
  - **What the training data show** (observable only; `.mlflow-check/model3/c5_size_data.py`
    → `c5_size_data.out`, checked by an independent reviewer (Fable 5.2: sound; clustered
    standard errors, `duplicates="drop"` and a clearer name applied), run once during
    planning, saved afterwards as it ran). Children per apartment by fifths of size: 0.86,
    0.85, 0.92, 0.90, and 0.77 in the largest fifth (47–160 apartments). An NB2 GLM with the
    offset and δ = 0.058: size alone θ = −0.096 (95% CI by neighborhood −0.197 to 0.006); with
    the real total's 10 features θ = −0.005 (SE 0.023; by neighborhood −0.062 to 0.052). Given
    the features, children are proportional to apartments; the large buildings' lower rate
    comes with fewer 5- and 6-room apartments (correlation with size −0.19) and more new-area
    projects (+0.13). Adding θ moves no feature coefficient by more than 0.002 and leaves the
    intercept at −0.409, so C4's true β and β0 stay.
  - **The user's decision (dialog): the true θ is −0.10**, the size-alone slope: plausible, and
    about 4 posterior SDs from 0, so the case shows θ is found and told apart from
    "proportional". Not chosen: the training fit's −0.005 (a model that never learned θ would
    pass); −0.25 (farther from the data).
  - **Tests** (`test_modeling_bayesian_total.py`, 19 cases): the log density against scipy
    gains a θ = 0.3 case; the size term is centered on the training mean of log(apartments),
    in the inputs, the fitted attribute and `predict` on rows three times as large (whose own
    mean is larger by log 3), also after `set_params(size_coefficient=False)`; no center
    without θ; θ without the exposure raises, an exposure passed. `simulate_totals` gains a
    required `size_coefficient`, centered on the buildings' own mean of log(apartments), as
    `fit` centers on its rows.
  - **The recovery case** (fitted with θ; same buildings and seeds; 4 × (500 + 500), 25 s for
    the file):

    | Parameter | True | Posterior mean | Posterior SD | SDs off |
    |---|---|---|---|---|
    | intercept | −0.41 | −0.460 | 0.029 | −1.70 |
    | ses | 0.03 | 0.063 | 0.016 | +2.06 |
    | median_age | −0.06 | −0.037 | 0.019 | +1.26 |
    | avg_household_size | 0.49 | 0.518 | 0.020 | +1.44 |
    | 4_rooms_share | 0.03 | −0.002 | 0.015 | −2.22 |
    | 5_rooms_share | 0.08 | 0.057 | 0.017 | −1.37 |
    | 6_rooms_share | 0.08 | 0.023 | 0.028 | −2.07 |
    | n_daycares_500m | −0.01 | −0.024 | 0.013 | −1.16 |
    | school_status_existing | 0.10 | 0.166 | 0.027 | +2.47 |
    | school_status_planned | −0.02 | 0.011 | 0.036 | +0.87 |
    | project_type_new_area | 0.27 | 0.307 | 0.023 | +1.62 |
    | log(1/δ) | 2.847 | 2.819 | 0.076 | −0.37 |
    | θ | −0.10 | −0.122 | 0.022 | −1.02 |

    Diagnostics: worst R-hat 1.0032, smallest effective sample size 1,342, 0 divergences.
  - **Reading.** Every value is within 3 posterior SDs (M48), and the diagnostics meet M22's
    limits. θ is learned from the data: its posterior SD is 0.022 against the prior's 0.5, and
    its mean is 5.6 SDs from 0. As a group the gaps are larger than C4's: the sum of squared SDs
    off is 33.9 against 14.5 at C4, with 13 expected. The parameters are correlated, so that
    sum spreads much wider than for independent ones: the intercept moved down while the
    uncentered indicators moved up, one shift of correlated parameters rather than many. The
    simulated totals differ from C4's (other means, the same seed). One seed cannot tell this
    from a small sampler effect; C15 runs every recovery case again. The 3-SD rule alone would also pass a θ left at its prior; the
    log-density test guards that.
  - **The user's follow-up questions** (answers verified by Fable 5.2):
    - **Center on the median, since the apartments are skewed?** The center changes no
      prediction and not θ: moving it only shifts β0, by θ × 0.074 for the median. The log
      removes most of the skew: the middle 90% of buildings spans 14 apartments below and 68
      above the median on the raw scale, 0.56 and 1.12 on the log scale, and the mean–median
      gap shrinks from 23% (40.5 against 33) to 7% (the geometric mean 35.5 against 33). The
      mean keeps β0 and θ nearly uncorrelated (about −0.15; about −0.3 at the median; exactly 0
      only at the NB2-weighted mean, about 39 apartments); neither matters to NUTS here. **The
      user: keep the mean.**
    - **How big is the effect, and does it help?** Not significant given the features (−0.005,
      interval −0.06 to +0.05). It moves a typical prediction by ±0.24% (about 0.07 of a child;
      0.9 at most, on the 160-apartment building); the shift itself changes the total's RMSE
      by about 0.01 (at most 0.1–0.2), while the fitted θ's own uncertainty (SD about 0.025)
      costs about +0.03 to +0.05. Its value is as a test of "proportional to size". **The
      user: keep it for now, and consider dropping it at D3 if it is still not significant
      (M52).**
  - **Reviews (Fable 5.2):** the plan (sound; applied: the raise test's `match=` with an
    exposure passed, the 13-value count of the rule's 3.5%, the `fit` docstring, the log of the
    exposure taken once; θ's posterior SD in the reading) and the code before the checks (no
    correctness error; every new line of `total.py` caught by a named mutation; one line
    restored to its three-line form for the formatter).
  - **Checks, each run once:** ruff (lint passed; the formatter rewrapped two files), mypy on
    the three files (no issue), the total's tests with `-rP` (19 passed in 25.7 s), the
    contract test (27 passed in 5.0 s).
- **C6 (2026-12-15 to 16, Opus 5.5).** `modeling/bayesian/neighborhood_effect.py`:
  `NeighborhoodEffect`, the hierarchical neighborhood effect as a component of each step of the
  model (M53–M56, §8.3), exported from `modeling/bayesian/__init__.py` and `modeling/__init__.py`.
  The total is unchanged (C7).
  - **Four versions, each reviewed by the user.**
    - **First:** §8.3 as B0 wrote it, a frozen record `Neighborhoods` (level, id column, ids)
      with `from_training_rows`, `without_id_column`, `positions`, a static `pyro_effects`
      and `effects_at_rows` (rules zero, expected $\sigma^2/2$, drawn from
      $\mathcal N(0, \sigma^2)$). The user chose in the dialog that it return one effect per
      building. 16 tests passed. Rejected: the effect should be a component added to each
      step; the id column dropped by the steps; its own `fit` and `predict`; unclear names
      ("positions", "site"), `to_event` calls and unseen rules; every dimension written down.
    - **Second:** `NeighborhoodEffect`, `fit`, `transform`, `sample_total`, `sample_split`,
      `predict(draws, half, ids)`; the unseen rules decided (M54). 10 tests passed. Reviewed:
      `random_state` should default to `None`; `transform` is only a mapping to an index;
      "split" differs from Model 2's "probability"; the step belongs in the constructor under a
      better name than "half"; one sample method; meaningful names (not `numbers`, `picked`);
      why a generator per unseen neighborhood.
    - **Third:** the methods below, under that version's names. Reviewed: `add_to` only should
      create the effect, the step's model adding it; `indices_of`, `building_effects` and
      `buildings` are poor names; audit every other name.
    - **Fourth, this one:** the fourth pass below.
  - **What each method does** ($J$ neighborhoods seen, $n$ buildings, $D$ draws, $K-1 = 2$ free
    cohorts; $u_j = \sigma z_j$; every shape is in §8.3 and in a comment on its line):
    - **`fit(neighborhood_ids)`:** `neighborhoods_`, (J,), in order of first appearance;
      raises on an unknown `step` or `unseen`, which would otherwise show late or never.
    - **`indices_of(neighborhood_ids)`:** each building's neighborhood index $j[b]$, (n,), −1
      if not seen at fit.
    - **`add_to(linear_predictor, neighborhood_indices)`:** σ ~ HalfNormal(0.5) and $z$ in the
      plate `<step>_neighborhoods`, both of the shape the predictor has per building: () for
      the total's $\log\mu$ (n,), (K − 1,) for the probability step's free scores (n, K − 1),
      an event over the cohorts; returns the predictor plus σ z at the indices.
    - **`predict(parameter_draws, neighborhood_ids)`:** σ z per draw at each building's
      neighborhood, (D, n) or (D, n, K − 1). For an unseen neighborhood, by `unseen`: an error
      naming the ids, zero, or "drawn": a random stream per unseen id from
      `SeedSequence(random_state, spawn_key=(crc32(id),))` picks a donor neighborhood per draw,
      `donor_indices` (D,), and the id's buildings take `donor_effects`, (D,) or (D, K − 1).
  - **The user's decisions (dialog):**
    - **The component** (M53); **one spread per free cohort** (M55).
    - **The unseen rules** (M54), after three rounds of formulas: "no adjustment", the exact
      mean $e^{\sigma^2/2}$ (the log-normal mean by completing the square; +0.7% at σ ≈ 0.12),
      and the two kinds of draw step by step. Chosen: `"error"` (the default), `"zero"`,
      `"drawn"` from an **existing** neighborhood. A claim of the session, that existing
      neighborhoods spread too narrowly because of shrinkage, was wrong and corrected (Fable
      5.2): shrinkage narrows the posterior means, not the per-draw values.
    - **Equally likely donors, not weighted by buildings** (the user asked whether large
      neighborhoods should weigh more). The model's unit is the neighborhood: a new one is one
      more sample from the population of neighborhoods, each existing one counting once (brms's
      practice). Large neighborhoods already weigh more through their precise draws; weighting
      the pick would answer "the neighborhood of a random existing building" and pull new
      neighborhoods toward the large ones' effects. Training neighborhoods have 1–13 buildings.
    - **The third pass:** the step named "probability", as in Model 2 (M56); `step` in the
      constructor, checked by the model (C7, C10); one stream per unseen neighborhood with
      `random_state=None` by default; the module named after its class.
  - **Reviews (Fable 5.2).** The redesign (sound; the plate form and both steps in one trace
    checked in Pyro 1.9.1); each plan (a batch-dependent "drawn" fixed before code; the method
    named `indices_of`, its first name clashing with the argument; `step` checked at `fit`); the
    dimension tables, every shape run with J = 3, n = 5, D = 4, K − 1 = 2; each code version
    (second: two test bugs and a message bug fixed before the run; third: 27 mutations, all
    killed; applied: one missing shape comment, the stream-key comment, `unseen` checked at
    `fit`, no hard-coded J and D in the test helper, comments above long lines).
  - **The fourth pass (2026-12-16).** The Pyro method only creates the effect:
    `pyro_effects(neighborhood_indices, *, effect_shape)` samples σ and $z$ of `effect_shape`
    (`()` for the total, `(K − 1,)` for the probability step, which the component cannot know)
    and returns σ z at each building's index, (n,) or (n, K − 1); C7's `pyro_model` adds it to
    $\log\mu$. An instance method returning one value per building, unlike the first version's
    rejected static `pyro_effects`.
    - **The user's choices (dialog):** each building's effect, not each neighborhood's (it
      matches `predict_draws`, and the −1 hazard stays in the component), named
      `pyro_effects` (`sample` would be a third meaning beside `pyro.sample` and
      `NutsSampler.sample`); `get_neighborhood_indices` (it wraps pandas' `get_indexer` and
      returns what callers call `neighborhood_indices`); `building_indices` for one unseen
      neighborhood's buildings (they index buildings, not neighborhoods).
    - **`predict` → `predict_draws`**, decided from practice at the user's ask: sklearn's
      `predict` gives one value per row and other outputs are `predict_<kind>`
      (`predict_proba`); brms's `posterior_linpred` returns draws × rows; the models' `predict`
      returns a mean. Still the fit/predict pair, named for its draws.
    - **Renames from a Fable 5.2 audit**, one vocabulary (`neighborhood_indices` 0 … J − 1,
      `building_indices` 0 … n − 1, codes from `factorize`): `unseen` → `unseen_neighborhoods`,
      `neighborhoods_` → `neighborhood_ids_`, `building_effects` →
      `neighborhood_effects_per_building`, `is_unseen` → `is_in_unseen_neighborhood`,
      `unseen_ids`/`unseen_id_codes` → `unseen_neighborhood_ids`/`unseen_neighborhood_codes`,
      `donor_indices` → `donor_neighborhood_indices`, `n_cohort_dimensions` →
      `n_event_dimensions`; the tests' constants `TOTAL_…` beside `PROBABILITY_…`.
    - **Reviews (Fable 5.2):** the plan (the places in this document to update, `predict_draws`'
      library facts, `TOTAL_PARAMETER_DRAWS` rather than `TOTAL_DRAWS`) and the code (no
      correctness error; no old name left; applied: σ's event shape pinned by a test, the
      Pyro test named for its return, two wordings).
    - **Checks, each run once:** ruff (lint passed; the formatter rewrapped both files), mypy
      (one error in the new test: a trace site's `fn` is typed as a callable; narrowed with
      `isinstance`, first wrongly against Pyro's `TorchDistribution`, which Pyro's `HalfNormal`
      is not, so the test file failed 2 of 12; then against torch's `Distribution`: mypy clean,
      12 passed in 2.6 s), the contract test (27 passed in 3.8 s).
    - **After the user's questions on the added axes:** `scales[:, None]` is needed in
      `predict_draws` only (σ (D,) must meet z (D, J) on the draws, not on J; inside
      `pyro_effects` there is no draw axis); the donor's `[:, None]` repeats one donor per
      draw over the neighborhood's m buildings, now a named step,
      `donor_effects_for_buildings` (the user's choice). ruff, mypy and the test file once
      more: clean, 12 passed in 3.2 s.
  - **Library facts:** `pd.factorize(..., use_na_sentinel=False)` turns `None` and NaN into one
    missing id, `nan`; `get_indexer` gives −1 for an unseen id; a plate is a `"sample"` site in
    the trace; `to_event(0)` returns the distribution unchanged; `SeedSequence(None or int,
    spawn_key=(k,))` equals `spawn()`'s k-th child; fancy indexing returns a copy.
  - **Tests** (`tests/unit/test_modeling_bayesian_neighborhood_effect.py`, 12 cases, no NUTS;
    named as in the fourth pass):
    - the indices in order of first appearance, and −1; a misspelled `step` raises;
    - `pyro_effects` for both steps: the shapes and event shapes from the priors, the plate on
      $z$, σ z at repeated, out-of-order indices, the log density against scipy;
    - a seen neighborhood's effect, both steps;
    - `"error"` names the id; `"zero"`;
    - `"drawn"`: the id's own donors, shared within a neighborhood, the same alone and in a
      batch, following `random_state`; without a seed, values among that draw's seen effects
      and still shared; a missing id as its own neighborhood; one donor for both cohorts;
    - an unknown unseen rule raises at `fit`.
  - **Checks of the third version, each run once:** ruff (lint passed; the formatter rewrapped
    the test file), mypy (4 files, no issue), the new test file (12 passed in 3.1 s), the
    contract test (27 passed in 3.4 s). The second version's checks had passed too (10 and
    27); the first's (16 and 27).
- **C7 (2026-12-16, Opus 5.5).** The hierarchical total: `BayesianTotalModel` takes the settings
  `neighborhood_effect` (a `NeighborhoodEffect` or `None`) and `neighborhood_column`;
  $\log\mu_b$ gains $u_{j[b]} = \sigma_u z_{j[b]}$. `TotalInputs` gains `neighborhood_effect`
  (fitted) and `neighborhood_indices` (n,), and the model the fitted attributes
  `neighborhood_effect_` and `neighborhood_column_`.
  - **What each method does.**
    - **`fit`:**
      - It raises on an effect without a column, or on one whose `step` is not `"total"` (it
        would name its parameters `probability_*`).
      - With a column, it reads the ids and drops the column before the features, at every
        level, so one X serves every variation. An integer id would otherwise enter the matrix
        product as a number.
      - With an effect, it fits a clone on the ids and maps each building to its index.
      - It sets both new attributes with the others, after the sampling.
    - **`pyro_model`:** adds `pyro_effects(indices, effect_shape=())`, (n,), to $\log\mu$,
      outside the buildings' plate.
    - **`predict`:** adds `predict_draws(parameter_draws_, X[neighborhood_column_])`, (D, n), to
      $\log\mu$ before `exp` and the mean over the draws. An unseen neighborhood follows the
      component's rule.
      - It drops no column: the features are picked by `feature_names_`, which leave the id
        out. A transformer also ignores unlisted columns, so a drop there was dead code (Fable's
        mutation check).
  - **The user's decisions (dialog):**
    - **Each half reads and drops its own id column, and keeps the name it was fitted with.**
      The user asked twice whether Model 3 or `NeighborhoodEffect` should own the column.
      - Each half is also fitted alone: the tuning run's 6 totals and 3 probability steps, with
        only `fit(X, y, exposure)`.
      - Model 3 handing the ids down would need the `groups` argument M14 turned down.
      - With neighborhoods ignored there is no effect object, yet the column must still be
        dropped.
      - So Model 3 (C11) passes the same X to both halves. `neighborhood_column_` follows the
        class's rule that a setting changed after fit cannot change a prediction.
    - **The recovery case does not fit θ**: one new thing per case.
    - **The true σ_u, "rely on the data and best practices": 0.12**, P2's observable spread for
      the linear total.
      - A building's log noise is about 0.30, so 6 buildings know their neighborhood to about
        0.12: a credibility of about 0.5, as P2's 0.47.
      - σ_u's posterior SD was expected at about 0.014; it came out at 0.017.
  - **Tests** (`test_modeling_bayesian_total.py`, 30 cases):
    - **The log density against scipy** gains a neighborhood case (half-normal σ_u, normal z, σ
      z[j] in log μ), the only check that `pyro_model` adds the effect.
    - **The id column never enters the design matrix**, with and without an effect. The ids
      20, 10, 30 are integers whose indices 0, 1, 2 differ from them.
    - **Fit hands the sampler each row's index and a fitted copy**, and the setting stays
      unfitted; without an effect the sampler gets `None`.
    - **The two settings' errors.**
    - **Predict adds each row's effect per draw**, on hand-written draws, and is unchanged after
      `set_params` clears both settings.
    - **An unseen neighborhood under `"zero"`** gets no effect, while the seen rows keep theirs.
    - **A failed refit leaves the effect as it was**, on reordered ids.
    - **Simulation helper** (`bayesian_simulation.py`):
      - `simulate_totals` gains a required `neighborhood_effects` (n,).
      - C4's table moved into it as `posterior_beside_truth`, matched by name, so a missing
        name gives NaN and fails.
      - C4's case on it reproduced C5's table to the last digit.
  - **The recovery case** (913 real buildings in 149 neighborhoods, 1–13 each; the true $z_j$ by
    sorted id, seed 0; 4 × (500 + 500); about 2 min):

    | Parameter | True | Posterior mean | Posterior SD | SDs off |
    |---|---|---|---|---|
    | intercept | −0.41 | −0.422 | 0.040 | −0.31 |
    | ses | 0.03 | 0.054 | 0.022 | +1.07 |
    | median_age | −0.06 | −0.075 | 0.026 | −0.58 |
    | avg_household_size | 0.49 | 0.502 | 0.026 | +0.44 |
    | 4_rooms_share | 0.03 | 0.000 | 0.016 | −1.90 |
    | 5_rooms_share | 0.08 | 0.066 | 0.017 | −0.84 |
    | 6_rooms_share | 0.08 | 0.075 | 0.029 | −0.17 |
    | n_daycares_500m | −0.01 | −0.008 | 0.017 | +0.14 |
    | school_status_existing | 0.10 | 0.117 | 0.038 | +0.44 |
    | school_status_planned | −0.02 | −0.032 | 0.048 | −0.26 |
    | project_type_new_area | 0.27 | 0.309 | 0.027 | +1.44 |
    | log(1/δ) | 2.847 | 2.736 | 0.079 | −1.41 |
    | σ_u | 0.12 | 0.115 | 0.017 | −0.33 |

    - **The neighborhoods' effects:** 95.3% of the 149 true $u_j$ lie inside their 95%
      intervals, matched by id (the rule asks at least 90%).
    - **Diagnostics:** worst R-hat 1.0017, smallest effective sample size 785, 0 divergences.
  - **Reading.**
    - **All three rules pass:** every value lies within 3 posterior SDs, the effects' coverage
      holds, and the diagnostics meet M22's limits.
    - **σ_u is learned from the data:** 6.7 posterior SDs above 0, against a prior SD of 0.30.
      A guard asserts more than 3, since a σ_u left at its prior would pass the 3-SD rule.
    - **Wider posteriors, as expected:** the neighborhood-level SES and median age, the
      intercept and the school indicators have posterior SDs 1.3–1.4 times C5's, because they
      now share information with u.
    - **Coverage:** 95.3% sits at the nominal level.
  - **Reviews (Fable 5.2).**
    - **The plan:** sound. Applied: ids that differ from their indices, the truth matched by id
      and not by position, the column name kept at fit (put to the user), no zeros term, a stop
      if a limit is missed, and two docstrings.
    - **The code, before the run:** no correctness bug.
      - What it checked: the plates' shapes on the 913 buildings, the int64 indices, pickling to
        two loky workers, and C4's refactor (identical data and 13 values).
      - Mutations: 13 run, 11 caught. The two that survived led to two changes: `predict`'s
        dead drop came out, and the failed-refit test came in.
      - Also applied: typed locals in `fit`, a typed test helper (no `type: ignore`), the
        index test split from the matrix test, and "effects" in place of "adjustments".
  - **Checks, each run once:**
    - ruff: lint passed; the formatter rewrapped the test file.
    - mypy on the subpackage and the two test files: 6 files, no issue.
    - The total's tests with `-rP`: 30 passed in 153 s.
    - The contract test: 27 passed in 5.0 s.

- **C8 (2026-12-16, Opus 5.5).** The fixed-effects level: `NeighborhoodEffect` takes the setting
  `level` (`"hierarchical"`, the default, or `"fixed_effects"`; M57), and `NutsSampler` the setting
  `full_mass` (M59). The total's code is unchanged; only two docstrings changed.
  - **The model at this level.** $u_j = s\,z_j$ with $s = 1$ fixed and $z_j \sim \mathcal N(0, 1)$,
    so $u_j \sim \mathcal N(0, 1^2)$; there is no σ site.
    - A neighborhood of $m$ buildings keeps the share $\lambda = s^2 / (s^2 + \tau^2/m)$ of what its
      buildings show ($\tau \approx 0.30$, a building's log noise). At $m = 6$: 0.985 here, against
      0.49 under a learned σ ≈ 0.12 (P2: 0.47).
    - A seen neighborhood's draws are its own $z_j$ per draw. An unseen one gets no effect under
      `"zero"` (M11), and `"drawn"` raises (M58).
  - **What each method does.**
    - **`fit`:** also raises on an unknown `level`, and on `"drawn"` at the fixed-effects level.
    - **`pyro_effects`:** under hierarchical, σ ~ HalfNormal(0.5) as before; under fixed effects,
      σ is the constant `FIXED_EFFECTS_SCALE = 1.0`. Then $z$ in its plate, and σ z at each
      building's index.
    - **`predict_draws`:** σ (D,) or (D, K − 1) with an axis for J under hierarchical, and the
      number 1 under fixed effects; then σ z and the unseen rules, unchanged.
    - **`NutsSampler.run_chain`:** `NUTS(pyro_model, full_mass=self.full_mass)`.
  - **The user's decisions (dialog):**
    - the setting's name, values and default (M57);
    - "drawn" refused at this level (M58);
    - the two neighborhood recovery cases on shared helpers;
    - after the failed first run, a probe of a dense mass matrix: the user keeps the
      fixed-effects level in any case;
    - the dense matrix as a sampler setting, with the usual 500 warmup steps (M59).
  - **Tests:**
    - **`test_modeling_bayesian_neighborhood_effect.py`, 17 cases (+5):**
      - the fixed level's Pyro parameters for both steps: no σ site; z's shape, event and plate;
        z returned at the indices; the log density $\sum \log \mathcal N(z; 0, 1)$ against scipy;
      - its `predict_draws` on draws holding z only;
      - an unknown level raises at fit;
      - "drawn" at the fixed level raises at fit.
    - **`test_modeling_bayesian_total.py`, 32 cases (+2):**
      - the unseen test is parametrized by level: under "zero" an unseen neighborhood gets the
        features' prediction, and the seen rows get σ z or z;
      - `_neighborhood_case` and `_coverage_and_correlation_of_the_effects` are shared by the two
        neighborhood recovery cases. C7's case reproduced C7's table to the last digit.
  - **The recovery case** (C7's 913 buildings in 149 neighborhoods and true effects, σ_u = 0.12;
    `NutsSampler(full_mass=True)`, 4 × (500 + 500); 162 s in the probe, 195 s in the test):

    | Parameter | True | Posterior mean | Posterior SD | SD in C7 (hierarchical) | SDs off |
    |---|---|---|---|---|---|
    | intercept | −0.41 | −0.414 | 0.173 | 0.040 | −0.02 |
    | ses | 0.03 | 0.016 | 0.102 | 0.022 | −0.14 |
    | median_age | −0.06 | −0.118 | 0.118 | 0.026 | −0.49 |
    | avg_household_size | 0.49 | 0.403 | 0.117 | 0.026 | −0.74 |
    | 4_rooms_share | 0.03 | −0.007 | 0.016 | 0.016 | −2.27 |
    | 5_rooms_share | 0.08 | 0.070 | 0.018 | 0.017 | −0.53 |
    | 6_rooms_share | 0.08 | 0.066 | 0.031 | 0.029 | −0.45 |
    | n_daycares_500m | −0.01 | 0.010 | 0.086 | 0.017 | +0.24 |
    | school_status_existing | 0.10 | 0.070 | 0.147 | 0.038 | −0.20 |
    | school_status_planned | −0.02 | −0.045 | 0.176 | 0.048 | −0.14 |
    | project_type_new_area | 0.27 | 0.291 | 0.036 | 0.027 | +0.59 |
    | log(1/δ) | 2.847 | 2.744 | 0.082 | 0.079 | −1.25 |

    - **The neighborhoods' effects:** 99.3% of the 149 true $u_j$ lie inside their 95% intervals
      (mean width 0.91, against 0.35 hierarchical). The posterior means correlate 0.57 with the
      truth (0.61 hierarchical).
    - **Diagnostics:** worst R-hat 1.0067 (the dispersion), smallest ESS 1,550, 0 divergences.
  - **Reading.**
    - **All rules pass:** each value within 3 SDs, coverage at least 90%, correlation above 0.3,
      no σ among the draws, and M22's limits.
    - **M11's cost, measured:** the intercept and the six neighborhood-level coefficients have
      posterior SDs 3.7–5.0 times C7's. Only z's prior pins them. The building-level ones (room
      shares, project type, dispersion) are unchanged.
    - **The intervals are wide** at this level. Coverage alone would pass effects matched to the
      wrong ids, hence the correlation check (Fable). On the seven wide values the 3-SD rule is
      weak; the exact scipy tests carry the correctness.
  - **The first run's failure and the probe.**
    - **The first run:** with Pyro's default diagonal mass matrix, the fixed-effects case missed
      the limits (worst R-hat 1.108, ESS 31, 0 divergences). Its values, coverage (0.993) and
      correlation (0.577) passed. The intercept and the neighborhood-level coefficients trade
      off against the free effects along directions only the priors pin, and NUTS barely moved
      along them. Every other test passed (31).
    - **Probe `c8_dense_mass_probe.py` → `c8_dense_mass.out`** (the tests' own data; checked by
      Fable 5.2, who added the baseline arms and the 1500-step arm; run once):

      | Fit | Time | Worst R-hat | Smallest ESS | Limits |
      |---|---|---|---|---|
      | fixed effects, diagonal, 500 warmup | 101 s | 1.108 | 31 | missed |
      | hierarchical, diagonal, 500 warmup | 111 s | 1.0017 | 785 | met |
      | fixed effects, dense, 500 warmup | 162 s | 1.0067 | 1,550 | met |
      | hierarchical, dense, 500 warmup | 575 s | 1.0116 (σ_u) | 636 | missed |
      | fixed effects, dense, 1500 warmup | 189 s | 1.0006 | 2,503 | met |

    - **The verdict:** dense for the fixed-effects level only (M59). A fixed matrix follows a
      straight valley but not the curved funnel of a learned σ.
  - **Reviews (Fable 5.2).**
    - **The plan:** sound. Applied:
      - the mypy declarations of `scale` and `scales`;
      - the SD expectation corrected from "about twice" to 2–5 times;
      - the check that no σ is among the draws;
      - the unseen test parametrized, not copied;
      - three docstrings.
    - **The code, before the run:** no correctness bug; C7's data bit for bit the same. Mutations:
      σ still sampled, σ read at the fixed level, a scale other than 1, either check in `fit`
      removed, all caught. Effects matched to the wrong ids were not caught, which led to the
      correlation check. Also applied: two docstrings, and the interval width printed.
  - **Checks, each run once:**
    - **The first version:** ruff (lint passed, nothing reformatted), mypy (6 files, no issue),
      the effect's tests (17 passed in 2.9 s), the total's tests with `-rP` (31 passed, the
      fixed-effects recovery failed, 4.2 min), the contract test (27 passed in 4.2 s).
    - **After `full_mass`:** ruff and mypy (clean), the fixed-effects recovery case (passed in
      195 s, the probe's dense numbers to the last digit), the sampler's and the contract tests
      (36 passed in 20 s).

- **C9 (2026-12-16, Opus 5.5).** `modeling/bayesian/probability.py`: `ProbabilityInputs` (`X`,
  `intercept_prior_centers`, `counts`) and `BayesianCohortProbabilityModel`, §3's
  Dirichlet-multinomial split with neighborhoods ignored. Settings: `sampler`, `reference_cohort`
  (required, M60) and `feature_transformer`. It is exported from `modeling/bayesian/__init__.py`
  and `modeling/__init__.py`, and the contract test has its example. The neighborhood settings
  come at C10, `split_totals` at C12.
  - **What each method does** ($n$ rows, $P$ features, $K$ cohorts, $K-1$ free, $D$ draws):
    - **`pyro_model`:** the three priors (`probability_intercepts` (K − 1,),
      `probability_coefficients` (P, K − 1), `probability_log_concentration` ()); the free
      scores, (n, K − 1), with the reference's 0 appended last; the softmax, (n, K); and Pyro's
      `DirichletMultinomial(ξ p_b, total_count = each row's sum)` observed as `cohort_counts`
      in the plate `probability_buildings`.
    - **`fit`:** it raises on:
      - X and y of different lengths;
      - a y with fewer than two cohort columns (a Series included);
      - a reference not among y's columns;
      - a cohort without a child.

      It orders the counts with the free cohorts in y's order and the reference last, inside
      the fit only. It builds fresh float64 inputs with the centers $\log(n_k/n_{\text{ref}})$,
      samples, then sets `parameter_draws_`, `diagnostics_`, `feature_transformer_`,
      `feature_names_`, `cohorts_` and `reference_cohort_` together.
    - **`predict`:**
      - `features @ coefficients`: (n, P) @ (D, P, K − 1) gives (D, n, K − 1);
      - plus the intercepts, then the reference's 0 appended;
      - `scipy.special.softmax` over the cohorts, then the mean over the draws, (n, K);
      - a frame named in the fit's order, then selected by label into y's order, with X's
        index. It reads only the fitted cohorts and reference.
  - **The user's decisions (dialog):**
    - **The reference cohort is elementary, by a required setting** (M60). The user asked why
      high school and which is preferred. The answer: predictions are practically the same for
      any reference. Elementary is the largest cohort and the middle of the lifecycle, so the
      coefficients read as younger and older contrasts. High school had been the reference
      only as y's last column.
    - **The recovery case redivides each building's children.** The user asked twice what the
      totals were for. The answer: the targets are the three cohort counts, but a
      Dirichlet-multinomial must be told how many children it divides. Each of C4's 913
      buildings keeps its number of children from the simulated city; only the division is
      drawn. Not chosen: totals drawn from the total's equation, which would have touched the
      total's tests.
    - **The observed site is `cohort_counts`**: it names what is observed, as `total` does.
    - **The contract example reuses Model 2's count table** (`_cohort_counts()`, two cohorts,
      `reference_cohort="a"`). The user's question: any table of whole-number counts is valid
      Dirichlet-multinomial data.
  - **What ξ means, explained before the code.** A building of 34 children (0.84 per apartment
    × 40.5) expects 9.3 in kindergarten, with an SD of 2.60 under pure chance. At ξ ≈ 160, what
    the training buildings show (A2: log ξ 5.07, 118–226), the SD is 2.85 and the building's
    own share varies about ±3.5 points. At the prior's center ξ = 20 it would be 4.17 and ±9.7
    points.
  - **Library facts (Pyro 1.9.1, scipy 1.18, numpy 2.5):**
    - `DirichletMultinomial.log_prob` reads the total from the counts, but validation checks
      the counts against `total_count`, so the default 1 raises.
    - In the plate it has batch (n,) and event (K,), and its per-building log-probability
      equals scipy's `dirichlet_multinomial`. A building with 0 children adds 0.
    - numpy's `dirichlet` takes one vector: the helper draws gammas and divides by their sum.
    - `rng.multinomial` takes per-row integer totals and raises on float ones.
  - **Tests** (`tests/unit/test_modeling_bayesian_probability.py`, 9 cases). The data are 100
    rows, 4 features, cohorts kg, el, hs with el the reference in the middle, and 2
    hand-written draws:
    - the log density against scipy;
    - fit hands the sampler the fitted features, the reordered counts and the centers, and
      `predict` centers new rows on the training means;
    - predict's average of the shares: y's columns, X's index, reordered columns, the
      reference as fitted;
    - a one-cohort y or an unknown reference raises (×3);
    - a cohort without a child raises;
    - X and y of different lengths raise;
    - a failed refit with another reference and another column order leaves the model as it
      was;
    - fresh writable float arrays;
    - the slow recovery case.

    `bayesian_simulation.py` gains `simulate_cohort_counts`.
  - **The recovery case.** C4's 913 buildings, the 13 features of
    `probability__room_share_x_daycare`, each building's own number of children, and the
    division drawn with seed 0. The true values are A2's separate fit, converted exactly to
    the elementary reference ($\gamma_{\text{kg}} - \gamma_{\text{el}}$, $-\gamma_{\text{el}}$)
    and rounded. 4 × (500 + 500); 53 s for the file.

    | Parameter | Kindergarten: true / mean / SD / SDs off | High school: true / mean / SD / SDs off |
    |---|---|---|
    | intercept | −0.66 / −0.588 / 0.049 / +1.47 | 0.23 / 0.295 / 0.043 / +1.51 |
    | ses | 0.01 / 0.056 / 0.025 / +1.84 | 0.02 / 0.033 / 0.023 / +0.57 |
    | avg_household_size | −0.05 / −0.046 / 0.031 / +0.12 | 0.04 / 0.034 / 0.027 / −0.21 |
    | median_age | −0.15 / −0.199 / 0.029 / −1.69 | 0.14 / 0.092 / 0.025 / −1.95 |
    | 4_rooms_share | −0.07 / −0.036 / 0.043 / +0.79 | −0.01 / 0.000 / 0.040 / +0.25 |
    | 5_rooms_share | −0.06 / −0.048 / 0.045 / +0.28 | 0.07 / 0.095 / 0.040 / +0.61 |
    | 6_rooms_share | 0.01 / −0.153 / 0.079 / −2.05 | 0.06 / 0.033 / 0.069 / −0.40 |
    | n_daycares_500m | 0.06 / 0.023 / 0.019 / −1.91 | −0.06 / −0.053 / 0.018 / +0.41 |
    | school_status_existing | −0.02 / −0.077 / 0.045 / −1.29 | −0.03 / −0.106 / 0.038 / −1.99 |
    | school_status_planned | 0.20 / 0.191 / 0.052 / −0.18 | −0.34 / −0.472 / 0.050 / −2.66 |
    | project_type_new_area | 0.27 / 0.270 / 0.034 / −0.01 | −0.31 / −0.279 / 0.031 / +1.01 |
    | 4_rooms_share × daycares | 0.01 / 0.013 / 0.024 / +0.14 | 0.00 / 0.010 / 0.023 / +0.44 |
    | 5_rooms_share × daycares | 0.00 / 0.012 / 0.024 / +0.52 | −0.02 / −0.016 / 0.021 / +0.19 |
    | 6_rooms_share × daycares | −0.05 / 0.011 / 0.039 / +1.54 | 0.01 / 0.020 / 0.036 / +0.27 |

    log ξ: true 5.075, posterior 5.354 (SD 0.234), +1.19 SDs. Diagnostics: worst R-hat 1.0026,
    smallest effective sample size 1,419, 0 divergences.
  - **Reading.**
    - **All 29 values lie within 3 posterior SDs** and the diagnostics meet M22's limits.
    - **The largest gap**, planned school for high school at −2.66 SDs, lies away from 0, so
      it is not the prior's pull toward 0.
    - **Over 29 values** a largest gap of 2.66 or more happens about one time in five by chance.
      The sum of squared SDs off is about 42 against 29 expected; the parameters are
      correlated, as at C5 (33.9 against 13).
    - **ξ is learned from the data:** posterior SD 0.23 against the prior's 1.5.
    - **One seed.** C15 runs every recovery case again.
  - **The user's review of `probability.py`** (six notes; Fable 5.2 verified the answers):
    - **`reference_cohort` stays a `str`, not a `Literal`.** Cohort names are y's column labels,
      i.e. data: `n_elementary` here, `"a"` in the contract example. They are checked against
      y's columns at `fit`, as sklearn does with `pos_label`.
    - **`to_event(n)`** turns the n rightmost batch dimensions into one event:
      - `to_event(1)` for the intercepts, (K − 1,) = (2,): one vector parameter;
      - `to_event(2)` for the coefficients, (P, K − 1) = (13, 2): one matrix parameter.

      Under NUTS the log density is the same without it; what it says is what the parameter
      is. Comments added.
    - **ξ is the total of the Dirichlet's concentrations**, $\alpha_b = \xi\,p_b$. Calling it
      "the concentration" is standard (brms: the precision φ). **The user: keep the name**, with
      a comment.
    - **"Free scores" renamed (the user's choice):** `free_logits` (n, K − 1), each cohort's
      log-odds against the reference, $\log(p_{b,k}/p_{b,\text{ref}})$, Agresti's
      baseline-category logits; and `cohort_logits` (n, K), the softmax's input with the
      reference's 0. Not chosen: `log_odds` beside `logits`, which are synonyms and would hide
      K − 1 against K.
    - **The fit order is stored as `free_cohorts_`**, the draws' cohort axis in order, like
      `feature_names_` or sklearn's `classes_`. `predict` and the recovery case read it instead
      of recomputing it.
    - **The output.** The DM's outcome is counts that sum to $C_b$, with mean $C_b\,p_{b,k}$.
      `predict` returns the expected proportions $\mathbb E[p_{b,k}]$, as Model 2's step does.
      The composite's $\mathbb E[\mu_b]\,\mathbb E[p_{b,k}]$ is the exact posterior predictive
      mean, because the two halves share no parameter. Intervals need paired draws
      (`split_totals`, C12).
    - **Checks after the review, each run once:** ruff (lint passed, nothing reformatted), mypy
      (8 files, no issue), the probability tests with `-rP` (11 passed in 54 s; the recovery
      table equal to the first run's to the last digit; `.mlflow-check/model3/c9_review_tests.out`),
      the contract test (32 passed in 4.4 s).
  - **Reviews (Fable 5.2).**
    - **The plan:** sound. Applied:
      - integer totals for `rng.multinomial`;
      - a test that fit hands the sampler the fitted features;
      - the redundant real 20 + 20 test dropped (the contract's refit runs one);
      - 4 features, so a swapped axis changes a shape;
      - one y check;
      - §8.5's claim about Model 2 corrected.
    - **The reference change:** the conversion is exact, the numbers right. Applied: predict
      reorders by label and reads only the fitted values, the check order in `fit`, and the
      failed refit with another reference.
    - **The code, before the run:** no correctness bug. 27 of 27 mutations caught. All 29
      true values were recomputed from A2's draws; the transformer equals notebook 03's; the
      simulation's variances match the DM formula on 200,000 draws. Applied:
      - one conversion of y in `fit`;
      - the cohorts' order changed in the failed-refit test;
      - two clearer comments;
      - these document edits.
    - **For C15:** the diagnostics check is now copied in the total's and this test file, and
      could move into the helper.
  - **Checks, each run once:**
    - ruff: lint passed; the formatter rewrapped the two new files.
    - mypy on the subpackage, the helper and the two test files: 8 files, no issue.
    - The new test file with `-rP`: 11 passed in 53 s (`.mlflow-check/model3/c9_probability_tests.out`).
    - The contract test: 32 passed in 4.4 s.

- **C10 (2026-12-16, Opus 5.5).** The probability step's two neighborhood levels:
  `BayesianCohortProbabilityModel` takes the settings `neighborhood_effect` (a
  `NeighborhoodEffect` with `step="probability"`, or `None`) and `neighborhood_column`; each free
  cohort's logit gains $v_{j[b],k} = \sigma_{v,k} z_{j[b],k}$. `ProbabilityInputs` gains
  `neighborhood_effect` (fitted) and `neighborhood_indices` (n,), and the model the fitted
  attributes `neighborhood_effect_` and `neighborhood_column_`. The neighborhood component and
  the total are unchanged.
  - **The model** (the user asked for the equations before the code):

    $$G_{b,k} = \gamma_{0,k} + w_b^\top\gamma_k + v_{j[b],k}\ \ (k = \mathrm{kg}, \mathrm{hs}),\qquad G_{b,\mathrm{el}} = 0,\qquad v_{j,k} = \sigma_{v,k}\,z_{j,k},\quad z_{j,k} \sim \mathcal N(0, 1)$$

    σ_v ~ HalfNormal(0.5) per free cohort (hierarchical) or 1 (fixed effects). The effect moves
    the free logits only, $p_{b,k}/p_{b,\mathrm{el}} = e^{\gamma_{0,k} + w_b^\top\gamma_k}\,e^{v_{j[b],k}}$:
    the expected shares, never ξ.
  - **What each method does** ($n$ rows, $J$ neighborhoods, $K - 1 = 2$ free cohorts, $D$ draws):
    - **`fit`:** raises first on an effect without a column, or on one whose `step` is not
      `"probability"`; then C9's y checks. With a column it reads the ids and drops the column at
      every level; with an effect it fits a clone on the ids and maps each building to its index.
      Both new attributes are set with the others, after the sampling.
    - **`pyro_model`:** adds `pyro_effects(indices, effect_shape=(K − 1,))`, (n, K − 1), to the
      free logits, outside the buildings' plate, before the reference's 0 and the softmax.
    - **`predict`:** adds `predict_draws(parameter_draws_, X[neighborhood_column_])`,
      (D, n, K − 1), to the free logits per draw before the softmax; an unseen neighborhood
      follows the component's rule. It drops no column: `feature_names_` leave the id out.
  - **The user's decisions (dialog):**
    - **What the real buildings show, explained before the recovery cases.** A2's hierarchical
      split put σ_v at 0.031 and 0.022 (high school the reference then; about 0.02–0.04 under
      elementary), intervals 0.001–0.08; P2 found no neighborhood share in the split's errors. A
      neighborhood's ~208 children know its log-odds to about ±0.19 (kindergarten,
      $\sqrt{(1/57 + 1/80) \times 1.2}$; ±0.18 high school), so a spread of 0.03 keeps about 2%
      of what a neighborhood shows and cannot be told from 0.
    - **The true σ_v: 0.20 for both free cohorts.** The user asked for best practice, data-driven
      and not too strict; the priors are unchanged (the true value is the simulated city's). 0.20
      is typical under the prior (its 31st percentile; 0.03 is at its 5th) and matches the real
      data's resolution, so each neighborhood is pulled about halfway to 0, as in C7. About 7
      times what the real buildings show, said in the test's comment.
    - **The pass rules, per cohort (C7's and C8's):** each single value within 3 posterior SDs
      (M48); per free cohort at both levels at least 90% of the 149 true effects inside their 95%
      intervals and a correlation of the posterior means with the truth above 0.3; hierarchical:
      each σ_v more than 3 posterior SDs above 0; fixed effects: no σ among the draws; M22's
      limits. A correct model fails a case about 9–10% of the time (about 8% from the 3-SD rule,
      about 1% per cohort from coverage).
    - **The dense mass matrix's warmup: a probe first, then 1,500 steps (M61).** Fable's plan
      review found that at 500 steps Pyro learns the dense matrix from 200 draws for 327
      parameters. Probe `c10_dense_warmup_probe.py` → `c10_dense_warmup.out` (the recovery case's
      data; checked by Fable 5.2; run once):

      | Fixed effects, dense | Time | Worst R-hat | Smallest ESS | Divergences | Largest SDs off | Coverage kg / hs | Correlation kg / hs |
      |---|---|---|---|---|---|---|---|
      | 500 warmup | 1,255 s | 1.0066 | 1,497 | 0 | 1.59 | 0.980 / 0.980 | 0.604 / 0.647 |
      | 1,500 warmup | 1,399 s | 1.0018 | 1,534 | 0 | 1.64 | 0.980 / 0.973 | 0.606 / 0.645 |

      Both met the limits; 1,500 steps for the margin, at 11% more time.
  - **Tests** (`tests/unit/test_modeling_bayesian_probability.py`, 24 cases, +13):
    - the log density against scipy, parametrized ignored / with the effect (σ_v (2,) and z
      (3, 2), σ_v different per cohort so a swapped axis shows);
    - the id column never enters the design matrix, with and without an effect (integer ids
      20, 10, 30, whose indices differ from them);
    - fit hands the sampler each row's index and a fitted copy, the setting left unfitted;
      without an effect the sampler gets `None`;
    - the two settings' errors;
    - predict adds each row's effect per draw before the softmax, rows summing to 1, unchanged
      after `set_params` clears both settings;
    - an unseen neighborhood under `"zero"` gets the features' shares at both levels, the seen
      rows keep σ z or z, rows summing to 1;
    - a failed refit leaves the effect as it was, on reordered ids;
    - the three slow recovery cases on shared helpers (`_real_buildings`, `_simulated_y`,
      `_intercepts_coefficients_and_concentration`, `_neighborhood_case`,
      `_coverage_and_correlation_of_the_effects`, matched by id and by cohort name).
      `simulate_cohort_counts` gains a required `neighborhood_effects` (n, K − 1).
  - **The recovery cases** (C9's 913 buildings in 149 neighborhoods, their own numbers of
    children, true values as C9, true $v_{j,k} = 0.20\,z_{j,k}$ by sorted id, seed 0; 4 chains
    of 500 draws). The neighborhood-level coefficients and the intercepts (posterior SD):

    | Parameter | True kg / hs | C9 (ignored) SD kg / hs | Hierarchical: mean, SD, SDs off kg / hs | Fixed effects: mean, SD, SDs off kg / hs |
    |---|---|---|---|---|
    | intercept | −0.66 / 0.23 | 0.049 / 0.043 | −0.613, 0.072, +0.65 / 0.367, 0.064, +2.13 | −0.581, 0.174, +0.46 / 0.247, 0.173, +0.10 |
    | ses | 0.01 / 0.02 | 0.025 / 0.023 | 0.026, 0.039, +0.41 / 0.076, 0.033, +1.68 | 0.041, 0.104, +0.30 / 0.077, 0.108, +0.52 |
    | median_age | −0.15 / 0.14 | 0.029 / 0.025 | −0.184, 0.046, −0.74 / 0.121, 0.039, −0.48 | −0.145, 0.121, +0.04 / 0.134, 0.125, −0.05 |
    | school_status_planned | 0.20 / −0.34 | 0.052 / 0.050 | 0.167, 0.080, −0.41 / −0.343, 0.069, −0.05 | 0.098, 0.179, −0.57 / −0.179, 0.179, +0.90 |
    | project_type_new_area | 0.27 / −0.31 | 0.034 / 0.031 | 0.235, 0.043, −0.82 / −0.346, 0.038, −0.96 | 0.254, 0.053, −0.31 / −0.284, 0.050, +0.52 |
    | log ξ | 5.075 | 0.234 | 4.921, 0.178, −0.87 | 5.044, 0.194, −0.16 |
    | σ_v | 0.20 / 0.20 | — | 0.211, 0.025, +0.45 / 0.176, 0.025, −0.98 | — (not a parameter) |

    | Neighborhood effects | Coverage kg / hs | Mean 95% width kg / hs | Correlation kg / hs |
    |---|---|---|---|
    | hierarchical | 0.946 / 0.913 | 0.61 / 0.52 | 0.679 / 0.654 |
    | fixed effects | 0.980 / 0.973 | 1.21 / 1.13 | 0.606 / 0.645 |

    - **Diagnostics:** hierarchical worst R-hat 1.0067, smallest ESS 682, 0 divergences; fixed
      effects (`NutsSampler(full_mass=True, n_warmup=1500)`) 1.0018, 1,534, 0 (the probe's
      1,500-step arm to the last digit). C9's case reproduced C9's table to the last digit.
  - **Reading.**
    - **All rules pass in both cases, per cohort.** Largest gaps: high school's intercept +2.13
      SDs (hierarchical) and kindergarten's 4-room share +1.64 (fixed effects).
    - **σ_v is found:** 0.211 and 0.176 against 0.20, 8.6 and 7.1 posterior SDs above 0 (6–9
      expected), against a prior SD of 0.30.
    - **The effects are found:** correlations 0.65–0.68 hierarchical and 0.61–0.65 fixed
      (0.55–0.7 expected). High school's hierarchical coverage, 0.913, is close to the rule (14
      misses of 149 allowed, 13 occurred); the expected miss count is 7.5, so a value this low
      happens a few percent of the time.
    - **M11's cost, measured for the split:** at the fixed-effects level the intercepts and the
      neighborhood-level coefficients have posterior SDs 3.4–5.0 times C9's; the building-level
      room shares and interactions 1.1–1.2 times, project type 1.6 times, ξ 0.8 times. At the
      hierarchical level the intercepts and neighborhood-level coefficients are 1.4–1.6 times
      C9's, as at C7.
    - **Time:** the fixed-effects fit took about 23 minutes with its chains in parallel, against
      about 4 for the hierarchical one: D3's time estimates must count it.
  - **Reviews (Fable 5.2).**
    - **The plan:** sound on shapes, Pyro usage and the tests; must-fix: the dense matrix's
      warmup at 327 parameters (the probe above). Applied: the corrected expectations (31st
      percentile, ±0.18 for high school, correlation 0.55–0.7, σ_v 6–9 SDs), the failure rate
      in the tests' comments, the predict test at one level (the unseen test covers both), the
      cohorts matched by name, the docstrings and §8.5's `neighborhood_column_`.
    - **The code, the tests and the probe, before any run:** no must-fix. 15 mutations, all
      caught (the effect removed or on one cohort, either check removed, the column not dropped
      or dropped only with an effect, no clone, indices by sorted id, the attribute set before
      the sampling, the effect not added or added as its mean in predict, the current setting
      read in predict). C9's simulated counts byte-identical after the refactor. Applied: the
      fixed-effects case's failure rate, a comment's children count (~210), §8.5.
  - **Checks, each run once:**
    - ruff: lint passed; the formatter rewrapped the test file and the probe. (The first call
      passed the four paths as one string in zsh and checked nothing; it was repeated with the
      paths listed.)
    - mypy on the subpackage, the helper, the test file and the probe: 8 files, no issue.
    - The probe: 1,255 s and 1,399 s for its two fits.
    - The probability tests with `-rP`: 24 passed in 1,721 s
      (`.mlflow-check/model3/c10_probability_tests.out`).
    - The contract test: 32 passed in 5.0 s.

- **V1 (2026-12-19, Opus 5.5).** `scoring.py` scores draws: `crps_loss`, `interval_coverage`,
  `mean_interval_width`, each `(y_true, y_draws, *, cohort=None) -> float`, the draws first,
  `(n_draws, *y_true.shape)`, pooled over every cell or one cohort's column (`cohort=`, as the
  other metrics); the two interval scores also take `lower_quantile=0.025` and
  `upper_quantile=0.975` (the user, at the review of the code), checked
  `0 ≤ lower < upper ≤ 1`. `utils.check_paired_draws` checks the shape, at least two draws and finite values
  for all three. `pyproject.toml` and `uv.lock` gain `scoringrules` (with `array-api-compat`; no
  other package moved).
  - **The scores**, per cell with draws $Y_1, \dots, Y_m$ and count $y$, then the mean over the cells:

    $$\widehat{\mathrm{CRPS}} = \frac1m\sum_i |Y_i - y| - \frac{1}{2m(m-1)}\sum_{i\ne j}|Y_i - Y_j|,\qquad \text{coverage} = \overline{\mathbb 1[\ell \le y \le u]},\qquad \text{width} = \overline{u - \ell}$$

    with $\ell, u$ the draws' 2.5% and 97.5% quantiles by `np.quantile`'s default.
  - **Decisions (the user):** the argument `y_draws` (M78); CRPS from scoringrules'
    `crps_ensemble(…, m_axis=0, estimator="pwm")`, after the user asked for a built-in and for its
    compatibility with Pyro and torch to be checked (M77); numpy, not torch, and `np.quantile`'s
    default for the interval, the same as Pyro's `pi` (M78); `uv lock` run.
  - **Tests (`tests/unit/test_scoring.py`, by hand):** draws (0, 2, 4) against 1 and (3, 3, 5)
    against 5 give 1/3 and 2/3, pooled 0.5 (the plain m² estimator: 5/6); equal draws score the
    absolute error; per cohort, each of the three equals the pooled score of that column alone
    (and differs from the other column's); the pooled CRPS is the mean of the cohorts'; coverage 2/3
    and width 7.6/3 on three cells (a count on its bound inside; the smallest and largest draw would
    not be the bounds); draws last, fewer than two draws, a NaN or an infinity rejected by all three;
    `compute_metrics` gives the draw metrics per cohort and composite; the quantiles 0 and 1 (the
    smallest and largest draw) give coverage 1 and width 8/3 on the same three cells; reversed, equal or out-of-range
    quantiles rejected.
  - **The compatibility check** (`.mlflow-check/model3/v1_scoringrules_check.py`, under
    `-W error`, `v1_scoringrules_check.out`): **its first run failed** at its first line, which
    asserted that importing `scoring` leaves torch unloaded; the package root loads LightGBM and
    then torch through the old stack, so the premise was wrong, not scoringrules (a diagnostic:
    scoringrules alone, with a CRPS call, loads neither torch nor numba). The user chose to fix the
    line and run once more, after a Fable check. The second run passed: scoringrules loads no torch
    (numba is not installed); LightGBM fits after the package, Pyro and scoringrules are loaded;
    `"pwm"` against `"fair"` at most 8.9e-16 per cell (400 integer draws × 50 × 3); torch tensors
    against numpy 0; `crps_loss` against the mean of `"fair"` 0; `np.quantile` against Pyro's `pi`
    7.1e-15 on the counts, 1.3e-15 on continuous draws.
  - **Reviews (Fable 5.2).**
    - **The plan:** facts and hand values confirmed; must-fix (seen after the first run): the
      torch premise, and `uv.lock`.
    - **The code and tests:** no must-fix; applied: the two-draw guard moved into
      `check_paired_draws` (zero draws raised numpy's `IndexError`, one gave a zero-width
      interval), the width function's style.
    - **The corrected script:** no must-fix; applied: numba printed, not asserted (not installed);
      `crps_loss` against `"fair"`; the interval also on continuous draws.
  - **Checks, each run once:**
    - ruff: lint passed on the source and tests; the formatter rewrapped the test file; the
      script's lint findings (unused `noqa`, import style) fixed by hand, its import order kept.
    - mypy: the first call named only the test file and the script, which replaces the configured
      files, so it was repeated on `scoring.py` and `utils.py`: no issue in either.
    - The scoring tests: 114 passed in 3.0 s.
  - **The user's review of the code:** `per_cell` renamed `crps_by_cell`; the interval's quantiles
    made arguments (above). A Fable 5.2 review found one must-fix: at 25% and 75% the test's
    coverage equals the default's (2/3), so it could not catch the quantiles ignored; the test
    uses 0 and 1 instead. Checks once more: ruff passed (the formatter rewrapped the test file);
    mypy found the test's `**dict` arguments ill-typed for the keyword-only `cohort`, so they are
    passed by name and mypy on the test file then passed; the scoring tests 123 passed in 3.0 s
    (the fixed test alone, once more, passed).
- **V2 (2026-12-19, Fable 5.2 designed and read the result, Opus 5.5 wrote the script).** The SVI
  probe through Lightning: `.mlflow-check/model3/v2_svi_lightning.py` (`fit`, then `report`) →
  `v2.out`; the fits' files in `v2.nosync/` (local, 409 MB). `pyproject.toml` and `uv.lock` gain
  `lightning>=2.6,<3` (2.6.6, with `pytorch-lightning`, `lightning-utilities`, `torchmetrics`; no
  other package moved; installed with `uv pip install` at the locked versions). Nothing under
  `src/` or `tests/` changed.
  - **The design, the user's choices in the dialog:** three schedules (constant, `ExponentialLR`
    to a tenth of the start by the last step, `ReduceLROnPlateau` halving after 5 epochs without
    improvement down to a tenth); the four prior widths × 0.5, × 1, × 2 together; every fit runs
    10,000 training steps and stopping rules are replayed on the recorded losses.
  - **What ran, once (45 minutes):** 290 fits of §3's total and split (neighborhoods ignored and
    hierarchical) with `AutoMultivariateNormal` (mvn) and `AutoNormal`, on the 913 training
    buildings, scored on the 305 validation buildings. Per model step × level × guide: rates
    0.003, 0.01, 0.03, 0.1 × 3 schedules; seeds 1–4 and widths × 0.5, × 2 on 3 schedules at 0.01;
    three other starts. The models are a hybrid so the draws compare with A2's one to one: A2's
    site names and reference cohort (high school), `src`'s plates. Epochs of 100 training steps
    (a `DataLoader` over the full batch 100 times), so the epoch mean is the smoothed loss. The
    reference fit: Adam at 0.01, seed 0, the prior median start, `init_scale` 0.1.
  - **Seconds** (10,000 steps, alone on the machine):

    | Model step, level | mvn | `AutoNormal` | A2's NUTS, 4 chains in sequence |
    |---|---|---|---|
    | split, ignored | 27 s | 27 s | 164 s |
    | split, hierarchical | 45 s | 38 s | 1,381 s |
    | total, ignored | 22 s | 23 s | 59 s |
    | total, hierarchical | 33 s | 36 s | 392 s |

    Per training step, hierarchical mvn, split / total: 4.5 / 3.3 ms in 100-step epochs, 6.0 /
    3.6 ms with one step per epoch (§9.2's form), 4.0 / 2.7 ms in a plain Pyro loop.
  - **The posterior beside A2's NUTS draws** (shift = difference of means in NUTS SDs; SD ratio =
    SVI SD / NUTS SD; over the 41 or 44 main parameters, at rate 0.01):

    | | mvn, constant | mvn, decaying | `AutoNormal`, constant | `AutoNormal`, decaying |
    |---|---|---|---|---|
    | ignored: largest shift | 0.91 | 0.20 | 0.67 | 0.19 |
    | ignored: SD ratio, median (smallest) | 0.94 (0.80) | 0.99 (0.93) | 0.51 (0.26) | 0.48 (0.30) |
    | hierarchical: largest shift | 0.61 | 0.16 | 0.64 | 0.62 |
    | hierarchical: SD ratio, median (smallest) | 0.93 (0.62) | 0.97 (0.65) | 0.45 (0.23) | 0.46 (0.23) |

    mvn with a decaying rate reproduces NUTS; `AutoNormal` halves the parameters' SDs (the
    intercepts' to a quarter), as a guide without correlations must. The smallest mvn ratio is
    $\sigma_u$ (0.62–0.65: a Normal on the log scale against a skewed posterior; the split's
    neighborhood effects' SDs are at a median 0.89). One seed. The two decaying schedules agree
    within 0.01.
  - **Validation scores, hierarchical, reference fits** (NUTS / mvn exponential / `AutoNormal`
    exponential):

    | Row | RMSE | CRPS | 95% coverage |
    |---|---|---|---|
    | kindergarten | 4.729 / 4.752 / 4.690 | 2.208 / 2.216 / 2.208 | 0.964 / 0.964 / 0.964 |
    | elementary | 4.910 / 4.859 / 4.931 | 2.466 / 2.446 / 2.475 | 0.967 / 0.964 / 0.970 |
    | high school | 4.982 / 4.981 / 4.965 | 2.464 / 2.468 / 2.454 | 0.964 / 0.964 / 0.967 |
    | composite | 4.875 / 4.865 / 4.863 | 2.379 / 2.377 / 2.379 | 0.965 / 0.964 / 0.967 |
    | total | 10.517 / 10.500 / 10.406 | 5.262 / 5.246 / 5.238 | 0.967 / 0.961 / 0.961 |

    Neighborhoods ignored: composite CRPS 2.423 / 2.422 / 2.421, RMSE 4.987 / 4.984 / 4.996. On
    validation the guides cannot be told apart, nor SVI from NUTS (the 95% interval's mean width,
    hierarchical composite: 16.76 / 16.72 / 16.68): a count's predictive spread is, we infer,
    mostly the NB2 and Dirichlet-multinomial noise, not the parameters' uncertainty. At a constant
    rate the scores move more (ignored, mvn: composite RMSE 5.143). A2's NUTS RMSE is reproduced
    (4.9866 and 4.8747, asserted).
  - **Where the loss flattens** (loss per training building, 100-step means):
    - Constant rate: flat within 200–5,500 steps, sooner at a higher rate, but at a higher loss
      with more noise; mvn suffers most (hierarchical split, final loss 4.607 / 4.711 / 4.956 at
      0.003 / 0.01 / 0.03, against 4.570–4.580 decaying).
    - Decaying: every rate from 0.003 to 0.03 ends at the same loss within 0.002 where
      neighborhoods are ignored. Hierarchical mvn is still falling slowly at 10,000 steps
      (split: 4.570 at 0.003, 4.580 at 0.01, 4.618 at 0.03), and there its loss is above
      `AutoNormal`'s at 0.01 (+0.005) and 0.03 (+0.04): a richer guide with a higher loss is
      not yet fitted. ("Still falling" under the exponential schedule is partly by construction:
      its rate falls until the last step.)
    - Rate 0.1: the hierarchical split with mvn diverged in all three schedules (an invalid
      Dirichlet concentration after 149, 149 and 4,326 steps); recorded as a result.
    - mvn's final loss is lower than `AutoNormal`'s by 0.013 (split) and 0.003 (total) per
      building where neighborhoods are ignored, and by 0.002–0.005 hierarchical at 0.003.
  - **Held-out CRPS along the steps** is flat from step 1,000 within its noise (200 draws: an SD
    between checkpoints of 0.006–0.014 on the split's composite, 0.03–0.08 on the total), while
    the loss still falls; at step 500 the total with neighborhoods ignored is still 0.23–0.35
    worse. The later steps refine the posterior's spread, not the predictions.
  - **Stopping rules replayed** (smallest improvement 0.0001 per building; 0 gives the same
    stops; 0.001 stops up to 2,300 steps sooner, e.g. total hierarchical mvn 3,400 → 2,100):

    | Model step, level, guide | Constant, patience 5 / 10 epochs | Plateau, patience 5 / 10 epochs |
    |---|---|---|
    | split, ignored, mvn | 2,200 / 2,700 | 2,200 / 5,800 |
    | split, hierarchical, mvn | 3,300 / 3,800 | 3,300 / no stop |
    | total, ignored, mvn | 3,300 / 3,800 | 3,300 / 6,000 |
    | total, hierarchical, mvn | 3,400 / 3,900 | 3,400 / no stop |
    | split, hierarchical, `AutoNormal` | 2,600 / 3,100 | 2,600 / 6,000 |
    | total, hierarchical, `AutoNormal` | 3,100 / 3,600 | 3,100 / 5,100 |

    With the plateau schedule and mvn, a stopping patience equal to the scheduler's (5) stops
    before the first halving (at 2,300–3,500), so the rate never decays (`AutoNormal`'s totals
    halve once, at 3,000, just before their stop): the stopping patience must be the longer one.
    With patience 10, hierarchical mvn does not stop within 10,000 steps. The running mean
    checked every step (§9.2's form) stops up to 1,300 steps away from the epoch form (total
    hierarchical mvn: 2,161 against 3,400 at patience 5). "CRPS lost" (the checkpoint at the
    stop minus the last checkpoint) ranges from −0.15 to +0.15 on the total and ±0.03 on the
    split's composite, the size of one checkpoint's noise (SD between late checkpoints: 0.03–0.08
    and 0.006–0.014); it carries the last checkpoint's noise, so it shows no loss but cannot
    exclude a small one. Lightning's real `EarlyStopping` (patience 5, 0.0001) stopped at 3,300
    (split) and 3,400 (total), equal to its replay, with losses equal to the full fit's.
  - **Seeds against prior widths** (the SD of validation CRPS over 5 seeds beside the SD over the
    3 widths; 1,000 draws):

    | | Constant: seeds / widths | Exponential: seeds / widths | Plateau: seeds / widths |
    |---|---|---|---|
    | split, ignored, mvn, composite | 0.0100 / 0.0047 | 0.0020 / 0.0061 | 0.0025 / 0.0049 |
    | split, hierarchical, mvn, composite | 0.0085 / 0.0064 | 0.0038 / 0.0083 | 0.0039 / 0.0103 |
    | total, ignored, mvn | 0.078 / 0.009 | 0.011 / 0.018 | 0.020 / 0.012 |
    | total, hierarchical, mvn | 0.038 / 0.008 | 0.017 / 0.010 | 0.014 / 0.009 |
    | combined, hierarchical, mvn, composite | 0.0099 / 0.0032 | 0.0045 / 0.0017 | 0.0038 / 0.0026 |
    | combined, hierarchical, `AutoNormal`, composite | 0.0182 / 0.0033 | 0.0097 / 0.0015 | 0.0053 / 0.0028 |

    A decaying rate cuts the seeds' SD by 2 to 7 times, to about the noise of 1,000 draws
    (below). Even then, halving or doubling every width moves the CRPS by about as much as a new
    seed does: the widths' SD exceeds the seeds' for the split with mvn and for some rows where
    neighborhoods are ignored, and not for the hierarchical total or the hierarchical combined
    model. The one consistent width effect: half widths cost high school about 0.02 in the split,
    on a CRPS of 1.70.
  - **The starting point** (constant 0.01): every start ends at the same loss within 0.002. Flat
    at 800–2,300 from the prior median, 1,000–2,100 from the prior mean, 800–2,300 from
    "feasible"; `init_scale` 0.01 is faster where neighborhoods are ignored (300–500) and slower
    for hierarchical mvn (2,500–3,500). The fits share one seed, so their random streams are
    coupled (two `AutoNormal` starts end with draws 1e-5 apart).
  - **The number of draws** (the SD of CRPS over blocks of the reference fit's 10,000 draws): the
    split's composite 0.008 / 0.005 / 0.003 / 0.002 at 100 / 250 / 500 / 1,000 draws; the total
    0.04 / 0.02–0.03 / 0.013–0.024 / 0.007–0.020.
  - **Same seed, same draws:** the draws and losses of the plain fit, the fit after a LightGBM
    fit, the 5 joblib workers and the grid's twin with the held-out callback differ by 0;
    LightGBM fitted before and after SVI gives the same predictions.
  - **Warnings and log lines**, in the process and in a joblib worker alike: a torch
    `FutureWarning` (`isinstance(treespec, LeafSpec)`, raised at every step), "GPU available but
    not used", "does not have many workers"; log lines "GPU available", "TPU available",
    "`Trainer.fit` stopped" and a litlogger tip. No `lightning_logs/`.
  - **Trials per hour** (5 folds in sequence, one model step, the patience-5 stop at a constant
    rate): 6–15 s per fit, 30–75 s per trial, 48–122 trials an hour; at most 5 times that with
    the folds in 5 processes. A stop near 6,000 steps (plateau, patience 10) roughly doubles the
    seconds; a hierarchical mvn fit that never stops takes 33–45 s (16–22 trials an hour).
    §9.2's one-step epochs are a third slower for the split.
  - **Library facts found** (Pyro 1.9.1, Lightning 2.6.6, torch 2.14):
    - A training step is 2.2–4.5 ms, of which the model's maths is about 0.2 ms; `JitTrace_ELBO`
      raises `KeyError` under `module_local_params=True`. Speed comes only from fewer steps.
    - `Predictive(model, guide=guide)` fails at `X @ coefficients` when a parameter sits in a
      plate (the neighborhood effects); calling the guide once per draw gives clean shapes
      (1,000 draws in 0.6 s). §9.2's `sample` is re-decided at V3.
    - The guides' default starts differ: `AutoMultivariateNormal` `init_to_median`, `AutoNormal`
      `init_to_feasible`.
    - `init_to_mean` with `AutoNormal` on a plated site makes a parameter whose elements share
      one memory cell, and Adam refuses to update it; a `.clone()` of the start fixes it.
    - A plain list as `train_dataloaders` is read as several dataloaders; `DataLoader([batch] *
      100, batch_size=None)` works. `barebones=True` disables `self.log`, so `EarlyStopping`
      raises. Parameters stay float64 under the default precision.
    - Each new epoch's `DataLoader` iterator takes one number from torch's generator, so a seed's
      result belongs to its epoch form.
  - **The user's decisions at the stop (M79–M84):** the multivariate guide for V3–V6 and a
    structured guide probed at V7 (the user had expected a custom guide in V2; none was tested);
    the rate fixed at 0.01 and halved when flat, not searched; reduce-then-stop on 100-step
    epochs (patience 10 epochs, smallest improvement 0.001, at most 10,000 steps); 1,000 draws;
    the prior mean as the start; the trial count at V14.
  - **Reviews (Fable 5.2).**
    - **The record:** every table confirmed against `v2.out`; seven overstated sentences
      corrected (the stops under 0.001, the running mean's distance from the epoch form, where
      the widths' SD exceeds the seeds', flat from 1,000 not 500, the meaning of "CRPS lost", the
      plateau claim for `AutoNormal`, mvn not yet fitted at 0.01 and 0.03).
    - **The plan:** six must-fix applied before the script was written (the worker pattern, a
      one-sided flatten rule, `min_lr` for the plateau schedule, the dataloader fallback, SDs on
      both sides of seeds against widths, the shapes A2's functions expect).
    - **The script:** the two models' log density equals A2's to the last digit, the count draws'
      moments match theory, the replay equals Lightning's real `EarlyStopping`; one must-fix
      applied (a diverged fit stopped the whole run; it is now recorded in a marker file).
    - **The smoke run** (200 steps, `v2_smoke*`) found the `init_to_mean` fact; fixed, then the
      run.

- **V3 (2026-12-20, Opus 5.5), built, then set aside at the user's review (M89).** What follows
  is the parked draft (`.mlflow-check/model3/v3_parked/`), the starting point of V11a; nothing of
  it is in `src/` or `tests/`. `modeling/bayesian/inference.py`: Pyro's Lightning example with
  V2's rules. `SviLightningModule(LightningModule)`: `training_step` returns the ELBO loss of the
  full batch, appends its value per row to `losses` and logs it per epoch (`loss_per_row`, what the
  halving and the stop watch); `configure_optimizers` gives Adam and `ReduceLROnPlateau`.
  `StochasticVariationalInference`: six settings (M87); `fit(model, *tensors)` seeds (M86), builds
  `AutoMultivariateNormal` and `Trace_ELBO()(model, guide)`, calls the loss once (the guide's
  parameters exist only after a first call), and runs a quiet CPU `Trainer` with `EarlyStopping`
  and `max_steps` over a `DataLoader` of the full batch repeated `steps_per_epoch` times, the three
  known warnings filtered inside `fit`; it keeps `predictive_`, `losses_`, `stopped_early_` (M88);
  `sample(*tensors)` returns `predictive_(*tensors)`, seeded (M85). `bayesian/__init__.py` sets
  `module_local_params=True` (M71) and Lightning's rank-zero logger to WARNING (every info line
  comes from it), beside the thread and dtype lines; both packages export the class. `sampling.py`
  is unchanged. Importing `age_group_prediction.modeling` now loads lightning (7.5 s wall for the
  whole import under `-W error`, cold).
  - **The dialog (the user's choices):** the user found the first proposal for `sample` (the guide
    once per draw, then `Predictive` given the draws) overcomplicated and asked for the standard
    flow of a model, a guide and `Predictive`, the necessary state only, and whether `SeededTorch`
    is needed: M85, M86, M88; the settings with the halving tied to the stopping patience (M87); the
    loss curve in memory, logged by the notebook (M88, after the user asked about `MLflowLogger`);
    the halving's threshold equal to the stop's (M87, after the plan's review).
  - **Library checks (Pyro 1.9.1, torch 2.14, inline, nothing written):** on a 913-row Poisson model
    with 5 neighborhood effects in a plate and a deterministic rate per row,
    `Predictive(model, guide=guide)` fails with `X @ coefficients` ("mat1 and mat2 shapes cannot
    be multiplied (913x3 and 1x3)": the guide's draws carry a size-1 dimension) and with
    `parallel=True`; the guide called once per draw (it needs no arguments once fitted) and
    `Predictive(model, posterior_samples=…)` work (0.54 + 0.38 s for 1,000 draws); written
    `(X * coefficients).sum(-1)` and `raw[..., index]`, `Predictive(model, guide=guide)` works
    (0.69 s; `coefficients` `(1000, 1, 3)`, `scale` `(1000, 1)`, `raw` `(1000, 5)`, the rows'
    sites `(1000, 913)` and `(1000, 7)` for 7 new rows; the rate equal to the formula;
    `return_sites` selects); `parallel=True` on that form grew to about 7 GB and was stopped.
    `torch.random.fork_rng(devices=[])` + `torch.manual_seed`: the same seed gives the same draws,
    another differs, the caller's torch, numpy and `random` states come back.
  - **Tests (`tests/unit/test_modeling_bayesian_inference.py`, real SVI):** a Normal-mean model,
    20 rows, `mean ~ N(0, 1)`, each observation `~ N(mean + offset, 1)`, posterior SD 0.218, the
    data's mean 2. With the defaults: the draws' keys and Pyro's shapes, their mean within 0.25
    posterior SDs and SD within 30% of the formula's; three new rows' draws minus the mean's average
    to their offsets (±0.15); the fit stops before 10,000 steps. With tiny settings (10-step epochs,
    patience 2, 50 steps, 20 draws): a fit cut at 50 steps says so; the same seed gives the same
    draws, another seed differs; the caller's random state is untouched; no file is written; under
    `-W error` nothing is raised and no Lightning log line arrives; a fit in a joblib worker equals
    one here. Moved from the sampling tests: `lightgbm` first; a fresh process fits LightGBM after
    the import. The sampling tests keep their NUTS tests.
  - **Reviews (Fable 5.2).**
    - **The plan:** prototyped the flow in the installed libraries; the default fit stops at
      1,500–2,100 steps in about 3 s. Must-fix applied: mypy rejects a list as the `DataLoader`'s
      dataset (a typed ignore); the SD tolerance 15% → 30% (seed 0 gave a ratio of 1.13: the stop at
      0.001 per row cannot resolve a scale error of about 15%). Should-fix applied: the threshold
      question (M87, the user's choice), the tensor convention and Pyro's shapes in the docstrings and
      a test, the data's mean in the test's docstring. Nits applied: Lightning's log lines quieted
      once at import; a docstring sentence on a non-finite loss.
    - **The code:** no must-fix. Its in-memory run: the default fit stops at 1,600 steps, the rate
      0.01 for 12 epochs and 0.005 for 4; the halving and the stop apply the same strict 0.001
      rule; a fit called twice on one object gives the same draws; `max_steps` mid-epoch ends at
      exactly `max_steps`; Pyro's global parameter store stays empty; `module_local_params` touches
      no other code (no `PyroModule` or `pyro.param` elsewhere). Applied: the docstrings said the
      rate is halved "after `patience // 2` flat epochs", but torch halves once more than that many
      are flat (in the default run 6 flat epochs, then 4 at the halved rate); at `patience` 2 or less
      the stop comes before any halving (said in the class docstring; the tiny test settings
      therefore never halve, the default fixture does); `training_step`'s batch is a list; the
      non-finite-loss sentence. Not applied (offered to the user): an assertion pinning the loss
      per row on the default fixture (about 1.34; the total would be about 27). After the fixes,
      ruff and mypy on `inference.py` passed (the formatter joined one signature).
  - **Checks, each run once** (outputs `.mlflow-check/model3/v3_*.out`):
    - ruff: the first call passed the file list as one word (zsh) and checked nothing; run properly,
      it flagged the import block of `bayesian/__init__.py` (`logging` after `lightgbm`, which must
      stay first: an `isort: off/on` block, as the tests use) and two lines the formatter rewraps
      (a comment moved above its line; `ruff format` on the test file).
    - mypy: the `DataLoader` variable needed an annotation (the ignore did not cover it); after it,
      mypy on the two files passed (one more run, of the fix).
    - The new tests: 11 passed in 25.6 s (the joblib worker 8.5 s, the fresh process 6.1 s, the
      default fit 2.8 s).
    - The sampling tests: 6 passed in 30.5 s. The contract tests: 32 passed in 15.3 s.
    - `python -W error -c "import age_group_prediction.modeling"`: exit 0.
  - **The user's review and the set-aside.** The user asked: why `SviLightningModule` and not
    `SVILightningModule` (PEP 8 writes acronyms in capitals; the draft followed `NutsSampler`, the
    outlier, M90); what `loss_per_row` means (the negative ELBO of the full batch divided by the
    rows, a row being one building: `negative_elbo_per_building`, the user's choice, M90); whether a
    batch is a batch of examples (no: with `batch_size=None` each step gets the whole data, a list
    with one tensor per model argument, every row in each: `(20,)` twice on the test model,
    e.g. `(913, n_features)` and `(913,)` on Model 3, the same objects every step); and why the
    wrapper came now, since in Pyro's example the model, data, guide, loss and optimizer are made
    outside and `trainer.fit` is called. The user wants Model 3's classes first, the training part
    afterwards if needed. An independent Fable 5.2 read agreed on each point: the wrapper rebuilds the
    sklearn layer M63 removed; the model sub-tasks can be tested without a fit; the fit belongs in
    `src/` only once V14's joblib workers need to import it. The user chose to set all of it aside
    (M89). The plan's Fable review added M71's line to the set-aside: in Pyro 1.9.1 a `PyroModule`
    holding only `PyroSample` priors gives the same log density, prior draws and NUTS draws with it
    on or off; only a guide uses it. The two drafts moved to `.mlflow-check/model3/v3_parked/`;
    `modeling/__init__.py`, `bayesian/__init__.py` and the sampling tests went back to V2's
    committed state (the three package guards with them, until V6 moves them to a package test
    file). §9.3 gained V11a (training) and V11b (the recovery cases and the structured-guide probe);
    V4–V10 keep only tests that need no fit. V3 commits only this document. A Fable 5.2 read of
    this document's diff found places that still named V3, V4 or V7 for what moved, all fixed. It
    also found a fact for V4's tests, checked in Pyro 1.9.1's `predictive.py`: prior draws alone do not
    test the broadcast rule, since without a guide or given draws `Predictive` adds the size-1
    dimension only to its output. Fed back through `posterior_samples`, the draws reach the model
    with it (M85's prefix, V4's row).
- **V4 (2026-12-20, Opus 5.5).** The total is a Pyro model, `BayesianTotalModel(PyroModule)`:
  neighborhoods ignored, the exposure on or off, no θ (V5); tested without a fit (M89).
  `total.py`: `TotalPriors`, a frozen record of the four numbers that come from no data (§3's
  0.5, 0.25, 3, 1.5, each with its comment), and `DEFAULT_TOTAL_PRIORS`, a module constant as the
  default argument (ruff's B008 refuses a call in a default). `BayesianTotalModel(n_features,
  intercept_prior_center, priors)` stores its three settings; `forward(features, log_exposure,
  totals=None)` samples β0, β (one vector, an event) and log(1/δ) with `pyro.sample`, outside the
  plate, computes `log μ = log A + β0 + (features * β).sum(-1)` and samples `total` in the plate
  `buildings` (observed, or drawn when `totals` is None), and returns it. It raises when the
  features' column count differs from `n_features`: the broadcast-safe product would spread one
  column over every coefficient silently, where `@` raised. The static `intercept_center` and
  `to_tensors` (M91). Gone: `TotalInputs`, the `BaseAgeGroupModel` wrapper (`fit`, `predict`),
  the module constants, the θ and neighborhood code (back at V5, V7), the total's contract
  example, and the old tests with the three slow recovery cases (M93). Both `__init__.py` files
  export `TotalPriors`; the subpackage's docstring says NUTS remains for the probability step
  until V6.
  - **The dialog (the user's choices):** the user did not follow the first question (a preparer
    class against methods against nothing) and said the transformations belong outside the model,
    since the coefficients follow the transformed table's columns; asked plainly, the two static
    methods on the model, the center a model argument (asked for the best practice: a center from
    the training rows, as brms and rstanarm), plain site names, the recovery cases restored at V11b
    (M91–M93).
  - **Library checks (Pyro 1.9.1, in memory):** prior draws from `Predictive(model, num_samples=n)`
    are `intercept` `(n, 1)`, `coefficients` `(n, 1, 3)`, `total` `(n, n_rows)`, while the model
    sees `()` and `(3,)`; fed back through `posterior_samples` (sequentially, `v[i]`), the model
    sees `(1,)` and `(1, 3)`, and with `@` it fails ("mat1 and mat2 shapes cannot be multiplied
    (7x3 and 1x3)"). mypy reads a `PyroSample` attribute as `PyroSample` (`Tensor + PyroSample`
    fails; a `Tensor` annotation refuses the assignment): hence `pyro.sample` in `forward` (M92).
  - **Tests (`tests/unit/test_modeling_bayesian_total.py`, 15, no fit):** the log density by
    `poutine.trace` equals scipy's NB2 plus the three Normal priors, the default numbers written
    out, with and without the exposure (center −0.17 against a conditioned −0.2, so a dropped
    center fails); another `TotalPriors` with every number changed matches scipy with those
    numbers; `intercept_center` with and without an exposure; `to_tensors`: float64 copies (also
    of float arrays), log A or zeros, `None` totals, and an (n, 1) column, a short vector or a
    single exposure raise; a one-column table against 3 coefficients raises; prior draws' shapes;
    `forward` returns the `total` site; the parameter draws alone (`total` left out, else fixed to
    its old values) fed back give `(20, 100)`, and `(20, 7)` on 7 new rows.
  - **Reviews (Fable 5.2).** *The plan:* no must-fix; it ran the planned model (log density equal
    to scipy, −39.0377568343) and found the `@` model passes the prior-draw test but fails the
    fed-back one. Applied: `pyro.sample` in `forward` in place of `PyroSample` attributes (no
    `type: ignore`; Pyro's Lightning example's form); the shape gate in `to_tensors`; `total`
    dropped from the fed-back draws; values that cannot cancel; `__all__` and the stale NUTS
    docstrings. *The code:* no must-fix; each test fails when its guarded fault is put in (the
    center dropped, a prior number ignored, `@`, `forward` returning None). Applied: the column
    check in `forward` (an (n, 1) table gave a finite log density, −393.1); the features' copy
    guarded on a float array; a wrong test comment (a short vector raises in torch). Not applied:
    `sampling.py`'s docstring still names `"total_coefficients"` as an example site (deleted at
    V6); `intercept_center` warns (−inf) when every total is 0, documented.
  - **Checks** (outputs `.mlflow-check/model3/v4_*.out`): ruff found B008 (the default) and two
    rewraps, then passed; mypy found an `np.sum` on an `ArrayLike` and an unnarrowed `None` in a
    test, then passed (13 files); the total's tests 14 passed in 3.4 s; the contract tests 27
    passed (32 before: the total's 5 cases left); the probability, neighborhood-effect and
    sampling tests with `-m "not slow"` 46 passed, 4 deselected (their slow cases are NUTS fits
    V4 does not touch, up to 23 minutes); `python -W error -c "import age_group_prediction.modeling"`
    exit 0. After the code review's fixes, once: ruff and mypy passed, the total's tests 15
    passed in 2.9 s.
  - **Second round, at the user's review (M91 rewritten, M92, M94).** The user asked whether
    `to_tensors` belongs in the model (no: moved out, the caller makes the tensors and `forward`
    checks their shapes); whether the model trains on batches or on the whole set at once (full
    batch only, since the plate took `len(features)` as all the data; the user wants minibatches
    and asked how a minibatch's likelihood differs from a subsample: in Pyro a subsample is how a
    minibatch is declared, and the plate's N/B scale makes each step an unbiased estimate of the
    full-data ELBO; then whether the scale means the batch approximates the whole likelihood: yes,
    in expectation, the priors counted once); `features` → `X` (`totals` kept); and why the center
    is separate (it comes from the data; unchanged). Checked in Pyro 1.9.1 before the choice: the
    Lightning example's N in the constructor fails on predicting 1,000 rows after 913 ("subsample_size
    does not match len(subsample), 1000 vs 913"); hence `n_buildings` per call. Now `forward(X,
    log_exposure, totals=None, n_buildings=None)`: `X` must be (n_rows, n_features), the exposure
    and the totals (n_rows,), `n_buildings` no fewer than the rows (Pyro's own message would blame
    a model/guide mismatch). Tests (18): `to_tensors`'s three left; added a batch of 100 as 400
    buildings (the priors plus 4 × the NB2 sum, by scipy; 100 as 100 equals the full batch), the
    shape errors (a column, a single value, one short, for the exposure and the totals; a 1-D or
    one-column X) and `n_buildings` below the rows. Reviews (Fable 5.2): the plan (no must-fix;
    replicated: 9.13 × on 100 of 913, priors unscaled; `Predictive` on 7–5,000 rows; one
    `Trace_ELBO` step with `AutoMultivariateNormal` and `n_buildings=913` clean under `-W error`;
    for V11a: `Predictive(..., parallel=True)` with a guide fails on this model, β arriving as
    (draws, 3); the default sequential way works); the code (no must-fix; applied: a 1-D X slipped
    past the column check, the boundary `n_buildings` = rows untested, the comments split by topic,
    the docstring of `n_buildings`; not applied: `DEFAULT_TOTAL_PRIORS` against `priors: TotalPriors
    | None = None`, a frozen constant kept for the shorter code). Checks, each once (`v4b_*.out`):
    ruff, mypy (13 files), the total's tests 18 passed in 3.3 s, `-W error` import exit 0; after the
    review's fixes ruff, mypy, 18 passed in 3.6 s. The contract and the other Bayesian tests were
    untouched by this round and not rerun.
- **V5 (2026-12-20, Opus 5.5).** Addition 1: the size coefficient θ in `BayesianTotalModel`, §3's
  $\log\mu_b = \log A_b + \theta(\log A_b - \overline{\log A}) + \beta_0 + x_b^\top\beta$, θ ~ N(0,
  0.5²) (M8, M52, M95). `TotalPriors` gains `size_coefficient_width = 0.5`; the constructor gains
  `log_exposure_center: float | None = None` (the training rows' mean of log A_b, computed by the
  caller; None: no θ site); `forward` samples `size_coefficient` in an `if`, outside the plate,
  after the other three priors, and adds θ (log A_b − the stored center), so new rows are centered
  on the training mean; it raises when the center is set and `log_exposure` is all 0. The
  minibatch scale (M94) and the broadcast-safe products (M85) are unchanged.
  - **The dialog (the user's choices, M95):** one optional center, not a switch beside it; the
    caller computes the mean in one line, no helper; `forward` raises on an all-zero exposure.
    The number from the data: 3.571 on the 913 training buildings (SD 0.473; `c5_size_data.out`),
    and at least 13 apartments per training building, so a real exposure is never all 0.
  - **Tests (`tests/unit/test_modeling_bayesian_total.py`, 25, no fit; 7 new):** the log density
    with θ = 0.3 equals scipy's (θ's prior and term written out); on rows three times as large
    (log A + log 3, the same totals) the density equals scipy's with the training center, the
    only test that tells it from the rows' own mean (equal on the training rows; −1182.77 against
    −871.67 by the plan review); the prior-numbers test runs with θ and all five numbers changed
    (θ's 0.9); without a center no `size_coefficient` site; θ with the zeros of "no exposure"
    raises; prior draws with θ give `size_coefficient` `(20, 1)` and `total` `(20, 100)`; the
    fed-back test runs with and without θ (`(20, 100)`, `(20, 7)` on new rows), feeding every
    drawn site but `total`. The helpers gain `log_exposure_shift` (added to log A only) and
    optional θ arguments for scipy. Its recovery case waits for V11b (M93).
  - **Reviews (Fable 5.2).** *The plan:* no must-fix; checked in Pyro 1.9.1 on an in-memory
    replica (the equation, the broadcast shapes, `poutine.condition` ignoring θ's key for a model
    without θ, `.any()` on float64 and tensors with grad). Applied: the 1-apartment edge
    documented, `log_exposure_shift`, the fed-back keys, the error test matching its message,
    `float(...)` on the test center, the docstrings. *The code:* no must-fix, no should-fix; θ has
    an empty plate stack and scale 1 (50 rows as 200 buildings: likelihood exactly 4 times, θ's
    prior unchanged); `Predictive` with an `AutoMultivariateNormal` guide after 3 SVI steps gives
    θ `(7, 1)` and totals `(7, 5)` on new rows. Each fault put in fails its test: the rows' own
    mean (the shifted-rows test), θ's width ignored (the prior-numbers test), θ without a center
    (4 tests), the check removed (the error test). Applied: the comment's dataset number left
    `src`, the docstring names the "no exposure" input. Not applied: a minibatch test with θ
    (structural; checked by hand).
  - **Checks** (`.mlflow-check/model3/v5_static.out`, `v5_tests.out`, `v5_after_review.out`):
    mypy passed (13 files); ruff's first call got one quoted path (zsh), then passed, format asked
    for one rewrap of a test decorator, then passed; the total's tests 25 passed in 3.3 s; the
    contract tests 27 passed; `python -W error -c "import age_group_prediction.modeling"` exit 0.
    After the review's wording fixes: ruff passed, the total's tests 25 passed in 3.4 s.
- **V6 (2026-12-20, Opus 5.5).** The probability step is a Pyro model,
  `BayesianCohortProbabilityModel(PyroModule)`, with neighborhoods ignored, built like V4's total;
  tested without a fit (M89). `probability.py`: `ProbabilityPriors`, a frozen record of §3's four
  data-free numbers (0.5, 0.25, 3, 1.5, each with its comment), and `DEFAULT_PROBABILITY_PRIORS`.
  `BayesianCohortProbabilityModel(n_features, intercept_prior_centers, reference_index, priors)`
  raises on a reference position outside the cohorts; the static `intercept_centers(cohort_counts,
  reference_index)` (M97); `forward(X, cohort_counts=None, n_buildings=None)` samples `intercepts` (an
  event of the free cohorts), `coefficients` (an event of `(n_features, n_cohorts − 1)`, a column
  per free cohort) and `log_concentration` with `pyro.sample`, outside the plate; computes the free
  logits broadcast-safe, `intercepts + (X[:, :, None] * coefficients).sum(-2)` (M85); puts the
  reference's 0 at `reference_index` (M96); and, in the plate `buildings` scaled as the total's
  (M94), records `shares` and samples the observed `cohort_counts` only when given (M98). It returns the
  shares. Gone: `ProbabilityInputs`, the module constants, `pyro_model`, `fit`, `predict`,
  `sampling.py` (`NutsSampler`, `NutsDiagnostics`, `SeededTorch`) and its test file, the probability
  step's contract example, and the old tests with their three slow NUTS recovery cases (their true
  values stay in git at 28571a9: γ0 −0.66 kindergarten, 0.23 high school, ξ 160, σ_v 0.20, the
  real feature transformer; V11b restores them, as M93 for the total). `tests/unit/bayesian_simulation.py`
  stays, unused until V11b. `neighborhood_effect.py`, unused in `src/` since V6, keeps two NUTS
  comments until V7 replaces it. Both `__init__.py` files export `ProbabilityPriors` and no NUTS
  name; the subpackage's docstring no longer names NUTS.
  - **The dialog (the user's choices, M96–M98):** the reference as a required position, the
    model putting the 0 there (not the caller reordering the columns, nor names); the centers by a
    static helper passed to the constructor, as the total's; without counts, a deterministic
    `shares` site and no count site.
  - **Library checks (Pyro 1.9.1, in memory):** `DirichletMultinomial.sample()` with totals that
    differ per row raises "Inhomogeneous total count not supported by `sample`"; `pyro.deterministic`
    is a masked `Delta` observed at its value, so it adds 0 to the density, and `Predictive` returns
    it; prior draws are `intercepts` `(n, 1, 2)`, `coefficients` `(n, 1, 4, 2)`,
    `log_concentration` `(n, 1)`, `shares` `(n, n_rows, 3)`; with `AutoMultivariateNormal`, three
    SVI steps on 100 rows as 913 buildings run and `Predictive(model, guide=guide)` gives `shares`
    `(5, 7, 3)` on 7 new rows.
  - **Tests (`tests/unit/test_modeling_bayesian_probability.py`, 18, no fit):** the log density by
    `poutine.trace` equals scipy's `dirichlet_multinomial` plus the three Normal priors with the
    reference first, in the middle and last (values that cannot cancel: intercepts away from unequal
    centers, eight different coefficients, log ξ 4); another `ProbabilityPriors` with all four
    numbers changed; 100 rows as 400 buildings (the priors plus 4 × the DM sum; 100 as 100 equals the
    full batch); `intercept_centers` in the columns' order, a cohort without a child raises; a
    reference position 3 or −1 raises in the constructor and in the helper; the shape errors (X 1-D
    or one column; counts a cohort short, a vector, a row short; `n_buildings` below the rows; removed at
    V7's stop by M101);
    `forward` returns the `shares` site, equal to scipy's shares; prior draws' shapes and no `cohort_counts`
    site; the parameter draws fed back give each row's shares, `(20, 100, 3)` and `(20, 7, 3)`,
    equal to the prior draws' shares of those rows. Unlike the total's, the fed-back test does not
    catch `X @ coefficients`: with a coefficient matrix `@` batches over the size-1 dimension and
    gives the same values; the sum form stays for M85's rule. `tests/unit/test_modeling_bayesian_package.py`
    (new, 2): the two guards moved verbatim from the sampling tests (`lightgbm` the package's first
    import; a fresh process fits LightGBM and runs torch after the import); the joblib-fit guard
    returns at V11a.
  - **Reviews (Fable 5.2).** *The plan:* one must-fix: the plan claimed the fed-back test catches
    `X @ coefficients`, which holds only for the total's vector β (checked: `@` breaks only with
    `parallel=True`). Applied: the claim dropped, the fed-back shares compared by value, the
    `shares` exclusion recorded in M98 (with it in, `Predictive` returns `{}`), `zeros_like` for the
    reference's column, the position check also in `intercept_centers` (numpy takes −1 silently),
    one duplicate assertion dropped. Verified on an in-memory replica: the density equal to scipy
    at the three positions (−406.669, −470.338, −505.376), the deterministic site adds 0, 30 SVI
    steps run. *The code:* no must-fix. Each fault put in fails a test (the 0 appended last or
    first, a center dropped, each prior number ignored, the plate unscaled, `exp` dropped, each
    check removed, `shares` not returned or not recorded, `to_event(1)` on γ); two survive, `@`
    and `event_dim` dropped from the deterministic site, both changing nothing in the sequential
    flow. Applied: `torch.exp(log_concentration)[..., None] * shares`: with vectorized draws (a
    `vectorize_particles` ELBO, `parallel=True`) ξ `(D, 1)` met the shares' rows, raising or, with as
    many draws as rows, silently giving row n draw n's ξ; the total is safe there. Not applied: a
    `parallel=True` test (M85 uses none); a check against empty centers (shares of shape (n, 0));
    dropping the second minibatch assertion (it tests the boundary).
  - **Checks** (`.mlflow-check/model3/v6_static.out`, `v6_tests.out`, `v6_full_suite.out`,
    `v6_after_review.out`): ruff passed; the formatter asked for two rewraps and mypy for one
    narrowing in a test (a trace value is `Any | None`), then both passed (9 files); the
    probability, package and contract tests 42 passed in 6.5 s (18, 2, 22; the contract's 27 less
    the probability example's 5); the grep for `NutsSampler`, `NutsDiagnostics`, `bayesian.sampling`
    and `.sampling import` in `src` and `tests` found nothing; `python -W error -c "import
    age_group_prediction.modeling"` exit 0; the full suite 1,679 passed, 1 skipped, 1 xfailed in
    11 min (its 13 warnings from the old stack and MLflow). After the review's fix, once: ruff
    passed, the formatter joined one line, mypy passed, the probability tests 18 passed in 3.5 s.
  - **Second round, at the user's review.** The user asked six questions. Answered: `np.delete`
    on the 1-D `children` needs no axis (no axis 1 exists; the default equals axis 0); the
    `torch.cat` puts the 0 first at position 0 and last at `n_cohorts − 1`, while −1 would put it in
    the middle, hence the constructor's refusal; `shares` sits inside the plate because it is per
    building (checked: inside, its plate is `buildings` with scale 4.0 for 6 rows of 24; outside,
    `Predictive(parallel=True)` fails, "size of tensor a (6) must match the size of tensor b (4)").
    The user's choices: `counts` → `cohort_counts` (the argument, the site, `intercept_centers`'s
    argument, both messages; a bare `counts` could mean the totals too at V10); `zeros_like` kept,
    as torch's idiom, with a comment on what it makes; `forward` keeps returning the shares. Added
    comments: the free logits' shapes step by step, the zeros' shape, why `shares` is in the plate;
    a local `n_cohorts` keeps the shape check on one line. Plan review (Fable 5.2): every fact
    reproduced; applied a whole-word grep in place of a pattern that missed most uses, both messages
    named, the test locals renamed. Checks (`v6b_checks.out`): the probability tests 18 passed in
    5.0 s; `-W error` import exit 0; ruff, mypy and the grep were first given the two paths as one
    word (zsh) and checked nothing, then, run properly, passed (ruff, format, mypy on 2 files) and
    the grep found `counts` only in prose. Code review (Fable 5.2): no must-fix or should-fix;
    shapes checked in memory at positions 0, 1, 2. Applied: one docstring paragraph reflowed;
    ruff passed after it.
- **V7 (2026-12-21, Opus 5.5).** Addition 2: the hierarchical neighborhood effect in the total,
  §3's $\log\mu_b = \log A_b + \beta_0 + x_b^\top\beta\ [+\ \theta(\log A_b - \overline{\log A})] + u_{j[b]}$,
  $u_j = \sigma_u z_j$, $z_j \sim \mathcal N(0, 1)$, $\sigma_u \sim \text{HalfNormal}(0.5)$ (M75,
  M99, M100). `neighborhood_effect.py` is rewritten: `NeighborhoodEffect(PyroModule)` with
  `training_neighborhood_ids` (kept once each as `seen_neighborhood_ids`, J), `scale_prior_width=0.5` and `handle_unseen_neighborhoods` (`"error"`, the
  default, or `"drawn"`); `forward(neighborhood_indices)` raises on a negative index and, under
  `"error"`, on an index ≥ J (naming the first 10 rows and the count), samples `neighborhood_scale`
  (σ_u, ()) and, in the plate `neighborhoods`, `neighborhood_standardized_effects` (z, (J,)), and
  returns `effects[..., neighborhood_indices]`, (n,); under `"drawn"`, rows with an index ≥ J add
  the site `unseen_neighborhood_donors`, a uniform `Categorical` over the J seen neighborhoods in
  the plate `unseen_neighborhoods`, and take their donor's σz. The method `create_neighborhood_indices(
  neighborhood_ids)` gives 0 … J − 1, or J, J + 1, … for the unseen ids.
  `BayesianTotalModel` gains `neighborhood_effect=None` (a sub-module) and `forward` the last
  argument `neighborhood_indices=None` (every existing call unchanged); both or neither, else it
  raises, and the indices join the (n_rows,) shape checks (both removed at the stop by M101); the effect is added to log μ outside the
  buildings' plate. Without the effect nothing changes. Gone: the sklearn component (`step`,
  `level`, `random_state`, `fit`, `get_neighborhood_indices`, `pyro_effects`, `predict_draws`) and
  its two module constants; `FIXED_EFFECTS_SCALE` returns at V8 (*not returned: a setting, M103*). The subpackage's docstring names
  the effect.
  - **The dialog (the user's choices, M99, M100):** the unseen rules as before, "raise an error, or
    sample from the observed effects", with "zero" at V8; the error in `forward` (the user asked
    whether that is best practice: yes, as brms raises in `posterior_predict` with
    `allow_new_levels = FALSE`, and the rule stays in one place); the id-to-index step on the effect
    ("in the neighborhood"; a static method at first, a method on the stored ids after the stop); σ_u's width in the constructor. Not chosen: a new
    effect from $\mathcal N(0, \sigma_u^2)$ (the session's recommendation), no effect.
  - **Library checks (Pyro 1.9.1, in memory):** a site the guide does not have is drawn from its
    prior by `Predictive(model, guide=guide)`, with each draw's σ_u (shown first for a new z, then
    for the donors); after 50 SVI steps with `AutoMultivariateNormal`, on new rows each unseen
    building equals its donor's σz per draw, shared within its neighborhood, seen rows unchanged,
    the picks uniform; fed back through `posterior_samples` z arrives as (J,) and σ_u as (1,), and
    the donors are drawn fresh, (D, U).
  - **Tests (no fit).** `tests/unit/test_modeling_bayesian_neighborhood_effect.py` (replaced, 12; 14 after the stop):
    the indices of training ids not in index order and of new ids (`[2, 3, 4, 3]`); a missing id as
    one unseen neighborhood (`[1., nan, 7.]` → `[0, 3, 4]`); duplicate seen ids raise (replaced at the stop); each
    building's σz at repeated, out-of-order indices; the log density against scipy's `halfnorm` and
    `norm` at widths 0.5 and 0.9; a negative index, an unseen one under `"error"`, an unknown rule
    raise; `"drawn"` with J = 4, two unseen neighborhoods, donors `[3, 0]`, the donors' `probs` all
    1/J; two draws of σ_u (2, 1) and z (2, J) each read their own effects (the `...` in both
    indexings); no donor site on seen rows. `tests/unit/test_modeling_bayesian_total.py` (34, +9):
    the log density with the effect against scipy, u read by id, on all rows and as 400 buildings
    (likelihood 4×, σ_u and z once); the prior-numbers test with the effect's width 0.8; the
    indices in the shape-error cases; the both-or-neither error; prior draws σ_u (20, 1), z (20, 4),
    total (20, 100); the parameter draws fed back on the same rows (no donor site) and on 7 new rows
    with two unseen neighborhoods under `"drawn"` (total (20, 7), donors (20, 2)).
  - **Reviews (Fable 5.2).** *The plan:* sound; replicated the minibatch scale, the guide flow and
    the donors. One must-fix, applied: `pd.factorize`'s default gave a missing unseen id −1, so the
    index J − 1, the last seen neighborhood, silently (`use_na_sentinel=False`). Also applied: the
    docstring on the donor site in training (a fresh autoguide raises "Continuous inference cannot
    handle discrete sample site"), the no-donor assertion, the helper's argument names, duplicates
    raising in our words, donor values that cannot cancel, the 7 fed-back rows named, the message
    capped. *The code:* no must-fix; 23 mutations, 21 caught; the two left (`effects[index]` and
    `effects[donors]` without `...`) led to the two-draw test, and the conditional assertion in the
    fed-back test became a parametrized count; two docstring wordings and §9.3's V7 row fixed.
  - **Revised at the stop (2026-12-22, the user's review):** the effect stores the seen ids
    (`pd.Index(training_neighborhood_ids).unique()`, duplicates accepted) in place of
    `n_neighborhoods`, which becomes a property; `create_neighborhood_indices(neighborhood_ids)`, a
    method, replaces the static helper; clearer names (`neighborhood_indices`,
    `neighborhood_effects`, `donor_indices`) and the donor step's comment with an example table; the
    setting renamed `handle_unseen_neighborhoods` (sklearn's `handle_unknown` form; the plate keeps
    `unseen_neighborhoods`, a list of neighborhoods); the
    donors' distribution written `probs=torch.ones(J) / J` (the user asked whether `logits=zeros`
    is uniform: yes, torch subtracts `logsumexp`, so any constant vector is). The weighting was
    asked: uniform kept (M99), checked by Fable 5.2 and in brms's source. An empty batch is left as
    is (`.max()` raises; no caller passes zero rows). Fable 5.2 plan review: one must-fix, applied,
    `pd.Index(ids).unique()` in place of `pd.Index(pd.unique(np.asarray(ids)))`, which gave a
    non-unique index for `None` and `NaN` mixed and turned a list's `NaN` into `'nan'`; the stale
    references in the module's messages fixed. Tests: the duplicate-raising test replaced by the
    stored ids from repeated training ids (`["N_20", "N_10", "N_30"]`, J = 3) and by `None` and
    `NaN` mixed as one seen neighborhood, and a training `NaN` kept apart from the string `'nan'`
    (it pins `pd.Index` on both sides); the effect built from ids in both files. Fable 5.2 code
    review: accept, no code must-fix; 17 mutations in memory, 13 caught, 2 equivalent (`logits=zeros`,
    unnormalized `ones`), 2 survivors (`np.asarray` before `pd.Index` on either side) killed by the
    `'nan'` test; §7's line and the "helper" wording in M99 and §9.3 fixed; M100 notes that `None`
    and `NaN` merge for ids of one type. Checks (`.mlflow-check/model3/v7b_static.out`,
    `v7b_tests.out`, `v7b_after_review.out`): ruff found an unused import and mypy three
    `ArrayLike` errors (`None` ids, the Index reassigned), fixed by typing the ids
    `Iterable[Hashable]` and naming the Index `row_neighborhood_ids`, then ruff, the formatter and
    mypy (6 files) passed; the effect's, the total's and the contract tests 69 passed (13, 34, 22);
    the `-W error` import exit 0; the grep for the old API found nothing. The full suite was not
    rerun (only these modules and their tests changed; 1,682 passed at V7). After the review's fixes, once: ruff, the formatter and mypy passed, the two test files 48
    passed (14, 34). After the rename to `handle_unseen_neighborhoods`
    (`v7b_rename.out`): ruff passed; the formatter wrapped the unknown-rule test, moving its
    `# type: ignore` off the argument, so mypy failed once; the comment put back on the argument and
    the message wrapped, then ruff, the formatter and mypy passed; the three test files 70 passed
    (14, 34, 22), the effect's again 14.
  - **Round 3 at the stop (2026-12-22, M101):** the user found the total's `forward` checks too
    many and asked for only the necessary ones, in Model 3, the shared ones not twice. Checked in
    memory which bad inputs Pyro catches without them (M101's table); the user kept `n_buildings` in
    `forward`. The total's `forward` lost five checks (X's columns, one value per row, both or
    neither, θ's exposure, `n_buildings`), the probability step's three (X's columns, the counts'
    shape, `n_buildings`); `n_buildings = n_rows if n_buildings is None else n_buildings`; the
    effect added under `if self.neighborhood_effect is not None:` alone. Eight test functions removed: five in the
    total's file (7 cases), three in the probability step's (5 cases). Fable 5.2 plan
    review: sound, three must-fixes applied (the fit bypasses a chaining parent, so the check goes in
    the shared frames-to-tensors method; the table corrected: only an (n, 1) column raises in
    training; the right M-rows: M38, M91, M94, M95) and the `and` form dropped. Code review (Fable 5.2): sound, no
    code must-fix; a missing `neighborhood_indices` with the effect fails loudly ("'<' not supported
    between instances of 'NoneType' and 'int'"), under both rules; applied: the total's test
    docstring ("its checks"), "a scale of 1, allowed" in two tests, M95's "not chosen", the total's
    §9.2 signature, the counts' shape in V10's check list. Checks (`.mlflow-check/model3/v7c_*.out`):
    ruff found an unused `n_cohorts` and two unused `Callable` imports, removed, then ruff, the
    formatter and mypy (7 files) passed; the total's, probability step's, effect's and contract
    tests 70 passed (27, 7, 14, 22); the `-W error` import exit 0; the grep for the removed
    messages found only an unrelated comment in the independent cohorts' test. After the review's
    fixes, once: ruff and the formatter passed, the two test files 34 passed (27, 7).
  - **Round 4 at the stop (2026-12-22, M102, record only):** the user asked why each step has both
    a center argument and a static helper, and whether the centers should be grouped; both
    recommendations taken: the centers' computations move to `model.py` at V10, the constructors keep
    separate numbers. Fable 5.2 plan review: sound; applied: no "Model 3 fit" (M63, V11a), V14's
    per-fold centers, M95 marked, the moved tests named. At the user's ask, an independent Fable 5.2
    check of the two questions, asked neutrally: the same verdicts, with the constraint that the
    computations are static or class methods (recorded in M102).
  - **For V11a:** a validation ELBO on rows with an unseen neighborhood under `"drawn"` warns
    "Found vars in model but not guide"; draws from a prediction on unseen rows hold
    `unseen_neighborhood_donors`, which, fed back to other rows, would be reused silently: feed back
    the parameters only (drop the donor site, as `total`). `Predictive(..., parallel=True)` with
    unseen rows raises in `torch.cat` (M85 uses the sequential flow).
  - **Checks** (`.mlflow-check/model3/v7_static.out`, `v7_tests.out`, `v7_full_suite.out`,
    `v7_after_review.out`): ruff passed, the formatter rewrapped two files; mypy found three
    unnarrowed trace values in the new test (`Any | None`, a site's `fn` typed as a callable),
    narrowed with `isinstance`, then passed (6 files); the effect's, the total's and the contract
    tests 67 passed in 6.9 s (11, 34, 22); `python -W error -c "import age_group_prediction.modeling"`
    exit 0; the grep for the old names in `src` and `tests` found nothing; the full suite, before the code review's two test changes, 1,682 passed, 1 skipped, 1 xfailed in 17 min (its 13 warnings from the old stack and MLflow, as at V6). After
    the code review's fixes, once: ruff and the formatter passed, mypy passed, the two test files 46
    passed in 4.5 s.
- **V8 (2026-12-22, Opus 5.5).** Addition 3: the fixed-effects level of the neighborhood effect,
  §3's $u_j = s\,z_j$, $z_j \sim \mathcal N(0, 1)$, $s = 1$ (so $u_j \sim \mathcal N(0, 1^2)$, no σ
  site), beside the hierarchical $u_j = \sigma_u z_j$ (M17, M57, M58, M103). `NeighborhoodEffect`
  gains `level` (`"hierarchical"`, the default, or `"fixed_effects"`) and `fixed_effects_scale=1.0`;
  `handle_unseen_neighborhoods` gains `"zero"`. The constructor raises on an unknown level, an
  unknown rule, and `"drawn"` at the fixed level. `forward` samples σ_u only when hierarchical and
  otherwise multiplies z by s, so the two levels share every other line; under `"zero"` the table of
  effects grows by zeros that keep u's dtype and any leading draw dimension
  (`new_zeros((*shape[:-1], U))`), under `"drawn"` by the donors' effects as before. The total
  changed in one docstring and one comment only. The probability step's effect waits for V9, the recovery case for
  V11b.
  - **The dialog (the user's choices, M103):** the level as one named setting (the independent
    Fable 5.2 check, asked neutrally, the same); for s the session proposed a constructor setting,
    the user asked why not 1.0 written in the code, then whether σ's prior width could serve both
    levels and what the best practice is. A second neutral Fable 5.2 check: not one argument (a
    prior's width at one level, the spread itself at the other, with different defaults), and s a
    setting so the prior-sensitivity refit reaches every prior width, never searched. The user
    chose the setting.
  - **Library checks (Pyro 1.9.1, in memory):** at the fixed level the trace holds the plate and z
    only; 5 SVI steps with `AutoMultivariateNormal` ran under `-W error` (its sites: the intercept,
    the coefficients, log(1/δ), z), and `Predictive` with the guide gave totals (5, 4) on new rows
    holding an unseen neighborhood (index J under "zero"); prior draws z (6, J), total (6, 5); fed
    back on 7 new rows, total (6, 7); "zero" with z of (2, J) gives (2, J + U). The plan's review
    repeated these at both levels and rules, `Predictive(parallel=True)` included, except "drawn"
    with unseen rows, which still raises under `parallel=True` (V7's note; M85 uses the sequential flow).
  - **Tests (no fit).** `tests/unit/test_modeling_bayesian_neighborhood_effect.py` (21, +7): the
    fixed level at s = 1.0 and 2.0, conditioned on σ_u = 0.3 too, returns s·z at repeated,
    out-of-order indices, has no `neighborhood_scale` site, and its log density is scipy's
    Σ log N(z; 0, 1); "zero" at both levels gives `[0, u1, 0, 0, u3]` at indices `[J, 1, J + 1, J, 3]`
    with no donor site; the two-draw test parametrized by "drawn" and "zero" (zeros in both draws'
    unseen columns); an unknown level raises; "drawn" at the fixed level raises when built; the
    unknown-rule test now uses `"nearest"`. `tests/unit/test_modeling_bayesian_total.py` (25, +4):
    the effect against scipy by level × (all rows, a batch of 400; the likelihood 4 times, the
    effect's priors once; at the fixed level u = z by id and the σ_u 0.15 in the conditioned values
    unused); the fed-back draws by (hierarchical, "drawn") and (fixed effects, "zero") × (same rows,
    7 new rows with two unseen neighborhoods): totals (20, n_rows), donors only under "drawn" with
    unseen rows. The helpers `_scipy_neighborhood_log_priors(None)` (z's terms only) and
    `_scipy_neighborhood_effects(scale)`.
  - **Reviews (Fable 5.2).** *The plan:* sound, no must-fix; the planned `forward` rerun in memory
    at both levels and rules, each listed fault (σ sampled at the fixed level, s dropped, zeros
    without the draw dimension, "zero" into the donor branch, either new check removed) failing a
    test. Applied: one fixed-level test with three assertions in place of two, the total's
    fixed-level prior-draw case dropped (the fed-back case runs it), `new_zeros`, shape comments with
    `...`, the unlisted docstrings and record rows (M17, M19, M66, M99, the V7 note), and
    `fixed_effects_scale` recorded as deliberately unchecked. *The code:* no must-fix; correct at both
    levels and three rules, sequential and `parallel=True` (except V7's known "drawn" case); 30
    mutations in memory, one survivor (s applied at the hierarchical level too), killed by building
    the hierarchical effect test with `fixed_effects_scale=2.0`; two equivalent (`!= "fixed_effects"`,
    `torch.zeros`). Applied: that test, `forward`'s docstring (σ_u hierarchical only, `(..., n)`),
    three record wordings (the `parallel=True` exception, "one docstring and one comment", §9.3's
    "s = 1"). Not applied: "(superseded: M103)" in §8 (history, superseded by §9 as a whole).
  - **Checks** (`.mlflow-check/model3/v8_static.out`, `v8_tests.out`, `v8_full_suite.out`): ruff
    and the formatter passed; mypy refused a float assigned to `scale`, typed from the tensor branch,
    so `scale: torch.Tensor | float` is declared before the branch, then mypy passed (4 files); the
    effect's and the total's tests 46 passed in 3.6 s (21, 25); the contract tests 22 passed;
    `python -W error -c "import age_group_prediction.modeling"` exit 0; the full suite, before the code review's two changes, 1,678 passed, 1 skipped, 1 xfailed
    in 11.5 min (4 fewer than V7's 1,682: the total's, the effect's and the probability step's files held 34,
    11 and 18 cases at that run and hold 25, 21 and 13 now, after V7's later rounds and V8's +11; its 13
    warnings from the old stack and MLflow). After
    the code review's fixes (`v8_after_review.out`), once: ruff, the formatter and mypy passed (2 files),
    the effect's tests 21 passed.
- **V9 (2026-12-22, Opus 5.5).** Addition 4: the neighborhood effect in the probability step,
  §3's $G_{b,k} = \gamma_{0,k} + w_b^\top\gamma_k + v_{j[b],k}$ for the two free cohorts, with
  $v_{j,k} = \sigma_{v,k} z_{j,k}$, $z_{j,k} \sim \mathcal N(0, 1)$, $\sigma_{v,k} \sim
  \text{HalfNormal}(0.5)$ (σ_v of shape (2,), M55), or $s\,z_{j,k}$ at the fixed-effects level (M9,
  M12, M103, M104). *Revised in the second round below: `int = 1`, always a row per building.*
  `NeighborhoodEffect` gains the last argument `effects_per_neighborhood: int |
  None = None`: None is the total's one effect per neighborhood, unchanged; an integer k samples σ
  as one event of (k,) and z as (J, k) in the neighborhoods' plate with an event of k
  (`.expand(effect_shape).to_event(len(effect_shape))`, a no-op for None), keeps a trailing effect
  dimension on one path ((..., J, 1) for None, dropped at the end), grows the table of effects on
  dim −2 (a row of zeros under `"zero"`, the donor's whole row under `"drawn"`), and returns each
  building's row, (..., n, k). `BayesianCohortProbabilityModel` gains `neighborhood_effect=None`
  (its constructor raises unless the effect gives one effect per free cohort) and `forward` the last
  argument `neighborhood_indices=None`; the effect is added to the free logits outside the
  buildings' plate, before the reference's 0 is put in. `total.py`, its tests and `__init__.py`
  unchanged. M101's sentence now covers the probability step too: an effect without indices fails
  at `None < 0`, indices without an effect are ignored. The recovery cases wait for V11b.
  - **The dialog (the user's choices, M104):** the form, one setting on the same class (not a second
    class, two instances with a site-name prefix, or the class unchanged inside a cohort plate);
    under `"drawn"` one donor shared by the cohorts (not one per cohort); the name
    `effects_per_neighborhood` (not `n_effects`, `n_free_cohorts`). An independent Fable 5.2 check,
    asked neutrally, gave the same two verdicts, with prototypes of the forms in memory (the cohort
    plate: `"drawn"` raised on new rows, "Tensors must have same number of dimensions: got 2 and 3",
    and the step's sites gained a dimension, `intercepts` (5, 1, 1, 2), `shares` (5, 1, 6, 3)) and
    brms's `get_new_rdraws` fetched (one level per new level and draw for all its effects).
  - **Library checks (Pyro 1.9.1, in memory):** one sampling line with `effect_shape` `()` gives
    today's draws, σ (5, 1), z (5, 4); with `(2,)`, σ (5, 1, 2), z (5, 4, 2). The plan's review
    prototyped `forward`: fed back, σ arrives (1, 2) and z (J, 2), so `scale * z` needs no
    unsqueeze; vectorized (D, 1, 2) × (D, J, 2) also works; on 6 rows as 24 buildings σ and z carry
    scale 1, the likelihood 4.
  - **Tests (no fit).** `tests/unit/test_modeling_bayesian_probability.py` (33, +20): hand-set σ_v
    (0.15, 0.4) and z of (4, 2), all different, ids not in index order read by id on the scipy side;
    the log density against scipy's `dirichlet_multinomial` plus the priors by level × reference
    first, middle, last × (all rows, 100 rows as 400 buildings: the likelihood 4 times, the effect's
    priors once); the prior-numbers test with the effect's width 0.8; an effect giving None, 1 or 3
    effects raises in the constructor; prior draws σ (20, 1, 2), z (20, 4, 2), shares (20, 100, 3);
    the parameter draws fed back (`shares` left out, M98) by (hierarchical, "drawn") and (fixed
    effects, "zero") × (same rows, 7 new rows with two unseen neighborhoods): shares (20, n_rows,
    3), donors (20, 2) only under "drawn" with unseen rows, and under "zero" the unseen rows' shares
    equal those of the same draws without the effect. `tests/unit/test_modeling_bayesian_neighborhood_effect.py`
    (28, +7): with two effects, each building's row σ_v,k z_j,k (or s z_j,k at s = 2.0, no σ site)
    at repeated, out-of-order indices and its log density by scipy, per level; "zero" rows of zeros
    with no donor site, "drawn" with donors [3, 0] the donors' whole rows and, drawn rather than
    conditioned, one donor per unseen neighborhood, (U,); the "error" test and the two-draw test
    (σ (2, 1, 2), z (2, J, 2)) parametrized by None and 2.
  - **Reviews (Fable 5.2).** *The plan:* no must-fix; the planned `forward` prototyped at every
    shape path. Applied: the check's reason (silent at 1 or 2 rows), a value check on unseen rows
    at prediction, z different per cohort in the effect's tests, the record's cross-references on
    M55 and M99, the docstring on 1 giving (n, 1). *The code:* no must-fix; the total bit-for-bit
    unchanged (the same traces at HEAD and now, sampled, vectorized and fed back, at both levels and
    three rules); one SVI step on a minibatch and guide-based `Predictive` with unseen rows under
    `AutoMultivariateNormal` and `AutoNormal`; `Predictive(parallel=True)` works except "drawn"
    with unseen rows (M104). Mutations in memory, each caught: a donor per cohort, the cohorts
    swapped (in the effect or the step), the unseen rows first in the table, wrong indices at
    prediction, the effect's priors in the buildings' plate, σ sampled at the fixed level, the
    effect on the reference too, the effect dropped, the check removed or weakened, the squeeze
    wrong, the zeros without the draw dimension; s dropped is caught by the effect's s = 2.0 only
    (the step's tests use s = 1); σ without `to_event` only by the prior-draw shape test. Applied:
    the constructor's comment (0 gives (n, 0) silently, not an error; the step refuses anything but
    its free cohorts), the donor-shape assertion on a drawn rather than conditioned site (it read
    back its own conditioned value), σ's shape comment, σ_u named as the step's σ_v. Not applied:
    the new-row constants placed mid-file (as in the total's test file); `True` passing as k = 1.
  - **Checks** (`.mlflow-check/model3/v9_static.out`, `v9_tests.out`, `v9_full_suite.out`,
    `v9_after_review.out`): ruff and the formatter passed; mypy refused an unnarrowed trace value
    in a test (`Any | None`), narrowed with `isinstance`, then passed (4 files); the probability
    step's tests 33 passed, the effect's 28, the total's 25 (unchanged), the contract tests 22;
    `python -W error -c "import age_group_prediction.modeling"` exit 0; the full suite 1,705
    passed, 1 skipped, 1 xfailed in 11.3 min (V8's 1,678 + 27; its 13 warnings from the old stack
    and MLflow). After the code review's fixes, once: ruff, the formatter and mypy passed (2 files),
    the effect's tests 28 passed.
  - **Second round, at the user's review (2026-12-22, M104 rewritten).** The user's two notes:
    `effects_per_neighborhood=1` set the flag `one_effect` to False and gave (n, 1), so None and 1
    both meant one effect in two shapes; and `*draw_shape, _, n_effects = neighborhood_effects.shape`
    in the "zero" branch was hard to read (`draw_shape` is the "..." of u's (..., J, k): () in
    training and in the sequential `Predictive`, (D,) when D draws come at once). An independent
    Fable 5.2 check, asked neutrally, preferred the count always an integer (checked in memory: the
    total's log density equal at both levels, prior and fed-back draws and a guide working); the
    user agreed ("always an integer simplifies things"). Now `effects_per_neighborhood: int = 1`:
    σ (k,), z (J, k), each building's row (..., n, k), with no flag, no `expand(())` no-op and no
    unsqueeze/squeeze; the total takes its one column, `[..., 0]`, and its constructor refuses a
    count other than 1 (a 2 would use the first column silently); the "zero" branch names
    `draw_shape = neighborhood_effects.shape[:-2]` on its own line. The total's σ_u and z draws
    gain a trailing 1, (20, 1, 1) and (20, J, 1). Tests: the total's conditioned σ_u (1,) and z
    (J, 1), its prior-draw shapes, a new test (an effect of 2 raises); the effect's one-effect
    values (1,) and (J, 1) with expectations of (n, 1), so `pytest.approx` checks the shape (the
    "zero" test had compared with a list, which passed (n,) too); the parametrizations by None
    now by 1; the step's mismatch test by 1 and 3; one assertion that σ_v is one event of (2,).
    Fable 5.2 plan review: no must-fix; applied the (n, 1) expectations, the prior-draw comment,
    §9.3's row, k from the setting in the zeros. Code review: no must-fix; the shape grid (k 1 and
    2 × levels × rules × plain, fed back, vectorized) without a mismatch, the total's log density
    equal to HEAD's to the last digit in 10 cases, and every listed mutation caught (`[..., 0]`
    dropped, `[0]`, both checks removed, (n,) for k = 1, zeros without the draw dimension, a donor
    per cohort, one σ shared by the cohorts, the cohorts swapped); applied: k spelled once
    (`n_effects`), "at the hierarchical level" in two docstrings, the step's comment ("any other
    count"), the σ event-shape assertion (σ without `to_event` had survived the effect's file).
    Checks (`.mlflow-check/model3/v9b_static.out`, `v9b_tests.out`, `v9b_after_review.out`), once:
    ruff and mypy passed, the formatter rewrapped one line (6 files); the effect's tests 28 passed,
    the total's 26, the probability step's 32, the contract tests 22; the `-W error` import exit 0.
    After the review's fixes: ruff and the formatter passed, mypy refused an unnarrowed trace value
    (a site's `fn` typed as a callable), narrowed with `isinstance`, then passed (3 files); the three
    test files 28, 26, 32 passed, the effect's again 28. The full suite was not rerun (only these
    modules and their tests changed; 1,705 passed at V9's first round).
- **V10 (2026-12-22, Opus 5.5).** Model 3 itself, `BayesianTotalTimesProbabilityModel` in the new
  `model.py` (M47, M63, M101, M102, M105): a plain class holding the two steps, one fitted feature
  transformer per step, `use_exposure` and `neighborhood_column="neighborhood_id"`; no training. The
  constructor checks each transformer's width against its step's `n_features` and θ only with
  `use_exposure`. The static `intercept_center` and `intercept_centers` moved here from the steps,
  bodies unchanged (θ's center stays one line at the caller, M95). `create_step_inputs(X, y=None,
  exposure=None)` returns each step's `forward` arguments as a dict (X from the step's transformer,
  log A or zeros, the totals as y's row sums, the counts, each step's indices from its own effect),
  checking the exposure (given under `use_exposure=True`, one value per row) and y's shape (n_rows,
  K) once; a passed exposure under `use_exposure=False` is ignored, as `CountModel`. `sample_counts(X,
  exposure=None, *, n_draws=1_000, random_state)` runs `Predictive(step, num_samples=n_draws)` once
  per step on the rows inside `torch.random.fork_rng(devices=[])` seeded by `random_state`, then
  splits in numpy: per draw and building a Dirichlet(ξ p_b) as gammas normalized, then
  `Generator.multinomial` of that draw's total, counts (n_draws, n_rows, K). `total.py` and
  `probability.py` lost the helpers and their numpy imports; their docstrings name Model 3's methods.
  Both `__init__.py` files export the class; `modeling/__init__.py` says Model 3's Bayesian classes do
  not subclass `BaseAgeGroupModel`.
  - **The dialog (the user's choices, M105):** a required `random_state`; the six fields; the method
    `create_step_inputs` returning two dicts. The draws: the session first recommended the caller
    passing parameter draws for Model 3 to feed back (an independent Fable 5.2 check, asked
    neutrally, agreed between that and drawing inside); the user asked whether the draws belong in
    Pyro's `Predictive` "outside" and what the best practice is. A second neutral Fable 5.2 check,
    with a third option (the caller runs `Predictive` for each step, Model 3 only splits), found
    Pyro's one call per step on the predicted rows best, placed inside `sample_counts`; the user
    chose it.
  - **Library checks (in memory):** numpy 2.5.1's `Generator.dirichlet` refuses a 2-D α ("object
    too deep for desired array"); `Generator.multinomial` broadcasts totals (D, n) against shares
    (D, n, K). The plan review: `y.to_numpy(dtype=float)` and the transformed X are float64; NB
    totals cast to int64 exactly (up to 64,656 drawn); 1,000 draws on 913 rows in 0.54 s for both
    `Predictive` calls and 0.25 s for the split; at ξ = 0.01 all of a row's gammas can underflow to 0
    (121 of 200,000 rows) and the multinomial then raises on the NaN, so a comment, no check.
  - **Tests.** `tests/unit/test_modeling_bayesian_model.py` (new, 24, no fit): each draw's counts
    sum to the totals redrawn from the total step under the same seed; with every prior pinned
    (totals Poisson(200), ξ = 4) each cohort's share has the softmax of the centers as its mean and
    p(1 − p)(C + ξ)/(C(1 + ξ)) as its variance; with the probability step's own priors and its effect
    on (totals Poisson(10,000), ξ = 1e8) each draw's C_k / C equals that draw's redrawn shares of that
    row; shapes and integer counts on the same rows and on 7 new rows with two unseen neighborhoods,
    with and without the effects; the same seed gives the same counts, another seed others, the
    caller's torch, numpy and `random` states unchanged; the step inputs (the two effects built from
    opposite id orders, so a step reading the other's indices fails); without y, effects or exposure
    only X and zeros, a passed exposure ignored; the checks (a one-column transformer for each step,
    θ without the exposure, a missing exposure, an (n, 1) exposure, counts a cohort or a row short);
    the four moved helper tests on the new file's data. The total's file 24 (−2), the probability
    step's 30 (−2, and the reference test keeps its constructor half).
  - **Reviews (Fable 5.2).** *The plan:* no must-fix; prototyped in memory over 12 combinations
    (effects, exposure, θ). Applied: the split's own test (four faults kept every row sum: no
    Dirichlet, `exp` dropped, ξ fixed at 1, cohorts swapped), an exposure ignored rather than refused
    under `use_exposure=False` (as `CountModel`), the docstring and record items, the width test over
    both steps, opposite id orders, the row-short case. *The code:* no must-fix; every listed fault
    caught by mutation (the split's four, indices swapped, either width check, each data check,
    `fork_rng`, totals not y's row sums, numpy unseeded). Applied: the shares test (three mutants had
    survived the whole file: the rows' shares reversed, draw 0's shares for every draw, the
    probability step without its indices; each now caught, `.mlflow-check/model3/v10_mutations.out`),
    three stale "the caller …" sentences (`total.py`, `probability.py` and its test), the
    constructor's loop as two plain checks, the shape comments.
  - **Checks** (`.mlflow-check/model3/v10_static.out`, `v10_static_after_fix.out`, `v10_tests.out`,
    `v10_full_suite.out`, `v10_after_review.out`): ruff passed; the formatter asked for three
    rewraps and mypy refused `np.random.get_state()[1]` (a dict-or-tuple), read as
    `get_state(legacy=False)["state"]`; then ruff, the formatter and mypy passed (8 files); the
    model's, total's, probability step's, effect's and contract tests 127 passed in 6.8 s (23, 24,
    30, 28, 22); `python -W error -c "import age_group_prediction.modeling"` exit 0; the full suite, before the code review's fixes, 1,724 passed, 1 skipped, 1 xfailed in 10.9 min (its 13 warnings from the old stack and MLflow, as before).
    After the review's fixes, once: ruff, the formatter and mypy passed (5 files), the three changed
    test files 78 passed (24, 24, 30).
  - **Second round, at the user's review (2026-12-22, Opus 5.5; M106).** `model.py` and its tests
    rewritten; the steps changed in docstrings only. The class keeps its name and holds the two
    steps, one fitted transformer per step, `exposure_column="n_apartments"` and
    `neighborhood_column="neighborhood_id"`; the constructor checks only θ against `exposure_column`.
    `create_step_inputs(step, X)` makes one step's `{"X"[, "neighborhood_indices"]}`, checking the
    transformed X's width there; `create_log_exposure(X)` reads the column through
    `ExposureTransformer` (zeros under None). `sample_draws(X, *, n_draws=1_000, random_state)` runs
    the two `Predictive` calls, then `dist.Dirichlet(ξ p_b).sample()`, all inside one seeded
    `fork_rng`, then numpy's multinomial of each draw's totals, and returns
    `TotalTimesProbabilityDraws(cohort_counts, total_draws, probability_draws)`, exported from both
    `__init__.py` files. "Model 3", `sample_counts` and `use_exposure` left `bayesian/`,
    `modeling/__init__.py` and the Bayesian test files (the grep finds nothing; `CountModel`'s own
    `use_exposure` stays). mypy refused the two step types in one `if/elif` (`model` declared as their
    union, then passed).
    - **Tests** (`test_modeling_bayesian_model.py`, 24, no fit): X and the 7 new rows gain
      `n_apartments`; the three draw tests read the returned tuple (each draw's counts sum to its
      `total`; the DM's mean and variance with every prior pinned, ξ = 4; each draw's C_k / C equals
      its `shares` at ξ = 1e8 with the effect on); new: the exposure reaches the total (pinned Poisson
      priors at 10 children per apartment, θ on and pinned at 0: each row's mean total over 200 draws
      is A_b × 10 within 5%); shapes of the counts, `total` and `shares` on the same and the new rows,
      with and without effects; the same seed gives the same counts and the same two dicts, another
      seed other counts, the caller's states untouched; each step's inputs (its features, its own
      effect's indices; only `X` without an effect; an unknown step raises); the log exposure (the
      column's log, or zeros); the checks (a one-column transformer raises in `create_step_inputs`
      for each step; θ without `exposure_column` in the constructor); the four helper tests; after the review, the two columns read by
      their names (renamed columns give the default's log exposure and indices). Removed:
      the step-inputs-with-y, the missing- and (n, 1)-exposure and the y-shape tests.
    - **Checks** (`.mlflow-check/model3/v10b_*.out`): ruff and the formatter passed (one file
      rewrapped first); mypy one error, fixed, then ruff, the formatter and mypy passed (8 files,
      `v10b_static_after_fix.out`); the model's, total's, probability step's, effect's and package
      tests 107 passed (23, 24, 30, 28, 2; `v10b_tests.out`); the contract tests, missed in that run
      (the package file run in their place), then once, 22 passed (`v10b_contract.out`);
      `python -W error -c "import age_group_prediction.modeling"` exit 0 and the grep empty
      (`v10b_import_grep.out`). The full suite not rerun (1,724 at the first round).
    - **Code review (Fable 5.2):** no must-fix; 32 mutants on copies
      (`.mlflow-check/model3/v10b_review/mutants.out`), every listed one caught (no Dirichlet, zeros
      for the exposure, swapped indices, the width or θ check dropped, `fork_rng` dropped, totals
      redrawn, the shares rolled over rows or draws, …); six survived. Applied: a test with renamed
      columns (survivors `neighborhood_column` and `exposure_column` ignored, which now raise a
      `KeyError`); the other seed's totals compared too (survivor: torch's seed fixed); the tuple's
      shapes said to be the total's, for example; a clearer shape comment. Left: a fixed numpy seed,
      ξ averaged over draws, the two steps sharing a seed (contrived). After the fixes, once
      (`v10b_after_review.out`): ruff, the formatter and mypy passed (2 files), the model's tests 24
      passed.
    - **At the stop.** The user asked whether the inputs miss the targets (`totals`,
      `cohort_counts`) and `n_buildings`. A neutral Fable 5.2 check: keep the targets out until
      their training caller exists (V11a decides an optional `y`); never `n_buildings` from the
      method (it describes the call, not the frame); fix the docstring that caused the question.
      The user took both, then asked whether they are best practice. A second Fable 5.2 check,
      against the installed Pyro 1.9.1: in source, `plate`'s `size` is "size of the collection
      being subsampled" (`pyro/primitives.py`) and `subsample_messenger.py:174` scales the
      likelihood by `size / subsample_size`, so the dataset's owner passes 913 and a short last
      batch (913 = 7 × 128 + 17) is scaled right; by judgment, sklearn keeps y out of
      `transform`/`predict` and PyTorch puts targets in the training batch; Pyro's Lightning
      example is not installed, so not checked. It also caught a false line in the planned
      docstring ("all prediction needs": the total also needs `log_exposure`). The docstring now
      names the caller's additions; then, once, ruff and the formatter passed
      (`v10b_docstring.out`).
- **V11 (2026-12-22, Opus 5.5).** The prior predictive check (M18) on the src classes, as a
  section of the new notebook `notebooks/03b_bayesian_model.py` (M107); nothing in src or
  tests changed.
  - **The stop first (M107).** V10's `sample_draws` already draws from the priors (no guide yet), so
    the row's "one function" existed. The session proposed a throwaway script; the user asked
    whether it needs one, and chose the notebook now, its characterization test with PR 2, the
    coverage by best practice (five settings), tables plus one figure, and the name `03b`. Three
    neutral Fable 5.2 checks, the first against Pyro 1.9.1's `predictive.py`.
  - **The notebook.** Data, share transform and split copied from 03 (X keeps `neighborhood_id`,
    11 columns); the two transformers of M25 fitted on the 913 training buildings (10 and 13
    columns, as `a1.out` prints them; this run does not print them); `build_model(total_level, exposure_setting, probability_level)` builds the effects,
    the centers by the class's static methods (θ's center one line), the steps and the class; five
    `sample_draws(train X, n_draws=1_000, random_state=42)` calls. Per setting two tables, training
    beside the priors, per cohort first: the per-building quantities' quantiles (1–99%, the
    simulated buildings pooled over the draws) with δ, ξ, σ_u, σ_v; the citywide quantities (one
    value per dataset: training's value, the priors' mean, 5%, 50%, 95%). One plotly grid: the
    three neighborhood levels by each cohort's share (among buildings with a child) and children
    per apartment (cut at 4), training densities over the prior draws', bins centered on 0, w, 2w,
    … and normalized over the full range. The tables are printed as well, for the record.
  - **The check** (`.mlflow-check/model3/v11_prior_check.out`, the notebook run once as a script,
    exit 0, no warning; about 12 s by the shell's `time`, not in the file). Per cohort first, neighborhoods ignored (training beside the priors,
    5%–95% of buildings with a child): kindergarten share 0.02–0.45 against 0–0.79, elementary
    0.20–0.56 against 0–0.80, high school 0.15–0.62 against 0–0.87; citywide shares 0.273 / 0.383 /
    0.344 against prior medians 0.282 / 0.346 / 0.342 (5%–95% about 0.11–0.52, 0.19–0.53,
    0.16–0.60); buildings with no child of the cohort 5.1% / 1.4% / 0.9% against prior means 15% /
    8.4% / 11%. The total: children per apartment 0.21–1.80 against 0.13–3.84; above 3 per
    apartment 0.2% against 8.0%; citywide 0.84 against a median of 1.01 (5%–95% 0.35–3.08); no
    child 0.1% against 0.6%.
    - **Beside A1's stand-in** (confirmed priors; the src classes with elementary as the
      reference): above 3 per apartment 8.0% (A1 8.4%), fixed effects 17.2% (17.3%), hierarchical
      10.0% (10.5%), with θ 8.1% (8.7%); the rate's 95% point 3.84 (3.93); δ's median 0.049
      (0.048); ξ's 20.8 (19.0); σ_u's 0.34 (0.34); σ_v's 0.34 and 0.34 (A1 against high school:
      0.35 and 0.31); the kindergarten share's 95% point 0.79 (0.80). Every row compared agrees
      within the noise of 1,000 draws, so the src priors are A1's confirmed table. The other two
      cohorts' rows differ as the reference moved from high school to elementary (M60): the
      elementary share's 95% point 0.80 (A1 0.90), high school's 0.87 (0.76); citywide medians
      elementary 0.346 (0.386), high school 0.342 (0.312). Either way the reference's citywide
      share sits below training (0.346 against 0.383; A1's high school 0.312 against 0.344), the
      free cohorts on it.
    - **By size, θ:** children per apartment in the smallest and largest tenth of buildings, prior
      medians 0.78 and 0.80 (training 0.83 and 0.75); 95% points 4.3 and 4.5 with θ, 4.3 and 3.5
      without.
    - **No exposure, checked for the first time:** children per building 5–153 (median 32) against
      training's 6–85 (27), 99% point 308 against 143; buildings with no child 0.4%. Divided by the
      real apartments it shows the missing offset: the smallest tenth's median 1.7 children per
      apartment and the largest's 0.31, against training's 0.83 and 0.75. Above "3 per apartment"
      12% of buildings, from small buildings given a typical building's children.
    - **Still wide by design**, as in A1: fixed effects allow a building of 8 children per
      apartment at the 95% point (training 1.8) and a largest building of 1,622 children at the
      median dataset; every setting puts at least 5% of buildings with a child at a share of 0 for each
      cohort, and at least 1% at 1 (the output does not separate the causes: small totals, a 5%
      point of 4 children, the coefficients' and the effects' widths, and ξ's low tail). The
      "8.0% above 3" is a mean over skewed datasets: the median dataset has 2.5%, the 95% one 36%.
  - **Reviews (Fable 5.2).** *The plan:* one must-fix, applied: under "no exposure" the
    per-apartment rows would read as prior width, so children per building is that setting's row
    and the caveat is printed; also applied: a by-size row for θ, the parameter rows, pre-binned
    densities normalized before the cut, the run without `-W error` (as the notebook tests run).
    *The notebook, before its run:* no must-fix (`marimo check` passed; the quantities, shapes and
    copied cells checked, toy runs of the pandas and plotly calls); applied: short row titles,
    `legendgroup`, centered bins, `exposure_setting` and `training_apartments` in place of names
    that shadowed the notebook's `exposure`, the feature counts once, the caveat printed, "~10%".
    *The work, after the run:* no must-fix; every number in this entry and M107 matched the
    outputs. Applied: the reference's effect on the cohort rows beside A1, no single cause for the
    shares at 0 and 1, the facts not in an output marked, "a section" for "the first section", and
    the notebook title's list of its three sections (markdown only, after the run; then once ruff,
    the formatter and `marimo check` as before, `v11_static_after_work_review.out`). Left for the
    user: the unused validation and test parts and the `exposure` series (kept for PR 2 and as 03's
    positivity check), and the column count by a transform (code changes after the one run).
  - **Checks** (`.mlflow-check/model3/v11_static.out`, `v11_static_after_fix.out`,
    `v11_static_after_review.out`, `v11_prior_check.out`, `v11_import.out`): ruff found 7
    `PLR1711` and 1 `B018` (marimo's bare `return` and the figure as a cell's last expression,
    as in 03 and 04, 22 and 2 between them, left), and 2 `RUF059` (the unused validation and test parts, now
    cell-private); the formatter rewrapped the file (03 and 04 are not ruff-formatted either);
    mypy passed (33 files, src unchanged). After the fixes, ruff showed only marimo's 8, the
    formatter passed, `marimo check` exit 0. The notebook run once (above); `python -W error -c
    "import age_group_prediction.modeling"` exit 0. No test file changed, so no test run.
  - **The redesign at the user's review (2026-12-23, M108; Opus 5.5 implemented, Fable 5.2
    planned and reviewed).** The wrapper's two static methods became module functions:
    `compute_total_intercept_center` and the new `compute_log_exposure_center` in `total.py`,
    `compute_cohort_intercept_centers` in `probability.py`, exported from the package; their
    four tests moved to the steps' test files, one added for the log exposure center. In the
    notebook, `build_model` became three cells: the prior centers computed once and printed
    (β0 −0.1714, without the exposure 3.5302; θ's center 3.5715; γ0 −0.3391 and −0.1065), the
    builders `build_total_model` and `build_probability_model` (the feature counts from
    `len(transformer.feature_names_)`), and the settings loop that builds the wrapper.
    Checks, once each: ruff and the formatter (the notebook keeps marimo's 8), mypy passed,
    81 tests passed, `marimo check` exit 0; the notebook rerun
    (`.mlflow-check/model3/v11_prior_check_redesign.out`) is identical to
    `v11_prior_check.out` in every table, the new `prior_centers` line apart.
    The two open cleanups, the user's choices: the validation and test parts stay cell-private
    (the same split code as 03; the tuning sections need them); the centers and the tables
    read the apartments from `train_age_group.exposure`, the checked series, in place of
    `X["n_apartments"]` (rerun identical, `v11_prior_check_exposure.out`).
- **V11a (2026-12-23, Opus 5.5).** Training: each step's guide fitted by SVI through Lightning.
  - **The stop first (M109–M114, M71).** Five questions and one the plan had left open (how
    `sample_draws` gets the guides, M105), each after a neutral Fable 5.2 check run on the
    installed Pyro 1.9.1, Lightning 2.6.6 and torch 2.14 (inline, nothing written). The user asked
    for the best practice three times: on the fit's form (they prefer classes when the complexity
    or saving calls for one: the guide holds the whole trained state, saved by its `state_dict`
    without pickle, so a function, M109); on minibatches (they wanted them configurable now, M111;
    the libraries' rule for a batch at or above the rows checked in Pyro's, torch's and sklearn's
    sources at their ask); and on a record of settings (M112). They chose the builders in src now,
    from computed centers (M114), against the check's "wait for V14".
  - **The code.** `bayesian/__init__.py`: `pyro.settings.set(module_local_params=True)` and
    Lightning's rank-zero logger at WARNING beside the thread and dtype lines (the check: without
    the setting a second fresh guide on the same model starts from the first fit's parameters);
    the new names exported, `SVISettings` and `SVIFit` also from `modeling`. `inference.py` (new, from the
    parked draft): `SVISettings`, `SVIFit`, `SVILightningModule`, `fit_svi` (M109–M112). The draft's
    `StochasticVariationalInference` class, its `sample` and `n_draws` are gone; its loss per row,
    `len(batch[0])`, became the loss over the training rows' count, right on minibatches too.
    `model.py`: `create_step_inputs(step, X, y=None)` (M110), `sample_draws` with the guides
    (M113). The notebook: the builders' cell gone, the settings loop builds the neighborhood
    effect (None at "ignored") and the two steps with their constructors (M115; the three src
    builders of M114 were built, then removed).
  - **Tests** (`tests/unit/test_modeling_bayesian_inference.py`, new; real SVI on a Normal-mean
    model of 20 rows, posterior SD 0.218, its plate scaled for minibatches as the steps'): the
    guide's draws match the posterior (mean within 0.25 SD, SD within 30%); a default fit stops
    early and says so, a 50-step fit is cut and says so; batches of 5 reach the same posterior; a
    batch size of 20 or 21 equals None bit for bit; the same seed gives the same losses and guide
    state, another seed differs; the caller's torch, numpy and `random` states untouched; no file
    written; no warning and no Lightning log line under `-W error` (both paths); a fit in a joblib
    worker equals one here. The package guard's fresh process asserts `module_local_params`. The
    wrapper: the inputs' keys with and without y, the targets equal y's row sums and y, a reversed
    y raises; draws from two 50-step guides (the probability step's on batches of 16 with its
    effect, the new rows with two unseen neighborhoods under "drawn"): counts sum to the totals,
    the parameters differ from the prior draws under the same seed.
  - **Checks of the first build, each once** (`.mlflow-check/model3/v11a_*.out`): ruff's first call passed the file
    list as one word (zsh, as at V3) and checked nothing; run again with an array, it passed. The
    formatter rewrapped five files (three long lines, three trailing blank lines). mypy: src
    passed (34 files); the new test's numpy state check read `get_state()` as a tuple, which
    numpy's types call a dict, fixed with `legacy=False` as the wrapper's tests do, then passed.
    `marimo check` exit 0, one warning on the user's empty cell (kept); the notebook keeps
    marimo's 8 ruff findings. The tests: 155 passed in 27.7 s (the six Bayesian files and the
    contract test). `python -W error -c "import age_group_prediction.modeling"` exit 0. The
    notebook run once as a script: its output equals `v11_prior_check_exposure.out` (no
    difference), so the prior path is unchanged.
  - **The user's notes at the stop (2026-12-23), before validating the work.** The three builders
    go (M115): the notebook builds the effect and the steps explicitly. Opus 5.6 replaces Fable
    5.2 for the complex work and the reviews (M116). The user had no time to validate the work,
    so a new session finishes V11a: it removes the builders, applies the findings of the Fable
    5.2 review of the work that was running at the note (saved verbatim in
    `.mlflow-check/model3/v11a_review.md`, none applied yet), reruns the checks once, has an Opus
    5.6 review, then stops for the user's review. Uncommitted.
  - **The finish (2026-12-23, Opus 5.6).** The builders are gone (M115; their diff is kept in
    `.mlflow-check/model3/v11a_builders_removed.patch`): `total.py`, `probability.py`,
    `neighborhood_effect.py` and their tests are again as committed at V11. The review's
    should-fix items: (1) `stopped_early` now reads Lightning's `EarlyStopping.stopped_epoch > 0`;
    comparing the steps with `max_steps` called a fit that went flat at step 1,600 of at most 1,600
    cut. (2) The minibatch loss per building is pinned to the full batch's within 0.02 (last 100
    steps: 1.334 and 1.338). (3) A new test sets `min_improvement=1e6`, so every epoch after the
    first is flat and the fit stops at exactly (1 + 3) × 10 = 40 steps, also with `max_steps=40`.
    (4) No check of the settings' values (M117). The nits: the guides' test renamed, a comment
    names `min_improvement`, `SVILightningModule` no longer exported from `modeling`; left:
    `create_step_inputs`' second test of the step, M109's sizes. An independent Opus 5.6 review
    of the finish found no must-fix; applied: stale rows marked (M4, M70, M94, M106, M108, §9.2,
    V14's), a comment and an import's layout in src.
  - **Checks of the finish, each once** (`v11a_finish_*.out`): ruff and the format check passed
    after the formatter rewrapped one notebook line; mypy finds nothing in `modeling` or the six
    test files (run on all of `src` this time, it reports 44 errors in the old stack and the
    simulator, none in a file V11a touches); `marimo check` gives its one warning on the user's
    empty cell. 146 tests passed (155 less the builders' 11, plus 2), in three processes at once.
    The `-W error` import exits 0; the notebook's output equals `v11a_prior_check.out`.
  - **The second round, at the user's review (2026-12-23, Opus 5.6; M118–M121).** The user asked
    why the learning rates were constants, how to pass another guide or loss, where the trainer
    belongs, why the full batch was a repeated list, and what `SVIFit` tracks. The guide and the
    loss now come from the caller as one object; both rates are settings; one `StackDataset`
    dataloader replaces the two branches; `SVIFit` keeps the rate of each step; the trainer stays
    inside. Tests: the 40-step test also pins the rates (0.02 for 30 steps, then the minimum 0.015
    for 10); a new one trains an `AutoNormal` guide with two particles and gets that guide back.
  - **Checks of the second round, each once** (`v11a_round2_*.out`): ruff, the format check and
    mypy (`modeling`, the two changed test files) pass; 147 tests passed, in three processes at
    once; the `-W error` import exits 0. The notebook was not rerun: it does not train.
    An independent Opus 5.6 review found no must-fix; applied: `fit_svi`'s sentence on a
    hand-written guide, and stale lines of this record.
  - **The third round, at the user's second review (2026-12-23, Opus 5.6; M122–M124).** The user
    asked whether 10,000 steps are too many, whether the trainer should use the M1's GPU, several
    processes or a logger, whether the rates are worth keeping, and how a seed of None should
    work. Four real fits and a CPU–GPU timing, run once after an independent check of the script
    (`v11a_real_fits.*`, `v11a_cpu_mps.*`), kept `max_steps` and the trainer (M123). The rates
    left `SVIFit` (M122); `rng` replaced `random_state` (M124). Tests: both rates reach Adam and
    its scheduler; for the fit and the draws, one generator gives each call its own numbers and
    repeats from its seed, and no seed gives different results.
  - **Checks of the third round, each once** (`v11a_round3_*.out`): ruff, the format check, mypy
    (`modeling`, the two changed test files) pass; `marimo check` gives its one warning; the two
    test files that call the changed code: 38 passed; the `-W error` import exits 0. The notebook
    ran once: the data's numbers and the prior centers are the same, the simulated ones moved by
    the draws' noise (most in the 1% and 99% quantiles). An independent Opus 5.6 review found
    nothing to fix in the code; applied: notes on which numbers predate M124.
- **V11b.1 (2026-12-23, Opus 5.6).** The guide: three compared, then the user's choice applied.
  - **The probe** (M125, M126): `.mlflow-check/model3/v11b_guides.py` → `v11b_guides.out`, 18 fits
    of both steps, 4 at a time; the neighborhoods hierarchical, 913 training and 305 validation buildings. *Main
    parameters*: the intercepts, coefficients, δ or ξ, and σ. Means over 5 seeds, ± the SD between
    them.
  - **Validation**, CRPS / RMSE (the full covariance's are the longer runs where a fit was cut):

    | | NUTS | Full covariance | Linked blocks | Two blocks |
    |---|---|---|---|---|
    | kindergarten | 2.203 / 4.724 | 2.208 / 4.735 | 2.210 / 4.753 | 2.208 / 4.743 |
    | elementary | 2.459 / 4.903 | 2.466 / 4.914 | 2.476 / 4.951 | 2.461 / 4.901 |
    | high school | 2.466 / 4.990 | 2.465 / 4.973 | 2.468 / 4.992 | 2.472 / 5.011 |
    | composite | 2.376 / 4.874 | 2.380 / 4.875 | 2.385 / 4.900 | 2.380 / 4.886 |
    | total | 5.252 / 10.507 | 5.258 / 10.516 | 5.273 / 10.607 | 5.261 / 10.561 |

    The composite's SD between seeds is 0.005–0.010 (CRPS) and 0.015–0.029 (RMSE); the guides' 95%
    intervals cover 0.959–0.966 of the counts, NUTS's 0.958–0.968. CRPS cannot separate the guides; linked blocks' RMSE is 0.5% (composite)
    and 0.9% (total) above full covariance's, about 2.6 standard errors.
  - **The SDs beside NUTS's** (guide SD / NUTS SD; NUTS's own noise is about 2.5%):

    | | Full covariance | Linked blocks | Two blocks |
    |---|---|---|---|
    | total, main parameters but σ: median (smallest) | 0.99 (0.93) | 0.85 (0.72) | 0.68 (0.58) |
    | probability, the same | 0.98 (0.90) | 0.94 (0.89) | 0.93 (0.78) |
    | neighborhood effects u, total / probability: median | 1.00 / 0.89 | 0.95 / 0.91 | 0.93 / 0.70 |
    | σ, total | 0.67 | 0.62 | 0.62 |
    | σ, probability: kindergarten / elementary | 0.71 / 0.80 | 0.68 / 0.70 | 0.54 / 0.62 |
    | σ's mean, shift in NUTS SDs: total | +0.14 | −0.41 | −0.63 |

    Two blocks fails as A2's draws predicted (about 0.61, an inline Gaussian estimate before the probe): it cannot trade a neighborhood-level coefficient
    against the effects. No guide gets σ's SD right, a Normal on the log scale against a skewed
    posterior (V2). V11b.2's pass rule must allow for it.
  - **Training:**

    | | Full covariance | Linked blocks | Two blocks |
    |---|---|---|---|
    | steps, median: total / probability | 7,800 / 10,900 | 3,600 / 4,600 | 4,700 / 4,500 |
    | seconds, median: total / probability | 30 / 68 | 19 / 28 | 18 / 21 |
    | loss per building: total / probability | 3.5833 / 4.5761 | 3.5827 / 4.5617 | 3.5843 / 4.5625 |

    The full covariance was cut at 10,000 steps on the probability step in every seed; its longer runs
    changed the SDs and scores by no more than the noise. With elementary as the reference (one seed) the
    order of steps and losses is the same.
  - **Not known:** whether linked blocks stopped before its links were learned (its loss on the
    total equals the full covariance's, at less than half the steps); the guides at the fixed-effects level.
  - **The crash.** The probe's first run restarted the computer: it asked `Predictive` for 10,000 draws in one
    call in each of 5 processes, about 51 GB on a 16 GB machine (the processes' sizes in macOS's `panic-full-2026-12-23-165624.0002.panic`). The smoke run's 20
    draws could not show it. The script then drew in batches of 200, in 4 processes, with a guard on
    free memory (never below 35%); the 15 loss curves saved before the crash were reproduced exactly.
  - **The code** (M127–M130): `LinkedBlocksGuide`, `max_steps=20_000`, `draw_in_batches`. Tests: every link
    exists and trains; a missing or an extra name raises; a joblib worker returns the guide; draws from
    a linked guide with unseen neighborhoods; 450 draws come in batches of 200, 200 and 50, none repeated.
  - **Checks, each once** (`v11b1_*.out`): ruff, the format check and mypy (`modeling`, the two changed test files)
    pass after two type annotations; 134 tests passed (the six Bayesian test files); the `-W error` import and the
    notebook exit 0, the notebook's simulated numbers moved by the draws' noise; the memory in `v11b_draw_memory_*.out`.
  - **Reviews (Opus 5.6):** both plans and the probe's script, no must-fix in any. Applied: a final loss over
    every seed, NUTS's noise labelled, the RMSE difference stated, the test of the links. The review
    of the code and this record: no bug; one false sentence here (which draws a seed keeps, M130) and six
    smaller points, all applied (the test now also pins each parameter's kind of distribution).
  - **The user's review:** `main_sites` became `shared_parameter_names`, and the one-line function
    that copied the start moved into its only use; the copy itself stays, since without it Adam raises.
    ruff, mypy and the two changed test files pass again (`v11b1_review_*.out`).
- **W0 (2026-12-27, Opus 5.6).** The plan changed at the user's request (M131–M138, §10). Its checks ran
  once, outside the project, their scripts not kept: an in-memory prototype on the real component classes with simulated data (a
  joint fit of 42 parameters stopped by itself after 4,900 steps, 25 s; every draw's cohorts summed to
  its total), and §10.3's comparisons on the real counts. An independent Opus 5.6 review of the plan ran
  both forms, full batch and in batches of 64; its five must-fix points are applied: the sampler by
  beta-binomials (conditional binomials can round above probability 1), the feature-width check kept,
  the draws' seed, `parallel=True`'s silent failure (§10.4), `total.py`'s docstrings. Only this file changed.
- **T0 (2026-12-27, Opus 5.6).** The total alone comes first, at the user's request (M139–M142, §10.6). An
  independent Opus 5.6 review of the plan measured it inline, nothing written: one fit 9–11 s in all three
  exposure settings, each stopping by itself; a trial of 5 folds in 4 processes 24–28 s and about 2.5 GB;
  out-of-fold PIT coverage with default priors 50.1 / 79.0 / 95.3%. Applied: the objective logged as
  `crps` (notebook 04 leaves the new runs out by it), the metrics on draws apart from those on their mean,
  one seed per fit and its draws, the cut fit's error raised by our code, the feature set of T1's fit named,
  a shift added to the calibration rule, no ranking against Models 1 and 2, θ's width not searched, and
  `check_store.py` left as it is. Only this file changed.
- **W1 (2026-12-27, Opus 5.6).** The sampler the hierarchical composite needs; nothing removed.
  - **`distributions.py`:** `DirichletMultinomial`, Pyro's with only `sample` replaced. At the plan's review the
    user asked why Pyro's own class is not used in `forward`: it scores a total per row but draws only when
    every row has the same total. The class docstring and §10.2 say so.
  - **Dropped at the user's review:** `inputs.py`, with `create_total_inputs` and `create_model_inputs`, was
    built and tested, then deleted: the data is prepared outside, first in the notebook (M144).
  - **Checks of the first build** (`w1_*.out`): ruff, the format check and the `-W error` import pass; mypy, after two
    type annotations, reports only the two errors of the user's draft `forward` in `model.py`; 145 tests passed (the
    two new files, five other Bayesian files, the contract test; `test_modeling_bayesian_model.py` left out
    until W2). **After the removal** (`w1_review_*.out`): the same static
    checks give the same results, and the sampler's and the package's tests pass (8).
  - **This file:** M143's new order goes in with W1; stale references corrected (§9.5's opening, §10's
    opening, T0's row, §10.2's table).
  - **Timing** (inline, script not kept; §10.2): for 305 buildings, 10 draws one building at a time and 100
    all at once, each scaled to 1,000. The reviewer's own runs gave about 46 s and 0.12 s.
  - **Review of the first build (Opus 5.6):** no must-fix; its 14 deliberate mistakes, 7 of them in the sampler,
    were all caught by the tests. Applied: the timing's source. **After the removal:** no must-fix; applied: W2's
    list of removals names `create_step_inputs` and `create_log_exposure`, and M144's checks are tested at T3 and W4b.
- **W2 (2026-12-27, Opus 5.6).** The hierarchical composite as one Pyro model; the old chain removed.
  - **`model.py`, first round (replaced below, M146):** `BayesianCompositeModel`, the shared `forward` (the width check, the total and the probability
    step under their scopes, then the form's last step in the buildings' plate), and
    `BayesianHierarchicalCountModel`, whose last step is one `DirichletMultinomial`. Only the second is
    exported: nobody builds the base. It replaces the user's draft `forward`.
  - **`probability.py` (now `concentration.py`):** `forward(X, neighborhood_indices=None)` returns ξ p; no counts, plate or `shares` site.
  - **Removed, with their tests and exports:** `sample_draws`, `draw_in_batches`, `TotalTimesProbabilityDraws`,
    `create_step_inputs`, `create_log_exposure`, `BayesianTotalTimesProbabilityModel` (its form comes at W4a, chosen by a field),
    `LinkedBlocksGuide` with its constant and imports. `inference.py` and `total.py` otherwise change in
    docstrings only.
  - **Pyro 1.9.1:** `scope` also renames a plate's own site, so the trace holds `total/buildings` and
    `buildings`. The probability step alone, without a plate, no longer gets the size-1 draw dimension from
    `Predictive`; its test gives that dimension explicitly.
  - **The notebook (M145):** the tensors in one cell; the prior check by `Predictive(model)`, three settings.
  - **The prior check** (`w2_prior_check.out`, 10 s, peak 0.87 GB) against `v11b1_prior_check.out`, by the rule fixed
    before the run (a cohort's median citywide share within 0.02, the median citywide children per apartment
    within 15%): passes in the three settings; the largest shifts are 0.010 and 3.4%.
  - **Checks** (`w2_*.out`): ruff, the format check, the `-W error` import and `marimo check` pass (its one
    warning, the empty last cell, was there before); mypy found 6 type errors in the tests, fixed, and passes; 133 tests
    passed (the seven Bayesian files and the contract test), and the two files changed after that pass again (32).
    `w2_example.py`, one building through `forward`, checked by a subagent before its run, gives its hand-computed values.
  - **Review (Opus 5.6):** no must-fix. Of 17 deliberate mistakes the tests caught 15. One survivor, the exposure
    dropped at prediction only, is now tested (prediction uses the same mean and concentrations as training).
    The other, ξ's `[..., None]`, matters only for several draws at once: to test at W6. Also applied: three
    docstrings; the two changed test files pass again (`w2_after_review.out`).
  - **The user's review (M146):** the step is named "concentration"; one class, `BayesianCompositeModel`, in place of
    the base and `BayesianHierarchicalCountModel` named above. Names and structure only: the same 133 tests, and the
    prior check's tables equal the first round's line by line but for ξ's label (`w2b_*.out`). `w2_example.py` is
    kept as it ran; it imports the old names, so it no longer runs.
    An independent Opus 5.6 review: no must-fix in the code; two wrong lines of this file and some wording corrected.
  - **Known for T1 and W3:** a log exposure given as (n, 1) instead of (n,) raises nothing and gives a wrong
    density, so the notebook's tensor code must keep it (n,).
- **W4a (2026-12-27, Opus 5.6).** The composite's second form, total times probability (M147–M150).
  - **First round (replaced below). `probability.py`:** `BayesianCohortProbabilityModel(added_count)`: given α, it returns the
    probabilities, observed at the smoothed shares in training, drawn at prediction; a childless building
    is masked out. **`model.py`:** `cohort_counts_form` and `added_count` (renamed below); only `forward`'s last step
    changes. The total step, the concentration step, `fit_svi` and the notebook are unchanged.
  - **Pyro 1.9.1:** `pyro.deterministic` is a masked `Delta` with `obs`: it adds 0 to the log density, and
    `Predictive` returns it with the other sites. torch's Dirichlet accepts a share of 0 and gives an infinite
    log density, so M133's "refuses" is corrected.
  - **One building through both forms** (`w4a_example.py`, checked by a subagent before its run): 9 / 13 / 12
    children, α = 6.5 / 7.5 / 6.1. Training: the total's log density is −3.24 in both; the cohorts' is −4.85 for the
    counts, 2.62 for the shares 26.8 / 38.0 / 35.2% (a density, so the two do not compare). Prediction, first draw,
    total 62: 14 / 35 / 13 against 15.6 / 23.6 / 22.8. All equal the subagent's own scipy numbers, and
    the first form's draws equal W2's.
  - **Checks** (`w4a_*.out`, `w4a_tests/`): ruff, the format check, the `-W error` import and mypy (6 type errors in the new
    tests, fixed) pass; the full suite, 1,740 passed, 1 skipped, 1 expected failure, in 7:18 with 4
    processes taking files from one queue, against about 11 minutes.
  - **Review (Opus 5.6):** no must-fix. The first form is bit-identical to the last commit's (trace, draws,
    random state, one seed). Of 17 deliberate mistakes the tests caught 15; the two survivors, the default form changed and
    a building with one child masked, are now tested. Also applied: two docstrings and a comment. The
    two test files pass again (`w4a_after_review.out`).
  - **The user's review (M147):** the draw moves into `forward`; `probability.py` and its test file are removed,
    their cases (a building with one child, an added count of 0) moved to the composite's tests. The full suite above ran on
    the first round; after the move, the Bayesian files and the contract test pass (144), as do the static checks, and
    `w4a_example.py` prints the same lines (`w4a2_*.out`). A second independent review: no must-fix in the code, all 13
    deliberate mistakes caught; applied: a wrong sentence in M149, W4b's row, two shorter tests (20 pass again).
    Then `added_count` was renamed `smoothing_pseudocount` (M149); the composite's tests pass again (`w4a3_*.out`).
- **T1 (2026-12-28, Opus 5.6).** The total alone, one fit with default priors, in `notebooks/03c_bayesian_total_model.py`
  (M152–M165).
  - **The notebook:** notebook 03's setup (data, split, folds, the 7 count feature sets, the MLflow cell; no run
    logged, the test part not kept); the fit step by step; the evaluation. It checks X's width against the model's
    `n_features`, which would fail without an error.
  - **The fit** (`t1g_notebook.out`): stopped by itself after 3,500 steps, 10 s.
  - **Scores, training / validation:** RMSE 11.77 / 10.91, MAE 8.07 / 7.74, WMAPE 23.6 / 23.9%, bias +0.1 / +1.1, CRPS
    5.71 / 5.43; coverage of the 50, 80 and 95% intervals on validation 54 / 83 / 96%. A2's NUTS on validation: RMSE
    10.96, CRPS 5.45. A2 scored each building's mean μ, the notebook the mean of its 1,000 drawn
    totals; scored as A2 it is 10.92 (`t1c_worked_building.out`), and three other seeds give 10.85–11.00
    (`t1_batch_size.out`).
  - **By size on validation, smallest to largest quarter:** WMAPE 31 / 30 / 24 / 20%, mean width of the 95% interval
    19 / 29 / 40 / 72 children, its coverage 96 / 95 / 97 / 95%. The largest quarter is predicted 4.4 children
    too high on average (+0.8 on training), near the edge of what chance gives a right model (95% range −5.2 to
    +4.7, from the fifth round's figure, `t1f_notebook.out`). Its true totals are also less spread than the drawn ones,
    SD 25.7 against 33.3, slightly beyond a right model's 95% range, 27.2 to 41.2; the other 7 rows are inside theirs
    (the sixth review's refit, `t1g_sd_check.py`). One in 8 rows is a weak sign: both for T2.
  - **The rounds with the user.** The training written out in the notebook (M152); then one function for each
    dataset, dataloaders written out, descriptive names, and the batch size chosen from a measured
    comparison (M155, M156); then `fit_svi` in place of the written-out training (M157). The written-out version, kept as
    `t1b_notebook_written_out.py`, equals `fit_svi` bit for bit with all the buildings and with 256
    (`t1b_final_*.out`).
  - **Checks:** ruff (only the two rules every marimo notebook here breaks, and F841 for three setup names the
    tuning will use: `code_tags`, `cv`, `cv_groups`), the format check, mypy
    and `marimo check` pass; 172 tests in four parallel groups, 35 s, with a new one in the tuning notebook's test
    file: 03 and 03c share the setup. After the last change that test and 36 Bayesian tests pass again (`t1c_*.out`).
  - **The fourth round** (M158–M161): `fit_svi` takes the dataset; `create_total_children_dataset` in `total.py`, with
    a test on 3 buildings; clearer names. The notebook's output equals the last run's but for the seconds and the MLflow line
    (`t1d_notebook.out`), and the 67 tests of the Bayesian model, the package and the shared setup pass
    (`t1d_*.out`).
  - **The fifth round** (M162, M163), the notebook only: two-step draws, separate score tables, the bias figure with
    both groupings, the legends above the figures. The fit and the parameters' table are the same; the scores
    moved only by the draws' chance.
  - **`model.py`:** the user wrote the Dirichlet out at each `pyro.sample`; the model is unchanged.
  - **After the fifth round:** the user's unused cell `svi_settings.steps_per_epoch * 913` is removed at their choice; the
    notebook's output is the same but for the seconds, and the shared-setup test passes (`t1f_*.out`).
  - **The sixth round** (M164, M165), the notebook only: one `Predictive` call a dataset, the ridge plot, two empty cells
    removed. The fit and the parameters' table are the same; the scores moved only by the draws' chance; the static
    checks and the shared-setup test pass (`t1g_*.out`, `t1g_figures/`).
  - **Last edits and approval:** the ridge caption names validation's largest group as the one to watch (its spread,
    from the sixth review), both panels share one axis. All of T1's checks once more on the final files: 66 Bayesian tests,
    the shared-setup test, mypy, ruff, `marimo check`, the notebook's output the same but for the seconds (`t1h_*.out`).
    Approved on 2026-12-28; the user commits.
  - **Reviews (Opus 5.6), one a round:** the first's own formulas gave the same overall scores, and a
    maximum-likelihood NB2 agreed with the fit; its one must-fix, a caption, is applied. The fifth's one must-fix, a
    caption that read a dot outside its 95% bar as a sure error, is applied too.
- **T2 (2026-12-29, Opus 5.6).** The calibration check of T1's fit (M168–M170). It only looks: §10.6's rule is applied
  at T5, on out-of-fold draws.
  - **`scoring.py`:** `randomized_pit(y_true, y_draws, rng)`, one value per cell: the share of draws below the count plus
    a random part of the share equal to it. No `cohort=`: the result keeps the cohort columns. Tests: a tie by hand, the
    cohort matrix, a flat PIT for draws from the true distribution, a U for too narrow ones, the seed, the draws' checks.
  - **Notebook 03c, section 4:** what the PIT is, the table, the figure. Sections 1–3 print what T1's last run printed, but
    for the seconds (`t2_notebook.out`).
  - **All validation buildings:** coverage 49.8 / 80.0 / 94.4%: no sign of a wrong width. Mean PIT 0.470, just inside its
    chance range (0.468–0.532): a slight lean toward predictions too high, as the bias of +1.1. The curve's largest gap is
    6.2 points of the 7.7 allowed. Training: 50.4 / 79.1 / 95.5%, mean 0.498.
  - **Validation's largest quarter:** mean PIT 0.442 (0.435–0.565), 80% coverage 85.5% (71.1–88.2%): the same lean as T1's
    two signs, too high and too wide, both inside their ranges. So no clear error, but these are the same 76 buildings:
    not an independent check. To read again at T5.
  - **By size:** of 40 values one is outside its range, about 2 expected by chance: validation's smallest quarter, mean PIT
    0.433 against 0.436, inside in 14% of 200 other random splits of the ties.
  - **Checks** (`t2_*.out`): ruff on `scoring.py` and its tests (the notebook has only its three accepted rules), the format
    check, mypy on the project's configured files and `marimo check` pass; `tests/unit/test_scoring.py` (131) and the
    shared-setup test pass.
  - **Review (Opus 5.6,** `t2_review/`**):** its own PIT equals the notebook's exactly, and no conclusion depends on the
    random split. Applied: the captions and M170 now say that buildings of one neighborhood err together (a bootstrap over
    neighborhoods puts validation's mean PIT at 0.432–0.508); a test that each cell has its own random number, the only
    kind of its 14 deliberate mistakes the tests missed; softer wording of the captions.
  - **The user's review:** section 4 now says that a mean PIT of 0.5 rules out a shift but not a wrong width, and
    explains the curve as the running total of the bars minus a right model's, with an example. The notebook's
    checks pass again. Approved on 2026-12-29; the user commits.
- **W5 (2026-12-29, Opus 5.5).** How closely a building's split follows its expected shares may vary with its size
  (M134, M171): a slope on log ξ, on centered log apartments, off by default.
  - **Shown before any question** (training numbers: 0.84 children per apartment, kindergarten 27.3%, ξ ≈ 160 from A2):
    the SD of the kindergarten share, in points, for the 5% and 95% buildings, 19 apartments (16 children, log A − center
    −0.627) and 101 (85 children, +1.044). Dirichlet-multinomial: 11.6 and 6.0 at one ξ; 11.8 and 5.5 at a slope of +0.5;
    11.5 and 6.6 at −0.5 (counting alone 11.1 and 4.8). Dirichlet: 3.5 and 3.5; 4.1 and 2.7; 3.0 and 4.5. In the counts form
    counting already makes small buildings noisier, and the slope mostly moves the large ones; in the shares form size
    enters only through ξ_b, and the DM's spreads would need a slope of about 0.83 (1.7 prior SDs; 913 buildings outweigh
    the prior).
  - **The user's answers:** "no exposure" is `None`, as in Models 1 and 2, in both steps and the composite; a step raises
    only when its size term needs the exposure; the total without an exposure sets log A_b to 0, so its formula stays.
    The names follow the total's (`log_exposure_center`, `size_coefficient_width`, `size_coefficient`).
  - **`concentration.py`:** the field `size_coefficient_width = 0.5`; `log_exposure_center=None` in the constructor;
    `forward(X, log_exposure=None, neighborhood_indices=None)`, the slope added to log ξ, which becomes (n_rows,), also
    with Predictive's (1,) draw values (sequential Predictive, `pyro/infer/predictive.py` l. 55, 109–111); the shares
    untouched. **`total.py`:** `log_exposure=None` (zeros inside when θ is off). **`model.py`:** `log_exposure=None`,
    passed to both steps.
  - **Tests** (160 with the contract test): the concentration step without a center has no slope site and reads no
    exposure; four buildings (12, 36, 140, 60 apartments) at a slope of 0.4 and a center of 3.571, unlike their own mean
    3.78, give hand-computed ξ_b p_b, the same expected shares as without the slope, and the slope's prior term; the
    slope's width reaches the density; a leading draw dimension gives the same concentrations; a center without an
    exposure raises, in both steps. The composite, both forms: at a slope of 0 the log density is today's plus the
    slope's prior, and at a slope of 0.4 the counts' likelihood uses each building's ξ_b; without an exposure the log
    density and the draws equal those with zeros; with the slope a short `fit_svi`, then `Predictive` on new rows, each
    draw with its own slope. The total's "no exposure" case passes None.
  - **Review (Opus 5.6,** `w5_review/`**):** no must-fix; shapes, centering, callers and the worked example re-derived.
    Of 15 deliberate mistakes the tests caught 12; missed were two that passed the composite's concentration step a
    wrong exposure (zeros, or log A recentred on the rows), closed by the composite's test at a slope of 0.4, and one that
    behaves as the code does. Applied: that test; the concentration step raises at the top of `forward`, as the total;
    `X.new_zeros`; docstring wording ("will guard", W7); §10.4's W5 row under M171.
  - **What ξ depends on, at the user's question** (M172): explained (ξ sets the floor of the share's spread), checked by
    Opus 5.6; then an observable probe by moments (`w5d_dispersion_probe.py` → `.out`, its script checked by Opus 5.6
    before its one run; 4 s, 0.4 GB): ξ about 166 (127–242); by children ∞ at ≤ 15, then 161, 272, 145, 115; by
    apartments 354, 676, 301, 120, 117; new area 100 (79–138) against urban renewal 415 (196–∞); room-share halves 142 and
    218, overlapping. ξ does not grow with size; project type differs most, tangled with size and neighborhoods. The
    user: test it later, at W3b and W4b with the neighborhoods in; W5 kept as built.
  - **Checks** (`w5_*.out`, after the review `w5b_*.out`, `w5c_format.out`): ruff and the format check on the six
    changed files, mypy on the project's files (35), the Bayesian test files and the modeling contract test (160) pass.
  - Approved on 2026-12-29; the user commits.

- **W6 (2026-12-29, Opus 5.6).** Neighborhood effects in both forms of the composite (M173, M174).
  - **The guide first** (`w6_guides.py` → `w6_guides.out`, its script checked by a subagent before its one run; 17 s, peak
    0.57 GB): M173's table of speeds. The fits of 300 steps show speed only. 1,000 parallel draws of the 305 validation
    buildings take about 0.25 s with any guide. The user asked whether the guides had been compared, and what batches and
    several components change; answered (M173), then chose one full covariance per step.
  - **`model.py`:** `forward(..., neighborhood_indices=None)`, passed to both steps; the constructor compares the two effects' ids;
    the docstring shows the guide and when to use `parallel=True`. **`neighborhood_effect.py`:** the donors by
    `torch.take_along_dim`, each draw its own; None indices raise. **`inference.py`:** `fit_svi` filters "Found plate
    statements in guide but not model: {'neighborhoods'}", since `scope` renames the plate's own site only.
    `total.py` and `concentration.py` are unchanged.
  - **At the user's review:** each step keeps its own donor for an unseen neighborhood (M175).
  - **Pyro 1.9.1:** `scope`'s own messages have the name None, so a `hide_fn` must accept it. Pickling an `AutoGuideList`
    breaks the original object (its next draws raise), while the loaded copy draws the same: after `pickle.dumps`, or a
    joblib worker, use the copy (T3, MLflow).
  - **Tests** (185 with the contract test): the log density with both effects against scipy (both forms, both levels, all rows and
    a minibatch); an effect in one step leaves the other unchanged; unseen neighborhoods under "zero" and "drawn", other
    donors per step; the same parameter draws, parallel and sequential, give the same means and concentrations, with
    as many draws as rows (this closes W2's open ξ `[..., None]`); after a short fit, 2,000 parallel and 2,000 sequential draws
    on new rows agree in mean and variance; the same seed; the two errors; 3 draws with their own donors in the effect.
  - **Checks:** ruff, the format check and mypy (35 files) pass; the full suite (`w6_full_suite.py` → `.out`), 1,789 passed, 1
    skipped, 1 expected failure, in 7.5 minutes with 3 processes, the largest 0.86 GB; one shared fixture takes most of it.
  - **Review (Opus 5.6,** `w6_review/`**):** no must-fix; all of its 26 deliberate mistakes were caught. Applied: two docstrings
    (`parallel=True` without an effect fails only with a guide), after which ruff, the format check, mypy and the
    package's tests pass again (`w6b_*.out`).
  - The user asked whether the ids check is needed: it never fires in correct code, and is kept because the mistake would be
    silent. Approved on 2026-12-29; the user commits.

- **W6b (2026-12-29, Opus 5.5).** The neighborhood indices from a fitted transformer, outside the effect (M176).
  - **W7's stop first:** its four open points were answered (M177); the user then asked for the dataset before the model,
    the indices made as the features are. An Opus 5.6 check, asked neutrally, recommended a fitted transformer; a plan review
    (Opus 5.6) moved it from `preprocessing.py`, whose docstring promises it learns nothing, to beside the effect, the user's
    choice after the best practice was explained (code that changes together lives together).
  - **`neighborhood_effect.py`:** `NeighborhoodIndexTransformer` (`fit`, `transform`, `seen_neighborhood_ids_`,
    `n_neighborhoods_`), the old map's body unchanged; `NeighborhoodEffect(n_neighborhoods, …)`, raising below 1; its errors
    name the transformer. **`model.py`:** the two effects' J compared in place of their ids. **`concentration.py`:** the
    docstring on an all-zero exposure (M177). Exported from both `__init__.py`. Notebook 03b unchanged (it builds no effect).
  - **Tests** (190 with the contract test after the review): the five id tests on the transformer; new: the indices follow
    the rows' order, not a Series' index, int64; `fit_transform` on a Series; `transform` before `fit` and a fitted
    transformer's `clone` raise `NotFittedError`; J = 0 raises; different J in the two steps raise. Every other test builds
    its effect from J.
  - **Checks** (`w6b2_*.out`): ruff and the format check on the ten changed files, mypy (35 files) pass; the Bayesian test files
    and the contract test, 87 + 102 passed, in two processes, peaks 0.61 and 0.46 GB. The first ruff run did not run (zsh kept
    the file list as one name); its rerun is the record.
  - **Review (Opus 5.6,** `w6b2_review/`**):** no must-fix; all 12 deliberate mistakes caught (the unseen codes without J,
    the missing-id sentinel, `np.asarray` for `pd.Index`, no `check_is_fitted`, J = 0 accepted, the J check removed or
    reversed, the −1s returned, `unique()` dropped, J off by one, int32). Applied: the concentration step's docstring (one
    training size gives log A_b − center = 0, so the slope keeps its prior; it does not trade off) and M177's wording; a
    long docstring line; the Series test fits on a list and transforms a Series with a shuffled index. Then ruff, the format
    check, mypy and the touched test files pass again (`w6b3_*.out`, 117 passed).

- **W7 (2026-12-29, Opus 5.5).** The composite's dataset function (M177).
  - **`model.py`:** `create_cohort_counts_dataset(age_group_dataset, total_feature_transformer,
    concentration_feature_transformer, *, use_exposure=True, neighborhood_index_transformer=None)`, before the class: a
    `StackDataset` named as `forward`'s arguments, `X_total`, `X_concentration` and `cohort_counts` always, `log_exposure`
    only with the flag, int64 `neighborhood_indices` only with the fitted transformer. No checks of its own (the docstring
    says why in one sentence) and no dataloader. Exported from `model.py`'s `__all__` and `bayesian/__init__.py`, as the
    total's function; the module docstring names it.
  - **Tests** (`test_modeling_bayesian_model.py`, "The dataset", 6 tests): two tables built from the file's own arrays (a
    pandas index from 100 and from 500), so the tensors are compared with `TRAIN_INPUTS` and `NEIGHBORHOODS` by
    `torch.equal`, with their names, shapes and dtypes, and a trace of the model with both effects; no `log_exposure`
    without the flag, no indices without the transformer; the new rows' indices equal `NEW_NEIGHBORHOODS` (seen ids keep
    their training index, two unseen ones J and J + 1); θ with a dataset without the exposure raises at `forward`; a
    100-step `fit_svi`, then `Predictive` on the new rows' popped inputs, without neighborhoods (sequential) and with both
    effects (`parallel=True`, `"drawn"`).
  - **Checks** (`w7_*.out`): ruff and the format check on the three changed files, mypy (35 files) pass; the Bayesian test
    files and the contract test, 124 + 73 passed, in two processes, peaks 0.59 and 0.64 GB. A leftover in the command line
    ran `ruff check` twice, unrecorded, before the recorded run.
  - **Measurement** (`w7_memory.py` → `.out`, one process, checked first by an independent Opus 5.6 subagent, which found
    that the guide cannot be built on popped inputs: the counts and totals would be latent discrete sites; it is built
    with the counts): the full model (θ, the size slope, hierarchical effects in both steps, one full covariance per step),
    the dataset from the new function, no fit (a fit's peak would hide the draws'). 1,000 draws of the 913 training
    buildings with `parallel=True` in **0.62 s**; the peak rose from 0.53 GB in use before the draws to **0.86 GB**,
    so the draws take about 0.33 GB (the largest array, the concentration step's (1000, 913, 13, 2) product, about 190 MB).
    W6's 0.57 GB for the validation draws was at most its fits' peak.
  - **Review (Opus 5.6,** `w7_review/`**):** no must-fix; all 17 deliberate mistakes caught by the tests (counts dropped,
    the transformers swapped, the exposure not logged or a column, indices by `pd.factorize` or a refitted transformer,
    float or int32 indices, the flag ignored either way, rows reordered, the transformer ignored, float32 features, int
    counts, `ids` for `groups`). The two index mistakes are caught only by the new-rows test, since the training ids come
    in index order. Applied: that test's name now says "dataset"; the index comment on its own line; `to_numpy` on the
    transform lines, as the total's. Then ruff, the format check, mypy and the model's test file pass again
    (`w7b_*.out`, 62 passed). At the stop the user kept the name, the arguments' names and `use_exposure=True` (M178).
- **W8 (2026-12-29, Opus 5.6).** No calibration correction is needed, so none is built (M179); how one would be made is M180.
  Nothing under `src/`, `tests/` or `notebooks/` changed.
  - **The question changed at the stop:** the user asked whether calibration is needed, what the best options and practices
    are, and to keep it simple. Two scripts answered, each checked by an independent Opus 5.6 subagent before its one run.
    They ran inline while the plan was being made and were saved afterwards as run, but for a first line.
  - **`w8_calibration.py` → `.out`:** out-of-fold draws (24 s a fit, one process, peak 0.70 GB). The total 49.9 / 78.5 / 95.3%,
    mean PIT 0.497; the cohorts as close (M179). On the 305 validation buildings two of 16 values are off: elementary's 50%
    intervals cover 56%, and high school's mean PIT is 0.465; neither shows out-of-fold.
  - **`w8_methods.py` → `.out`:** three maps, cross-fitted over the folds, on totals spoiled on purpose; the split alone given
    each building's true total (50 / 80 / 95%: kindergarten 51.3 / 79.2 / 94.8,
    elementary 52.8 / 82.7 / 97.1, high school 49.2 / 79.1 / 94.4; elementary more than 2 points too wide at every level,
    no interval over neighborhoods computed); what to correct (M180). 100 s, 2 processes.
  - **To look at in W3b:** kindergarten in the 346 new-area buildings, 44 / 75 / 94%, slightly narrow, and the split's best factor by
    project type, 0.75 in new-area and 1.7 in urban-renewal buildings. Both agree with M172 (new-area shares vary
    more); no interval was computed for either.
  - **Limits:** the simplest version at default priors; the map for one fold is learned from fits that trained on that
    fold's buildings (usual, small); the checker's simulation found that the rule flags about 13% of right models on these neighborhoods, somewhat
    more than §10.6's 9% for its coverage part alone (one target; not in the outputs; reading more targets raises it).
  - **The full suite, once** (`w8_full_suite.py` → `.out`), due since W6b's and W7's code: 1,801 passed, 1 skipped, 1 expected
    failure, 78 files, 4 processes, 7 minutes, the largest 0.86 GB.
  - **Notebook 03c, at the user's request** (`w8_notebook.py` → `.out`, `w8_figures/`): run as a script after W5–W7's changes
    under `src/`, it prints exactly what T2's run printed but for the fit's seconds; its four figures and `marimo check` are fine.
  - **Review (Opus 5.6)** of this entry, M179, M180 and §10 against the outputs: numbers right; applied: elementary's slightly
    wide split, open until W3b; what speaks against the chosen map; how kindergarten's share was spoiled; clearer limits.

## 7. Where the plan stands

Approved on 2026-12-12. Z1 is done: notebook 04 and its characterization test changed, nothing
under `src/`. A1 is done: the prior table in §3 is confirmed. A2 is done: the separate fits for all the tuning,
the joint fit later left `src/` (M51). A3 is done: chains in parallel with joblib (M36), LightGBM imported before torch in `src/` with a test (M37). B0 is done: the code design is §8, with the decisions M38–M48 and the code sub-tasks C1–C15. C1 is done: the subpackage, its import order, torch set once to one thread and float64 (M49), and the NUTS sampler. C2 is done: the total's equations with neighborhoods ignored, its buildings in a plate (M50). C3 is done: the total's wrapper, a self-contained `fit` and `predict`, and its contract example; the joint fit left `src/` (M51). C4 is done: the simulation helper (real buildings from the simulator, simulated totals) and the total's first recovery case. C5 is done: the size coefficient θ, recovered at a true −0.10. C6 is done: `NeighborhoodEffect`, the hierarchical neighborhood effect as a component of each step (`pyro_effects` returns each building's effect, the step's model adds it), with the unseen rules error, zero and drawn, and the second step named "probability" (M53–M56). C7 is done: the hierarchical total, its id column read and dropped by the total itself, and its recovery case (σ_u and the neighborhoods' effects found). C8 is done: the fixed-effects level (σ fixed at 1, M57; "drawn" refused, M58), fitted with a dense mass matrix, a new sampler setting (M59). C9 is done: the probability step with neighborhoods ignored, elementary its reference by a required setting (M60), its recovery case passed. C10 is done: the probability step's two neighborhood levels, both recovery cases passed per cohort, its fixed-effects fits with 1,500 warmup steps (M61). Next: C11. Open by design, each with
its stop: the log predictive density per cohort (C14), the feature shortlist and M10's list (D3),
the prior widths of the sensitivity refit (D4), the importance views (E1).
On 2026-12-18 the user chose SVI through PyroModule and LightningModule in place of NUTS, with
Optuna tuning (M62–M76). C1–C10's equations, priors' values, recovery data and tests' true values
are kept; their NUTS wrappers are rewritten by §9's sub-tasks. V0 is done: this plan records the
move. V1 is done: `scoring.py` scores draws (CRPS, the 95% interval's coverage and width; M77, M78). V2 is done: the SVI probe through Lightning ran once (`v2.out`, §6), and its choices are M79–M84 (the guide re-decided at V11b after a structured-guide probe (M89), the trial count at V14). V3 is done: the training code was built, then set aside at the user's review (M89, M90): Model 3's classes come first (V4–V11, tested without a fit), training at V11a, the recovery cases and the guide probe at V11b. V4 is done: the total is a `PyroModule` with neighborhoods ignored, the exposure on or off, full batch or minibatches, tested without a fit (M91–M94). V5 is done: the size coefficient θ, on when the total is given the training mean of log(apartments) (M95). V6 is done: the probability step is a `PyroModule` with neighborhoods ignored, the reference by position, the shares a deterministic site, tested without a fit (M96–M98); the NUTS code is deleted. V7 is done: the hierarchical neighborhood effect, a `PyroModule` sub-module of the total, with the unseen rules error and drawn (M99) and ids turned into indices by the effect's method on its stored seen ids (M100). V8 is done: the fixed-effects level (`level="fixed_effects"`, s the setting `fixed_effects_scale=1.0`, no σ site) and the unseen rule "zero" at both levels, "drawn" refused at the fixed level (M103). V9 is done: the neighborhood effect in the probability step, one per free cohort, by the effect's setting `effects_per_neighborhood`, an unseen neighborhood under "drawn" borrowing one donor's whole row (M104). V10 is done: Model 3, `BayesianTotalTimesProbabilityModel`, with `create_step_inputs(step, X)` (one step's tensors, X's width checked), `create_log_exposure` (the `n_apartments` column, or zeros), the prior centers' helpers, and `sample_draws` (one `Predictive` per step on the rows, Pyro's Dirichlet, numpy's multinomial; the counts and both steps' draws returned) (M105, M106 at the user's review). V11 is done: the prior predictive check on the src classes, as the prior-check section of `notebooks/03b_bayesian_model.py` (after the data and the split) (M107); the src priors reproduce A1's confirmed table, and "no exposure" was checked for the first time. V11a is done (approved 2026-12-23): training by `fit_svi` through Lightning (M109–M113, M71 re-decided), `sample_draws` from trained guides, no builder functions (M115), no check of the settings' values (M117); at the user's review the guide and the loss come from the caller, the learning rates are settings, one dataloader path, `rng` optional in place of `random_state`, `max_steps` and the trainer kept (M118–M124). From now on Opus 5.6 does the complex work and the reviews (M116). V11b.1 is done: of three guides beside A2's NUTS draws, the full covariance stays the default and `LinkedBlocksGuide` is a second option, a study's setting (M125–M128); at most 20,000 steps (M129); draws in batches (M130). Next: V11b.2, the recovery cases, their pass rule first (no guide gets σ's SD right: 0.62–0.80 of NUTS's in the two kept).
On 2026-12-27 the user changed the composite (M131–M138, §10): a `PyroModule` whose `forward` trains and predicts, in two forms, neighborhoods left out at first. W0 is done: this plan records it. The same day the user put the total alone first (M139–M142, §10.6): T0 is done, this plan records it. The order then changed (M143): W1, W2, W4a, then T1–T5, W3, W4b, then W5, W6. W1 is done: `DirichletMultinomial`, which draws when totals differ per row; the data is prepared in the notebook first (M144). W2 is done: `BayesianCompositeModel`, one `forward` that trains and predicts; the step that returns ξ p is the concentration step; the old chain and `LinkedBlocksGuide` are removed (M145, M146). W4a is done: the composite's second form, total times probability, its shares drawn inside `forward` (M147–M150). The order changed again (M151): T1, T2, W3, W4b, W5, W6, then T3–T5. T1 is done: the total alone, one fit, in notebook 03c (M152–M165). The order changed again (M166): every component first (T2, W5, W6, W7, W8), then the flow in notebook 03b (W3, W3b, W4b, T3–T6). T2 is done: the PIT and the calibration check of T1's fit (M168–M170). W5 is done: the concentration step's size slope, off by default and on with θ's center; no exposure is `None` in both steps (M171). W6 is done: neighborhood effects in the composite, one full covariance per step as the guide, draws at once with `parallel=True` (M173, M174). W7's stop settled its dataset function (M177) and moved the neighborhood indices out of the effect first, as W6b: W6b is done, a fitted `NeighborhoodIndexTransformer` and the effect taking J (M176). W7 is done: `create_cohort_counts_dataset`, the composite's dataset from an `AgeGroupDataset`; 1,000 parallel draws of the 913 training buildings take 0.62 s and about 0.33 GB. W8 is done: the simplest composite is calibrated out-of-fold, the total and each cohort's counts, so no correction is built (M179); the split given the true totals is read at W3b; how one would be made at T5 is M180. Next: W3. V11b.2 waits until T6 is done.

## 8. The code design (B0)

Decided with the user on 2026-12-13 (M38–M48). Names below are the code's names.

### 8.1 Files

All new, under `src/age_group_prediction/modeling/bayesian/` (M41):

| File | Holds |
|---|---|
| `__init__.py` | `import lightgbm  # noqa: F401` as its first import statement, with the reason (M37); torch set once to one thread and float64 (M49); then the exports |
| `sampling.py` | `SeededTorch`, `NutsDiagnostics`, `NutsSampler`, `PriorSampler` |
| `neighborhood_effect.py` | `NeighborhoodEffect` |
| `total.py` | `TotalInputs`, `BayesianTotalModel` |
| `probability.py` | `ProbabilityInputs`, `BayesianCohortProbabilityModel` |
| `model.py` | `BayesianTotalTimesProbabilityModel` |

Changed:

- `modeling/__init__.py` exports what a caller builds or reads: the three models, `NutsSampler`,
  `PriorSampler`, `NutsDiagnostics` and `NeighborhoodEffect`. The contract test finds a model only
  through this import. `SeededTorch` and the two records are not exported.
- `scoring.py` gains the Bayesian measures (C14).
- `tests/unit/test_modeling_contract.py` gains three examples, each with a one-chain 20 + 20
  sampler; its tests are unchanged (M38).

Not changed: `BaseAgeGroupModel`, Models 1 and 2, `hyperparameter_tuning/` (M23: no Optuna
study), `inspection/`.

Consequence: importing `age_group_prediction.modeling` loads torch and Pyro. Today the package
root already loads them through the old stack.

### 8.2 The sampler (`sampling.py`)

**`SeededTorch(seed)`**, a context manager, justified by M20 and its two callers (the samplers).
On entry: `torch.default_generator.manual_seed(seed)`. On exit: the caller's random state is put
back. The one thread and float64 are set once at the subpackage's import (M49, C1). Notes:

- `torch.default_generator.manual_seed` seeds the same CPU stream as `torch.manual_seed`, so
  A2's and A3's draws are unchanged. `torch.manual_seed` would also reseed this machine's MPS
  generator, which nothing here uses and which would then need restoring too (`torch/random.py`;
  C1 corrected "cannot be read back": torch 2.14 has `torch.mps.get_rng_state`).
- `pyro.set_rng_seed` and `pyro.clear_param_store` are not called: the first also sets numpy's
  and `random`'s state, and the models have no `pyro.param` (NUTS reads the store only for
  those).

**`NutsDiagnostics`**, a frozen dataclass, M22's three numbers: `worst_r_hat`,
`smallest_effective_sample_size` (both over every element of every sampled site),
`n_divergences`. One record, so a model stores it and a notebook logs it in one line. A NaN
must show: the worst value is numpy's `max` or `min` over all elements, which returns NaN if any
element is NaN (a chain that never moved has a NaN R-hat). The notebook marks a fit unless
`worst_r_hat <= 1.01`, which marks a NaN too.

**`NutsSampler(BaseEstimator)`**: a `BaseEstimator` for `get_params`, `clone` and a readable
`repr`, as `NegativeBinomialRegressor` is.

| Setting | Default | Why |
|---|---|---|
| `n_chains` | 4 | M20; 1 in the unit tests (M32) |
| `n_warmup` | 500 | M20 |
| `n_draws` | 500 | M20 |
| `full_mass` | `False` | M59: a dense mass matrix, for the fixed-effects level only; the probability step's fixed-effects fits also take `n_warmup=1500` (M61) |
| `random_state` | 0 | chain *c* is seeded `random_state + c` (M36); an integer, never `None`: a fit must be reproducible (M29) |

- `sample(pyro_model, *model_args) -> tuple[dict[str, np.ndarray], NutsDiagnostics]`: runs
  `run_chain` once per chain with `joblib.Parallel(n_jobs=n_chains, backend="loky")`, stacks the
  chains, computes the diagnostics, and returns each site's draws as
  `(n_chains * n_draws, ...)`, chain after chain. Nothing in `src/` needs the chain dimension
  after the diagnostics.
- `run_chain(pyro_model, chain, *model_args) -> tuple[dict[str, np.ndarray], int]`: one NUTS chain
  inside `SeededTorch(random_state + chain)`; returns its draws and its number of divergences.

No other setting: NUTS otherwise runs with Pyro's defaults, without a progress bar.

Facts the design rests on (each checked by the reviewer in the installed source):

- joblib starts no process for one job, with or without `backend="loky"`, so a one-chain fit
  runs in the calling process (M40).
- `backend="loky"` is named because joblib's default inside one of its own workers is threads
  (`joblib/_parallel_backends.py`, `get_nested_backend`), and threads would share torch's one
  random state. Named, it starts processes there too. C1 tests a two-chain fit inside a joblib
  worker. Not covered: a fit called from a thread-backend worker runs its chains in sequence in
  that thread, with a joblib warning.
- A worker loads LightGBM before torch because joblib pickles the task's function first, and
  that function is `run_chain`, a method of a class in `sampling.py`: unpickling it imports the
  subpackage, whose `__init__` imports LightGBM. For the same reason `model_args` are numpy
  arrays and plain values, never tensors, and `pyro_model` is a static method of a model class,
  pickled by its name.
- The Pyro functions turn the arrays into tensors with `torch.as_tensor`, which copies nothing.
  It warns on a read-only array, and `np.asarray` of a DataFrame is read-only under pandas 3, so
  `fit` builds every array as a fresh copy (§8.4).
- Pyro's `effective_sample_size` can be negative on very short chains (A2's note). The number is
  stored as it is; M22's limits are applied by the notebook.
- Not verified, for C1 to watch: A2's reviewer saw a crash when `torch.set_num_threads(1)` came
  after the data was loaded. In a one-chain fit the data exists before `SeededTorch` is entered.

**`PriorSampler(BaseEstimator)`** (M42), settings `n_draws = 1000` (A1's number) and
`random_state = 0`. `sample(pyro_model, *model_args) -> tuple[dict[str, np.ndarray], None]`:
the parameter sites drawn from the priors with `pyro.infer.Predictive`, inside `SeededTorch`; no
diagnostics. `Predictive` returns observed sites too unless told otherwise, so `return_sites` is
the model's unobserved sample sites, read from one trace of the model. The same call shape as
`NutsSampler.sample`, so a model takes either.

### 8.3 The neighborhood effect (`neighborhood_effect.py`)

Rewritten at C6 (M53–M56); the fixed-effects level added at C8 (M57, M58). A neighborhood's effect is $u_j = \sigma z_j$: the spread σ times
the neighborhood's standardized effect $z_j \sim \mathcal N(0, 1)$, the same model as
$u_j \sim \mathcal N(0, \sigma^2)$, sampled better by NUTS when neighborhoods have few
buildings. $J$ neighborhoods seen at fit, $n$ buildings, $D$ draws, $K - 1 = 2$ free cohorts.

| Quantity | Total step | Probability step |
|---|---|---|
| the predictor the model adds the effect to | $\log\mu$, (n,) | free scores, (n, K − 1) |
| `effect_shape`, one neighborhood's effect | `()` | `(K − 1,)` |
| σ, `<step>_neighborhood_scale`, hierarchical level only (1 at the fixed-effects level, no site) | () | (K − 1,), an event |
| $z$, `<step>_neighborhood_standardized_effects`, in the plate `<step>_neighborhoods` | (J,) | (J, K − 1), an event over the cohorts |
| a building's effect, `pyro_effects` | (n,) | (n, K − 1) |
| stored draws of σ / $z$ | (D,) / (D, J) | (D, K − 1) / (D, J, K − 1) |
| `predict_draws` | (D, n) | (D, n, K − 1) |

**`NeighborhoodEffect(BaseEstimator)`**, settings `step` (`"total"` or `"probability"`,
required; names the parameters), `level` (`"hierarchical"`, the default, σ learned, or
`"fixed_effects"`, σ the constant `FIXED_EFFECTS_SCALE = 1.0`; M57), `unseen_neighborhoods` (`"error"`, `"zero"` or `"drawn"`; M54) and
`random_state` (`int | None = None`, the seed of `"drawn"`).

| Method | What it does |
|---|---|
| `fit(neighborhood_ids)` | `neighborhood_ids_`, the ids seen, (J,), in order of first appearance; raises on an unknown `step`, `level` or `unseen_neighborhoods`, and on `"drawn"` at the fixed-effects level (M58) |
| `get_neighborhood_indices(neighborhood_ids)` | each building's neighborhood index $j[b]$, (n,), 0 … J − 1, or −1 if not seen at fit |
| `pyro_effects(neighborhood_indices, *, effect_shape)` | inside the step's Pyro function, outside its buildings plate: σ ~ HalfNormal(0.5) (hierarchical) or σ = 1 (fixed effects) and $z$, both of `effect_shape`; returns σ z at each building's index, (n,) or (n, K − 1), never given −1 (torch would read it as the last neighborhood); the step's model adds it |
| `predict_draws(parameter_draws, neighborhood_ids)` | each building's effect per draw from the step's draws, draws first; an unseen neighborhood by `unseen_neighborhoods` (M54). Under `"drawn"`, per unseen id: its own stream `default_rng(SeedSequence(random_state, spawn_key=(crc32(id),)))` picks `donor_neighborhood_indices` (D,), and the id's `building_indices` take `donor_effects`, the donor's effect in each draw, (D,) or (D, K − 1) |

In the steps' models (C7, C10): a setting `neighborhood_column`; `fit` and `predict` take
`X[neighborhood_column]` as the ids; `fit` drops the column at every level and `predict` picks the features by name, which leaves it out (M14, C7); they raise if an
effect is given without a column or with another step's `step`; they fit a clone into
`neighborhood_effect_`. The inputs record holds the fitted component and
`neighborhood_indices`; `pyro_model` adds `pyro_effects(neighborhood_indices, effect_shape=())` to $\log\mu$ under
`if inputs.neighborhood_effect is not None:`, as for θ, and `predict` adds `predict_draws`. The fixed-effects level (σ = 1,
M17) is the component's setting `level` (C8, M57); the steps' code is the same at both levels.

### 8.4 The total (`total.py`)

**`BayesianTotalModel(BaseAgeGroupModel)`**: §3's NB2 total. `y` is a Series, the total per row.

| Setting | Default | Why |
|---|---|---|
| `sampler` | required | `NutsSampler` or `PriorSampler` (M40, M42) |
| `feature_transformer` | `None` | the wrapper's convention; the caller scales the features, the priors assume columns of about unit spread |
| `use_exposure` | `False` | M38; `CountModel`'s name and default |
| `size_coefficient` | `False` | M8's $\theta$; raises without `use_exposure` |
| `neighborhood_effect` | `None` | M53; `None`: neighborhoods ignored |
| `neighborhood_column` | `None` | M14 |

| Fitted attribute | Why |
|---|---|
| `parameter_draws_` | the draws by site name; "parameter", not "posterior", since `PriorSampler` fills it too |
| `diagnostics_` | M22; `None` after a `PriorSampler` |
| `feature_transformer_` | the wrapper's convention |
| `feature_names_` | the coefficients' names, in their order (`FeatureTransformer`'s name for them): `predict` selects X's columns by them, since the coefficients are matched by position, and the notebook's parameter tables are labelled with them; with `feature_transformer=None` nothing else holds them |
| `use_exposure_` | `predict` follows how the model was fitted, as `CountModel` |
| `log_exposure_center_` | M8's centering, the training mean, needed at `predict`; `None` without the size coefficient |
| `neighborhood_effect_` | the fitted clone of `neighborhood_effect`, or `None` |
| `neighborhood_column_` | the id column as fitted: `predict` reads the ids from it, as it follows `use_exposure_` (C7, the user's choice) |

| Method | What it does |
|---|---|
| `pyro_model(inputs)`, static | §3's equations: the priors, `log_mean` plus `NeighborhoodEffect.pyro_effects`, the NB2 likelihood (torch's own, P1) in a plate over the buildings (M50, §8.9) |
| `fit(X, y, exposure=None)` | self-contained, as the other models (M51): checks only what would otherwise pass silently (X and y lengths, the exposure, a one-dimensional y), fits the features, builds the inputs and the prior center, runs `sampler.sample(self.pyro_model, inputs)`, and sets every fitted attribute together once the sampling succeeded |
| `predict(X, exposure=None)` | $\mathbb E[\mu_b]$ over the draws; an unseen neighborhood by the component's rule (M54) |
| `sample_totals(X, exposure, rng)` | step 1 of a count draw (M47): one NB2 total per draw and row, `(n_draws, n_rows)`; an unseen neighborhood by the component's rule |

**`TotalInputs`**, a frozen dataclass of numpy arrays and plain values: everything `pyro_model`
reads, and nothing a worker would need torch to unpickle. Fields: `X` (the features), `log_exposure`
(zeros without an exposure), `log_exposure_center` (`None` without the size coefficient;
`pyro_model` subtracts it), `neighborhood_effect` (fitted, or `None`), `neighborhood_indices`,
`intercept_prior_center`, `totals`. `fit` builds each array as a fresh float64 copy
(`np.array(..., dtype=float)`; positions int64): writable for `torch.as_tensor`, and an integer
or boolean feature column cannot break the matrix product.

Priors: §3's table. The widths and the noise center 3 (M43) are named constants at the top of
the module, each with its line of the table as a comment. Site names are A2's (`total_intercept`,
`total_coefficients`, `total_log_inverse_dispersion`, `total_neighborhood_scale`,
`total_neighborhood_standardized_effects`), plus `total_size_coefficient`.

### 8.5 The probability step (`probability.py`)

**`BayesianCohortProbabilityModel(BaseAgeGroupModel)`**: §3's Dirichlet-multinomial split. `y` is the cohort
counts, one column per cohort; the setting `reference_cohort` names the reference cohort (score
0; elementary, M60). `fit` raises on fewer than two cohorts, a reference not among y's columns,
or a cohort without a child (its prior center would be infinite; `CohortProbabilityModel` checks
only the last). An exposure is ignored.

Settings: `sampler`, `reference_cohort` (required, M60), `feature_transformer`,
`neighborhood_effect`, `neighborhood_column`, as the total's. Fitted attributes:
`parameter_draws_`, `diagnostics_`, `feature_transformer_`, `feature_names_`,
`neighborhood_effect_`, `neighborhood_column_`, as the total's, `cohorts_` (y's columns, for `predict`'s frame),
`free_cohorts_` (the draws' cohort axis in order: y's columns without the reference, as
`feature_names_` labels the coefficients) and `reference_cohort_`.

| Method | What it does |
|---|---|
| `pyro_model(inputs)`, `fit(X, y, exposure=None)` | as the total's; the likelihood is Pyro's `DirichletMultinomial` |
| `predict(X, exposure=None)` | $\mathbb E[p_{b,k}]$ over the draws, a DataFrame with y's columns, indexed like X; an unseen neighborhood by the component's rule (M54) |
| `split_totals(X, totals, rng)` | step 2 of a count draw (M47): `totals` is `(n_draws, n_rows)`; per draw and row the shares are drawn from the Dirichlet and the total is split by a multinomial, which together are the Dirichlet-multinomial; `(n_draws, n_rows, n_cohorts)`; an unseen neighborhood by the component's rule |

`ProbabilityInputs`: `X`, `neighborhood_effect`, `neighborhood_indices`,
`intercept_prior_centers`, `counts`. Site names are A2's (`probability_intercepts`,
`probability_coefficients`, `probability_log_concentration`, `probability_neighborhood_scale`,
`probability_neighborhood_standardized_effects`); the observed site is `cohort_counts` (C9, the
user's choice).

The count draws of both halves are numpy's, from the `rng` the caller passes; torch is not
involved after the fit. Notes for C12: numpy's `dirichlet` takes one concentration vector, so
the shares are gamma draws divided by their sum; a row whose concentrations are all below about
1e-4 gives gammas of 0 and shares of NaN, on which `multinomial` raises (this needs $\xi$ far
in its prior's low tail).

### 8.6 Model 3 (`model.py`)

**`BayesianTotalTimesProbabilityModel(BaseAgeGroupModel)`** (M39).

| Setting | Default | Why |
|---|---|---|
| `total_model` | required | a `BayesianTotalModel` |
| `probability_model` | required | a `BayesianCohortProbabilityModel` |

Fitted attributes: `total_model_`, `probability_model_`, the fitted copies.

| Method | What it does |
|---|---|
| `fit(X, y, exposure=None)` | fits a copy of each half, the total on y's row sums, each with its own sampler: two lines, as `TotalTimesProbabilityModel` (M51) |
| `predict(X, exposure=None)` | the total's prediction times the split's, as `TotalTimesProbabilityModel` |
| `sample_counts(X, exposure, rng)` | `probability_model_.split_totals(X, total_model_.sample_totals(X, exposure, rng), rng)`; raises if the halves hold different numbers of draws |

Draw *i* of the total is paired with draw *i* of the split. The two fits are independent, so any
pairing is valid (M7), provided the
two runs do not share their random numbers: chain *c* is seeded `random_state + c`, so the two
halves' samplers get `random_state` values at least `n_chains` apart (A2 used 100). The same
holds in the contract example and the unit tests.

The prior check (M18, M51): the notebook fits a copy of the model with a `PriorSampler` in
each half, their `random_state` values apart, and calls `sample_counts`. The two halves' priors
are then drawn independently. Nothing new in the model.

### 8.7 Tests

- **Unit tests** (M32): real NUTS, one chain of 20 + 20, about 100 rows, or, where the sampling
  does not matter, a test double of the sampler that returns hand-written draws (C3); one file per module,
  `tests/unit/test_modeling_bayesian_<module>.py`.
- **The equations**: each Pyro function's log density at fixed parameter values equals the same
  quantity written with scipy (A2's reviewer check, kept as a test).
- **Recovery** (M31, M48): `tests/unit/bayesian_simulation.py` simulates counts from §3's
  equations with numpy and known parameters, on real buildings from the project's simulator
  (their features and apartments; C4). Six cases marked `slow`, with the default 4 chains
  of 500 + 500; each is written and run once in the sub-task that builds its model or right
  after it, and all six run once more at C15. The total's first case is simulated and fitted
  with $\theta \ne 0$ from C5 on, so the size coefficient has no case of its own.
- **The contract**: three examples in `test_modeling_contract.py`, none with an exposure (M38).

### 8.8 Open, each with its stop

- C14: the log predictive density per cohort has no closed form under NB2 × DM (the total's
  and the whole count vector's do). C14 explains the options and asks.
- D4: how M19's refit widens the priors (M44). Fable 5.2's advice from C2: one
  `prior_width_multiplier = 1.0` per half, carried to the workers as a field of the record;
  changing the module's constants at run time would not reach the loky workers, which
  re-import the module.

### 8.9 Plates and events (M50)

One question decides between the two: **is this several separate outcomes, or one outcome
written with several numbers?**

**A plate: several separate outcomes.** Flip a coin three times. Each flip is its own outcome.
Once you know the coin, meaning its chance of heads $q$, the first flip tells you nothing about
the second: the flips are independent given $q$. So the probability of the three results is the
product of three probabilities, one per flip:

$$
P(\text{heads}, \text{tails}, \text{heads} \mid q) = q \times (1 - q) \times q
\qquad (q = 0.7:\ 0.7 \times 0.3 \times 0.7 = 0.147)
$$

A plate tells Pyro "these are separate outcomes". Pyro keeps one log-probability per flip and
adds them.

```python
with pyro.plate("flips", 3):
    pyro.sample("flip", dist.Bernoulli(0.7), obs=torch.tensor([1.0, 0.0, 1.0]))
# three log-probabilities, one per flip: log 0.7, log 0.3, log 0.7
```

**An event: one outcome written with several numbers.** A building has 10 children, and they
split into kindergarten, elementary and high school, say (3, 4, 3). That is *one* outcome, the
split, written with three numbers. The numbers are tied: they must add up to 10, so once you know
3 and 4, the last is 3. Its probability is therefore not a product of three separate
probabilities but one probability of the whole split. With shares 0.3, 0.4 and 0.3:

$$
P(3, 4, 3 \mid 10 \text{ children}) = \frac{10!}{3!\,4!\,3!}\; 0.3^3 \times 0.4^4 \times 0.3^3 \approx 0.078
$$

Pyro keeps one log-probability for the whole split.

```python
pyro.sample("split", dist.Multinomial(10, torch.tensor([0.3, 0.4, 0.3])),
            obs=torch.tensor([3.0, 4.0, 3.0]))
# one log-probability for the whole split: log 0.078
```

**In Model 3:**

- **The buildings' totals are the coin flips.** Each building's number of children is its own
  outcome, independent of the others given the parameters $\beta_0, \beta, \delta$ (and the
  neighborhood adjustments $u$, below). They take a plate (C2): $p(C_1, \dots, C_n) = \prod_b \mathrm{NB2}(C_b;\ \mu_b, \delta)$.
- **One building's three cohort counts are the split.** They are one outcome, tied to the
  building's total, so they form an event. The Dirichlet-multinomial makes the event by itself
  (C9).
- **The coefficients $\beta = (\beta_1, \dots, \beta_p)$:** their entries are independent, so a
  plate would give the same result. `.to_event(1)` is used only because β is one vector
  parameter, not a set of data points.
- **The split has both:** a plate over the buildings, and inside it one event per building.

**What the choice changes.** The choice exists only for independent numbers; tied numbers, like
the split, are always an event. For independent numbers NUTS adds up all the log-probabilities
anyway, so a plate and an event give the same number. The plate keeps one value per building,
which C14's log predictive density needs, and it raises if the data's size does not match the
number of buildings.

**With neighborhoods: independent given what?** Buildings of one neighborhood are indeed
dependent while their adjustment $u_j$ is unknown. The plate does not deny this: it claims
independence only *given* $u_j$. A plate's independence is always *given everything sampled
outside the plate*. Without neighborhoods that is $\beta_0, \beta, \delta$.
With the neighborhood term (C7) the adjustments $u_j$ are sampled too, outside the buildings'
plate. In code $u_j = \sigma_u \times \mathrm{raw}_j$, both sampled outside the plate, so giving
them gives $u_j$. The plate says:

$$
C_b \perp C_{b'} \mid \beta_0, \beta, \delta, u,
\qquad
p(C_1, \dots, C_n \mid \beta_0, \beta, \delta, u) = \prod_b \mathrm{NB2}(C_b;\ \mu_b, \delta),
\qquad
\log\mu_b = \log A_b + \beta_0 + x_b^\top\beta + u_{j[b]}
$$

Two buildings of one neighborhood are related, but only through their shared $u_j$; once $u_j$
is given, nothing else ties them. They are dependent only when $u_j$ is unknown and we average
over its possible values:

$$
p(C_1, \dots, C_n \mid \beta_0, \beta, \delta, \sigma_u)
= \int \prod_b \mathrm{NB2}(C_b;\ \mu_b, \delta)\ \prod_j \mathcal N(u_j;\ 0, \sigma_u^2)\ du
$$

This integral does not split into one factor per building (only into one per neighborhood).
NUTS never computes it: it draws $u$ with the other parameters, and at each draw the buildings'
terms are separate. So the plate stays right.

In the coin picture, each neighborhood has its own coin. While a coin's chance of heads is
unknown, a heads makes the next flip of that coin likelier to be heads too, so its flips are
dependent. Once the chance is known, they are separate. The same already holds without neighborhoods:
all buildings share β, and they are independent only given β.

**Plate names.** Two plates with one name in one trace raise an error, even one after the other.
Each half names its plate with its prefix, `total_buildings`, and `probability_buildings` in C9, so
that both can run in one trace, as in A2's joint script (the joint fit left `src/`, M51).

## 9. The move to SVI (2026-12-18)

Decided with the user on 2026-12-18 (M62–M76). Where this section and §8 or §5's sub-tasks C11–C15,
D, E and F differ, this section holds.

### 9.1 Why and what changes

Model 3 (NB2 total × Dirichlet-multinomial split) was built up to C10 on `feat/bayesian-dm-model`
with NUTS: static `pyro_model` functions inside sklearn-style wrappers, a `NutsSampler`, priors
as module constants, and no Optuna study (one NUTS fit takes 1–23 minutes). The user wants it as
in Pyro's Lightning example (https://pyro.ai/examples/svi_lightning.html): Pyro classes for the
model, a `LightningModule` trained by a Lightning `Trainer`, SVI, the priors and the other
settings tuned with Optuna, Bayesian and pointwise metrics, built incrementally.

The model's equations (§3) do not change. What changes: how the posterior is approximated, the
classes, where the priors live, how the best variation is chosen.

**The ELBO.** SVI replaces sampling by optimization. It fixes a simple family of distributions
$q_\phi(\theta)$, the guide, and moves the guide's parameters $\phi$ to maximize the evidence
lower bound:

$$\mathcal L(\phi) = \mathbb E_{q_\phi(\theta)}\big[\log p(y,\theta) - \log q_\phi(\theta)\big] = \log p(y) - \mathrm{KL}\big(q_\phi \,\|\, p(\theta\mid y)\big)$$

The first form is what the code computes: draw θ from the guide, score it under the model and
under the guide, take the difference. The second form says what maximizing it does: $\log p(y)$
does not depend on $\phi$, so a larger ELBO is a guide closer to the posterior. The loss that
Lightning minimizes is $-\mathcal L$, estimated from one draw of θ per step, which is why a single
step's loss is noisy (M73). The guide can be no better than its family:

- `AutoNormal`, $q(\theta)=\prod_i \mathcal N(m_i, s_i^2)$: each parameter its own Normal, with
  no correlation between parameters; where parameters trade off, it understates their spread.
- `AutoMultivariateNormal`, $q(\theta)=\mathcal N(m, LL^\top)$: one Normal over all the
  parameters, with a full covariance through a lower-triangular $L$; it follows the trade-offs, at
  the cost of many more guide parameters. The default (M127).
- `LinkedBlocksGuide` (V11b.1, M128), $q(\theta)=\mathcal N(\text{shared};\,m, LL^\top)\prod_i\mathcal N(z_i;\,a_i+w_i^\top(\text{shared}-m),\,s_i^2)$:
  a full covariance among the parameters shared by all buildings, each standardized neighborhood effect $z_i$ linked to
  them; faster, less exact.

**CRPS.** The score that chooses the best Bayesian model (M68):

$$\mathrm{CRPS}(F, y) = \mathbb E|Y - y| - \tfrac12\,\mathbb E|Y - Y'|$$

where $Y$ and $Y'$ are independent draws from the predictive distribution $F$ and $y$ is the
observed count: the mean distance of a draw from the truth minus half the mean distance between
two draws, in children, lower is better, and equal to the absolute error when $F$ is one point.

Unchanged: M14–M17 in spirit (the id column is never a feature; centers from the training rows),
M47 (a count draw is two steps), M49–M52, M55–M58, M60.

### 9.2 Files and classes

`src/age_group_prediction/modeling/bayesian/`:

| File | Holds |
|---|---|
| `__init__.py` | `import lightgbm` first; one thread, float64; M71's line and Lightning's logger at WARNING (V11a); `lightning` is imported only inside this subpackage |
| `inference.py` (new) | *Done at V11a (M109–M112, M118–M124).* `SVISettings` (a frozen record: `max_steps`, `steps_per_epoch`, `patience`, `min_improvement`, `learning_rate`, `min_learning_rate`, `batch_size`) and `DEFAULT_SVI_SETTINGS`; `SVIFit(guide, negative_elbo_per_building, stopped_early)`; `LinkedBlocksGuide(model, shared_parameter_names, init_scale=0.1)`, the second guide (V11b.1, M128); `SVILightningModule(loss_fn, n_buildings, settings)` (Pyro's example: `training_step` returns the negative ELBO of `loss_fn(**batch, n_buildings=...)` and logs it per building per epoch; `configure_optimizers` gives Adam and the plateau halving); `fit_svi(loss_fn, inputs, settings=DEFAULT_SVI_SETTINGS, *, rng=None)`, `loss_fn` the caller's `Trace_ELBO()(model, guide)`: seeded `fork_rng`, one warm call, `steps_per_epoch` shuffled batches per epoch, `EarlyStopping` and a quiet CPU `Trainer`, the three known warnings filtered inside. *Earlier: set aside by M89 (V3), parked in `.mlflow-check/model3/v3_parked/`.* |
| `total.py` | *Done at V4 (M91–M94); θ at V5 (M95).* `TotalPriors` (the data-free prior numbers, θ's width among them); `BayesianTotalModel(PyroModule)`: `__init__(n_features, intercept_prior_center, priors=DEFAULT_TOTAL_PRIORS, log_exposure_center=None, neighborhood_effect=None)` (the effect must give one effect per neighborhood; at V9, M104), `forward(X, log_exposure, totals=None, n_buildings=None, neighborhood_indices=None)` with every prior sampled inside it and outside the plate, θ only with a center, the plate scaled for minibatches, no input checks (M101); its prior centers from `compute_total_intercept_center` and `compute_log_exposure_center` beside it (M108) |
| `probability.py` | *Done at V6 (M96–M98); the neighborhood effect at V9 (M104).* `ProbabilityPriors` (the data-free prior numbers); `BayesianCohortProbabilityModel(PyroModule)`: `__init__(n_features, intercept_prior_centers, reference_index, priors=DEFAULT_PROBABILITY_PRIORS, neighborhood_effect=None)` (the effect must give one effect per free cohort), `forward(X, cohort_counts=None, n_buildings=None, neighborhood_indices=None)` with each building's row of effects added to the free logits outside the plate, with every prior sampled inside it and outside the plate, the reference's logit 0 at its position, the shares always a deterministic site and the counts only when given, the plate scaled for minibatches, no input checks (M101); its prior centers from `compute_cohort_intercept_centers` beside it (M108) |
| `neighborhood_effect.py` | *Done at V7 (M99, M100), hierarchical; the fixed-effects level at V8 (M103); one effect per free cohort at V9 (M104).* `NeighborhoodEffect(PyroModule)` (M75): `__init__(training_neighborhood_ids, level="hierarchical", scale_prior_width=0.5, fixed_effects_scale=1.0, handle_unseen_neighborhoods="error", effects_per_neighborhood=1)` storing `seen_neighborhood_ids`, `forward(neighborhood_indices)` returning each building's row of k effects, σ_k z_j[b],k, or s z_j[b],k at fixed effects, (n, k) (the total takes its one column) (an unseen neighborhood gets 0 under `"zero"`, or borrows a seen one's effects, its whole row, per draw under `"drawn"`, each seen one equally likely, hierarchical only); the method `create_neighborhood_indices`. Both steps hold it as `neighborhood_effect` and their `forward` takes `neighborhood_indices` |
| `model.py` | *Refined at V11a: `create_step_inputs(step, X, y=None)` gives every `forward` argument but `n_buildings`, y's index checked (M110); `sample_draws` takes `total_guide=` and `probability_guide=` (M113) and `rng=None` in place of `random_state` (M124).* *Done at V10 (M105; the second round, M106).* `TotalTimesProbabilityDraws(cohort_counts, total_draws, probability_draws)`, a NamedTuple; `BayesianTotalTimesProbabilityModel(*, total_model, probability_model, total_feature_transformer, probability_feature_transformer, exposure_column="n_apartments", neighborhood_column="neighborhood_id")`, θ checked against `exposure_column` in the constructor; the prior centers, static methods here until V11's redesign, are module functions in `total.py` and `probability.py` (M108); `create_step_inputs(step, X)`, one step's `forward` arguments as a dict, X's width checked (M101); `create_log_exposure(X)`, log A_b or zeros; `sample_draws(X, *, n_draws=1_000, random_state)`: one `Predictive` per step on the rows, Pyro's `Dirichlet` of ξ p_b, numpy's multinomial of each draw's totals. `draw_in_batches` makes each step's draws 200 at a time (V11b.1, M130) |
| `sampling.py` | *Deleted at V6*, with its test file; the two LightGBM guards moved to `tests/unit/test_modeling_bayesian_package.py` |

The `Trainer`: `accelerator="cpu"` (on this Mac `auto` picks MPS, which has no float64),
`devices=1`, `logger=False`, `enable_checkpointing=False` (else `lightning_logs/` appears),
`enable_progress_bar=False`, `enable_model_summary=False`; Lightning's known warnings are filtered
inside `fit`, since joblib workers do not inherit `-W` filters.

Elsewhere: `scoring.py` gains CRPS (by scoringrules, M77), coverage, width (V1, M78) and the log predictive density (V12);
`hyperparameter_tuning/` gains the search-space classes and the Bayesian tuning path (V13, V14);
`pyproject.toml` gains `lightning` (latest 2.6.6, needs torch ≥ 2.1); the two Bayesian examples
leave `tests/unit/test_modeling_contract.py` (the classes are no longer `BaseAgeGroupModel`s);
`notebooks/03b_bayesian_model.py` (V11, M107) starts the Bayesian model's notebook with the prior
check, and PR 2 adds its later sections.

Reused: `SeededTorch`, the equations and their comments, `tests/unit/bayesian_simulation.py`, the
recovery cases' true values, `FeatureTransformer` (fitted by the caller), the tuner's study
creation and storage (`CrossValidationTuner._optimize`), `log_tuning_run` in notebook 03.

Facts checked in the installed Pyro 1.9.1:

- `Predictive` adds a singleton dimension to draws: reshaped once, in `sample`.
- `DirichletMultinomial.sample()` raises when totals differ per row: the split of drawn totals is
  numpy's (shares from the Dirichlet, then a multinomial), in `model.py`.
- `vectorize_particles=True` needs broadcast-safe model code (`X @ coefficients` breaks it): one
  particle per step, no setting.
- `pyro.param` inside a `PyroModule` raises under M71: none is used.
- An autoguide records only the plates around parameters: every parameter stays outside the
  buildings' plate, so a fitted model predicts any number of rows (tested with a different row
  count).

Found at V2 (§6), in Pyro 1.9.1 and Lightning 2.6.6:

- `Predictive(model, guide=guide)` fails when a parameter sits in a plate (the neighborhood
  effects): `sample` is re-decided at V3; calling the guide once per draw works. With broadcast-safe model code it works (M85).
- `JitTrace_ELBO` fails under M71; `barebones=True` disables `self.log` and with it
  `EarlyStopping`.
- A list is not a dataloader: `DataLoader([batch] * n, batch_size=None)`.
- `init_to_mean` with `AutoNormal` on a plated site needs a `.clone()`.
- Warnings to filter in `fit`: torch's `LeafSpec` `FutureWarning`, "GPU available but not used",
  "does not have many workers".

### 9.3 Sub-tasks

Each code sub-task: Opus 5.5 implements and shows the code; an independent Opus 5.6 subagent (M116)
reviews before the stop; the user commits. The package imports and the suite passes after every
sub-task: each converts one module together with its own test file and its contract example. Unit
tests from V11a on run real SVI with tiny settings (about 100 rows, 50 steps, 20 draws); V4–V11 test without a fit (M89).

| Id | What | Model | The user verifies |
|---|---|---|---|
| V0 | Record this plan in `docs/MODEL3_PLAN.md`: M62–M76, the replaced decisions marked, a new §9 (this design and table), §7's status; the memory file | Opus 5.5 | the diff |
| V1 | `scoring.py`: CRPS from draws, per cohort and pooled, by the fair estimator (the spread term over m(m−1) pairs, unbiased at a few hundred draws); the 95% interval's coverage and width | Opus 5.5 | hand-computed examples |
| V2 | Probe, `.mlflow-check/model3/v2_svi_lightning.py`: add `lightning` to `pyproject.toml` and the environment; the script sets `module_local_params=True` itself (M71's line arrives at V3); fit today's total and split (ignored, hierarchical) by SVI through Lightning with `AutoMultivariateNormal` and `AutoNormal`. Reports per guide: seconds per fit; the step where the loss flattens, constant against decaying learning rate; posterior means and SDs beside A2's NUTS draws; validation RMSE and CRPS beside A2's; held-out CRPS along the steps beside the training loss. Once: same seed → same draws (plain, after a LightGBM fit, in 5 joblib workers); every warning under `-W error`; the SD of validation CRPS over 5 seeds beside its spread over 3 prior widths (if the seeds' SD is larger, a study cannot tell widths apart). One run, after a Fable check of the script. **Stop:** the guide(s); the maximum steps and the stopping rule's window, patience and smallest improvement; the learning rate's range and decay; the draws; the guide's starting point; the trial count the time allows | Fable 5.2 designs and reads the result; Opus 5.5 writes | the table; the dialog |
| V3 | *Built, then set aside (M89): moved to V11a; the three guards stay in the sampling tests until V6.* `inference.py` and M71's line. Tests on a Normal-mean model whose exact posterior is Normal: mean and SD near the formula; same seed, same draws; the caller's torch, numpy and `random` state untouched; the run stops before the maximum and says so; no `lightning_logs/` written; the three guards now in the sampling tests move here (`lightgbm` is the package's first import; a fresh process fits LightGBM after the import; a fit inside a joblib worker equals one outside) | Opus 5.5 | the code beside Pyro's example |
| V4 | The total, the smallest model: `TotalPriors`, `BayesianTotalModel(PyroModule)`, neighborhoods ignored, with and without the exposure; the old wrapper, `TotalInputs`, their tests and contract example go. Tests without a fit (M89): the log density against scipy via `poutine.trace`; a prior width changes it; prior draws from `Predictive(model, num_samples=…)` have shape `(n_draws, n_rows)`; fed back through `Predictive(model, posterior_samples=…)`, they reach the model with each parameter's leading size-1 dimension and give the same rows' shapes (M85's broadcast rule). **Stop:** which class prepares a model's tensors now that no wrapper's `fit` does (the fitted feature transformer, the prior centers from the training rows, the reference cohort, later the id-to-index step), shown as code previews | Opus 5.5 | the code beside §3; the dialog |
| V5 | Addition 1: the size coefficient θ, its prior width in `TotalPriors`. Its recovery case at V11b | Opus 5.5 | the diff: one term |
| V6 | The probability step, the smallest model: `ProbabilityPriors`, `BayesianCohortProbabilityModel(PyroModule)`, neighborhoods ignored; the old wrapper, its tests and its contract example go; `sampling.py`, its test file and exports are deleted; the two LightGBM guards (`lightgbm` is the package's first import; a fresh process fits LightGBM after the import) move to a package test file, the joblib-fit guard returns at V11a. Tests as V4's, without a fit | Opus 5.5 | the code beside §3 |
| V7 | Addition 2: `NeighborhoodEffect(PyroModule)`, hierarchical, in the total, with `scale_prior_width`; the id-to-index step; the old sklearn `NeighborhoodEffect` and its test file are replaced (unused since V6). Recovery of σ_u and the effects at V11b. An unseen id's index is never −1, which torch would read as the last neighborhood: `create_neighborhood_indices` never produces it, `forward` rejects it. *Decided at the stop:* `"error"` or `"drawn"` (borrowed from a seen neighborhood), the error in `forward`, ids to indices by the effect's method on its stored seen ids (revised from a static helper), donors uniform, σ_u's width in the constructor (M99, M100) | Opus 5.5 | the code; the dialog |
| V8 | Addition 3: the fixed-effects level (s = 1); an unseen neighborhood gets an error or no effect there, never a drawn one (M58): `handle_unseen_neighborhoods` gains `"zero"` (M99). Its recovery case at V11b. *Decided at the stop:* the setting `level`, s the setting `fixed_effects_scale=1.0`, not searched (M103) | Opus 5.5 | the diff |
| V9 | Addition 4: the neighborhood effect in the probability step, both levels. Its two recovery cases at V11b. *Decided at the stop:* one setting on the same class, `effects_per_neighborhood` (1, the default, for the total, 2 for the step; always a row per building), one donor per unseen neighborhood shared by its cohorts (M104) | Opus 5.5 | the diff; the dialog |
| V10 | `BayesianTotalTimesProbabilityModel`: `sample_counts`, and the one method that turns the frames into tensors for both steps and checks the data once (M101: X's columns, one value per building, the counts (n, K) for the cohorts; only what its tensor-making does not guarantee); the centers' computations as static or class methods beside it (M102): `intercept_center` and `intercept_centers` moved from the steps with their 4 tests (the total's intercept-center test, two cases; the probability step's centers, cohort-without-a-child and reference-index tests, the last split from its constructor half), θ's mean line; the steps' class docstrings that name the helpers updated. Tests on prior draws: cohort draws sum to that draw's total; shapes; the data checks. *Decided at the stop (M105):* the draws by `Predictive` inside `sample_counts`, a required `random_state`, the six fields, `create_step_inputs` returning two dicts. *Second round, at the user's review (M106):* `exposure_column` read from X by `create_log_exposure`; `create_step_inputs(step, X)` per step with the one width check; no targets; `dist.Dirichlet` then numpy's multinomial; `sample_draws` returning `TotalTimesProbabilityDraws`; "Model 3" out of src and tests | Opus 5.5 | the code |
| V11 | Draws from the priors (M18's check). *Decided at the stop (M107):* V10's `sample_draws` already is that function, so nothing in src; the check is a section of the new notebook `notebooks/03b_bayesian_model.py` (data and split as 03, five settings, tables per cohort and one figure), run once as a script | Opus 5.5 | the notebook; the tables |
| V11a | Training (M89, M90): M71's line, `SVILightningModule` and the fit flow from the parked draft (`.mlflow-check/model3/v3_parked/`), the logged loss `negative_elbo_per_building`. **Stop first:** the fit's form (a class in src, a function in src, or none), which must take its tensors from V10's checked method (M101); whether `create_step_inputs` takes an optional `y`, the targets built from the same rows and in the same order as X (M106); `n_buildings` passed by the training step, validation batches given their own size (M106); M86–M88 re-decided. Tests on the Normal-mean model (the posterior formula, seed, caller state, the stop, no files, no warnings, a joblib worker); the three package guards with M71's assert *Decided at the stop (M109–M114, M71):* `fit_svi` returning `SVIFit`, `SVISettings` with `batch_size` (None or at least the rows: the full batch, Pyro's rule), `create_step_inputs` with y, the guides as `sample_draws` arguments, the builders in src (then dropped by M115). *At the user's review (M118–M121):* the guide and the loss from the caller as `loss_fn`, both rates in `SVISettings`, one dataloader path; then `rng` in place of `random_state` (M124), no rates kept (M122), `max_steps` and the trainer unchanged (M123) | Opus 5.5 | the code beside Pyro's example; the dialog |
| V11b.1 | *Done (M125–M130).* The guide probe beside A2's NUTS draws; the guide's decision; `LinkedBlocksGuide`; `max_steps` 20,000; draws in batches | Opus 5.6 | the tables; the dialog; the code |
| V11b.2 | *After T6 (§10), adapted to the composites.* Recovery: the cases of V4–V9 (θ ≠ 0; σ_u and the effects beside the truth; both steps' neighborhood levels), fitted with the full covariance. **Stop first:** M48's pass rule, "within 3 posterior SDs", on V11b.1's SD ratios (§6) | Opus 5.6 designs; Opus 5.5 | the recovery table; the dialog |
| V12 | **Stop:** the log predictive density per cohort (§8.8); then its function in `scoring.py` | Opus 5.5 | the dialog; the code |
| V13 | *Done at T3, for the versions W4b keeps (M166, §10.6); its stop is T3's, and each composite is one fit (M131). After T6 only what T3 left out.* Search-space classes (M67), each range a field, each with explicit `suggest_*` methods returning the records. Shown as code previews first. **Stops:** what a "family" is for two steps with 3 × 3 level pairs (the planner's proposal: 3 studies of the total on the CRPS of total draws and 3 of the probability step on the CRPS of counts given the observed totals, since the steps are trained apart; against 9 studies of the combined model); the fields and default ranges; the guide is a study's setting, not a trial's choice (M127) | Opus 5.6 designs; Opus 5.5 | the dialog; the code |
| V14 | *Built at T3, for the versions W4b keeps (M166): a cut fit is a failed trial; for the total alone the exposure is a study's setting (M140, §10.6).* *One fit per composite; `LinkedBlocksGuide` is gone (M131, M135).* The Bayesian tuning path: per fold, fit the transformer and the model on the training rows (each fold's centers from its training rows through the helpers in `total.py` and `probability.py`, M108, following the trial's exposure choice, M102), score the validation rows' draws (CRPS; RMSE, WMAPE, bias of the mean recorded), the seed fixed per fold; a run that reached the maximum steps is recorded with a flag and left out when the best trial is picked. The study's guide setting builds each fit's guide (M127). **Stop:** what a study returns when every trial is flagged | Opus 5.5 | a 3-trial, 2-fold study on about 100 rows |
| V15 | Independent review of the package; the full suite with the slow cases; PR 1's text | Opus 5.6 | the findings; the PR |

After V2 (M79–M84), where they differ from the rows above and from §9.2 (and refined at V3: draws from `Predictive(model, guide=guide)`, M85; all of it applies at V11a, M89): `fit` gives the full
batch 100 times per epoch and stops by `EarlyStopping` on Lightning's epoch mean (no list, no
running mean; settings `patience` 10 epochs, smallest improvement 0.001, `max_steps` 20,000 since M129, rate
0.01 with `ReduceLROnPlateau`); draws come from `Predictive(model, guide=guide)` on broadcast-safe
model code (M85); the start is `init_to_mean`; the guides were compared at V11b.1 (M126, M127).

*Since M166, 03b's fits, studies, run and evaluation come at W3–T6 (§10), before V11b.2; what stays here is
notebook 04, M69's non-linear steps, the documents and any test allowance still missing.*
PR 2, re-planned in this section after V15 on V2's numbers: the Model 3 notebook, `03b_bayesian_model.py`, started at V11 with the prior check (M107), gains its characterization test, and `test_the_two_notebooks_share_one_setup` and the declared-features check of `tests/characterization/test_hyperparameter_tuning_notebook.py` need an allowance for its X keeping `neighborhood_id`; the notebook's later sections (one study
per family, logged to MLflow as notebook 03's; the Bayesian measures); the run; notebook 04
(M76's adapter; the best Bayesian model beside Models 1 and 2); M69's non-linear steps; the
documents.

### 9.4 Verification

- Per code sub-task, once each: `ruff`, `mypy --cache-dir <scratchpad>`, the sub-task's test file
  (its slow recovery case included, from V11b on), `tests/unit/test_modeling_contract.py`.
- V2: the probe's table in `.mlflow-check/model3/v2.out`.
- V6: `grep -rn "NutsSampler\|NutsDiagnostics\|bayesian.sampling\|\.sampling import" src tests`
  finds nothing; the full suite once.
- V14: the small study runs end to end; the same seed gives the same study.
- V15: the full suite; `python -W error -c "import age_group_prediction.modeling"`.

### 9.5 Session prompts

Opening (every session; joined with the sub-task text into one block; since 2026-12-19 the commit
message and the next prompt come only after the user's final approval):

```
Read docs/MODEL3_PLAN.md (§1 decisions, M62–M76 for the move to SVI and M131–M180; §3 the model; §6
record; §10 the composite and sub-tasks W0–W8 and T0–T6, in M166's order, which supersedes §9 where
they differ; §9 the SVI design, not §8) and the files your sub-task names.
First: find src tests notebooks configs checks docs .mlflow-check/model3 -type f -flags +dataless
| wc -l ; if not 0, download them with brctl download and recount before going on.
Rules: run only inside the project, scripts and outputs in .mlflow-check/model3/, with
~/.venvs/age-group-prediction/bin/python; static checks before long runs; each check and each
probe runs once, a probe only after an independent subagent checked its script; do not commit or
push. Every choice the
plan did not settle is mine (M2): explain it in plain words with a number from this data, give the
best practice and the justification of each option, then ask in the question dialog, your
recommendation first, options in plain words with one concrete example and without ids. Design
from what a real-data analyst sees, never from the simulator's hidden truth; results per cohort
first. Do exactly one sub-task, add its entry to the record, then stop and show me the work; only
after my final approval of the implementation, give me the commit message in a code block with no
Co-Authored-By line and the next sub-task's prompt in one code block with its model. Follow best practices and do not
overcomplicate: the simplest code that does the job, easy to read and follow (clear names, short
functions, no clever tricks, no unneeded layers or options); justify every class, field and option
or drop it; check library facts against the installed Pyro 1.9.1 and Lightning before relying on
them; an independent Opus 5.6 subagent reviews the work before the stop.
```

V1 (Opus 5.5):

```
Sub-task V1. Read §9.2, §9.3's V1 row, M68, and src/age_group_prediction/scoring.py with tests for
it. Add to scoring.py: the CRPS of count draws by the fair estimator (the spread term averaged over
the m(m−1) ordered pairs of distinct draws), per cohort and pooled over all building × cohort
cells, taking draws of shape (n_draws, n_rows, n_cohorts) or (n_draws, n_rows); the 95% central
interval's coverage and its mean width. Follow the existing functions' signatures and naming
(y_true first, cohort= keyword) as far as the draws allow, and stop and ask me where they do not.
Test each on a small hand-computed example (also: CRPS of draws that all equal one number is the
absolute error; a cohort's CRPS equals the pooled CRPS of that column alone). Run ruff, mypy (with
--cache-dir in the scratchpad) and the scoring tests once each. Show me the code with a short
explanation of each function.
```

T2 (Opus 5.5):

```
Sub-task T2: the calibration check of T1's fit. Read §10.6 (its "Calibration" part), M152–M165, T1's
record in §6, then src/age_group_prediction/scoring.py with tests/unit/test_scoring.py, and
notebooks/03c_bayesian_total_model.py.
Build:
1. In scoring.py, randomized_pit(y_true, y_draws, rng): for each building, where its real total falls
   among its draws, 0 to 1, a tie split at random. Follow the draw metrics' shapes and checks. Tests:
   draws from the true distribution give a flat PIT; too narrow draws give a U shape; a tie computed
   by hand; the same rng gives the same values.
2. Section 4 of notebook 03c, on T1's fit, training and validation: the PIT histogram with the range
   chance gives a flat one, and the 50, 80 and 95% coverage read from the PIT, overall and by size
   group (the groups of section 3).
To look at: validation's largest quarter. Its mean is predicted 4.4 children too high (60.9 true, 65.3
drawn; a right model's 95% range is about -5 to +5), and its true totals are less spread than the drawn
ones (SD 25.7 against 33.3; a right model gives 27.2 to 41.2, .mlflow-check/model3/t1g_sd_check.py). It is
one row of 8, so it may be chance: say what the PIT adds. T2 only looks: the rule that decides a
correction needs out-of-fold draws and is applied at T5.
The notebook:
- Ask me to close it without saving before you edit it. VS Code adds empty cells when it saves: compare
  the file with the last commit first.
- One call of Predictive a dataset gives the parameters and the totals (M164). Short clear names, metrics
  written out one a line, a caption a reader understands at first read. A gap in a small group is read
  against what chance gives, never as a sure error.
- Run it as a script on the scratch store, never the root mlflow.db: PYTHONPATH=src,
  MLFLOW_TRACKING_URI=sqlite:///<project>/.mlflow-check/model3/t1_store/mlflow.db,
  MLFLOW_EXPERIMENT_NAME=t1-scratch,
  AGE_GROUP_MLFLOW_ARTIFACT_LOCATION=<project>/.mlflow-check/model3/t1_store/artifacts
  Sections 1-3 must print what .mlflow-check/model3/t1h_notebook.out holds, but for the seconds
  (validation RMSE 10.907, CRPS 5.431, 95% coverage 95.7%).
- Its ruff messages PLR1711, B018 and F841 are known and accepted.
Checks, the independent ones at the same time: ruff on the changed files, mypy on
src/age_group_prediction (--cache-dir in the scratchpad), tests/unit/test_scoring.py, the test
test_the_bayesian_total_notebook_shares_the_setup, marimo check, the notebook as a script, the new
figures looked at as images; then the independent Opus 5.6 review.
After my final approval: the commit message, then W5's prompt (§10.4 has its row and its model).
```

Later prompts are printed by the session before them.

## 10. The composite as one Pyro model, in two forms (2026-12-27)

Decided with the user from 2026-12-27 (M131–M180). Where this section and §9 differ, this section holds.
Neighborhoods were left out until W6; since then each step may have an effect.

### 10.1 The two models

Shared, for building b (features x_b, w_b; apartments A_b):

- total: `log μ_b = log A_b + β0 + x_bᵀβ`, `C_b ~ NB2(μ_b, δ)` (`total.py`, unchanged)
- concentration: `p_b = softmax(γ0 + w_bᵀγ)` (reference logit 0), `log ξ ~ N(3, 1.5²)`, `α_b = ξ p_b`; with the size
  option (W5, M171) `log ξ_b = log ξ + slope · (log A_b − center)`, `slope ~ N(0, 0.5²)`, `α_b = ξ_b p_b`, the center θ's
- neighborhood effects (W6): `log μ_b` gains `u_j[b]`, each free cohort's logit gains `v_j[b],k` (§3's levels)

They differ only in the last step:

| Form | Training | Prediction |
|---|---|---|
| Hierarchical, `"dirichlet_multinomial"` | `counts_b ~ DM(C_b, α_b)`, C_b observed | C_b drawn, then `DM(C_b, α_b)`: whole numbers summing to C_b |
| `"total_times_probability"` | `s_b ~ Dirichlet(α_b)`, `s_b = (counts_b + 0.5) / (C_b + 1.5)`; no term when C_b = 0 | C_b and s_b drawn; `counts_b = C_b · s_b` |

The total step returns the observed total in training and a drawn one at prediction (`obs=`, Pyro's
standard). The expected shares never read the total, so training cannot come to rely on the true one.

### 10.2 The code (`src/age_group_prediction/modeling/bayesian/`)

```python
class BayesianCompositeModel(PyroModule):          # model.py
    def __init__(self, total_model, concentration_model,
                 cohort_counts_form="dirichlet_multinomial", smoothing_pseudocount=0.5): ...

    def forward(self, X_total, X_concentration, log_exposure=None, cohort_counts=None, n_buildings=None,
                neighborhood_indices=None):
        # raise if X_total or X_concentration has another width than its step's n_features
        totals = None if cohort_counts is None else cohort_counts.sum(-1)
        with scope(prefix="total"):                # pyro.contrib.autoname; both have "coefficients"
            totals = self.total_model(X_total, log_exposure, totals, n_buildings, neighborhood_indices)
        with scope(prefix="concentration"):
            concentration = self.concentration_model(X_concentration, log_exposure, neighborhood_indices)  # α
        with pyro.plate("buildings", size=n_buildings or len(X_total), subsample_size=len(X_total)):
            if self.cohort_counts_form == "dirichlet_multinomial":
                return pyro.sample("cohort_counts", DirichletMultinomial(concentration, totals), obs=cohort_counts)
            # "total_times_probability": Dirichlet(α), observed at the smoothed shares in training
            shares = dist.Dirichlet(concentration)
            if cohort_counts is None:
                cohort_counts = totals[..., None] * pyro.sample("probabilities", shares)
            else:
                smoothed_counts = cohort_counts + self.smoothing_pseudocount
                pyro.sample("probabilities", shares.mask(cohort_counts.sum(-1) > 0),
                            obs=smoothed_counts / smoothed_counts.sum(-1, keepdim=True))
            return pyro.deterministic("cohort_counts", cohort_counts, event_dim=1)
```

Use, the same for both forms:

```python
# train_inputs, new_inputs: dictionaries of forward's tensors, from W7 made by the dataset function
train_dataset = StackDataset(**train_inputs)
guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)
fit = fit_svi(Trace_ELBO()(model, guide), train_dataset, rng=0)
torch.manual_seed(0)
draws = Predictive(model, guide=fit.guide, num_samples=1_000)(**new_inputs)
draws["cohort_counts"]                             # (1000, n_rows, 3)
```

With a neighborhood effect in either step, the guide has one full covariance per step (M173, written out in the
composite's docstring) and the draws are made at once:
`Predictive(model, guide=fit.guide, num_samples=1_000, parallel=True)(**new_inputs)`.

| File | Change |
|---|---|
| `distributions.py` (new) | `DirichletMultinomial(dist.DirichletMultinomial)` overriding only `sample`: Pyro's refuses totals that differ per row. One Pyro `BetaBinomial` per cohort from the children left, the last cohort the rest: the exact DM, no division. Why Pyro's own class cannot serve `forward`: training calls only `log_prob`, which takes a total per row; prediction calls `sample`, which raises unless every row has the same total. Calling it one building at a time takes about 47 s for 1,000 draws of 305 buildings, against 0.3 s |
| `concentration.py` (was `probability.py`, M146) | `forward(X, neighborhood_indices=None)` returns α_b; its counts, plate, `n_buildings` and `shares` site go |
| `model.py` | The class above. Removed: `create_step_inputs` and `create_log_exposure` (the notebook makes the tensors, M144), `sample_draws`, `draw_in_batches`, `TotalTimesProbabilityDraws`, `BayesianTotalTimesProbabilityModel` with its transformers and column names in the constructor, and the uncommitted draft `forward` |
| `inference.py` | `fit_svi`, `SVISettings`, `SVILightningModule` (now `SVITrainingPlan`, M161) unchanged but for docstrings, and since T1 `fit_svi` takes a dataset (M159). `LinkedBlocksGuide` removed: it names one step's sites, so it cannot guide the composite (kept in git, `cbb8387`) |
| `total.py` | Docstrings; at T1 `create_total_children_dataset` (M160) |
| `neighborhood_effect.py` | At W6: each draw its own donors under `"drawn"`; None indices raise (M174). At W6b: `NeighborhoodIndexTransformer`, the id→index map, fitted on the training ids; the effect takes J (M176) |
| `__init__.py` (and `modeling/__init__.py`), `03b_bayesian_model.py`, tests | Follow the changes |

### 10.3 What the choices rest on

Fits without features on the training buildings with a child, scored on the validation buildings.
Coverage is of the 95% intervals. Given each building's **true** total (the split alone):

| Trained on | Kindergarten share (children's: 27.3%) | Coverage, ≤15 / 16–45 / >45 children | Interval width, >45 | CRPS |
|---|---|---|---|---|
| Counts, Dirichlet-multinomial | 26.3% | 0.99 / 0.97 / 0.90 | 24.0 | 2.062 |
| Shares + 0.000001, one ξ | 21.4% | 0.87 / 1.00 / 1.00 | 51.0 | not measured |
| Shares + 0.1, one ξ | 24.4% | 0.82 / 0.98 / 0.98 | 34.6 | 2.150 |
| Shares + 0.5, one ξ | 25.5% | 0.73 / 0.95 / 0.95 | 29.6 | 2.094 |
| Shares + 0.5, ξ by apartments | 25.7% | 0.76 / 0.96 / 0.91 | 27.1 | 2.090 |
| Shares + 0.5, ξ by children | 26.3% | 0.79 / 0.94 / 0.90 | 24.0 | 2.070 |

With the total **drawn**, as at prediction: hierarchical 3.918; one ξ 3.928 (+0.009 ± 0.010 standard
error against hierarchical); ξ by apartments 3.935 (+0.017 ± 0.006); ξ by children 3.926 (+0.007 ±
0.002). Without features the total is much noisier (δ 0.30 against about 0.06), so only the
comparison is informative; W4b repeats it with the features, on the real fits. A share drawn from a Dirichlet is never
exactly 0, so its intervals miss the real zeros of small buildings whatever ξ is.

### 10.4 Sub-tasks (one stop each: the user reviews, then commits)

The order (M166): W1, W2, W4a, T1, T2, W5, W6, W6b, W7, W8 (done);
then the flow, in notebook 03b, one step a task: W3, W3b, W4b, then T3–T6 (§10.6).

| Id | What | Model |
|---|---|---|
| W0 | *Done.* This section, M131–M138, the replaced decisions marked, §7 | Opus 5.6 |
| W1 | *Done.* `distributions.py`, with tests; nothing removed yet | Opus 5.5 |
| W2 | *Done (M145, M146).* The concentration step returns α; the composite, one class; the removals (also from both `__init__.py`), with their tests, which build their tensors directly; the notebook's prior check on `Predictive(model)`, its tensors made in the notebook (M144): site names `total/…` and `concentration/…`, its two neighborhood settings out until W4b (M166) | Opus 5.6 |
| W4a | *Done (M147–M150).* The field `cohort_counts_form` and the total-times-probability form, its Dirichlet draw inside `forward`, with tests | Opus 5.6 |
| W5 | *Done (M171).* How closely a building's split follows its expected shares may vary with building size: a slope on log ξ, on centered log apartments, `~ N(0, 0.5²)`, off by default. The expected shares themselves do not change (M134). The composite passes `log_exposure` to the concentration step. Without an exposure (`None`) a step with a size term raises (M171); an all-zero exposure would leave the slope doing nothing, silently: the dataset function refuses it (W7); until then the docstring says so | Opus 5.5 |
| W6 | *Done (M173, M174).* Neighborhoods in both forms: `neighborhood_indices` in the composite's `forward`; predictions with `parallel=True`; the guide, one full covariance per step | Opus 5.6 |
| W6b | *Done (M176).* The neighborhood indices from `NeighborhoodIndexTransformer`, fitted on the training ids outside the model; `NeighborhoodEffect` takes J; the composite compares the two effects' J | Opus 5.5 |
| W7 | *Done (M177).* The composite's dataset function in `model.py`, as `create_total_children_dataset` in `total.py`, built before the model (M177): both feature sets, log apartments only with `use_exposure`, cohort counts always, and neighborhood indices only when given the fitted `NeighborhoodIndexTransformer` (M176). No checks of its own and no zero guard (M177). No dataloader of ours: `fit_svi` makes training's, and one `Predictive` call takes a whole dataset (M164), the counts popped, with `parallel=True` only when neighborhoods are on; its memory is measured here | Opus 5.5 |
| W8 | *Done, nothing built (M179, M180).* Is a calibration correction needed? No: out-of-fold, the total and each cohort's counts are calibrated; the split given the true totals is read with intervals at W3b (elementary slightly wide). How one would be made, if T5 asks for it, is recorded | Opus 5.6 |
| W3 | Training: the simplest version (Dirichlet-multinomial, no size option, no neighborhoods), its first real fit; validation scores, per cohort first, beside A2's no-neighborhood RMSE (`a2.out`: composite 4.99, total 10.96). 03b's comments that name W6 for the neighborhood settings then say W4b | Opus 5.5 |
| W3b | Calibration: T2's check on that fit, per cohort and by building size, and by project type (M172). W8 saw kindergarten slightly narrow in new-area buildings out-of-fold (44 / 75 / 94%), and elementary slightly wide in the split given the true totals (53 / 83 / 97%): give both an interval over neighborhoods | Opus 5.5 |
| W4b | The versions on validation at default settings, one change at a time: the two forms (with a smoothing pseudocount of 1 beside 0.5, M149); the size option; neighborhoods, where the prior check's two neighborhood settings return and what its figure shows is decided (M145). Paired differences on CRPS and RMSE, and T2's calibration check, per cohort, by building size and by project type (M172). The size option leaves `src` unless it improves CRPS or the calibration by building size; a project-type term in log ξ is built only if new-area buildings come out miscalibrated (M172). **Stop:** which one or two versions are tuned, and what happens to the other options | Opus 5.6 |

After T6, §9.3 resumes at V11b.2 (recovery), adapted to the composites.

Known since W6: without a neighborhood effect `parallel=True` raises, or gives silently wrong draws when
the draws equal the rows in number, so it is used only with an effect and tested against sequential
draws; the `"drawn"` rule's donor lookup is safe for many draws at once.

### 10.5 Verification

- W1: the sampler's mean and variance match the DM formula; rows with different totals sum to their
  own total, including 0; `log_prob` equals Pyro's.
- W2: a feature tensor of the wrong width raises.
- W2, W4a: the log density equals scipy's; a minibatch counts its likelihood for all buildings; one
  forward trains with counts and predicts without them; hierarchical draws sum to the drawn total;
  the same seed gives the same draws; a short `fit_svi` then `Predictive` runs on new rows.
- W3, W4b, and W7's memory measurement: one process, peak memory printed, with a stop above 4 GB.
- Each code sub-task, once: ruff, mypy, the Bayesian test files and the contract test (independent
  files run at the same time), `marimo check` when the notebook changes, an independent Opus 5.6 review.
- W5: at a slope of 0 the log density is today's; the slope's term equals a hand-computed one.
- W6b: the moved id tests on the transformer; `fit_transform`, `clone` unfitted, `transform` before `fit`; J below 1 and
  different J in the two steps raise.
- W7 (M177): each tensor row by row, its name, shape and dtype (float64, indices int64); no `log_exposure` without
  the flag, no indices without the transformer; seen and unseen neighborhoods; a size term without `log_exposure`
  raises at `forward`; a short fit, then `Predictive` on popped inputs, with and without neighborhoods.
- T5, only if a correction is written (M180): draws made too narrow, and shifted, on purpose come out calibrated;
  calibrated draws stay almost unchanged; corrected cohorts sum to the corrected total.
- W4a, W6 and W8: the full suite once.

### 10.6 The total alone, the first run (T0–T2), and the flow's tasks T3–T6

Written for the total alone. Since M166, T3–T6 run on the full model in notebook 03b; what this section says of
tuning and the best run (03c's sections 5 and 6, the three studies, the tuner's file, the times) holds for the total
alone, if T3's stop keeps it, and is T3's starting point for the full model.

The model exists (`BayesianTotalModel`, neighborhoods left out) and trains by `fit_svi` with a full-covariance
guide (about 12 parameters, about 10 s); its draws come from `Predictive`.

**Like Models 1 and 2, and what differs**

| | Models 1 and 2 (notebook 03) | The Bayesian total |
|---|---|---|
| Data, split, folds, seeds, 7 count feature sets | seed 42, 913 / 305 / 305, 5 folds | the same |
| Studies | one per family × exposure on/off, 100 trials, 10 random | one per exposure setting (on, off, on + size effect θ), 100 trials, 10 random |
| A trial draws | feature set, estimator settings | feature set, prior width of β (0.05–1, log) |
| Objective | composite RMSE | CRPS of the total (M68), logged as `objective_metric="crps"`; every other metric recorded but the log loss, which a single total does not have |
| After the study | refit on train, score train and validation, log to MLflow | the same |
| Best run | lowest validation RMSE | lowest validation CRPS |
| Bootstrap | 1,000 replicates over neighborhoods | the same |

The other prior widths stay fixed, θ's too: 913 buildings decide those parameters, not their priors.
Exposure off is expected to lose clearly (RMSE about 21 against 12 in the review's check with
`glm_base`): these feature sets leave out the apartments. The test part is not read; its one look stays with the final composite.

**The notebook, `notebooks/03c_bayesian_total_model.py`**

1. **Setup**: data, split, folds, count feature sets, MLflow cell, as notebook 03 (a test pins them equal, but for the objective).
2. **One fit, step by step**, default priors, feature set `count__log_excess_household` (A2's): the tensors, the prior centers, the guide, `fit_svi`; the
   loss curve and whether it stopped by itself; a table of each parameter's mean and 95% interval;
   then `Predictive` on the training and validation buildings.
3. **Evaluation**, train and validation:
   - from the mean of the draws: Poisson deviance, MAE, RMSE, WMAPE, bias
   - from the draws: CRPS; coverage and mean width of the 50%, 80% and 95% intervals
   - by size group (4 groups by predicted total), with a ridge plot of true against drawn totals; observed
     against predicted, with intervals
4. **Calibration check**: the PIT's histogram and cumulative curve, and the table of coverage and mean PIT, overall and by size group.
5. **Tuning**, behind a run button: the three studies, each logged to MLflow as it finishes.
6. **The best run**: sections 3 and 4 on it, bootstrapped, beside Models 1 and 2's saved validation
   scores for the total (RMSE 10.70 and 10.62, MAE 7.65 and 7.62; intervals in the "best runs" run). Shown side by
   side, not ranked: those models were tuned on the composite's RMSE, this one on the total's CRPS, and
   separate intervals (about ±1.4) cannot separate them. The composite's paired comparison with them is T6, in 03b (M166).

**Calibration**

- **PIT**: for each building, where its real total falls among its draws, from 0 to 1; flat is calibrated,
  a U shape means intervals too narrow. For counts, ties are split at random (the randomized PIT);
  plain intervals on whole numbers cover slightly too much, so the decision reads the PIT.
- **On what**: out-of-fold draws of the best run on the 913 training buildings (each predicted by a fit
  that did not see it). More precise than 305 validation buildings, which then judge any correction.
- **Rule, fixed now**: correct only if, at 50%, 80% or 95%, the PIT coverage is off by more than 2
  points and its bootstrap interval over neighborhoods excludes the nominal level; or if the mean PIT's
  interval excludes 0.5 (predictions shifted up or down, which coverage can miss). The coverage part
  alone would flag about 9% of perfectly calibrated models. With default priors the review measured
  50.1 / 79.0 / 95.3% and a mean PIT of 0.47–0.52, so a correction is unlikely.
- **If it fails, a stop** (T5): first look for a cause in the model, by cohort, size group and project type; if none,
  the correction of M180 is written then (M179): the total by a map of its quantile levels learned from the
  out-of-fold PIT, the split by one factor on α. The rule above is read on the total, for the map, and on each cohort
  given the true totals, for the factor.

**Code**

| File | Change |
|---|---|
| `scoring.py` | `randomized_pit(y_true, y_draws, rng)` → one value per cell |
| `hyperparameter_tuning/bayesian_total.py` (new) | `BayesianTotalComponent` (exposure setting, feature transformer, `TotalPriors`): fits on rows and draws totals for rows. `BayesianTotalSearchSpace`: each range a field. `BayesianTotalTuner(CrossValidationTuner)`: overrides `score_fold` (fit, draw, score), adds `tune_total_model` and `recorded_draw_metrics` (CRPS, coverage, widths, on the draws; `recorded_metrics` read their mean); folds, aggregation, study storage and loading are inherited |
| `notebooks/03c_bayesian_total_model.py` (new) | The notebook |
| `hyperparameter_tuning/cross_validation.py` | Annotations only: `cross_validate` and `score_trial` accept the component too |

- The component raises `RuntimeError` when `fit_svi` reports a fit cut at `max_steps`; the study already
  records that as a failed trial: a fit that did not converge cannot win (M73).
- Each fold computes its own feature transformer and prior centers from its training rows; one
  `random_state` seeds every fit and its draws, so trials differ by their settings only.
- The new runs share the studies folder and the MLflow experiment (tag `model=bayesian_total`). Notebook
  04 leaves them out by its `objective_metric = 'rmse'` filter. `check_store.py` stays as it is: it
  describes the finished 24-run store, and already fails on it since HEAD has moved.
- 4 processes at most, not 5 (M-series Mac, 16 GB); about 2.5 GB in all (measured).

**Sub-tasks**

| Id | What | Model |
|---|---|---|
| T0 | *Done.* This section, M139–M142, the T rows before W1 (the order since changed by M143, M151, M166), calibration in W3–W5 | Opus 5.6 |
| T1 | *Done (M152–M165).* The notebook's sections 1–3 on one fit; the total's dataset made by `create_total_children_dataset` in `total.py`, trained by `fit_svi` | Opus 5.6 |
| T2 | *Done (M168–M170).* `randomized_pit`; section 4 on that fit | Opus 5.6 |
| T3 | **Stop first:** what is tuned (W4b's one or two versions; the total alone too, or not) and the time of a fit. The component, the search space and the tuner, with tests; the prior check (M18) at β's prior widths 0.05 and 1 | Opus 5.6 |
| T4 | The studies, with MLflow logging; a 3-trial study on a scratch store. Then the user clicks the run. For the total alone: about 40 minutes per study (24–28 s per trial, measured), 2 hours in all; the full model's time comes from T3 | Opus 5.5; the user clicks |
| T5 | Evaluation of the best run, per cohort first, bootstrapped; the calibration rule on out-of-fold draws. **Stop**, if the rule asks for a correction: a cause in the model first, then M180's correction, written then, with tests | Opus 5.6 |
| T6 | The comparison with Models 1 and 2, per cohort first: paired differences, the total beside theirs | Opus 5.6 |

W2 replaced the user's draft `forward` in `model.py` before these runs (M143).

**Verification**

- T1: the notebook runs as a script; its RMSE beside A2's NUTS total without neighborhoods (10.96).
- T2: draws from the true distribution give a flat PIT; too narrow ones a U shape; a hand-computed tie.
- T3, on about 100 rows with short fits: the same seed gives the same study; a stored study loads
  without fitting; validation rows never reach the transformer or the centers; a cut fit is a failed trial.
- T4: a script run without clicks fits nothing and opens no MLflow run; a logged run is skipped the
  second time; the logged objective is `crps`, and notebook 04's filter
  still finds only its 24 runs.
- T5: refitting the best run reproduces its logged scores.
- Each code sub-task, once: ruff, mypy, its test files and the contract test (independent files at the
  same time), `marimo check`, an independent Opus 5.6 review. The full suite once at T6.
