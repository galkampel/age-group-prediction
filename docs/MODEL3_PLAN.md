# Model 3 plan: a Bayesian NB2 total × Dirichlet-multinomial split

**Approved by the user on 2026-12-12**, after two planning sessions (2026-12-11 and
2026-12-12). Branch `feat/bayesian-dm-model`, from `main`. The planning changed nothing under
`src/`, `tests/` or `notebooks/`; its probes are git-ignored scripts in `.mlflow-check/model3/`.
§1 holds the decisions, §3 the model, §5 the sub-tasks, §7 where the plan stands.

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
| M4 | **Each sub-task names who plans and who implements**: Fable 5.2 plans and designs (and reviews the complex parts), Opus 5.5 implements, Sonnet 5.5 does the mechanical work. The code and its documentation explain the model well enough to follow without this plan. | user, 2026-12-11 |
| M5 | **Model 3 is tuned over a set of variations, ordered from simple to complex**: the exposure setting, the neighborhood level of each half, and the feature sets. Each variation is motivated and its effect estimated before it is fitted; all are compared on validation and the best one is tested once at the end. Refines M3: the steps are candidates of one comparison, not gates passed one by one. | user, 2026-12-12, round 1 |
| M6 | **The user runs and validates the variations in a notebook** (which one: M28). | user, 2026-12-12, round 1 |
| M7 | **Both ways of fitting are valid and both are tried**: one joint NUTS run, and two separate runs (total, split). The training totals are observed, and the likelihood is NB2(total) × DM(counts given the total) with no shared parameter, so both target the same posterior; prediction treats the unknown total jointly either way. How they are compared: M24. | user, 2026-12-12, round 1 |
| M8 | **The exposure variation is two settings**: the exposure on, and the size coefficient: the exposure stays and the centered log(apartments) is added as a feature with a coefficient $\theta$, so the size's full coefficient is $1 + \theta$ and "proportional to size" is $\theta = 0$, which its posterior interval tests. Plain "off" is not fitted: Model 2's Poisson GLM and NB2 totals scored 7.43–7.51 without the exposure (the summary's section 7.1, validation composite RMSE). | user, 2026-12-12, round 1 |
| M9 | **The neighborhood enters the split at three levels**: ignored, fixed effects, hierarchical. P2 found no neighborhood share in the split's errors; the user includes the levels to check that inside the model. | user, 2026-12-12, round 1 |
| M10 | **Further variations are listed, not decided now**; each is decided at a later stop, on the simpler variations' results: slopes that vary by neighborhood (possible only for the building-level features: project type, room shares, size); one learned prior scale shared by the coefficients (how the planner read the user's "global-level" hierarchy; the user may mean something else); heavy-tailed neighborhood effects; one neighborhood effect shared by both halves (it needs the joint fit, so choosing it reopens M24); Poisson and multinomial as simpler likelihoods; group-level features built from the id column. | user, 2026-12-12, round 1 |
| M11 | **The fixed-effects level is a free adjustment per neighborhood with the features kept**: the same intercepts as the hierarchical level, with a wide fixed spread in place of a learned one, so the two levels share their code. A neighborhood absent from training gets no adjustment, in the mean and in an interval alike (an adjustment drawn from the wide spread would be absurd). A known cost: with free adjustments, the five neighborhood-level features' coefficients are estimated far less precisely, since the adjustments can take over their job. Not chosen: 150 indicator columns in place of the five neighborhood-level features. | user, 2026-12-12, round 1 |
| M12 | **The total has the same three neighborhood levels, and each half chooses its own**: 9 combinations (for example a hierarchical total with a split that ignores neighborhoods). For an intercept the three levels are the whole range: spread 0, learned, wide. | user, 2026-12-12, round 1 |
| M13 | **The plan and the model's documentation write every variation as LaTeX equations, each component explained and motivated** (§3). | user, 2026-12-12 |
| M14 | **The neighborhood id reaches Model 3 as a group column of X**: Model 3's X keeps `neighborhood_id`, a constructor setting names the column, and it never enters the design matrix as a number (`FeatureTransformer` drops unlisted columns, `remainder="drop"`). The mixed-model convention (lme4, brms, Bambi). No change to `BaseAgeGroupModel`, Models 1 and 2, `cross_validation.py`, `permutation.py` or `shap_values.py`. Consequences: a second table in the notebooks; the neighborhood gets its own importance; exact SHAP would evaluate 2^11 coalitions. Not chosen: a `groups` argument on `fit` and `predict`. | user, 2026-12-12, round 2 |
| M15 | **A neighborhood absent from training gets the average over neighborhoods under the hierarchical level**: the total's mean is multiplied by $e^{\sigma_u^2/2}$ per posterior draw (exact); the split, which has no closed form, gets no adjustment; an interval draws one new adjustment per posterior draw. `predict` stays deterministic. | user, 2026-12-12, round 2 |
| M16 | **Priors come from the training rows where they can, and are weak and explained where they cannot** (table in §3). The centers are computed inside `fit` from the rows it receives. The earlier code's priors are not used. Caveat: a data-based center uses the data twice; only centers are taken and every width stays weak. The user confirms the table at A1. | user, 2026-12-12, round 3 |
| M17 | **The fixed-effects spread is $s = 1$**: about 8 times the 12% spread P2 measured on training, so a neighborhood is free in practice and a one-building neighborhood still gets a finite estimate. | user's rule, 2026-12-12, round 3 |
| M18 | **The prior predictive check runs once and is shown in the notebook**: the model draws from its priors; the notebook shows the simulated children per apartment and cohort shares. Nothing runs inside `fit`. | user, 2026-12-12, round 3 |
| M19 | **Prior sensitivity: the best variation is refitted once with every prior twice as wide**, and its validation scores per cohort and main parameters are reported beside the original. Never used to choose. | user, 2026-12-12, round 3 |
| M20 | **Every fit runs 4 chains of 500 warmup + 500 draws**, float64, one torch thread, one seed per chain. `fit` seeds torch only and restores its state and thread count, so the caller's random state is untouched (`pyro.set_rng_seed` is not used). | user, 2026-12-12, round 4 |
| M21 | **Chains in parallel are preferred if possible, and decided after a probe** (A3: the code change, the speed-up, bit-for-bit equality). Until then: chains in sequence, which P1 proved. Decided at A3: M36. | user, 2026-12-12, round 4 |
| M22 | **A fit that misses a diagnostic limit is recorded, marked, and cannot win**: `fit` always finishes and stores its worst R-hat, smallest effective sample size and divergences; a variation with R-hat above 1.01, effective sample size below 400, or any divergence is marked in the comparison table and cannot be the best model. | user, 2026-12-12, round 4 |
| M23 | **The best variation is chosen on validation**: each is fitted once on the 913 training buildings and scored on the 305 validation buildings; the best composite RMSE among the unmarked ones wins. No Optuna study and no CV: the priors are fixed, so there is no numeric setting to search. A prediction is a total times a split, so each half is in effect chosen among its own few candidates (6 totals and 3 splits per feature set). Close scores are told apart by the paired bootstrap intervals (the interval of the difference between two models' scores, over resampled neighborhoods); with 305 buildings a narrow win may be chance, and the table says so. | user, 2026-12-12, round 5 |
| M24 | **Joint against separate is settled first, on a small subset** (A2; the planner's choice of subset: no neighborhoods, and hierarchical on both halves). Expected: the same scores and parameters up to sampling noise (M7), so the probe mainly measures time and code. If one way dominates (faster, the paired interval of the score difference holds 0, the parameters agree within Monte Carlo error), only that way is built in `src/` and fits every variation. Otherwise the user decides on the numbers. | user, 2026-12-12, round 5 |
| M25 | **Features: 2–5 sensible candidate sets per half, Model 2's best among them; the exact shortlist is decided later, on results** (D3). The start: `count__log_excess_household` and `probability__room_share_x_daycare`. A new interaction or transformation is used if it improves the predictions; a clearly inferior naive set may be skipped. Proposed additions: `glm_base` as the reference; `count__room_share_x_ses`; `probability__room_share_x_median_age`. | user, 2026-12-12, round 6 |
| M26 | **Model 3 reports the existing metrics unchanged (RMSE chooses) and four Bayesian measures on validation, per cohort and for the total, reported only**: the 95% predictive interval's coverage and mean width; a posterior predictive check figure; CRPS; the log predictive density. | user, 2026-12-12, round 7 |
| M27 | **No PIT histogram**: the four measures of M26 are enough. | user, 2026-12-12, round 7 |
| M28 | **A dedicated notebook holds everything specific to Model 3** and logs each variation as an MLflow run; notebook 04 reads Model 3's best run for the shared views and the test look. | user, 2026-12-12, round 8 |
| M29 | **Notebook 04 refits Model 3's best variation and requires its logged scores bit for bit**, as for Models 1 and 2. No saved posterior draws. | user, 2026-12-12, round 8 |
| M30 | **Permutation importance and SHAP for Model 3 are decided after a cost measurement** (E1). | user, 2026-12-12, round 8 |
| M31 | **Every model is validated by a recovery test** (the user's rule, "best practices to validate each model", applied by the planner): counts simulated from the model's own equations with known parameters; each true value must lie inside its 95% posterior interval. Six cases (each half at each neighborhood level) on one shared simulation helper, the size coefficient recovered in the total's; marked `slow`. Each case is written in the sub-task that builds its model, so an error shows at once. | user's rule, 2026-12-12, round 9 |
| M32 | **Unit tests run real NUTS with tiny settings** (about 100 rows, 1 chain of 20 + 20); no mocked sampler. They check behavior, not accuracy. The chain count and lengths are constructor settings. | user, 2026-12-12, round 9 |
| M33 | **The code is written in sub-tasks small enough for the user to follow each one.** Each adds one readable piece with its unit tests, ends at a stop, and shows the user the code it wrote with a short explanation. The split matters for the code; documentation sub-tasks may be larger. | user, 2026-12-12 |
| M34 | **The old stack is deleted in a separate PR after Model 3 is merged**, with its own short plan. Model 3 imports nothing from it. | user, 2026-12-12, round 10 |
| M35 | **The separate fits are used for all the tuning, and both ways are implemented in Python.** A2 (§6): separate is faster in both variations (the joint run is 17% and 28% slower), every validation score's paired interval holds 0, and the parameters agree up to sampling error in practice (one block of the split exceeded the 3-error rule in one variation, at most 0.14 of a posterior standard deviation). Replaces M24's "only that way is built": the joint fit is kept as a second way, for which B0 proposes a thin composition of the two halves' model functions. The verdict's rules, set in the dialog before the run: the separate time is the sum of its two runs in sequence with a gap under 10% a tie; all five score rows must hold 0; every main parameter within 3 Monte Carlo errors. | user, 2026-12-13, A2 |
| M36 | **A fit runs its chains in parallel with joblib, one process per chain**, each seeded as in sequence (the first seed plus the chain's number). A3 (§6): the draws equal the sequential fit's bit for bit, and the fit is about 3.8 times faster with 4 chains, for about 5 added lines. Settles M21. Not chosen: Pyro's own `num_chains` (equal draws too, but 32–48% slower here, two workarounds, and it waits forever on a worker that died); chains in sequence. | user, 2026-12-13, A3 |
| M37 | **LightGBM is imported before torch inside `src/`, at the Model 3 module that imports torch, and a test guards it.** A3 (§6): a fresh process that imports torch first crashes in a LightGBM fit. The import sits on the line above torch's with a comment; one test in a fresh process imports the package and fits a LightGBM model, so deleting the old stack (M34), which holds the rule today, cannot remove the protection. B0 names the file. Not chosen: the package's top `__init__.py`; the notebooks and documents only. | user, 2026-12-13, A3 |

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
G_{b,k} = \gamma_{0,k} + w_b^\top\gamma_k + v_{j[b],k}\ \ (k = \mathrm{kg}, \mathrm{el}),
\qquad
G_{b,\mathrm{hs}} = 0,
\qquad
p_{b,k} = \frac{e^{G_{b,k}}}{\sum_l e^{G_{b,l}}}
$$

$$
(C_{b,\mathrm{kg}},\ C_{b,\mathrm{el}},\ C_{b,\mathrm{hs}}) \mid C_b \sim \mathrm{DM}(C_b,\ \xi\,\mathbf p_b),
\qquad
\mathrm{Var}(C_{b,k} \mid C_b) = C_b\,p_{b,k}(1 - p_{b,k})\,\frac{C_b + \xi}{1 + \xi}
$$

- $G_{b,k}$: one score per cohort; high school is the reference, since only differences matter.
- $v_{j,k}$: the neighborhood's adjustment of the shares, the same three levels as $u_j$.
- $\xi$: how closely a building follows its expected shares; a large $\xi$ is a plain multinomial.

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
| $\gamma_{0,k}$ | $\mathcal N(\log(n_k / n_{\mathrm{hs}}),\ 0.5^2)$; −0.23, +0.11 | training: the children's shares 27.3 / 38.3 / 34.4%. Width changed from 1: a kindergarten share of 0.13–0.48 |
| $\beta$, $\gamma_k$ | $\mathcal N(0, 0.25^2)$ | weak. Width changed from 0.5: with 10 and 13 features the joint spread between buildings is 0.56 and 0.77 on the log scale, against an observed spread of about 0.65 |
| $\theta$ | $\mathcal N(0, 0.5^2)$ | weak, centered on "proportional to size" |
| $\delta$ | $\log(1/\delta) \sim \mathcal N(3, 1.5^2)$ | center changed from 2 to the training value by moments (0.058; $e^{-3} = 0.05$), the width left weak: 0.004–0.5 |
| $\xi$ | $\log\xi \sim \mathcal N(3, 1.5^2)$ | weak; P1 ran with it; no training measurement to center it on |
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
  to the user in the question dialog.
- **Part C, the code (M33).** Small sub-tasks, each one piece with its unit tests (M32) and a stop
  where the user reads the code. The list in §5 is fixed by Part B's design.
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
| C1 | The sampler: runs the chains in parallel (M36), seeds, restores state, returns draws and diagnostics (M20, M22); the import order and its test (M37) | B0 | Opus 5.5 | the code; same seed same draws; random state untouched |
| C2 | The total, neighborhoods ignored, exposure on: priors from the rows, `fit`, `predict`; the contract example as B0 settled it; the simulation helper and the first recovery case | B0 | Opus 5.5 | the code beside §3's equation; the contract tests; the true values inside their intervals |
| C3 | The total's size coefficient (M8), with its recovery | B0 | Opus 5.5 | the diff; $\theta$ recovered on a simulated example |
| C4 | The total's hierarchical level: the group column and the id-to-index map (M14), the new-neighborhood mean (M15); its recovery case | B0 | Opus 5.5 | the diff; the id column is not in the design matrix; the rule's test |
| C5 | The total's fixed-effects level (M11, M17); its recovery case | B0 | Opus 5.5 | the diff; a new neighborhood gets the features' prediction |
| C6 | The split, neighborhoods ignored; its recovery case | B0 | Opus 5.5 | the code beside §3's equation; rows sum to 1 |
| C7 | The split's two neighborhood levels; their recovery cases | B0 | Opus 5.5 | rows sum to 1 at each level; a new neighborhood gets the no-neighborhood shares |
| C8 | The two halves together: the product (or A2's joint model) and the draws of counts, with M15's interval rule | B0 | Opus 5.5 | cohort draws sum to the total's; a new neighborhood's interval is wider |
| C9 | The draws from the priors (M18) | B0 | Opus 5.5 | the code; draws change with the prior, not with the counts |
| C10 | The Bayesian measures in `scoring.py` (M26) | B0 | Opus 5.5 | each measure on a hand-computed example |
| C11 | Independent review of the package (correctness, simplicity, readability); the slow recovery cases run once; PR 1's text | Fable 5.2 | Fable 5.2 | the findings, each reproduced; 6 recovery cases pass; the PR |
| D1 | The notebook: data, Model 3's table, the prior check | Fable 5.2 | Opus 5.5 | the notebook opens; the prior figure |
| D2 | The variations' fits, diagnostics, comparison table, MLflow logging | Fable 5.2 | Opus 5.5 | a run on 2 variations with tiny settings |
| D3 | The run (the user clicks); the stops on results: features (M25), M10's list | Fable 5.2 | user clicks; Opus 5.5 | the comparison table; the dialogs |
| D4 | The Bayesian measures, the posterior predictive figure, the sensitivity refit (M19) | Opus 5.5 | Opus 5.5 | coverage near 95% or explained |
| E1 | The time and memory of SHAP and permutation importance for Model 3 (M30; 2^11 × 50 rows × 2,000 draws is 1.6 GB per call unless chunked) | Fable 5.2 | Opus 5.5 | the timings; the dialog |
| E2 | Model 3 in 04: the refit check (M29), the shared views, `check_store.py` counts | Opus 5.5 | Opus 5.5 | 04 rebuilds Model 3 bit for bit |
| E3 | The test look (the user clicks, once) | no design needed | user clicks; Sonnet 5.5 | `check_store.py` 0 failures |
| F1 | The model's document and the guides | Opus 5.5 | Opus 5.5 | equations equal §3's |
| F2 | The summary's sections; links | Fable 5.2 | Opus 5.5; Sonnet 5.5 for links | each number cites its table |
| F3 | Independent review of the notebooks and documents; PR 2's text | Fable 5.2 | Fable 5.2 | the findings; the PR |

At each stop the session prints: what was done, the code it wrote with a short explanation (Part
C), the commit message in a code block, the next sub-task's prompt in one code block with its
model, and at a PR the title, body, squash text, branch deletion and the next branch's commands.

### Session prompts

Opening (every session; joined with the sub-task text into one block):

```
Read docs/MODEL3_PLAN.md (§1 decisions, §3 the model, §5 sub-tasks, §6 record) and the files your
sub-task names. First: find src tests notebooks configs checks docs .mlflow-check/model3 -type f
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

## 7. Where the plan stands

Approved on 2026-12-12. Z1 is done: notebook 04 and its characterization test changed, nothing
under `src/`. A1 is done: the prior table in §3 is confirmed. A2 is done: the separate fits for all the tuning,
both ways implemented (M35). A3 is done: chains in parallel with joblib (M36), LightGBM imported before torch in `src/` with a test (M37). Next: B0. Open by design, each with its stop: the code design (B0), the feature shortlist and M10's list (D3), the
importance views (E1).
