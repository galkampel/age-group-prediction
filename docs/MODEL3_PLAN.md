# Model 3 plan: a Bayesian NB2 total × Dirichlet-multinomial split

**Draft, in rounds with the user (started 2026-12-11).** Branch `feat/bayesian-dm-model`, from
`main`. The planning session changes nothing under `src/`, `tests/` or `notebooks/`; its probes are
git-ignored scripts in `.mlflow-check/model3/`. Not approved yet: §1 fills one round at a time, §3
says where the planning stands, and the parts and sub-tasks are written once the rounds are done.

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

## 3. Where the planning stands (handoff)

Done on 2026-12-11: the read-only review (§0), decisions M1–M4, both probes (§2). Nothing is
committed; `docs/MODEL3_PLAN.md` is the only tracked-side change, and it is untracked.

Next: the decision rounds, one topic each, each recorded in §1 as it is answered.

1. Structure and extensions: the ladder of steps (M3), from §2.3's first row.
2. The neighborhood id's route into the model (a `groups` argument, a column of X, or another way).
3. Priors and prior predictive checks.
4. Inference and diagnostics.
5. Tuning and variant selection.
6. Features.
7. Metrics and selection.
8. MLflow and notebooks 03 and 04.
9. Tests (contract, recovery on simulated data).
10. The old stack.

Then: the parts, the sub-task table (who plans and who implements each, M4), the session prompts,
an independent Fable 5.2 review of the whole plan, and the user's approval. Implementation starts
only after that.
