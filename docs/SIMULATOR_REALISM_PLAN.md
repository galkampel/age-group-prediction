# Simulator realism: the plan

> **Status (2026-11-24):** step 1 complete and merged (PR #29). The record is §10.

The simulator's neighborhood model is stylized: household size ignores SES, daycares ignore
demand, school status is independent of everything, and the levels (household size 2.6, median
age 37) are European rather than Israeli. The project summary (`docs/PROJECT_SUMMARY.md`, branch
`docs/project-summary`, paused under its decision P12) will describe a realistic simulator
instead. This plan revises the simulator **step by step, one PR per step, neighborhoods first**.

> **Step 2 (2026-11-24):** buildings and the room mix, planned in §11 on
> `feat/realistic-buildings`; decisions R11–R17. B0–B3 committed (the intercept is −0.88, not
> −0.95); B4 done (the review and the PR description). **Complete and merged (PR #30).** The
> record is 11.9.

> **Step 3 (2026-11-24):** children per apartment and the building-size scales, planned in §12
> on `feat/realistic-children`; decisions R18–R24. C0–C4 committed (the intercept stays −0.89);
> C5 done (the review and the PR description). **Complete and merged (PR #31, `3ab0360`)**, and
> `main` is merged into `docs/project-summary`. The record is 12.10.

> **Step 4 (2026-11-25):** the cohort split, planned in §13 on `feat/realistic-cohorts`;
> decisions R25–R30. K0–K3 committed (the reference shares kept by 13.3's rule). **Complete and
> merged (PR #32, `81c8cc5`)**, and `main` is merged into `docs/project-summary`. Next: the
> summary's S1c.4. The record is 13.10.

> **Step 5 (2026-11-29):** the household-size reference becomes the mean, 3.18, planned in §14 on
> `feat/realistic-reference`; decisions R31–R35. Ordered by `docs/NEXT_PHASE_PLAN.md` (A0.2, T2).
> 5.0–5.4 done. **Complete and merged (PR #34, `575ba0e`)**; `main` merged into
> `docs/project-summary` (`a74682c`). The record is 14.10.

> **Step 6 (2026-11-29):** the observed building column `project_type` (urban renewal or new
> area), the tower odds on SES and project type, and the room mix without its Dirichlet layer,
> and one `OneHot` over the categoricals on the modeling side, planned in §15 on
> `feat/realistic-project-type`; decisions R36–R43. Ordered by `docs/NEXT_PHASE_PLAN.md` (A0.2,
> T1 and T3). 6.0–6.4 done. **Complete and merged (PR #35, `2ebd412`).** The record is 15.10.

> **Step 7 (2026-11-30):** the project type's direct effects on the children count and the cohort
> split (a new area: more and younger children), and smaller hidden effects (the features explain
> 83% of a building's total, from 72%), planned in §16 on `feat/realistic-children-noise`;
> decisions R44–R49. Ordered by `docs/NEXT_PHASE_PLAN.md` (A0.2, T1 and T4). 7.0–7.3 done. Added in 7.3b–7.3c: urban
> renewal is likelier where a school exists, planned in §17 (R50, R51); 7.3d–7.4 done, next the PR. The
> records are 16.10 and 17.9.

## 1. Decisions

| # | Decision |
|---|---|
| R1 | Goal: data close to real behaviour, **calibrated to Israel** at the level of urban neighborhoods (statistical areas). SES is a **national** standardized index: 0 is the national average, units of SD. |
| R2 | Step by step: **step 1 = neighborhoods** (this plan, in detail). Steps 2–4 (buildings and room mix; children per apartment; the cohort split) are outlined in §7 and each gets its own Fable design consult and plan section before it starts. |
| R3 | Draw order: **demographics first, facilities last** (demand drives supply): SES → median age → household size → daycares → school status. |
| R4 | School status depends on the demographics, kept minimal: two slopes on two drivers. |
| R5 | Daycares follow demand (household size, young age) and purchasing power (SES). The direct age term is in (Fable's final answer, 2026-11-24). |
| R6 | In step 1, downstream values change only where the new neighborhoods would make the existing model inconsistent: the feature references and scale, the children intercept, the SES² coefficient (§3). Everything else downstream waits for its step. |
| R7 | The SES² term of the children count goes to **0**. The U-shape now comes through household size, and keeping 0.05 would double count it. |
| R8 | The reference neighborhood of the outcome model equals the neighborhood baselines. A cross-section config check enforces it. |
| R9 | One PR per step, from `main`: step 1 on `feat/realistic-neighborhoods`. The runs (notebooks 03 and 04, the MLflow store) are redone only after the documentation is written (summary P12). |
| R10 | The real-world targets come from memory (Fable's), not from a lookup; each carries a confidence. The tests assert shapes and signs, not exact numbers. |
| R11 | Step 2, building size: the typical size stays about 40 apartments (user, 2026-11-24), so the targets keep their scale. It reads as newer, larger residential buildings, not the whole national stock. |
| R12 | Step 2: two building types (user). A **texture** building keeps the neighborhood's texture (6–10 floors); a **tower** is higher. The type is hidden in step 2: it shapes `n_apartments` and the room mix and is not a dataset column. It becomes a column only if step 3's analysis finds that the type should affect the children directly. **Step 6 (R36):** the type stays hidden; the project type is a separate, observed column. |
| R13 | Step 2: the chance of a tower rises with SES, with an older median age and with a planned school (user's suggestion, adjusted). The daycares are left out: they follow the population and mostly repeat SES. **Step 6 (R38) replaces this:** the chance rises with SES and is lower in urban renewal; median age and the planned school act only through the project type. |
| R14 | Step 2: a hidden neighborhood effect on the tower log-odds, so towers cluster within neighborhoods, and a hidden neighborhood texture in the size, so buildings of one neighborhood are alike. **Step 6 (R37):** a third hidden neighborhood value, the plan, clusters the project type. |
| R15 | Step 2: larger buildings hold smaller apartments (user): the room tilt gets a term in the building's own size. |
| R16 | Step 2, room mix: apartment size rises with SES and depends only weakly on household size, so large poor households are crowded. The room categories stay 3–6 (no new dataset column), with a lower 6-room share (user). |
| R17 | Step 2 changes downstream only the children intercept (R6). The fall of the children count in large-household neighborhoods is left to step 3 (user). |
| R18 | Step 3: the children model stays at the apartment level (user). Scope: the household-size relation, one interaction, a cap, the intercept. Not in the step: the zero share and family size (no two-part draw), the hidden effects' SDs, the main room effects, the daycare, school-status and median-age terms, $\phi$. **Step 7 (R44, R47) reopens two of these:** the hidden effects' SDs shrink and the count gets a building-level term, the project type. |
| R19 | Step 3: expected children are **proportional to household size minus 1.7**, the household size of an area without children aged 3–18. The exponent stays 1. |
| R20 | Step 3: the top target is revised. Children aged 3–18 per household equal household size times the population share aged 3–18, which gives about 2.0–2.4 at household size 5.0 (Haredi areas 2.4–2.6, Arab towns 1.7–1.9) and a slope of 0.6–0.7 per person, not 2.5–2.7 and 0.8–0.9 (medium). |
| R21 | Step 3: the model keeps one interaction (user: at least one, it may be non-linear). **Crowding:** rooms × the log household-size term, with a negative sign: where households are large, small apartments also hold many children. |
| R22 | Step 3: the count is capped at **10** by clipping the draw (user). |
| R23 | Step 3: the building-size log SDs become **0.25** (neighborhood texture) and **0.15** (the building's own), from 0.20 and 0.22 (user). |
| R24 | Step 3: the intercept is calibrated on the average of 31 seeds, not on seed 42 alone (B2's lesson). |
| R25 | Step 4 (user): the cohort split need not be exact; relations are added where they make it more realistic, without overcomplicating. The score keeps five terms: rooms, daycares, median age, household size, a planned school. |
| R26 | Step 4: the population's split is about **27 / 38 / 35%** kindergarten / elementary / high school. The reference shares are solved so that the realized shares land there (0.225 / 0.385 / 0.390); they are the probabilities of the reference apartment, not the population's. **Step 7 (R48):** the target stands; the shares are 0.186 / 0.371 / 0.443. |
| R27 | Step 4: one new relation: **a planned school shifts the split toward kindergarten** (−0.25 on the score; user, after the consult). It marks a new, growing neighborhood. |
| R28 | Step 4: the rooms × age bonus is removed (negligible), with its config field and the two positive-part helpers, which nothing else uses. |
| R29 | Step 4: the household-size coefficient becomes **+0.05** (from +0.15) and the room coefficient **+0.20** (from +0.30) (user, after the consult). |
| R30 | Step 4: unchanged: the building effect's SD (0.20), the daycare term (−0.20), the median-age term (+0.25) and the two slopes (−1.0, 1.1). No building-size term and no existing-school term (the consult found no clear case for either). **Step 7 (R46, R47):** the building effect's SD becomes 0.15 and the score gets a project-type term; still no building-size term. |
| R31 | Step 5 (user, A0.2): the household-size reference is the **population mean, 3.18**, not the household size of the SES-0 neighborhood (3.0). The reference neighborhood is now the average one in both demographics: median age 31, household size 3.18. |
| R32 | Step 5: the generator centres the squared SES term on its mean: $H = 3.18 - 0.06\,(M - 31) - 0.20\,S + 0.18\,(S^2 - 1) + \varepsilon$. The 1 is `ses_mean`² + `ses_sd`² from the config (no new field), and the code computes the SES-0 level first (baseline − 0.18 × that), then today's terms, so household size is unchanged to the last bit. The baseline equals the reference (R8 holds) and is the mean while `ses_mean` is 0; the SES-0, age-31 neighborhood keeps 3.00, and that level moves if `ses_sd` is changed. |
| R33 | Step 5 is a move of the reference, not a model change: every constant stated "at the reference" is re-solved so that the model is the same, then **rounded to its field's precision** (user, 2026-11-29). Slopes, scales and the childless size 1.7 do not change. |
| R34 | Step 5: 5.1 first proves that the exact re-solve reproduces `main`'s data bit for bit; only then does the config take the rounded values. The identity is the check that no use of 3.0 was missed. |
| R35 | Step 5, the rounded values (user, 2026-11-29): intercept −0.74, room effects 0.43 / 0.76 / 0.89, daycare intercept 1.07, school shares 0.585 / 0.185 / 0.230, cohort reference shares 0.222 / 0.384 / 0.394. The room base shares stay 0.30 / 0.41 / 0.24 / 0.05, their re-solved values at two decimals. They stand if the rounded model stays within 0.5% (mean) and 0.5 points (split) of the exact one on the same populations and the 31-seed mean stays in 0.865–0.885 (R24); on a failure the step stops, with no automatic re-centring. **Step 7 (R48)** replaces the intercept and the cohort shares; the count anchor test is re-stated (16.3). |
| R36 | Step 6 (user, A0.2): one new **observed building column, `project_type`**, with the values `urban_renewal` and `new_area`. It is drawn per building. In step 6 it has no term in the children count or the cohort split; those effects are step 7's (renewal: fewer, older children; a new area: young families). |
| R37 | Step 6 (user, 2026-11-29): $P(\text{urban renewal}) = \mathrm{logistic}(1.8 + 1.0\,\tilde M - 2.0\,\mathbb 1\lbrace\text{planned school}\rbrace + p_j)$, with a hidden neighborhood plan $p_j \sim \mathcal N(0, 3.0^2)$ and **no SES term**. Most new buildings are urban renewal (65%). Renewal sits in older neighborhoods (a mild slope); a planned school marks a new area. Renewal in low-SES areas is not modelled: it needs a direct SES term, and the age slope alone gives a small positive relation (+0.07). **Step 7 (R50)** adds an existing-school term and moves the intercept. |
| R38 | Step 6 (user, 2026-11-29; replaces R13's terms): $P(\text{tower}) = \mathrm{logistic}(-1.6 + 0.7\,S - 1.0\,\mathbb 1\lbrace\text{urban renewal}\rbrace + r_j)$, $r_j \sim \mathcal N(0, 1.0^2)$ as before. The median-age and planned-school terms are removed: both stood in for what the project type now states. Renewal keeps the texture; a new area has more towers. The tower share stays about 15%. |
| R39 | Step 6 (user, A0.2 T3): the room mix's **Dirichlet layer is removed**. The room counts are one multinomial draw around the expected shares. The layer was measured and is not essential (15.2). |
| R40 | Step 6 (user, 2026-11-29): the children intercept stays **−0.74**. 6.2 measures the level and the paired difference against step 5 and records them; step 7 changes the children model and re-centres (R24). R35 and step 5's anchor tests stand. **Done in step 7 (R48).** |
| R41 | Step 6 (user, 2026-11-29): the column is declared on the modeling side in this step (notebooks 01–04, their pin tests, the feature docs), as its own sub-task. The old `ModelingSchema` stack, which only tests use, is not extended: it ignores the column. |
| R42 | Step 6: the project type has no term in the room mix and none in the building's size; it acts on size only through the tower odds. A direct room-mix term is a lead (15.7). |
| R43 | Step 6 (user, 2026-11-30, 6.3c): **one `OneHot` over every categorical column.** `categories` maps each column to its declared levels, the first being the reference; `drop="first"` drops it (the GLMs and the logistic model), `drop=None` keeps every level (the trees: they need no reference). A one-hot plan is applied to exactly the mapping's columns, in its order, checked at fit. `reference_category` and `unknown_policy` go: an unknown level always raises. Supersedes 6.3b's second plan; the old `FeatureSpec` stack keeps its own category spec. |
| R44 | Step 7 (user, A0.2 and 2026-11-30): the project type enters **both outcome stages as a main effect on one dummy, $\mathbb 1\lbrace\text{new area}\rbrace$**. The reference apartment sits in an urban-renewal building, the majority type and the models' one-hot reference. No interaction. |
| R45 | Step 7 (user, 2026-11-30): the children count gets **+0.20** on the log mean for a new area: an urban-renewal apartment holds 18% fewer children at the same features. |
| R46 | Step 7 (user, 2026-11-30): the cohort score gets **−0.30** for a new area: its children are younger. |
| R47 | Step 7 (user, 2026-11-30): the hidden effects shrink by about 0.7: the count's building effect **0.18** and neighborhood effect **0.14** (from 0.25 and 0.20), the cohort's building effect **0.15** (from 0.20). $\phi$ stays 3. Target: the features explain 80–85% of the variance of a building's total (measured 82.7%). |
| R48 | Step 7: the intercept is re-centred on 31 seeds (R24), **−0.81**, and the cohort reference shares are re-solved to keep 27 / 38 / 35 (R26), **0.186 / 0.371 / 0.443**. 7.2 checks the code against `s7_level.out` seed by seed and does not re-centre. |
| R49 | Step 7 (user, 2026-11-30): unchanged: the cap, the school terms of both stages (the larger planned-school gap is a lead, 16.7) and every other term. The models get no project-type interaction: the simulator's term is a main effect. |
| R50 | Step 7, added (user, 2026-11-30, 7.3b and 7.3c): **urban renewal is likelier where a school exists.** $P(\text{urban renewal}) = \mathrm{logistic}(1.2 + 1.0\,\tilde M + 1.0\,\mathbb 1\lbrace\text{existing school}\rbrace - 2.0\,\mathbb 1\lbrace\text{planned school}\rbrace + p_j)$. The intercept moves from 1.8 to 1.2 to keep about 65% renewal; no school is the reference level. The age slope, the planned term, the plan's SD and "no SES term" stay (R37). |
| R51 | Step 7, added: **no re-centring** after R50. On 31 seeds the level is 0.8737 and the split 27.0 / 38.0 / 35.1, so the intercept −0.81 and the reference shares stay (R48). 7.3d checks the code against `s7_3c_level.out` seed by seed. |

## 2. Step 1: the neighborhood model

In draw order, per neighborhood $j$. $s$ is SES, $a$ median age, $H$ average household size, $D$
daycares within 500 m.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | SES | $s = \mathrm{clip}(\mathcal N(0, 1^2), -2.5, 2.5)$ (unchanged) | national standardized index |
| 2 | Median age | $a = \mathrm{clip}(31 + 3.5\,s + \mathcal N(0, 4.5^2),\ 16,\ 50)$ | the lowest-SES areas (Haredi, Arab) are very young; high-SES areas are older |
| 3 | Household size | $H = \mathrm{clip}(3.0 - 0.06\,(a - 31) - 0.20\,s + 0.18\,s^2 + \mathcal N(0, 0.30^2),\ 1.8,\ 6.5)$ | falls with age (median age counts the children; old areas are empty nesters); reverse-J in SES |
| 4 | Daycares | $D \sim \mathrm{Poisson}(\exp[1.02 + 0.30\,(H - 3.0) + 0.35\,s - 0.03\,(a - 31)])$ | demand (large households, young areas) and purchasing power (SES) |
| 5 | School status | $P \propto (0.55\,e^{0.8 (H - 3.0)},\ 0.20\,e^{-0.08 (a - 31)},\ 0.25)$ over (existing, planned, none) | existing schools follow child demand; planned schools follow young, growing areas |

- The SES draws stay bit-identical to today for a given seed (same first draw).
- RNG order: the SES normal, the age noise, the household noise, the Poisson, then **one uniform
  per row** for school status (inverse CDF over the row's probabilities; `rng.choice` cannot take
  per-row probabilities).
- The school shares 0.55 / 0.20 / 0.25 are exact at the reference neighborhood ($H = 3.0$,
  $a = 31$), the pattern of `cohort.reference_shares`.
- Through age, the total SES effect on household size is $-0.41\,s + 0.18\,s^2$, minimal near
  $s \approx 1.1$.

### Calibration (Fable, 200,000–400,000 draws)

| Variable | Mean | SD | Range | Clipped | Target (confidence) |
|---|---|---|---|---|---|
| SES | 0.00 | 0.99 | −2.5 to 2.5 | 1.3% | by definition |
| Median age | 31.0 | 5.6 | 16 to 50 | 0.4% | national about 30 (high); Bnei Brak/Rahat about 17–20, Tel Aviv/Haifa about 35–38 (medium) |
| Household size | 3.18 | 0.61 | 1.8 to 6.3 | 0.2% | national 3.1–3.3 (high); SD across areas 0.6–0.8 (low) |
| Daycares | 3.03 | — | 0 up | — | about 3 within 500 m (low); zeros 6.4%, variance/mean 1.24 |
| School status | 57.6 / 18.6 / 23.8% | | | | base shares kept from the current config (low) |

Mean by SES bin:

| SES bin | ≤ −2 | −2…−1.5 | −1.5…−1 | −1…−0.5 | −0.5…0 | 0…0.5 | 0.5…1 | 1…1.5 | 1.5…2 | > 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Median age | 23.1 | 25.0 | 26.7 | 28.5 | 30.1 | 31.8 | 33.5 | 35.3 | 37.0 | 38.9 |
| Household size | 4.88 | 4.23 | 3.77 | 3.40 | 3.12 | 2.92 | 2.80 | 2.77 | 2.83 | 3.01 |

- **Daycares by SES**, in five bins (below −1.5, −1.5…−0.5, −0.5…0.5, 0.5…1.5, above 1.5): 2.76,
  2.68, 2.86, 3.36, 4.42.
- **Daycares by median age**, in six bins from under 24 to over 40: 3.65, 3.23, 3.01, 2.86, 2.77,
  2.66.
- **Household size targets** (medium confidence): about 5–6 in the lowest clusters, about 2.6–2.9
  in clusters 8–9, and a small rise at the top.

Correlations:

| Pair | Value | Target |
|---|---|---|
| SES, median age | +0.61 | +0.6 to +0.75 |
| SES, household size | −0.66 | |
| Median age, household size | −0.74 | −0.7 to −0.8 |
| Daycares, median age | −0.14 | |
| Daycares, SES | +0.21 | |
| Daycares, household size | +0.13 | |
| Daycares, median age, at fixed SES (partial) | −0.34 | |

The targets carry medium confidence.

**At 150 neighborhoods, seed 42** (before the daycare age term):
- SES SD 0.85 (sample luck, the same draws as today).
- Median age 30.7 ± 5.5 (18.3–45.5).
- Household size 3.17 ± 0.60 (1.8–4.57).
- No Haredi-like tail above $H = 4.6$ in this draw.

## 3. Step 1: downstream consistency

| Field | Now | New | Why |
|---|---|---|---|
| `features.household_size_reference` | 2.6 | 3.0 | must equal the reference neighborhood (R8) |
| `features.median_age_reference` | 37.0 | 31.0 | the same |
| `features.household_size_scale` | 0.5 | 0.75 | household-size SD doubled (0.29 → 0.61). At 0.5, neighborhoods with $H > 5$ average 4.96 children per apartment, more than $H - 1$; at 0.75 they average 2.47 (real about 2.65). This also damps the room-mix tilt and the cohort term consistently. |
| `total_children.intercept` | −1.30 | −1.00 | about 0.9 children aged 3–18 per household (about 2.8M children / 3M households, medium) |
| `total_children.ses_quadratic_coef` | 0.05 | 0.0 | R7 |

Full-run results, seed 42, with the earlier daycare formula (no age term):

| Variant | Children per apartment, mean / SD | Zero share | Max | Per building, mean / SD | Kindergarten / elementary / high school |
|---|---|---|---|---|---|
| Today | 0.602 / 0.962 | .609 | 14 | 24.2 / 15.1 | .390 / .331 / .279 |
| New neighborhoods, the five values | 0.872 / 1.279 | .515 | 37 | 35.1 / 23.4 | .375 / .336 / .289 |

Seeds 7 and 11 give 0.85–0.86 per apartment and 34.2–34.5 per building. **N2 re-verifies these
with the final daycare formula.** If the mean per apartment leaves 0.85–0.90, N2 recalibrates only
the intercept and records it.

## 4. Step 1: the config schema (`neighborhood` section)

```yaml
neighborhood:
  ses_mean: 0.0
  ses_sd: 1.0
  ses_min: -2.5
  ses_max: 2.5
  median_age_baseline: 31.0                # at SES 0 (replaces median_age_mean)
  median_age_ses_slope: 3.5                # years per SES SD (new)
  median_age_noise_sd: 4.5                 # replaces median_age_sd
  median_age_min: 16.0
  median_age_max: 50.0
  household_size_baseline: 3.0             # at SES 0 and the baseline age
  household_size_age_slope: -0.06          # persons per year
  household_size_ses_slope: -0.20          # new
  household_size_ses_quadratic_coef: 0.18  # new
  household_size_noise_sd: 0.30
  household_size_min: 1.8
  household_size_max: 6.5
  daycare_log_intercept: 1.02
  daycare_household_size_coef: 0.30        # demand, per person (new)
  daycare_ses_coef: 0.35                   # purchasing power
  daycare_age_coef: -0.03                  # young areas, per year (kept)
  school_status_reference_shares:          # replaces school_status_probs
    existing: 0.55
    planned: 0.20
    none: 0.25
  school_existing_household_size_coef: 0.8 # log-odds vs none, per person (new)
  school_planned_age_coef: -0.08           # log-odds vs none, per year (new)
```

- **Removed:** `median_age_mean`, `median_age_sd`, `school_status_probs`.
- **Centering:** household size, daycares and school status all center age at
  `median_age_baseline`, and household size at `household_size_baseline`.
- **Validation kept:**
  - the min ≤ max checks;
  - the noise SDs above 0;
  - the reference shares as an exact-key probability map.
- **Validation added:**
  - every reference share above 0 (its log is taken);
  - each baseline inside its bounds;
  - `household_size_min` above 1;
  - a cross-section check in `Config` that `features.household_size_reference` equals
    `neighborhood.household_size_baseline`, and `features.median_age_reference` equals
    `neighborhood.median_age_baseline` (R8).
- **No sign constraints** on the coefficients; the signs belong to the statistical tests.

## 5. Step 1: the tests

**New statistical tests.** These run on a large draw (e.g. 20,000 neighborhoods, a fixed seed)
and assert shapes and signs only:
- **SES:** mean about 0, SD about 1.
- **Median age:** correlation with SES above 0.4; the bottom SES decile's mean at least 8 years
  below the top decile's.
- **Household size:**
  - OLS on age, SES and SES² gives a negative age coefficient;
  - the bin means follow the reverse-J: the lowest SES bin is above the middle, the middle is
    above the minimum bin, and the top bin is above the minimum bin;
  - the overall mean is in 3.0–3.4.
- **Daycares:**
  - non-negative integers;
  - a Poisson regression on household size, SES and age gives positive, positive, negative
    coefficients;
  - the top SES quintile's mean is above the bottom quintile's;
  - the zero share is in 2–15%.
- **School status:**
  - labels exactly the three values;
  - P(existing) rises across household-size terciles;
  - P(planned) falls across age terciles;
  - the shares are near the reference shares in a window around $H = 3.0$, $a = 31$.
- **Bounds and reproducibility:** all values within bounds; the clipped share under 2% per
  variable; the same seed gives the same frame.
- **Consistency invariant** (full run): in at least 95% of neighborhoods, mean children per
  apartment is at most $H - 1.5$.
  - **Added in N4:** on a 1000-neighborhood run, at least 80% of the neighborhoods with
    $H > 4.5$ satisfy the same rule. The 95% rule alone barely detects a household-size scale
    that is too small (§10, N2 and N4).

**Config tests:**
- a removed field is rejected (`extra="forbid"`);
- a zero reference share is rejected;
- a baseline outside its bounds is rejected;
- the reference-equality check fires.

**Existing tests to update:**
- `tests/unit/test_neighborhood.py`, `tests/unit/test_config.py` and `tests/unit/helpers.py`
  (the removed fields).
- `tests/unit/test_pipeline.py` and `tests/unit/test_rng_convention.py`, if they pin the draw
  order or counts.
- `tests/validation/helpers.py` pins mean children 0.40–0.61 and zero share 0.60–0.75. These
  become about 0.75–1.00 and 0.45–0.60.
- `tests/characterization/fixtures/` (e.g. `eda_jupyter_baseline.json`) and the notebook
  characterization tests pin today's outputs. They are regenerated in N3, after the values are
  final.

## 6. Step 1: effects on the benchmark

- **Collinearity:**
  - VIFs across three seeds: SES 1.9–2.5, household size 2.4–3.4, median age 2.4–2.8, daycares
    about 1.1, school dummies 1.3–1.6 (today all are at most 1.6).
  - This is moderate and realistic.
  - Importance (permutation, SHAP) will be shared among SES, age and household size.
  - The coefficient-recovery tolerances for household size and age loosen.
- **Model families:** linear and tree models were not separated before and will not be after. In
  an untuned check, a Poisson GLM beat Poisson boosting in every run. The GLM's D² for the building
  total rises from about 0.3 to about 0.45; the hidden effects still leave more than half
  unexplained.
- **Targets:** building totals are more spread out (SD 23 against 15, maximum about 260), so a few
  large-household neighborhoods weigh more in the metrics.
- **School status** is now weakly informative of household size and age, so its coefficients
  (0.10, 0.04) are partly confounded.

## 7. Later steps (outlined; each gets a Fable consult and its own plan section)

Steps 2–4 are candidates, not commitments. The project summary's sessions analyze each component
with the user before its part of section 2 is written, and the user decides whether it gets a
step (`docs/PROJECT_SUMMARY_PLAN.md`, decision P13). The known issues below are that analysis's
leads.

| Step | Component | Known issues (from Fable's step-1 run) |
|---|---|---|
| 2 | Buildings and room mix | Large-household, low-SES areas get larger apartments (mean rooms 4.39 against 4.04); in Israel they are crowded. Building size may depend on the area. |
| 3 | Children per apartment (**planned in §12**) | The NB tail: a maximum of 37 children in one apartment (needs a cap or a larger $\phi$). Zero share 0.52 against about 0.60 real. Too flat at small households (0.45 children at $H = 2.2$; real about 0.1–0.3). |
| 4 | The cohort split (**planned in §13**) | Reference shares 0.40/0.35/0.25 against a real 27/38/35% for ages 3–6/7–12/13–18. The household-size coefficient (+0.15) cancels the median-age term in large-household areas, so the split is flat over household size; Israel has a mild tilt to the young there. A planned school has no effect on the split. |
| 5 | The household-size reference (**planned in §14**) | The reference 3.0 is the SES-0 neighborhood's household size, not the mean (3.18); decided in `docs/NEXT_PHASE_PLAN.md` A0.2 (T2). |
| 6–7 | More realism steps, then the reruns | Ordered by `docs/NEXT_PHASE_PLAN.md` (2026-11-28): four topics are analyzed and decided together (exogenous drivers, household size, room mix, apartments); the decided changes are steps 5–7 (the reference; project type and the room mix; children and noise), planned here as §14–§16 (**step 7 planned in §16**). The reruns of notebooks 03 and 04 on a fresh MLflow store follow the last step (R9, summary P15), then the failure analysis that replaces the summary's S5a onward. |

## 8. Step 1 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| N0 | The branch `feat/realistic-neighborhoods` from `main`; this document committed | user | no | |
| N1 | The config schema and validation (§4) and the new neighborhood draws (§2), with their unit and statistical tests (§5) | Opus 5.5 | yes | 2026-11-24 |
| N2 | The downstream values (§3), the cross-section check, the validation-helper ranges, the consistency invariant; a full run confirming §3's targets with the final daycare formula | Opus 5.5 | yes | 2026-11-24 |
| N3 | Regenerate the characterization fixtures; the full test suite; update the docs that name the old fields (grep for every removed and renamed field) | Sonnet 5.5 | no | 2026-11-24 |
| N4 | An independent review of the whole step against this plan, then the PR description | Fable 5.2 | is the review | 2026-11-24 |

### N0. Setup (the user)
1. On `docs/project-summary`, commit the summary's changes (not this document).
2. `git switch -c feat/realistic-neighborhoods main`. This document is untracked, so it comes
   along.
3. Commit it: `docs(simulator): the plan for a realistic, Israel-calibrated simulator`.

### N1. Config and the neighborhood draws (Opus 5.5, review)
Done when:
- [x] The `neighborhood` section and its settings class follow §4, with the validation rules.
- [x] The neighborhood component draws §2 in its order, with the school status from one uniform
      per row.
- [x] The unit tests (config, neighborhood) and the statistical tests of §5 pass; the other
      neighborhood-dependent unit tests are updated.
- [x] A check script prints the marginals, the SES-bin means and the correlations on a large
      draw, next to §2's numbers.
- [x] Review findings reproduced and fixed.

### N2. Downstream consistency (Opus 5.5, review)
Done when:
- [x] The five values of §3 are in the config, and the cross-section check is in `Config`.
- [x] A full run (150 neighborhoods, rate 9, seeds 42, 7, 11) prints children per apartment and
      per building, the zero share, the max and the cohort shares, next to §3's table. The
      intercept is recalibrated only if the mean leaves 0.85–0.90.
- [x] The validation helpers' ranges are updated, and the consistency invariant is a test.
- [x] Review findings reproduced and fixed.

### N3. Fixtures, the suite, the docs (Sonnet 5.5)
Done when:
- [x] The characterization fixtures are regenerated, and the diff of each is explained in §10.
- [x] The full test suite passes (output shown).
- [x] Every doc naming a removed or renamed field is updated. Historical plans and records under
      `docs/archive/` stay as they are.

### N4. Review and the PR (Fable 5.2)
Done when:
- [x] The step is reviewed against §1–§5 as a new reader; each finding is reproduced, then fixed.
- [x] The PR description is printed in the chat.

## 9. Session prompts

**The opening:**

```text
We are making the simulator realistic, step 1 (neighborhoods), on branch
feat/realistic-neighborhoods. Read docs/SIMULATOR_REALISM_PLAN.md first: §1 decisions, §2 the
model, §3 downstream, §4 the config, §5 the tests, §8 your sub-task, §10 the record. Rules: do
only this sub-task; the plan's values are decided (do not re-derive them; if one fails a check,
stop and show the evidence); scripts and their outputs go in .mlflow-check/realism/ (git-ignored)
and run with ~/.venvs/age-group-prediction/bin/python; static checks (ruff, mypy with
--cache-dir in that folder) before the tests; run each check once; do not commit. At the stop:
show the diff and the test output, tick the sub-task's "done when" boxes and add its entry to
§10, write the commit message in a text block (no Co-Authored-By line), and print the next
sub-task's prompt (this opening, a blank line, its text) in one code block, naming the model to
select.
```

| Sub-task | Text after the opening |
|---|---|
| N1 | `Implement N1: the neighborhood config schema and validation (§4) and the new neighborhood draws (§2), with their unit and statistical tests (§5) and a check script against §2's numbers. Run an independent review subagent before the stop.` |
| N2 | `Implement N2: the downstream consistency values (§3), the cross-section check, the validation-helper ranges and the consistency invariant, with a full run against §3's table. Run an independent review subagent before the stop.` |
| N3 | `Implement N3: regenerate the characterization fixtures, run the full test suite, and update the docs that name the removed or renamed fields.` |
| N4 | `Implement N4: review the whole step against the plan as a new reader; reproduce each finding before fixing it; then write the PR description.` |

## 10. Record

### Planning (2026-11-24)
- The user's review of the summary's section 2 questioned the neighborhood model. That led to
  this plan (summary decision P12).
- **First Fable consult:**
  - the age slope of household size is right in sign: the median age counts the children;
  - household size should follow a reverse-J in SES;
  - the daycares already had age and SES, but no demand;
  - demographics come before facilities;
  - the daycare and school terms are small against the hidden effects.
- **Second Fable consult:** the Israel-calibrated design of §2–§6.
- **Follow-up on daycares:** Fable recommended adding the direct age term, which needed SES 0.35
  and intercept 1.02 to keep the SES profile. The user had left this choice to Fable, so it was
  taken.
- The user chose:
  - Israel, national;
  - step by step, neighborhoods first;
  - a separate PR from `main`;
  - school status dependent, kept simple;
  - the runs after the documentation.

### N1 (2026-11-24, Opus 5.5; review Fable 5.2)
- **Config:** `NeighborhoodSettings` and `configs/simulation.yml` follow §4.
  - Removed: `median_age_mean`, `median_age_sd`, `school_status_probs`. `extra="forbid"`
    rejects each one.
  - Added rules:
    - each reference share must be above 0;
    - both baselines must be inside their bounds;
    - `household_size_min` must be above 1.
  - **The R8 cross-section check is left to N2**, as §8 places it. With today's `features`
    references (2.6, 37) it would fail until N2 sets them to 3.0 and 31.
- **Draws** (`NeighborhoodSimulator`): §2 in its RNG order.
  - The order is SES, age noise, household noise, the Poisson, then one uniform per row.
  - School status inverts the uniform through the row's cumulative probabilities, using only the
    first two edges, so a rounding error at 1.0 cannot index past the labels.
  - SES is bit-identical to the previous model.
- **Check script:** `.mlflow-check/realism/n1_neighborhood_check.py`, 400,000 draws, seed 2026.
  - Every §2 number matches to rounding: the marginals, clipped shares, daycare zeros and
    dispersion, school shares, the SES-bin means, the daycare bins and all seven correlations.
  - The 150-neighborhood, seed-42 summary matches too. The one exception is the median-age SD,
    which is 5.547: 5.5 rounded, where §2 has 5.6. The mean and range are identical, so this is
    rounding, not a different draw.
- **Tests:**
  - Unit:
    - an oracle test rebuilds every column in the documented RNG order;
    - SES is pinned to the previous model's values;
    - a reference-neighborhood test checks the exact shares and the rate at H = 3.0, a = 31;
    - config tests cover the removed fields, a zero share, baselines out of bounds on both
      sides, and `household_size_min` = 1.
  - `tests/validation/test_neighborhood_statistics.py` holds §5's statistical tests (20,000
    rows, a fixed seed).
  - Result: `tests/unit` plus the new file give 1397 passed, 1 skipped, 1 xfailed.
- **Expected failures until N2/N3:**
  - `tests/validation/test_calibration.py`: mean children 1.03 and zero share 0.50, against the
    old ranges.
  - The characterization and notebook tests that pin today's row counts and hashes.
- **Fable review:** no bugs, no spec deviations.
  - Fixed:
    - the SES test now pins literal values from HEAD;
    - the lower bound of each baseline is now tested;
    - the household-minimum test matches its message;
    - an over-long line is wrapped;
    - a needless `size=` change is reverted.
  - Kept:
    - **P(planned) across the age terciles:** the margin is the thinnest in the file, but no
      seed failed in 300.
    - **A NaN `household_size_min`** is reported under the baseline's name. This comes from the
      existing min/max check.
    - **`ses_mean` is not bounds-checked:** §4 names only the baselines.
    - **Pre-existing lint and mypy findings** on lines this change did not touch are left as they
      are.

### N2 (2026-11-24, Opus 5.5; review Fable 5.2)
- **Config:** §3's five values are in `configs/simulation.yml`:
  - `features.household_size_reference` 3.0, `features.median_age_reference` 31.0;
  - `features.household_size_scale` 0.75;
  - `total_children.intercept` −1.00;
  - `total_children.ses_quadratic_coef` 0.0.
- **R8 check:** `Config.validate_cross_section_contracts` now requires each `features` reference
  to equal its `neighborhood` baseline. Either side changed alone raises
  `features.<x>_reference must equal neighborhood.<x>_baseline`.
- **Full run** (`.mlflow-check/realism/n2_full_run_check.py`; 150 neighborhoods, rate 9, the
  final daycare formula):

  | Run | Per apartment, mean / SD | Zero share | Max | Per building, mean / SD | Kindergarten / elementary / high school | Invariant share |
  |---|---|---|---|---|---|---|
  | §3, seed 42 | 0.872 / 1.279 | .515 | 37 | 35.1 / 23.4 | .375 / .336 / .289 | |
  | seed 42 | 0.888 / 1.282 | .509 | 16 | 35.6 / 23.3 | .373 / .339 / .288 | 0.987 |
  | seed 7 | 0.871 / 1.261 | .512 | 19 | 34.9 / 22.3 | .371 / .336 / .293 | 1.000 |
  | seed 11 | 0.842 / 1.203 | .516 | 19 | 33.9 / 21.4 | .371 / .338 / .291 | 0.993 |

  - Seed 42's mean is inside 0.85–0.90 (0.012 from the top), so **the intercept is not
    recalibrated**.
  - Seed 11 (0.842) is just below §3's 0.85–0.86. The rule looks at seed 42 only.
  - The maximum is 16–19, where §3 had 37. That was one extreme draw, made with the earlier
    daycare formula.
- **Canonical config** (60 neighborhoods, rate 3, seed 42):
  - mean children 0.829 and zero share 0.520, inside the new ranges;
  - oracle recovery's maximum error is 0.084 against the tolerance of 0.20.
- **Validation helpers:** mean children 0.75–1.00 and zero share 0.45–0.60 (§5); the recovery
  tolerance stays at 0.20.
- **Tests:**
  - `test_calibration.py` gains the consistency invariant, on the benchmark's setup at seed 42.
  - `test_config.py` covers R8 from either side, plus the accepted case where both sides move
    together.
  - Two unit frames sat at the old reference point and are moved to H 3.0 and age 31:
    - the `test_design.py` reference row;
    - the room-effect test in `test_total_children_stage.py`. There the rooms × household
      interaction made its differences non-zero; the first test run caught it.
  - Result:
    - `tests/unit` plus the non-slow `tests/validation`: 1404 passed, 1 failed (that room-effect
      frame), 1 skipped, 1 xfailed;
    - after the fix, that file plus `test_recovery.py` (slow): 8 passed;
    - after the review, the three touched files: 39 passed.
- **Fable review:** no bugs, no spec deviations.
  - Fixed:
    - the R8 accepted case is now tested;
    - the positive-quadrant test's ages are widened (30 → 25), since it passed by one year
      against the new reference;
    - the invariant's docstring no longer overclaims.
  - **Open for N4 or the user: the invariant is weak.**
    - At the old scale of 0.5, seed 42 fails by one neighborhood (0.947), and 7 of 9 seeds pass.
    - Seed 42 has no H > 5 neighborhood.
    - It implements §5's 95% rule literally and catches gross errors (intercept −0.5 gives 0.760;
      scale 0.3 gives 0.847). A stronger test would change §5.
  - Recorded:
    - over 31 seeds of the canonical config, the mean spans 0.757–1.023 (seed 24 lies outside
      0.75–1.00); the `calibration` marker already calls it seed-sensitive;
    - the zero share spans 0.481–0.550;
    - recovery error spans 0.041–0.139;
    - `test_transforms.py` keeps the literals 2.6 and 0.5. It is self-contained, so they are
      stale but harmless.

### N3 (2026-11-24, Sonnet 5.5)
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`), regenerated
  by `capture_eda_baseline()` after checking that the writer reproduces the old file byte for
  byte. 9 fields changed, 42 did not:
  - `config.content_sha256`: `configs/simulation.yml` changed (N1, N2);
  - `final_dataframe.shape`: 1529 to 1523 rows; `final_dataframe.sha256` and the two summary
    hashes (`cohort_share_describe_sha256`, `feature_target_correlations_sha256`): every draw
    changed;
  - `buildings_per_neighborhood`: mean 10.19 to 10.15, SD 2.96 to 2.97, minimum 4 to 3;
  - `targets`: total children per building 24.2 to 35.6 (SD 15.1 to 23.3), maximum 118 to 187;
    kindergarten, elementary and high-school means 9.4 / 8.0 / 6.7 to 13.3 / 12.1 / 10.2.
    Zero shares are still at most 1.3%.
  - All nine quality checks are still true.
- **Pinned counts**, measured (`.mlflow-check/realism/n3_measure_pins.py`), in
  `test_objective_eda_notebook.py`, `test_hyperparameter_tuning_notebook.py` and
  `test_model_inspection_notebook.py`:

  | Pin | Old | New |
  |---|---|---|
  | rows, seed 42 | 1529 | 1523 |
  | rows, seed 7 | 1561 | 1564 |
  | split train / val / test | 917 / 306 / 306 | 913 / 305 / 305 |
  | `n_train_val` | 1223 | 1218 |
  | wrong second share (0.2) | 978 / 245 / 306 | 974 / 244 / 305 |
  | whole table to the second call | 1146 / 383 / 306 | 1142 / 381 / 305 |

  The wrong wirings still differ from the correct split, so each test still catches its bug.
- **Full suite**, no marker filter (slow, calibration and notebook tests included): 1494
  passed, 1 skipped, 1 xfailed, in 10 min 55 s.
  - The slow NUTS recovery test emits a `RuntimeWarning` (worst R-hat 1.086 against 1.05,
    effective sample size 25.7 against 50) and still passes. I did not run it on HEAD, so I do
    not know whether the warning is new. N4 can check.
- **Docs:** README and `FEATURE_TRANSFORMATIONS.md` give 1523 buildings. The §3.2 paragraph
  "The hypothesis, and what the simulator does" now says household size depends on SES and age
  and the children count has no direct SES term.
  - A grep of `README.md`, `docs/`, `src/`, `notebooks/`, `checks/`, `tests/` and `configs/`
    finds `median_age_mean`, `median_age_sd` and `school_status_probs` only in this plan and the
    config rejection test.
- **Stale until the reruns (R9), left as they are:**
  - the measured-result docs: `HYPERPARAMETER_TUNING.md` (917/306/306),
    `INDEPENDENT_COHORT_MODELS.md`, `MLFLOW_RUNS.md`, and the VIF, correlation and coefficient
    tables of `FEATURE_TRANSFORMATIONS.md` (including its "r = −0.13" mentions);
  - the handoffs, plans and records that name 1529, 917 or 1223;
  - `PARAMETER_REFERENCE.md` and `DATA_GENERATION_PLAN.md`, which describe an earlier panel
    design and not this simulator.

### N4 (2026-11-24, Fable 5.2)
The whole step (`git diff main..HEAD`, 17 files) read against §1–§5.
- **No defect in the model or the config.** The formulas, centering, clips and RNG order match
  §2; the fields, removed fields and validation rules match §4; the five values match §3.
- **Fixed:**
  - **The invariant** (N2's open item). Reproduced on 1000 neighborhoods, seeds 42, 7 and 11
    (`.mlflow-check/realism/n4_invariant_tail.py`):

    | Household-size scale | Share of all neighborhoods within $H - 1.5$ | Share of the $H > 4.5$ neighborhoods | Their mean children per apartment |
    |---|---|---|---|
    | 0.75 (now) | 0.976–0.985 | 0.949–0.975 | 1.96–2.27 |
    | 0.5 (before) | 0.946–0.956 | 0.237–0.487 | 3.66–4.73 |

    The 95% rule moves by three points; the tail moves by fifty or more. The user chose to add a
    second test, `test_large_household_neighborhoods_leave_room_for_the_adults`: at least 80% of
    the $H > 4.5$ neighborhoods (about 39 of 1000) within $H - 1.5$. §5 records the added rule.
  - **`docs/README.md`** had no row for this plan; added.
  - **§2:** the median-age SD at 150 neighborhoods is 5.5 (5.547), not 5.6.
- **Checked, not caused by this step:**
  - The NUTS `RuntimeWarning` in N3's full run: `tests/validation/test_bayesian_recovery.py`
    builds its own data and imports nothing from `student_simulator`.
  - `docs/MODULE_REFERENCE.md` names `NeighborhoodSimulator.generate`; the method is
    `sample_neighborhoods`. The line is the same on `main`.
- **Left:** `tests/unit/test_transforms.py` passes its own literals (2.6, 0.5, 37) to the
  transforms and does not read the config.
- **Tests:** `tests/validation/test_calibration.py`: 3 passed. The full suite was not rerun:
  N4 changed no source or config, and N3's run gave 1494 passed.

## 11. Step 2: buildings and the room mix

Decided on 2026-11-24 in the project summary's session (its decision P13): the analysis of the
summary's section 2.2 found two problems, and the user chose a step for both.

- **Room mix.** The poorest neighborhoods got apartments as large as the richest (mean rooms 4.26
  against 4.28), and the room mix followed household size (correlation 0.73) and not SES (0.04).
- **Building size.** A symmetric normal around 40 apartments, the same in every neighborhood.

Decisions R11–R17 (§1) hold the user's choices. Buildings per neighborhood and the Dirichlet
concentration are kept as they are.

### 11.1 The model

In draw order. $j$ is a neighborhood, $b$ a building; $S$, $M$, $H$, $Z$ are SES, median age,
household size and school status. $\tilde M = (M - 31)/10$ and $\tilde H = (H - 3.0)/0.75$ are the
existing scaled features.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | Buildings per neighborhood | $1 + \mathrm{Poisson}(\text{rate})$ (unchanged) | a sample-size setting |
| 2 | Tower propensity (hidden) | $r_j \sim \mathcal N(0, 1.0^2)$ | towers come by plan, so they cluster: a neighborhood has a renewal or a new-construction plan, or it does not |
| 3 | Texture (hidden) | $t_j \sim \mathcal N(0, 0.20^2)$ | buildings of one neighborhood were built in one era and are alike |
| 4 | Building type (hidden) | $P(\text{tower}) = \mathrm{logistic}(-2.35 + 0.7\,S_j + 0.3\,\tilde M_j + 0.7\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace + r_j)$ | SES: towers need high land value. Older age: the established neighborhoods that renewal targets. Planned school: new, growing neighborhoods |
| 5 | Apartments | $A_b = \mathrm{clip}(\mathrm{round}(m \cdot e^{t_j + e_b}),\ 8,\ 160)$, $e_b \sim \mathcal N(0, 0.22^2)$, $m = 30$ (texture) or $90$ (tower) | a texture building is mid-rise (6–10 floors); a tower is about three times larger; lognormal, so sizes are right-skewed |
| 6 | Room tilt | $q_b = 0.35\,S_j + 0.10\,\tilde H_j - 0.32\,\log(A_b / 30)$ | apartment size rises with SES; large households weigh little, so large poor households are crowded; larger buildings hold smaller apartments |
| 7 | Room mix | base shares $(0.30, 0.41, 0.24, 0.05)$ for 3–6 rooms; the tilt, the Dirichlet (30) and the multinomial as today | 6-room apartments are rare in apartment buildings |

- **RNG order:** the building counts (unchanged, first), then $r_j$ and $t_j$ (one normal each per
  neighborhood), then one uniform per building for the type, then one normal per building for
  $e_b$, then the Dirichlet and multinomial loop as today.
- **The number of buildings does not change** for a given seed: the count draw is still the first
  draw after the neighborhoods (1,523 at 150 neighborhoods, rate 9, seed 42). B1 verifies it.
- **The size reference of the tilt is the texture median (30):** a typical texture building has no
  size term. A building twice that size has about 0.10 fewer rooms per apartment.
- **The type, $r_j$ and $t_j$ are not returned** in any frame in this step (R12). The tests read the
  types through the sizes.
- **The per-building override** (`apartments_per_building`) stays: it replaces draws 2–5.
- **`rooms - 4.0` stays a literal** in the tilt, as today.

### 11.2 Calibration (20,000 neighborhoods × 10 buildings, seed 2026)

Scripts: `.mlflow-check/realism/s2_design_grid.py`, `s2_design_types.py`,
`s2_design_types_cluster.out`. The real-world targets are from Fable's memory (R10).

**Building size.**

| Quantity | Value | Target (confidence) |
|---|---|---|
| Tower share | 15.3% | a minority of buildings (low) |
| Tower share by SES band (below −1.5, −1.5…−0.5, −0.5…0.5, 0.5…1.5, above 1.5) | 3.6 / 7.8 / 13.8 / 22.9 / 35.4% | few towers in the poorest areas, which are low-rise (medium) |
| Tower share by median age (under 24 to over 40, six bands) | 6.7 / 10.0 / 13.8 / 17.8 / 22.6 / 29.4% | renewal in established neighborhoods (low to medium) |
| Tower share with a planned school / without | 21.4% / 13.9% | new neighborhoods (low to medium) |
| Neighborhoods with no tower among 10 buildings | 38% | towers cluster (medium) |
| Texture buildings: mean, 5th–95th percentile | 31.3, 18–49 | 6–10 floors, about 24–40 apartments (the user) |
| Towers: mean, 5th–95th percentile | 93.0, 55–146 | |
| All buildings: mean, SD, skew | 40.7, 26.1, 2.17 | the mean stays about 40 (R11); today's SD is 11.9, skew 0.06 |
| Percentiles 5 / 25 / 50 / 75 / 95 / 99 | 19 / 25 / 32 / 43 / 102 / 140 | |
| Clipped at 8 / at 160 | 0.00% / 0.39% | |
| Intraclass correlation of log size | 0.28 | alike within a neighborhood (high) |
| Mean size by SES band | 33.4 / 36.0 / 39.9 / 45.4 / 52.7 | |
| Correlation of size with SES / median age / household size | +0.19 / +0.14 / −0.13 | |

**Room mix** (apartment-weighted, with the size term).

| Quantity | Today | New | Target (confidence) |
|---|---|---|---|
| Mean rooms by SES band | 4.26 / 4.15 / 4.12 / 4.16 / 4.28 | 3.85 / 3.92 / 3.99 / 4.08 / 4.20 | rises with SES (medium) |
| Mean rooms, all | 4.16 | 4.01 | about 4 (medium) |
| People per room where $H > 4.5$ | 1.12 | 1.26 | about 1.3 in Haredi and Arab areas (medium) |
| 6-room share | 10.9% | 4.8% | 3–5% in apartment buildings (medium) |
| Mean rooms, texture / tower | — | 4.03 / 3.97 | larger buildings hold smaller apartments (the user) |
| Correlation of the expected mean rooms with SES / household size, without the size term | +0.04 / +0.73 | +0.97 / −0.47 | |

The expected mix is now close to a function of SES. The building's own Dirichlet and multinomial
draws keep the observed shares noisy (a share's SD between buildings is 0.05–0.09).

### 11.3 Downstream consistency

| Field | Now | New | Why |
|---|---|---|---|
| `total_children.intercept` | −1.00 | −0.95 | smaller apartments lower the children count through the room effects; the target stays 0.85–0.90 children per apartment (step 1, §3) |

Full runs with the room-mix values only (150 neighborhoods, rate 9;
`.mlflow-check/realism/s2_design_full_run.py`):

| Run | Per apartment, seed 42 / 7 / 11 | Zero share | Kindergarten share | Neighborhoods with $H > 4.5$, seed 42 |
|---|---|---|---|---|
| Today | 0.888 / 0.871 / 0.842 | .509–.516 | .371–.373 | 2.02 |
| New room mix, intercept −1.00 | 0.828 / 0.811 / 0.794 | .523–.527 | .387–.396 | 1.57 |
| New room mix, intercept −0.95 | 0.873 / 0.855 / 0.833 | .506–.514 | .388–.398 | 1.63 |

- **B2 re-verifies with the final model** (the types and the size term were not in these runs). The
  intercept is changed from −0.95 only if seed 42's mean leaves 0.85–0.90.
  **B2's outcome: −0.88** (seed 42 gave 0.818 at −0.95; 11.9).
- **Nothing else downstream changes in this step (R6).** Two effects are recorded as leads for the
  later steps, not fixed here (R17):
  - **Step 3:** children per apartment in the large-household neighborhoods fall from about 2.0 to
    about 1.6; the realistic level is about 2.7. The children count leans on rooms more than on
    household size. **B2's measure:** those two numbers rest on 3 neighborhoods; on 1000
    neighborhoods the fall is about 11% (2.27 / 2.21 / 1.96 to 2.02 / 1.89 / 1.80 at seeds 42 /
    7 / 11; 11.9).
  - **Step 4:** the kindergarten share rises from .37 to about .39, because rooms push the cohort
    score toward the older cohorts.

### 11.4 The config schema (`building` section)

```yaml
building:
  buildings_per_neighborhood_min: 1
  buildings_per_neighborhood_rate: 3.0
  tower_log_odds_intercept: -2.35       # at the reference neighborhood, no planned school (new)
  tower_ses_coef: 0.7                   # per SES SD (new)
  tower_median_age_coef: 0.3            # per scaled decade of median age (new)
  tower_planned_school_coef: 0.7        # log-odds, planned against the other two (new)
  tower_propensity_sd: 1.0              # hidden neighborhood effect on the log-odds (new)
  texture_apartments_median: 30         # replaces apartments_per_building_mean
  tower_apartments_median: 90           # new
  apartments_neighborhood_log_sd: 0.20  # the hidden texture (new)
  apartments_building_log_sd: 0.22      # replaces apartments_per_building_sd
  apartments_per_building_min: 8        # was 12
  apartments_per_building_max: 160      # was 80
  buildings_per_neighborhood: []
  apartments_per_building: []
  room_mix:
    supported_rooms: [3, 4, 5, 6]
    household_size_tilt: 0.10           # was 0.35
    ses_tilt: 0.35                      # was 0.20
    building_size_tilt: -0.32           # per log of size over the texture median (new)
    room_distance_divisor: 2.0
    dirichlet_concentration: 30.0
    base_shares: {"3": 0.30, "4": 0.41, "5": 0.24, "6": 0.05}
```

- **Removed:** `apartments_per_building_mean`, `apartments_per_building_sd`.
- **The median age is scaled** with the existing `features.median_age_reference` and
  `features.median_age_scale`; no new reference.
- **Validation added:** both medians inside the bounds; `apartments_per_building_min` above 0
  (the tilt takes the log of each size); the three SDs above 0. No ordering rule between the two
  medians: nothing fails when they are swapped, and the statistical tests catch it (B1, the
  user's decision).
- **Validation kept:** min ≤ max; the overrides inside the bounds; the base shares as an exact-key
  probability map.
- **No sign constraints** on the coefficients; the signs belong to the statistical tests.

### 11.5 The tests

**New statistical tests** (a large draw, a fixed seed; shapes and signs only). A building counts as
tower-sized at 52 apartments or more (between the texture's 95th percentile and the tower's 5th).

- **Size:**
  - all sizes are whole numbers inside the bounds; under 2% are clipped;
  - the skew is above 1; the mean is in 36–45; the median is in 28–36;
  - the intraclass correlation of log size is above 0.15.
- **Towers:**
  - the tower-sized share is in 8–22%;
  - it rises across the SES terciles, and across the median-age terciles inside the middle SES
    tercile (median age rises with SES, so a plain age split misses a flipped age sign);
  - it is higher with a planned school than without, inside the middle SES tercile;
  - **moved to a unit test (B1):** with the hidden effects and the size noise near zero, sizes are
    exactly 30 or 90, and the tower share of four kinds of neighborhood (the reference, a planned
    school, SES +1, age +10) matches the logistic formula. The propensity's own effect is pinned
    by the oracle test.
- **Room mix:**
  - mean rooms rise across the SES quintiles;
  - people per room in the neighborhoods with $H > 4.5$ is above 1.15;
  - the 6-room share is under 8%;
  - inside each SES tercile, tower-sized buildings have fewer mean rooms than the others;
- **The draw order:** an oracle unit test replays 11.1 with numpy and equals the simulator
  exactly; it also covers the building counts (drawn first) and the room-count sums. The building
  counts at 150 neighborhoods, rate 9, seeds 42 and 7 equal the previous model's (the check
  script).
- **Unchanged and still required:** the calibration ranges (mean children 0.75–1.00, zero share
  0.45–0.60) and both consistency invariants of §5.

**Config tests:** a removed field is rejected; a median outside the bounds is rejected; a zero SD
is rejected; a zero apartment minimum is rejected.

**Existing tests to update:** `tests/unit/test_building.py`, `tests/unit/test_config.py`,
`tests/unit/helpers.py`, `tests/unit/test_transforms.py` (the room function's new argument),
`tests/characterization/` (fixtures and pins, regenerated in B3). The pinned row counts and split
sizes should not change; B3 measures them. `tests/unit/helpers.py` needed no change: it names no
building field (B4).

### 11.6 Effects on the benchmark

- **`n_apartments` is no longer independent of the features:** its correlation with SES is about
  +0.19 and with median age +0.14. Given the features, the children rate still does not depend
  on it, so it remains the exposure. Tree models, which see it as a feature, will share some
  importance between it, SES and median age.
- **Targets:** the spread of the building counts grows with the size spread (size SD 26 against
  12), and a tower in a large-household neighborhood can hold several hundred children. A few
  towers will weigh heavily in RMSE.
- **Room shares** now carry SES information (the expected mix is close to a function of SES), so
  the importance of SES and of the room shares will be shared.
- **The 6-room share** halves, so `6_rooms_share` becomes a noisier feature.
- **Room shares now move with building size.** `notebooks/01_eda.py` states as a fixed finding
  that mean room shares vary little across the building-size bins. The range is 0.054 (0.039
  without the size term), and the 3-room share now rises with size, from .286 to .328 (B4,
  11.9). The sentence is to be checked at the reruns (R9).

### 11.7 Step 2 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| B0 | This plan committed on `feat/realistic-buildings` | user | no | 2026-11-24 |
| B1 | The config schema and validation (11.4), the type and size draws and the room tilt's size term (11.1), with their unit and statistical tests (11.5) and a check script against 11.2 | Opus 5.5 | yes | 2026-11-24 |
| B2 | The intercept (11.3), a full run on three seeds next to 11.3's table, the calibration ranges and the invariants | Opus 5.5 | yes | 2026-11-24 |
| B3 | Regenerate the characterization fixtures; the full test suite; update the docs that name the removed fields | Sonnet 5.5 | no | 2026-11-24 |
| B4 | An independent review of the whole step against this section, then the PR description | Fable 5.2 | is the review | 2026-11-24 |

**B1. Done when:**
- [x] The `building` section and its settings classes follow 11.4, with the validation rules.
- [x] The building component draws 11.1 in its RNG order; the building counts for seeds 42 and 7
      equal the previous model's.
- [x] The unit tests and the statistical tests of 11.5 pass.
- [x] A check script prints 11.2's quantities on a large draw, next to 11.2's numbers.
- [x] Review findings reproduced and fixed.

**B2. Done when:**
- [x] The intercept is in the config.
- [x] A full run (150 neighborhoods, rate 9, seeds 42, 7, 11) prints children per apartment and per
      building, the zero share, the maximum, the cohort shares and the children in the
      neighborhoods with $H > 4.5$, next to 11.3's table. The intercept is recalibrated only if
      seed 42's mean leaves 0.85–0.90.
- [x] The calibration ranges and both invariants pass, or the failure is shown with its numbers.
- [x] Review findings reproduced and fixed.

**B3. Done when:**
- [x] The characterization fixtures are regenerated, and the diff of each is explained in 11.9.
- [x] The full test suite passes (output shown).
- [x] Every doc naming a removed field is updated; `docs/archive/` stays as it is.

**B4. Done when:**
- [x] The step is reviewed against 11.1–11.5 as a new reader; each finding is reproduced, then
      fixed.
- [x] The PR description is printed in the chat.

### 11.8 Session prompts

**The opening:**

```text
We are making the simulator realistic, step 2 (buildings and the room mix), on branch
feat/realistic-buildings. Read docs/SIMULATOR_REALISM_PLAN.md first: §1 decisions (R11–R17 are
this step's), §11 the step (11.1 the model, 11.3 downstream, 11.4 the config, 11.5 the tests,
11.7 your sub-task, 11.9 the record), and §10 for how step 1's sub-tasks were recorded. Rules: do
only this sub-task; the plan's values are decided (do not re-derive them; if one fails a check,
stop and show the evidence); scripts and their outputs go in .mlflow-check/realism/ (git-ignored)
and run with ~/.venvs/age-group-prediction/bin/python; static checks (ruff, mypy with
--cache-dir in that folder) before the tests; run each check once; do not commit. At the stop:
show the diff and the test output, tick the sub-task's "done when" boxes and add its entry to
11.9, write the commit message in a text block (no Co-Authored-By line), and print the next
sub-task's prompt (this opening, a blank line, its text) in one code block, naming the model to
select.
```

| Sub-task | Text after the opening |
|---|---|
| B1 | `Implement B1: the building config schema and validation (11.4), the type and size draws and the room tilt's size term (11.1), with their unit and statistical tests (11.5) and a check script against 11.2's numbers. Run an independent review subagent before the stop.` |
| B2 | `Implement B2: the children intercept (11.3), a full run on three seeds against 11.3's table, the calibration ranges and the invariants. Run an independent review subagent before the stop.` |
| B3 | `Implement B3: regenerate the characterization fixtures, run the full test suite, and update the docs that name the removed fields.` |
| B4 | `Implement B4: review the whole step against §11 as a new reader; reproduce each finding before fixing it; then write the PR description.` |

After the PR is merged: merge `main` into `docs/project-summary` and start the summary's S1c.2.

### 11.9 Record

#### Planning (2026-11-24, Fable 5.2, in the project summary's session)
- **The analysis** (`.mlflow-check/summary/s1c1_analysis_2_2.py`, recorded in
  `docs/PROJECT_SUMMARY_PLAN.md` §9 on `docs/project-summary`) found the room mix and the
  building size unrealistic; the user chose a step for both.
- **The user's choices,** each asked with options:
  - the typical size stays about 40 (R11);
  - two building types, hidden in this step and revisited at step 3 (R12);
  - towers follow SES, an older median age and a planned school; the user's own suggestion also
    had the daycares, which were dropped because they follow the population and repeat SES (R13);
  - larger buildings hold smaller apartments (R15);
  - the room categories stay 3–6, with a lower 6-room share (R16);
  - the fall in children in large-household neighborhoods is left to step 3 (R17).
- **Design choices made in the session:**
  - the room tilt's values (0.35 on SES, 0.10 on household size), from eight candidates;
  - the hidden tower propensity (R14): without it the intraclass correlation of log size was 0.22
    and 30% of neighborhoods had no tower; with an SD of 1.0 it is 0.28 and 38%;
  - the bounds 8 and 160: 0.4% of sizes are clipped at the top.
- **Not run:** a full simulator run with the types and the size term; they need the code. B2 does
  it.

#### B1 (2026-11-24, Opus 5.5; reviews Opus 5.5 and Fable 5.2)
- **Config:** `building` follows 11.4. Removed `apartments_per_building_mean` and
  `apartments_per_building_sd` (`extra="forbid"` rejects them); bounds 8 and 160; the room tilt's
  new values and `building_size_tilt`.
- **Draws** (`BuildingSimulator`): 11.1 in its order. All the neighborhoods' propensities, then
  all their textures; one uniform per building for the type; one normal per building for the
  size; then the unchanged Dirichlet and multinomial loop.
  - The neighborhood draws are aligned to the buildings by repeating each by its building count:
    the rows run neighborhood by neighborhood.
  - The tower probability uses `scipy.special.expit` (scipy is already a dependency).
  - `expected_room_probabilities` takes `building_size_tilt` and the log of the size over the
    texture median, as a required argument.
  - The building context (SES, household size, median age, school status) is merged once and used
    by both stages.
- **Check script:** `.mlflow-check/realism/b1_building_check.py`, 20,000 neighborhoods, rate 9.
  The type is read exactly by replaying the draws; the replayed sizes equal the simulator's.
  - Every 11.2 quantity matches to sampling noise: tower share 0.151 (plan 0.153); by SES band
    0.035–0.355; texture 31.4 (18–49), towers 93.3 (55–147); mean 40.7, SD 26.0, skew 2.19; ICC
    0.29; mean rooms by SES band 3.85–4.20, exactly as planned; 1.27 people per room where
    $H > 4.5$; 6-room share 0.048; texture / tower rooms 4.03 / 3.97.
  - The building counts at 150 neighborhoods, rate 9: 1,523 (seed 42) and 1,564 (seed 7), equal
    to the previous model's.
  - It ran before the reviews' cleanup and was not rerun: the oracle test, which replays the
    draws with a hand-written logistic, still passes, so the draws are unchanged.
- **Tests:** `tests/unit` plus both statistical files: 1429 passed before the reviews, 1426 passed
  after (three duplicate tests removed), 1 skipped, 1 xfailed. Not run, expected to fail until
  B2/B3: `tests/validation/test_calibration.py` and the characterization and notebook tests.
  - Static checks: the 8 ruff and 4 mypy findings in the touched files are on untouched lines and
    exist at HEAD.
- **Correctness review (Opus 5.5):** no deviation from 11.1 or 11.4; the RNG order is pinned
  (mutations of the order fail the oracle); the statistical tests pass at five seeds with stable
  margins.
  - Fixed:
    - **A building with zero apartments now crashed** (`log 0` in the tilt; reproduced: numpy's
      "pvals contains NaNs"). `apartments_per_building_min` must now be above 0, with a test.
    - **The age half of the tower test could not catch a flipped age sign** (median age rises
      with SES). Now taken inside the middle SES tercile; a mutation with the age coefficient
      at −0.3 now fails it.
    - Four stale comments (the draw order's wording, the room tilt's comments, the base shares'
      comment).
  - Kept: the exact-type test switches the propensity off, so the propensity's marginal effect is
    pinned by the oracle only. The household tilt's sign is too weak to test statistically.
- **Simplicity review (Fable 5.2):**
  - Fixed: the neighborhood-to-building lookup replaced by the repeat (one argument fewer); the
    hand-written logistic replaced by `expit`; `cfg` renamed `settings`; two needless
    conversions removed; the method docstring cut to what the public one lacks; the room
    function's docstring cut to its one constraint; the `gt=0` on the medians removed (implied by
    the bounds once the minimum is above 0).
  - Tests: the building-count test and the same-seed test removed (the oracle and the existing
    RNG test cover them); the bounds test reduced to its one new assertion; the replay calls the
    room function instead of re-deriving it; short names replaced; the exact-type helper inlined.
  - **The user's decisions:** the median-order rule dropped (nothing fails without it; it forbade
    equal medians, the way to switch towers off); the SDs keep `gt=0`, the file's convention, so
    the exact-type test uses 1e-9 with a comment.

#### B2 (2026-11-24, Opus 5.5; review Opus 5.5)
- **Config:** `total_children.intercept` −1.00 → **−0.88**, not the planned −0.95.
- **Full run** (`.mlflow-check/realism/b2_full_run_check.py`; 150 neighborhoods, rate 9, the
  final model; output `b2_full_run_output.txt`, and `b2_full_run_output_at_-0.95.txt` for the
  first run):

  | Run | Per apartment, mean / SD | Zero share | Max | Per building, mean / SD / max | Kindergarten / elementary / high school | Invariant share | $H > 4.5$ |
  |---|---|---|---|---|---|---|---|
  | seed 42, −0.95 | 0.818 / 1.171 | .524 | 17 | 33.1 / 26.3 / 233 | .397 / .335 / .268 | 0.973 | 1.53 |
  | seed 42, −0.88 | 0.872 / 1.229 | .507 | 19 | 35.3 / 28.0 / 250 | .398 / .336 / .266 | 0.973 | 1.64 |
  | seed 7, −0.88 | 0.947 / 1.288 | .479 | 18 | 37.3 / 29.1 / 312 | .400 / .339 / .261 | 0.987 | 1.90 |
  | seed 11, −0.88 | 0.865 / 1.207 | .504 | 18 | 37.1 / 29.0 / 270 | .389 / .337 / .274 | 0.987 | 1.78 |

  - **The rule:** seed 42 at −0.95 gave 0.818, outside 0.85–0.90. The intercept moved by
    $\log(0.875/0.818) = +0.067$, rounded to +0.07; the second run gives 0.872.
  - **Why −0.95 was low** (the review, 31 seeds): the building types and the size term lower the
    mean by about 4% in log terms, and seed 42 was a high draw in the design runs (the room mix
    alone averages 0.855 at −0.95, against seed 42's 0.873). About 0.04 of the +0.07 is the
    model, 0.03 the seed.
  - **The change is centred** (the review, seeds 42 and 0–29): at −0.88 the mean averages 0.882
    (SD 0.038, range 0.822–0.979); seed 42 is the median; the intercept that centres the average
    on 0.875 is −0.888.
- **Canonical config** (60 neighborhoods, rate 3, seed 42): mean children 0.833 and zero share
  0.509, inside the ranges; oracle recovery's maximum error 0.070 against 0.20. Over 31 seeds
  (the review): mean 0.769–0.963, none outside 0.75–1.00 (step 1: 0.757–1.023, one seed
  outside); zero share 0.481–0.543; recovery error 0.043–0.159.
- **Tests:** `tests/unit` and `tests/validation -m "not slow"` (the calibration file with both
  invariants, both statistical files): 1429 passed, 1 skipped, 1 xfailed.
  `tests/validation/test_recovery.py` (slow): 1 passed. Not run: the characterization and
  notebook tests (B3). No source or test file changed, so no static check ran on them; ruff
  passes on the script.
- **Review (independent subagent, Opus 5.5):** no real problem. The script computes 11.3's
  quantities; the recalibration follows the rule; no file pins the intercept's value.
  - Observations recorded, not fixed:
    - **The $H > 4.5$ column rests on 3 neighborhoods at seed 42** (about 5 per run). 11.3's
      "2.0 → 1.6" came from the same noise. On 1000 neighborhoods (seeds 42 / 7 / 11) the tail
      averages 2.02 / 1.89 / 1.80 against step 1's 2.27 / 2.21 / 1.96: **step 2 lowers it by
      about 11%**, not by a fifth. The realistic level stays about 2.7 (lead for step 3).
    - **The tail invariant catches the old household-size scale (0.5) with less margin:** its
      pass share at 0.5 is 0.58 / 0.75 / 0.69 against the 0.80 threshold (step 1: 0.24–0.49).
      It still fails at 0.5, as it should. For B4 and step 3.
    - **The kindergarten share** is .389–.400 (31-seed average .395, the same at −0.95 and
      −0.88); step 1 had .371–.373. The new room mix causes nearly all of it, smaller apartments
      pushing toward the younger cohorts (lead for step 4).
    - **Building totals spread more:** SD 28–29 and maximum 250–312 (31 seeds: average maximum
      284, worst 525), against 18.7–21.0 and 150–177 with the room mix alone. Towers in
      large-household areas, as 11.6 expected.
    - **One seed is a noisy rule:** a single seed's mean has a 95% band of about ±0.075, wider
      than the 0.85–0.90 window. It worked here because seed 42 is the median. A later step's
      recalibration could use a multi-seed average instead.
    - Stale, older than this step: `docs/FEATURE_TRANSFORMATIONS.md` quotes an observed log
      rate of about −0.5 (now about −0.13); `docs/DATA_GENERATION_PLAN.md` has −0.79. For B3's
      doc pass.

#### B3 (2026-11-24, Sonnet 5.5)
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`), regenerated by
  `.mlflow-check/realism/b3_regenerate_eda_fixture.py` after it reproduced the old file byte
  for byte. 5 fields changed, 46 did not (`b3_fixture_diff.txt`):
  - `config.content_sha256`: `configs/simulation.yml` changed (B1, B2);
  - `final_dataframe.sha256` and the two summary hashes (`cohort_share_describe_sha256`,
    `feature_target_correlations_sha256`): every draw changed;
  - `summaries.targets`: total children per building mean 35.60 to 35.29, SD 23.3 to 28.0,
    maximum 187 to 250; kindergarten / elementary / high-school means 13.3 / 12.1 / 10.2 to
    14.0 / 11.9 / 9.4; the kindergarten share rises (B2's lead for step 4). Zero shares are
    still at most 1.8%.
  - **Not changed:** `final_dataframe.shape` (1523 rows) and the building-count statistics,
    because the building counts are drawn first and B1 kept them.
  - All nine quality checks are still true.
- **Pinned counts**, measured (`b3_measure_pins.py`): **none changed**. Rows 1523 (seed 42) and
  1564 (seed 7), split 913/305/305, `n_train_val` 1218, wrong second share 974/244/305, whole
  table to the second call 1142/381/305. No test file needed an edit.
- **Full suite**, no marker filter (slow, calibration and notebook tests included): 1517
  passed, 1 skipped, 1 xfailed, in 11 min 22 s (`b3_pytest_output.txt`). No source or test file
  changed, so no static check ran.
  - The slow NUTS recovery test emits the same `RuntimeWarning` as in N3 (worst R-hat 1.086,
    effective sample size 25.7) and passes. The numbers equal N3's, so step 2 did not change
    them; whether they are older than step 1 is still unchecked (a HEAD run was not made).
- **Docs:** `docs/SIMPLIFIED_MODEL_PLAN.md`: the building parameter table, Step 2 (types, hidden
  effects, lognormal sizes) and Step 3 (base shares, the building tilt with its size term, the
  parameter table) now follow 11.1 and 11.4; a note says its neighborhood and outcome sections
  are stale until the reruns. A grep of `README.md`, `docs/`, `src/`, `notebooks/`, `checks/`,
  `tests/` and `configs/` finds `apartments_per_building_mean` and `_sd` only in this plan and
  the config rejection test.
- **Stale until the reruns (R9), left as they are:** `FEATURE_TRANSFORMATIONS.md` (the observed
  log rate of about −0.5, the VIF and correlation tables), `HYPERPARAMETER_TUNING.md`,
  `INDEPENDENT_COHORT_MODELS.md`, `MLFLOW_RUNS.md`, `PARAMETER_REFERENCE.md` and
  `DATA_GENERATION_PLAN.md` (earlier panel design, −0.79).

#### B4 (2026-11-24, Fable 5.2)
The whole step (`git diff main...HEAD`, 11 files) read against 11.1–11.5.
- **No defect in the model or the config.** The draws and their RNG order match 11.1; the
  fields, the removed fields and the validation rules match 11.4; the intercept is B2's −0.88;
  each test of 11.5 exists; the dataset columns are unchanged (R12).
- **New check: does each statistical test fail when its own sign or value is wrong?** 11.4
  leaves the signs and the order of the medians to the statistical tests; B1 had verified the
  RNG order and the age sign only. `.mlflow-check/realism/b4_review_check.py` applies each
  mutation as a config override on the tests' own draw (20,000 neighborhoods, rate 9) and calls
  the test functions (output `b4_review_check_output.txt`):

  | Mutation | Tests that fail |
  |---|---|
  | none (the config) | 0 |
  | `tower_ses_coef` −0.7 | towers rise with SES |
  | `tower_median_age_coef` −0.3 | towers rise with age at fixed SES |
  | `tower_planned_school_coef` −0.7 | a planned school raises the tower share |
  | the two medians swapped | 6: clipping, the skew and the mean, the tower share, and the three tower tests |
  | no hidden texture or propensity (SDs 1e-9) | buildings of one neighborhood are alike |
  | `building_size_tilt` +0.32, and 0 | larger buildings hold smaller apartments |
  | `ses_tilt` −0.35 | apartments grow with SES; large households are crowded |
  | the old tilts (household 0.35, SES 0.20) | apartments grow with SES |
  | the old base shares (6 rooms 0.10) | 6-room apartments are rare |

  Every mutation fails at least one test, so no test is changed.
- **Fixed** (docs and one blank line):
  - `docs/README.md`: the row for this plan described step 1 only.
  - This plan's status header said B2 done, next B3.
  - 11.3's lead for step 3 now carries B2's 1000-neighborhood measure (about 11%, not a fifth).
  - `docs/SIMPLIFIED_MODEL_PLAN.md`: the Dirichlet row said the mixes stay near their
    neighborhood expectation; with the size term it is the building's.
  - 11.5 notes that `tests/unit/helpers.py` needed no change.
  - `tests/unit/test_building.py`: a third blank line before `_replay_buildings`.
- **Measured, left for the reruns (R9):** `notebooks/01_eda.py` has a fixed sentence, "Mean room
  shares vary little across building-size bins", with the advice to treat building size as
  distinct from the room mix. On the benchmark data (1,523 buildings, seed 42) the notebook's
  number, the largest range of a mean share across its 8 size bins, is 0.054; with the size
  term off it is 0.039. The level is still small, but the 3-room share now rises with size
  (.286 in the smallest bin, .328 in the largest) where it fell before (.311 to .277). The
  notebook is not edited in this PR; 11.6 records it.
- **Checked, left:**
  - **The tail invariant's margin** (B2's item): at the old household-size scale (0.5) its pass
    share is 0.58–0.75 against the 0.80 threshold, so it still fails as it should. The
    threshold is kept; step 3 changes the children model and can revisit it.
  - **The NUTS `RuntimeWarning`** (B3's item) is not this plan's: N4 found that
    `tests/validation/test_bayesian_recovery.py` imports nothing from `student_simulator`; its
    imports are unchanged.
  - `docs/MODULE_REFERENCE.md` names `BuildingSimulator.generate`; the method is
    `sample_buildings`. The line is the same on `main`.
- **Static checks:** on the step's source and test files, ruff reports 6 findings (import order
  and one unused import) and mypy the same 4 as B1, in `config.py`; all are on lines this step
  did not touch.
- **Tests:** `tests/unit/test_building.py`: 6 passed. The full suite was not rerun: B4
  changed no source or config, and B3's run gave 1517 passed.

## 12. Step 3: children per apartment, and the building-size scales

Decided on 2026-11-24 from the project summary's S1c.2 analysis
(`docs/PROJECT_SUMMARY_PLAN.md` §9 on `docs/project-summary`). Decisions R18–R24 (§1).

### 12.1 The model

$H_j$ is the neighborhood's household size, $r_i$ the apartment's rooms.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | Household-size term | $x_j = \log\dfrac{H_j - 1.7}{3.0 - 1.7}$ | children are the household members beyond the adults; 1.7 is the household size of an area with no children aged 3–18; 3.0 is the reference neighborhood, where the term is 0 |
| 2 | Log expected count | $\log\mu_i = -0.89 + \rho_{r_i} + 1.0\,x_j - 0.15\,(r_i - 4)\,x_j + \text{daycare, school and median-age terms} + u_b + w_j$ | $\rho$: the room effects (0, 0.45, 0.80, 0.95), unchanged. The interaction is crowding: the room gap shrinks where households are large and widens where they are small |
| 3 | Count | $n_i = \min(\mathrm{NB2}(\mu_i,\ \phi = 3),\ 10)$ | ten children inside a 16-year age span is about the limit |
| 4 | Building size (step 2's draw 5) | $A_b = \mathrm{clip}(\mathrm{round}(m \cdot e^{t_j + e_b}), 8, 160)$ with $t_j \sim \mathcal N(0, 0.25^2)$, $e_b \sim \mathcal N(0, 0.15^2)$ | a neighborhood's buildings share an era, a plan and plot sizes; the towers give the contrast inside a neighborhood |

- **Replaced:** `0.30 · H̃` and `+0.10 · (rooms − 4) · H̃`, with $\tilde H = (H - 3.0)/0.75$. The
  SES² term (coefficient 0 since step 1) is left as it is.
- **RNG order unchanged:** the building effects, the neighborhood effects, one NB2 draw per
  apartment. The clip uses no draw. The building counts and the hidden types are unchanged for a
  seed; the sizes change, so every later draw changes.
- **The scaled household size stays** in the room tilt and the cohort score, with
  `features.household_size_scale`.
- **Near the floor:** household size is clipped at 1.8, where the term is $\log(0.1/1.3)$ (a factor
  of 0.077). 3 of 1,000 neighborhoods sit there. The config must keep 1.7 below the minimum (12.4).

### 12.2 Calibration

All runs in memory (plan mode), the new model replayed on the simulator's own draws: 1,000
neighborhoods, rate 9, seeds 42 / 7 / 11 (about 410,000 apartments each). The targets are from
memory (R10).

**Household size** (mean children per apartment by the neighborhood's household-size band):

| Band's mean household size | 2.05 | 2.43 | 2.82 | 3.22 | 3.70 | 4.22 | 4.98 | Slope per person |
|---|---|---|---|---|---|---|---|---|
| Today | 0.45 | 0.61 | 0.72 | 0.88 | 1.09 | 1.39 | 2.09 | 0.44–0.51 |
| New (seed 42) | 0.20 | 0.42 | 0.66 | 0.92 | 1.20 | 1.54 | 2.03 | 0.61–0.63 |
| New, seeds 7 / 11 | 0.20 / 0.20 | 0.43 / 0.45 | 0.65 / 0.66 | 0.92 / 0.95 | 1.24 / 1.25 | 1.61 / 1.52 | 1.93 / 1.85 | |
| Target (confidence) | 0.15–0.25 (medium-high) | | | 0.90–0.95 (high) | | | 2.0–2.4 (medium) | 0.6–0.7 |

Children divided by (household size − 1.7), each band against the middle band: 0.95–1.06 (today
2.2–2.6 in the lowest band).

**Rooms and crowding** (children in a 6-room apartment over a 3-room one):

| Household size | under 2.6 | 2.6–3.5 | 3.5–4.5 | over 4.5 | Children at 3 / 6 rooms, over 4.5 |
|---|---|---|---|---|---|
| Today | 2.0–2.1 | | | 5.0–5.9 | 0.97 / 5.78 |
| New | 3.4–3.7 | 2.6 | 2.1 | 1.7–1.8 | 1.63 / 2.76 |

**Level, tail, cap:**

| Quantity | Today | New | Target (confidence) |
|---|---|---|---|
| Mean per apartment, 1,000 neighborhoods | 0.87–0.89 | 0.87–0.88 | about 0.9 (medium) |
| Zero share | 0.50 | 0.51–0.52 | about 0.60; not in the step (R18) |
| Maximum | 25–40 | 10 | above 10–12 does not occur (high) |
| Clipped draws; mean lost | — | 0.03–0.04%; 0.1% | |
| Apartments at exactly 10 | 0.04% | 0.07% | a small pile-up, invisible in building sums |
| Both invariants of §5 | 0.98; 1.00 | 0.995–1.00; 1.00 | |

**The intercept** (150 neighborhoods, rate 9, seeds 42 and 0–29): at −0.89 the mean is 0.879 (SD
0.042, range 0.820–0.991); the value centring 0.875 is −0.894. **Seed 42 is a low draw: 0.845**
(0.872 today). Seeds 7 / 11: 0.958 / 0.868.

**The canonical config** (60 neighborhoods, rate 3; 31 seeds): mean 0.777–0.961, zero share
0.490–0.547, all inside the ranges. Oracle recovery's largest error: 0.17 over 31 seeds (2 above
0.15), 0.05 at seed 42; the tolerance stays 0.20.

**Building size** (step 2's statistical draw: 20,000 neighborhoods, seed 20261125):

| Quantity | 0.20 / 0.22 | 0.25 / 0.15 |
|---|---|---|
| Mean, SD, skew | 40.7, 26.1, 2.19 | 40.6, 25.9, 2.18 |
| Percentiles 5 / 25 / 50 / 75 / 95 / 99 | 19 / 26 / 32 / 43 / 102 / 141 | 19 / 26 / 32 / 42 / 102 / 139 |
| Clipped at 160 | 0.41% | 0.37% |
| Intraclass correlation of log size | 0.28 | 0.375 |
| Texture-size variance between neighborhoods (formula) | 45% | 74% |
| 10th–90th percentile inside one neighborhood, texture buildings | 23–40 | 25–36 |
| Correlation with SES / median age / household size | +0.20 / +0.15 / −0.13 | the same |
| The 11 tests of 11.5 | pass | pass |

### 12.3 Downstream consistency

| Field | Now | New | Why |
|---|---|---|---|
| `total_children.intercept` | −0.88 | −0.89 | keeps the level: 0.879 on 31 seeds (R24) |

- **C3 re-verifies with the code.** The intercept changes from −0.89 only if the 31-seed mean
  (150 neighborhoods, rate 9, seeds 42 and 0–29) leaves 0.865–0.885.
- Nothing else downstream changes (R6). The cohort split is step 4.

### 12.4 The config schema

```yaml
building:
  apartments_neighborhood_log_sd: 0.25   # was 0.20
  apartments_building_log_sd: 0.15       # was 0.22

total_children:
  intercept: -0.89                        # was -0.88
  childless_household_size: 1.7           # new: household size with no children aged 3-18
  household_size_coef: 1.0                # was 0.30; now on log((H - 1.7) / (3.0 - 1.7))
  rooms_household_interaction_coef: -0.15 # was +0.10; now on (rooms - 4) x that log term
  max_children: 10                        # new: the count is clipped here
```

- **No field removed.** The two coefficients keep their names and change their feature.
- **Validation added:** `max_children` a whole number of at least 1; a cross-section check in
  `Config` that `childless_household_size` is below `neighborhood.household_size_min` (the log is
  taken).
- **A runtime guard** in the transform: a household size at or below the childless size raises a
  clear error (hand-built contexts bypass the clip).
- **Code:** a public `log_household_size_excess(values, reference, childless)` in
  `src/student_simulator/features.py`; the design column `household_size_scaled` becomes
  `log_household_size_excess`; `rooms_household_interaction` keeps its name; the clip follows the
  draw in `sample_total_children`.

### 12.5 The tests

**New statistical tests** (`tests/validation/test_children_statistics.py`: 1,000 neighborhoods,
rate 9, a fixed seed, the stages up to the totals; shapes and signs only). Each but the level
test fails on today's model (the level is unchanged; that test guards the intercept):

- **Small households hold few children:** the mean where household size is under 2.3 is below
  0.35 (new 0.23–0.26; today 0.47–0.53).
- **Proportionality:** children ÷ (household size − 1.7) in each of the seven bands is within 25%
  of the middle band (new 0.95–1.06; today 2.2–2.6 in the lowest).
- **Crowding:** the 6-to-3-room ratio where household size is over 4.5 is below the ratio where
  it is under 2.6, and below 2.6 (new 1.7–1.8 against 3.4–3.7; today 5.0–5.9 against 2.0–2.1).
- **The cap:** no count above 10; under 0.3% of apartments at the cap (today's maximum 25–40).
- **The level:** the mean is in 0.80–0.95.

**Unit tests** (`tests/unit/test_total_children_stage.py`):
- the log term is 0 at the reference and adds $\log 2$ when $H - 1.7$ doubles;
- the room difference in log $\mu$ at household size $H$ equals the room effects plus
  $-0.15\,(r - 4)\,x$;
- the counts equal the minimum of the replayed NB2 draw and the cap; with a very large intercept
  every count equals the cap;
- a household size at or below 1.7 raises;
- `test_household_size_main_effect_positive_for_supported_rooms` is rewritten for the new terms
  (the slope in $x$ is positive for every room count);
- the hand-built contexts move to the current references (3.0 and 31; they use 2.6 and 37).

**Config tests:** `childless_household_size` at or above the household-size minimum is rejected;
`max_children` of 0 is rejected.

**Changed:** the intraclass-correlation test of `test_building_statistics.py` asks for more than
0.30 (was 0.15): 0.28 fails, 0.375 passes.

**Existing tests to update:** `tests/unit/test_design.py` (the column list),
`tests/validation/helpers.py` (the recovery's expected coefficients),
`tests/characterization/` (fixtures and pins, regenerated in C4).

**Unchanged and still required:** the calibration ranges, both invariants of §5 (they pass at
0.995 and 1.00 and now guard only against a gross error) and the other ten tests of 11.5.

### 12.6 Effects on the benchmark

- **Household size is no longer log-linear.** A log-link model with a linear household-size term
  loses about 6% of the explained deviance against the true form (the consult's measure). Trees
  and splines can follow it; the modeling side has a spline option for SES only.
- **The rooms × household-size feature of the models keeps a ground truth, with the opposite
  sign.** `docs/FEATURE_TRANSFORMATIONS.md` (the total-stage pair) is revised at the reruns (R9).
- **Buildings in small-household areas are nearly empty of children** (0.2 per apartment), and
  the spread between neighborhoods grows (slope 0.63 against 0.48).
- **Building totals** (150 neighborhoods, rate 9, seeds 42 / 7 / 11): mean 34–38, SD 30–32,
  maximum 265–305 (step 2: SD 28–29, maximum 250–312).
- **The benchmark's seed gives a lower level:** 0.845 children per apartment at seed 42 (0.872
  today), because the intercept is centred on 31 seeds.
- **Sizes inside a neighborhood are more alike,** so `n_apartments` carries more neighborhood
  information (intraclass correlation 0.375), which matters for grouped splits.

### 12.7 Leads, not in this step

- **Affordability** (the user's relation: high-SES households afford large apartments): measured
  as rooms × SES above 0 at −0.10. It is recovered, but at SES over 1.5 a 6-room apartment then
  holds fewer children than a 5-room one (0.88 against 0.95), which has no support. Not taken;
  the room mix already gives high-SES areas larger apartments (step 2).
- **Families with many children avoid towers** (the user's relation; plausible: cost, upkeep
  fees, smaller apartments). It already holds through two paths, measured on seed 42: towers are
  rare where households are large (5.6% of buildings where household size is over 4, against
  19.5% in the middle band), and tower apartments are smaller. Tower-sized buildings hold 0.77
  children per apartment against 0.94, and 28% of the apartments with four or more children
  against 38% of all apartments. Inside large-household neighborhoods the gap is small (1.55
  against 1.71). A direct effect needs the hidden type (R12); the type stays hidden.
- **New buildings attract young families** (the user's relation): the data has no building age.
  For step 4: a higher kindergarten share where a school is planned or the building is a tower.
- **Median age in the room mix:** at a fixed SES the mean rooms do not move with age
  (3.88 / 3.89 / 3.85). The poorest areas already have the smallest apartments (3.88 against
  4.17).
- **The tail under the cap:** $\mu$ still reaches about 8.5 through the hidden effects; the cap
  hides it. The effects' SDs are out of scope (R18).
- **The zero share** stays 0.51 against about 0.60 (R18).

### 12.8 Step 3 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| C0 | This plan committed on `feat/realistic-children` | user | no | |
| C1 | The two building SDs (12.4), the ICC threshold (12.5), a check script against 12.2's building table | Sonnet 5.5 | no | x |
| C2 | The children model: the config and validation (12.4), the transform, the design, the cap (12.1), the unit, config and statistical tests (12.5), a check script against 12.2 | Opus 5.5 | yes | x |
| C3 | The intercept on 31 seeds (12.3), a full run on seeds 42 / 7 / 11, the calibration ranges, the invariants, the recovery check | Opus 5.5 | yes | x |
| C4 | Regenerate the characterization fixtures; the full test suite; update the docs that describe the changed terms | Sonnet 5.5 | no | x |
| C5 | An independent review of the whole step against §12, with a mutation check of the new tests (B4's form), then the PR description | Fable 5.2 | is the review | x |

**C1. Done when:**
- [x] The two SDs are in the config and the ICC test asks for more than 0.30.
- [x] A check script prints 12.2's building table on step 2's draw; the building counts at 150
      neighborhoods, rate 9, seeds 42 and 7 are still 1,523 and 1,564.
- [x] `tests/unit/test_building.py` and `tests/validation/test_building_statistics.py` pass.

**C2. Done when:**
- [x] `total_children` follows 12.4, with the validation rules and the runtime guard.
- [x] The design and the draw follow 12.1; the RNG order is unchanged.
- [x] The unit, config and statistical tests of 12.5 pass.
- [x] A check script prints 12.2's household-size, rooms and tail tables on seeds 42 / 7 / 11.
- [x] Review findings reproduced and fixed.

**C3. Done when:**
- [x] The 31-seed mean is printed; the intercept changes only by 12.3's rule.
- [x] A full run (150 neighborhoods, rate 9, seeds 42, 7, 11) prints children per apartment and
      per building, the zero share, the maximum, the cohort shares and both invariants.
- [x] The calibration ranges, the invariants and the recovery test pass, or the failure is shown
      with its numbers.
- [x] Review findings reproduced and fixed.

**C4. Done when:**
- [x] The characterization fixtures are regenerated, and each diff is explained in 12.10.
- [x] The full test suite passes (output shown).
- [x] `docs/SIMPLIFIED_MODEL_PLAN.md` follows 12.1 and 12.4; `docs/archive/` stays as it is; the
      docs that wait for the reruns (R9) are listed.

**C5. Done when:**
- [x] The step is reviewed against 12.1–12.5 as a new reader; each finding is reproduced, then
      fixed.
- [x] Each new test fails under its own mutation (the old coefficients, the interaction's sign
      flipped, no cap, the old SDs).
- [x] The PR description is printed in the chat.

### 12.9 Session prompts

**The opening:**

```text
We are making the simulator realistic, step 3 (children per apartment and the building-size
scales), on branch feat/realistic-children. Read docs/SIMULATOR_REALISM_PLAN.md first: §1
decisions (R18–R24 are this step's), §12 the step (12.1 the model, 12.3 downstream, 12.4 the
config, 12.5 the tests, 12.8 your sub-task, 12.10 the record), and 11.9 for how step 2's
sub-tasks were recorded. Rules: do only this sub-task; the plan's values are decided (do not
re-derive them; if one fails a check, stop and show the evidence); scripts and their outputs go
in .mlflow-check/realism/ (git-ignored) and run with ~/.venvs/age-group-prediction/bin/python;
static checks (ruff, mypy with --cache-dir in that folder) before the tests; run each check
once; do not commit. At the stop: show the diff and the test output, tick the sub-task's "done
when" boxes and add its entry to 12.10, write the commit message in a text block (no
Co-Authored-By line), and print the next sub-task's prompt (this opening, a blank line, its
text) in one code block, naming the model to select.
```

| Sub-task | Text after the opening |
|---|---|
| C1 | `Implement C1: the two building-size SDs (12.4), the ICC threshold (12.5) and a check script against 12.2's building table.` |
| C2 | `Implement C2: the children model's config and validation (12.4), the log household-size transform, the design and the cap (12.1), with the unit, config and statistical tests (12.5) and a check script against 12.2's tables. Run an independent review subagent before the stop.` |
| C3 | `Implement C3: the intercept on 31 seeds (12.3), a full run on three seeds, the calibration ranges, the invariants and the recovery check. Run an independent review subagent before the stop.` |
| C4 | `Implement C4: regenerate the characterization fixtures, run the full test suite, and update the docs that describe the changed terms.` |
| C5 | `Implement C5: review the whole step against §12 as a new reader; reproduce each finding before fixing it; run a mutation check of the new tests; then write the PR description.` |

After the PR is merged: merge `main` into `docs/project-summary` and start the summary's S1c.3.

### 12.10 Record

#### Planning (2026-11-24, Fable 5.2)
- **Source:** the S1c.2 analysis and the user's two decisions (the children step; the
  building-size scales).
- **Runs:** in memory only (plan mode); no script was saved. C1 and C2 write the check scripts.
- **Candidates measured for the household-size relation:**
  - log-linear at 0.40 / 0.50 / 0.60: the lowest band stays at 0.29–0.42, and at 0.60 the top
    reaches 3.35;
  - proportional with exponent 1.15: 0.15 / 0.93 / 2.23; it grows faster than proportionally
    and adds a value;
  - childless size 1.5: the lowest band is 0.27.
- **The Fable consult** (independent, with its own draws):
  - its targets: 0.15–0.25, 0.90–0.95 and 2.0–2.4 children at household size 2.05, 3.2 and 5.0;
    slope 0.6–0.7 (R20);
  - the proportional form, 1.7 and exponent 1; a clip at 10; 0.25 / 0.15 with the ICC threshold
    at 0.30;
  - it advised dropping the interaction and noted that crowding argues for a negative one.
- **The user's choices:** the cap of 10; at least one interaction, possibly non-linear; the
  relations of 12.7 recorded as leads.
- **Chosen in the session:** crowding alone. The user left "both" (crowding and affordability)
  to the session's judgment of realism; affordability gave an unsupported room profile (12.7).
- **Not run:** the code itself; the cohort shares under the new counts (C3).

#### C1 (2026-11-24, Sonnet 5.5)
- **Config:** `configs/simulation.yml`: `apartments_neighborhood_log_sd` 0.20 to 0.25,
  `apartments_building_log_sd` 0.22 to 0.15. No source file changed.
- **Test:** the intraclass-correlation test of `test_building_statistics.py` asks for more than
  0.30 (was 0.15).
- **Check** (`.mlflow-check/realism/c1_building_check.py`, output `c1_building_check_output.txt`;
  20,000 neighborhoods, rate 9, seed 20261125). New column against 12.2: mean / SD / skew
  40.6 / 25.9 / 2.18 (same); percentiles 19 26 32 42 102 139 (same); clipped at 160 0.37%
  (same); ICC 0.379 (plan 0.375); texture variance between neighborhoods 0.74 (same);
  10th–90th inside one neighborhood 25–36 (same); correlations +0.20 / +0.15 / −0.13 (same).
  Old column: 40.7 / 26.1 / 2.19; 19 26 32 43 102 141; 0.41%; ICC 0.283; 0.45; 23–39.
  Small differences from 12.2 (ICC 0.379, old 10th–90th 23–39) are the estimators' rounding.
- **Building counts** at 150 neighborhoods, rate 9: seed 42 gives 1,523 and seed 7 gives 1,564,
  both unchanged.
- **Tests:** `tests/unit/test_building.py` and `tests/validation/test_building_statistics.py`:
  17 passed (`c1_pytest_output.txt`). `ruff check` and `mypy` clean. `ruff format --check`
  flags the test file for formatting that was already there (not the edited line); left as it is.

#### C2 (2026-11-24, Opus 5.5; review Fable 5.2)
- **Config** (`configs/simulation.yml`, `TotalChildrenSettings`): intercept −0.89,
  `childless_household_size` 1.7 (new), `household_size_coef` 1.0, `rooms_household_interaction_coef`
  −0.15, `max_children` 10 (new, `Field(ge=1)`; 0 and 2.5 are rejected). `Config` rejects a
  childless size at or above `neighborhood.household_size_min`.
- **Code:** a public `log_household_size_excess(values, reference, childless)` in `features.py`
  (exported from the package). It raises when a household size, or the reference, is at or below
  the childless size. The total-children design column `household_size_scaled` became
  `log_household_size_excess`, and the interaction is `rooms_centered` × that term. The count is
  `np.minimum(NB2 draw, max_children)`. The cohort stage and the room tilt keep
  `scale_household_size`. The recovery's expected key in `tests/validation/helpers.py` is renamed;
  the recovery test itself runs in C3.
- **Check** (`.mlflow-check/realism/c2_children_check.py`, output `c2_children_check_output.txt`;
  1,000 neighborhoods, rate 9, the totals replayed from the generator state before the stage).
  - On all three seeds the capped replay equals the simulator's counts, so the RNG order is
    unchanged.
  - The "old" column is today's children model on C1's buildings.

  | Seed 42 | Old | New | 12.2 |
  |---|---|---|---|
  | Band children (band H 2.08 … 4.98) | 0.50 0.58 0.71 0.87 1.08 1.36 1.95 | 0.23 0.43 0.66 0.90 1.19 1.50 2.03 | 0.20 0.42 0.66 0.92 1.20 1.54 2.03 |
  | Slope per person (bands / neighborhoods) | 0.50 / 0.48 | 0.62 / 0.61 | 0.61–0.63 |
  | Children ÷ (H − 1.7), relative to the middle band | 0.95–2.28 | 0.95–1.03 | 0.95–1.06 |
  | 6 / 3-room ratio by H band | 1.95 2.71 3.66 5.50 | 3.65 2.50 2.04 1.81 | 3.4–3.7, 2.6, 2.1, 1.7–1.8 |
  | Children at 3 / 6 rooms, H > 4.5 | 0.90 / 4.95 | 1.55 / 2.82 | 1.63 / 2.76 |
  | Mean; zero share; maximum | 0.880; 0.505; 25 | 0.879; 0.510; 10 | 0.87–0.88; 0.51–0.52; 10 |
  | Clipped draws; mean lost; at 10 | —; —; 0.04% | 0.04%; 0.11%; 0.07% | 0.03–0.04%; 0.1%; 0.07% |
  | Invariants (all / H > 4.5) | 0.984 / 1.00 | 1.000 / 1.00 | 0.995–1.00 / 1.00 |

  - Seeds 7 / 11, new band children: 0.23 / 0.21, 0.45 / 0.46, 0.66 / 0.66, 0.91 / 0.94,
    1.20 / 1.20, 1.57 / 1.52, 1.93 / 1.85.
  - Seeds 7 / 11, other values: mean 0.871 / 0.871; invariants 0.996 / 0.995 and 1.00.
  - The lowest band reads 0.21–0.23 against 12.2's 0.20, inside the 0.15–0.25 target. Its mean
    household size is 2.05–2.09 here.
- **Band edges** (12.5 gives none): 2.25, 2.625, 3.0, 3.45, 3.95, 4.5, chosen to reproduce
  12.2's band means.
- **Tests:**
  - `tests/validation/test_children_statistics.py` (new, seed 42) holds the five tests of 12.5.
  - On today's model (the check's "old" column) four of them fail. The level test does not
    fail, since the level is unchanged: it guards the intercept, and 12.5's "each fails" is too
    strong for it.
  - In `test_total_children_stage.py`, the contexts moved to 3.0 and 31, and these tests were
    added: the log term, the room differences at H = 4.0, the replayed draw clipped at the cap,
    every count at the cap under an intercept of 8, and the guards.
  - In `test_config.py`, a childless size of 1.8 or 2.0 and `max_children` of 0 or 2.5 are
    rejected. In `test_design.py`, the column list is renamed.
  - Results: 96 passed on the eight affected files (`c2_pytest_output.txt`); 25 passed after the
    review (`c2_pytest_after_review.txt`).
- **Static checks:** ruff and mypy show no new findings. Pre-existing findings were left as they
  are: the import sorting in `config.py`, `features.py` and `__init__.py`, the format of the
  older test files, and four mypy errors in `config.py`.
- **Review** (independent, Fable 5.2):
  - It ran 20 mutated copies of the tree and found no bugs; every source-level mutant was killed
    except for the four test gaps below.
  - Each gap was reproduced (`.mlflow-check/realism/c2_repro/repro.py`), then fixed:
    - The cap test read the cap from the config. With a cap of 1,000 it passed (maximum 24). It
      now uses the literal 10, and fails at 1,000.
    - The household-size slope test was arithmetic on two config numbers and never called the
      simulator. It now takes `compute_log_mu` at H = 3.0 and 4.3 and expects 1.15 / 1.0 /
      0.85 / 0.70.
    - The proportionality test read the childless size from the config. It now uses the literal
      1.7.
    - The `reference <= childless` guard had no test. One was added.
  - Nits: `log_household_size_excess` is now exported, and the module docstring is corrected.
    Left as they are: lax int coercion for `max_children` (as for the other fields), and no bound
    on `childless_household_size` beyond the cross-section check (NaN still ends in the
    non-finite error).
- **Not run:** the calibration, invariant and recovery tests, and the 31-seed intercept check
  (C3); the characterization fixtures (C4).

#### C3 (2026-11-24, Opus 5.5; review Fable 5.2)
- **No file changed but this plan:** the intercept stays **−0.89**.
- **The intercept on 31 seeds** (`.mlflow-check/realism/c3_intercept_seeds.py`, output
  `c3_intercept_seeds.out`; 150 neighborhoods, rate 9, seeds 42 and 0–29):
  - The mean averages **0.8788** (SD 0.0429, range 0.820–0.991). Seeds 42 / 7 / 11 give
    0.845 / 0.958 / 0.868. All equal 12.2.
  - The centring intercept is −0.8943, which rounds to −0.89. The average is inside 0.865–0.885,
    so 12.3's rule keeps the value.
  - The review reran the 31 seeds at −0.894 and got 0.8742; the cap does not disturb the
    centring.
- **The canonical config on the same 31 seeds:**
  - Mean 0.777–0.961 and zero share 0.490–0.547, none outside the ranges.
  - Oracle recovery's maximum error 0.021–0.172 (average 0.086). Seeds 11 and 24 are above 0.15,
    none above 0.20. Seed 42 is 0.033 (12.2 said 0.05, from the plan-mode replay).
  - The worst case is `log_household_size_excess` at seed 11 (0.172): the margin across seeds is
    thin, but the test runs seed 42 only (for C5).
- **Full run** (`c3_full_run_check.py`, output `c3_full_run_output.txt`; 150 neighborhoods,
  rate 9):

  | Run | Per apartment, mean / SD | Zero share | Max | Per building, mean / SD / max | Kindergarten / elementary / high school | Invariant share | $H > 4.5$ |
  |---|---|---|---|---|---|---|---|
  | B2, seed 42 (−0.88) | 0.872 / 1.229 | .507 | 19 | 35.3 / 28.0 / 250 | .398 / .336 / .266 | 0.973 | 1.64 |
  | seed 42 | 0.845 / 1.211 | .524 | 10 | 34.1 / 30.0 / 265 | .398 / .337 / .266 | 0.993 | 1.77 |
  | seed 7 | 0.958 / 1.297 | .481 | 10 | 37.5 / 31.8 / 305 | .409 / .338 / .253 | 1.000 | 1.47 |
  | seed 11 | 0.868 / 1.222 | .513 | 10 | 36.8 / 30.9 / 276 | .395 / .334 / .271 | 0.993 | 1.92 |

  - **Building totals:** they equal 12.6 (mean 34–38, SD 30–32, maximum 265–305). Over 31 seeds
    (the review): mean 32.9–38.8, SD 26.8–34.2, maximum averaging 309 with a worst of 571 (B2:
    284 and 525).
  - **Cohort shares** (not run in the planning): over 31 seeds the review measured .400 / .336 /
    .264, with kindergarten .388–.413 (B2 averaged .395). A small upward drift, the lead for
    step 4.
  - **The tail invariant on its test's setup** (1,000 neighborhoods, rate 3): seeds 42 / 7 / 11
    have 38 / 40 / 39 tail neighborhoods averaging 2.11 / 1.98 / 1.98 children. The pass share is
    0.974 / 1.000 / 0.974 against the threshold of 0.80. Over all neighborhoods it is 0.989–0.991.
    (12.2's 0.995–1.00 and 1.00 were measured at rate 9; one neighborhood fails at rate 3.)
  - **Apartments at the cap** (the review): 0.046% / 0.072% / 0.043%.
- **Canonical config at seed 42:** mean 0.849, zero share 0.506, oracle recovery 0.033; all
  pass.
- **Tests:**
  - `tests/unit` and `tests/validation -m "not slow"` (the calibration ranges, both invariants,
    the three statistical files): 1445 passed, 1 skipped, 1 xfailed, 19 deselected, in 1 min 42 s
    (`c3_pytest_output.txt`). The 6 warnings come from mlflow in `test_gate8_tracking.py`.
  - `tests/validation/test_recovery.py` (slow): 1 passed (`c3_pytest_recovery.txt`).
  - Not run: the characterization and notebook tests (C4).
- **Static checks:** no source or test file changed. Ruff shows 5 style findings on the two
  git-ignored scripts: implicit string concatenation copied from B2's script, and unused `noqa`.
  They were left as they are.
- **Review** (independent, Fable 5.2):
  - It reproduced the numbers with its own code through the public pipeline: the 31-seed block,
    the centring, seed 42's full row, both invariants and the canonical block.
  - It found no bug, no gap, and no pin of −0.88 or of the old level or maximum. Tracked files in
    `src/`, `tests/` (without characterization), `checks/` and `configs/` were searched.
  - Its observations are recorded above: the invariants at rate 3, the recovery margin, the
    cohort drift, and the 31-seed building totals.

#### C4 (2026-11-24, Sonnet 5.5)
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`), regenerated by
  `.mlflow-check/realism/c4_regenerate_eda_fixture.py` after it reproduced the old file byte for
  byte. 5 fields changed, 46 did not (`c4_fixture_diff.txt`):
  - `config.content_sha256`: `configs/simulation.yml` changed (C1, C2);
  - `final_dataframe.sha256` and the two summary hashes (`cohort_share_describe_sha256`,
    `feature_target_correlations_sha256`): every draw after the building sizes changed;
  - `summaries.targets` (against step 2's fixture):

    | Target | Mean | SD | Max | Zero share |
    |---|---|---|---|---|
    | Kindergarten | 14.03 → 13.56 | 12.0 → 12.3 | 99 → 97 | 0.8% → 2.5% |
    | Elementary | 11.87 → 11.48 | 9.7 → 10.6 | 82 → 95 | 0.3% → 1.9% |
    | High school | 9.39 → 9.07 | 8.6 → 9.4 | 91 → 96 | 1.8% → 3.2% |
    | Total | 35.29 → 34.10 | 28.0 → 30.0 | 250 → 265 | 0% → 0.3% |

    The total's mean and SD equal C3's full run at seed 42 (34.1 / 30.0 / 265). More buildings
    sit near zero children where households are small. The spread grows with the building-size
    scales and the household-size slope (12.6).
  - **Not changed:** `final_dataframe.shape` (1523 rows) and the building-count statistics; the
    building counts are drawn first. All nine quality checks are still true.
- **Pinned counts**, measured (`c4_measure_pins.py`): **none changed**. Rows 1523 (seed 42) and
  1564 (seed 7), split 913/305/305, `n_train_val` 1218, wrong second share 974/244/305, whole
  table to the second call 1142/381/305. No test file needed an edit.
- **Full suite**, no marker filter (slow, calibration and notebook tests included): 1533 passed,
  1 skipped, 1 xfailed, in 11 min 31 s (`c4_pytest_output.txt`). No source or test file changed,
  so no static check ran.
  - The slow NUTS recovery test emits the same `RuntimeWarning` as in N3 and B3, with the same
    numbers (worst R-hat 1.086, effective sample size 25.7), and passes. Steps 2 and 3 did not
    change them.
  - The other warnings are mlflow's integer-schema hint in two tracking tests.
- **Docs:** `docs/SIMPLIFIED_MODEL_PLAN.md` now follows 12.1 and 12.4:
  - The building table and the size formulas: the SDs 0.25 and 0.15.
  - Step 4:
    - the intercept −0.89;
    - the household-size term $x_j=\log((H_j-1.7)/1.3)$ with coefficient 1.0;
    - the crowding interaction −0.15 on $Room_{c,i}\,x_j$;
    - the cap: $N_i=\min(\mathrm{NB2},10)$;
    - the coefficient table, the interaction text (slopes 1.15 / 1.00 / 0.85 / 0.70), and the
      statistical-check rows for the household-size and crowding checks.
  - The note that marks the neighborhood and outcome sections as stale now says that Step 4's
    total-children model is current.
  - `docs/archive/` is untouched.
- **Still stale until the reruns (R9), left as they are:**
  - In `docs/SIMPLIFIED_MODEL_PLAN.md`: the neighborhood section, the SES² line (0.05; the config
    has had 0 since step 1), the cohort step, and the statistical-check ranges for mean children
    (0.40–0.60) and zero share (60–75%).
  - A grep of `README.md`, `notebooks/` and the six docs of B3's list for the old column
    `household_size_scaled`, `household_size_coef`, `rooms_household_interaction` and
    `log_sd` finds no hit outside `docs/SIMPLIFIED_MODEL_PLAN.md`, `docs/SIMULATOR_REALISM_PLAN.md`
    and `src/`.
  - `FEATURE_TRANSFORMATIONS.md`, `HYPERPARAMETER_TUNING.md`, `INDEPENDENT_COHORT_MODELS.md`,
    `MLFLOW_RUNS.md`, `PARAMETER_REFERENCE.md` and `DATA_GENERATION_PLAN.md` still hold numbers
    from the earlier simulator (the total-stage pair's ground truth now has the household-size
    term on a log scale and the opposite interaction sign); they are redone at the reruns.

#### C5 (2026-11-24, Fable 5.2)
The whole step (`git diff main...HEAD`, 14 files) read against 12.1–12.5.
- **No defect in the model or the config.**
  - The log term, the interaction on that term, the clip after the draw (no extra draw) and the
    RNG order match 12.1.
  - The fields, the cross-section check, `max_children` of at least 1 and the runtime guard
    match 12.4.
  - The intercept is −0.89, and each test of 12.5 exists.
  - The cohort stage and the room tilt keep the scaled household size.
- **Does each new test fail under its own mutation?**
  `.mlflow-check/realism/c5_review_check.py` (output `c5_review_check_output.txt`).
  - **The statistical tests**, called on their own draw under a config override (1,000
    neighborhoods, rate 9, seed 42; the ICC test on 20,000 neighborhoods):

    | Mutation | Tests that fail |
    |---|---|
    | none (the config) | 0 |
    | the old model: 0.30 on $\tilde H$, +0.10 on rooms × $\tilde H$, −0.88, no cap | 4: small households, proportionality, crowding, the cap (maximum 25) |
    | `household_size_coef` 0.30 on the new term | small households, proportionality, the level (0.794) |
    | `rooms_household_interaction_coef` +0.15 | crowding |
    | `rooms_household_interaction_coef` 0 | crowding |
    | `max_children` 1000 | the cap (maximum 24) |
    | `intercept` −0.60, and −1.20 | the level (1.171, and 0.647) |
    | the old SDs (0.20 / 0.22) | buildings of one neighborhood are alike |

  - **The unit and config tests** read the config file, so each mutation is one source edit on a
    copy of the tree (`test_total_children_stage.py`, `test_config.py`, `test_design.py`; 63
    pass unmutated):

    | Source mutation | Tests that fail |
    |---|---|
    | no `np.minimum` in `sample_total_children` | the replayed draw; every count at the cap |
    | the interaction's sign flipped in the design | the slopes by room; the room differences |
    | the scaled term in place of the log term | the slopes by room; the room differences; the household-size guard (2) |
    | the household-size guard removed | the household-size guard (2) |
    | the reference guard removed | the reference guard |
    | the `Config` cross-section check removed | the childless-size config test (2) |
    | `Field(ge=1)` removed from `max_children` | `max_children` of 0 |

  Every mutation fails at least one test, so no test body is changed.
- **Fixed** (docs and one docstring):
  - This plan's status header said step 2 awaited its PR and step 3's next was C0.
  - `docs/README.md`: the row for this plan said "steps 3–4 outlined".
  - 12.5 said each statistical test fails on today's model; the level test does not (C2).
  - `tests/validation/test_children_statistics.py`: a broken line wrap in the module docstring.
- **Checked, left:**
  - **The recovery margin** (C3's item): the largest error is 0.172 at seed 11 against the
    tolerance of 0.20; the test runs seed 42 (0.033). 12.2 keeps 0.20.
  - **The tail invariant's threshold** (B4's item): the pass share is 0.974–1.000 against 0.80
    (C3). 12.5 keeps it; it now guards only against a gross error.
  - `docs/SIMPLIFIED_MODEL_PLAN.md` still shows `+0.05 SES²` in Step 4's formula and defines
    $HH_{0.5}$ with 2.6 in its §5. Both are on C4's list for the reruns (R9).
- **Static checks:** on the step's 10 source and test files, ruff reports 5 findings (import
  order, `__all__` order, two `collections.abc` imports) and mypy the same 4 as C2, in
  `config.py`. They are the pre-existing findings C2 recorded.
- **Tests:** `tests/validation/test_children_statistics.py`: 5 passed (`c5_pytest_output.txt`).
  The full suite was not rerun: C5 changed no source, config or test body, and C4's run gave
  1533 passed.

## 13. Step 4: the cohort split

Decided on 2026-11-25 from the project summary's S1c.3 analysis
(`docs/PROJECT_SUMMARY_PLAN.md` §9 on `docs/project-summary`). Decisions R25–R30 (§1).

### 13.1 The model

$r_i$ is the apartment's rooms; $D_j$, $M_j$ and $H_j$ are the neighborhood's daycares, median
age and household size; $P_j = 1$ where the neighborhood's school is planned, else 0.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | Building effect | $v_b \sim \mathcal N(0,\ 0.20^2)$ | unchanged: a building fills with one generation of families |
| 2 | Score | $\theta_i = 0.20\,(r_i - 4) - 0.20\,(1 - e^{-D_j/3}) + 0.25\,\dfrac{M_j - 31}{10} + 0.05\,\dfrac{H_j - 3.0}{0.75} - 0.25\,P_j + v_b$ | a positive score means older children. Rooms: families move to larger apartments as the children grow. Planned school: a new neighborhood holds young families |
| 3 | Probabilities | the softmax of $\log 0.225 - 1.0\,\theta_i$ (kindergarten), $\log 0.385$ (elementary), $\log 0.390 + 1.1\,\theta_i$ (high school) | the form is unchanged; only the three shares move |
| 4 | Counts | a multinomial of the apartment's total over the three cohorts | unchanged |

- **Replaced:** the room coefficient 0.30, the household-size coefficient 0.15, the reference
  shares 0.40 / 0.35 / 0.25.
- **Removed:** the bonus $+0.12\,\max(r_i - 4, 0)\,\max\!\big(\tfrac{M_j - 31}{10}, 0\big)$.
- **RNG order unchanged:** one effect per building, then one multinomial per apartment. Every
  draw up to the totals is the same for a seed, so the building totals do not change; only the
  split between the three targets does.
- **The reference apartment** ($\theta = 0$): 4 rooms, no daycares, median age 31, household size
  3.0, no planned school, building effect 0. Its shares are 22.5 / 38.5 / 39.0%. The
  population's are about 27 / 38 / 35%, because the mean score is about −0.14: the average
  neighborhood has daycares (about −0.12) and a fifth have a planned school (about −0.05).

### 13.2 Calibration

All runs in memory (plan mode), the new model replayed on the simulator's own draws: 1,000
neighborhoods, rate 9. The consult used seeds 42 / 7 / 11 / 2026 / 123, the session seeds
42 / 7 / 11; the two agree within a point wherever both measured. The numbers below are the
consult's, on seed 42 unless a range is given: expected shares in %, weighted by children,
kindergarten / elementary / high school. The targets are from memory (R10).

| Quantity | Today | New | Target (confidence) |
|---|---|---|---|
| Overall, five seeds | 39.8–40.4 / 33.5–33.7 / 26.1–26.5 | 26.7–27.1 / 38.0–38.1 / 34.8–35.3 | 27 / 38 / 35 (high, ±1 point) |
| Household size over 4.5 | 39 / 34 / 27 | 31 / 39 / 30 | 31 / 38 / 30 in Haredi areas (medium); Arab towns nearer 25–26 / 38 / 36–37 (medium) |
| Household size under 2.25 | 38 / 34 / 29 | 22 / 37 / 42 | 22–26 / 37 / 37–41 where the area is old (low) |
| Kindergarten at 3 / 4 / 5 / 6 rooms | 53 / 43 / 32 / 22 | 35 / 28 / 22 / 17 | a gap of 10–15 points, at most about 18 (low-medium) |
| Planned school against the others at the same median-age mix | 41 / 33 / 25 against 40 / 34 / 26 | 34 / 39 / 28 against 26 / 38 / 36 | kindergarten +6 to +10 points, high school −6 to −10 (low-medium) |
| Kindergarten, median age under 24 to over 38 | 43 to 31 | 33 to 19, falling in every band | right direction (high) |
| Kindergarten, existing school against none | 40 against 39 | 26 against 24 | no known direct effect (low) |
| Kindergarten, buildings of 60 or more apartments against smaller | +0.2 points | −0.7 to 0 points on five seeds | ambiguous; no term |
| SD of a building's expected kindergarten share (from the features alone) | 0.085 (0.053) | 0.078 (0.054) | cannot be calibrated |

**Household size** (the neighborhood's household-size band):

| Band | under 2.25 | 2.25–2.625 | 2.625–3.0 | 3.0–3.45 | 3.45–3.95 | 3.95–4.5 | over 4.5 |
|---|---|---|---|---|---|---|---|
| Today | 38 / 34 / 29 | 38 / 34 / 29 | 40 / 34 / 27 | 40 / 34 / 26 | 41 / 34 / 26 | 41 / 34 / 25 | 39 / 34 / 27 |
| New (+0.05) | 22 / 37 / 42 | 23 / 37 / 40 | 25 / 38 / 37 | 26 / 38 / 36 | 28 / 38 / 34 | 31 / 39 / 31 | 31 / 39 / 30 |
| At +0.10 | 24 / 38 / 39 | 24 / 37 / 38 | 26 / 38 / 36 | 27 / 38 / 35 | 28 / 38 / 34 | 29 / 38 / 33 | 28 / 38 / 34 |

At +0.10 the top band is at the national average and below the band under it, so there is no
tilt to the young.

**Planned school:** planned neighborhoods are only slightly younger (median age 29.8 against 30.1
with an existing school and 32.2 with none), so matching the age mix moves the comparison by
half a point. Inside each median-age band the kindergarten gap is 5.8–8.7 points.

**Candidates not taken:**
- **Reference shares of exactly 0.27 / 0.38 / 0.35** with the other new values realize
  31.7 / 37.1 / 31.2 on all five seeds.
- **Rooms:** 0.15 gives kindergarten 33 / 28 / 24 / 20 (a 13-point gap, the centre of the
  target); 0.25 gives 37 / 29 / 22 / 16 (the session's draw). 0.20 keeps more signal in the room
  mix.
- **Planned school:** −0.35 gives 36% kindergarten in planned neighborhoods, which reads as a
  brand-new neighborhood and is too strong for a fifth of all areas. −0.40 gives 38% against 24%
  (the session's draw).
- **Household size:** +0.075 gives kindergarten 23% to 30% from the lowest to the top band (the
  session's draw, six bands).

**Smaller draws** (realized shares from a multinomial on the replayed probabilities):

| Draw | Today | New |
|---|---|---|
| 150 neighborhoods, rate 9, seed 42 | 39.8 / 33.7 / 26.6 | 26.7 / 38.5 / 34.8 |
| 150 neighborhoods, rate 9, seed 7 | 40.9 / 33.8 / 25.3 | 27.6 / 38.3 / 34.1 |
| 150 neighborhoods, rate 9, seed 11 | 39.5 / 33.4 / 27.1 | 26.5 / 38.2 / 35.4 |
| The canonical config (60 neighborhoods, rate 3), seed 42 | 40.3 / 33.5 / 26.2 | 26.3 / 38.5 / 35.2 |
| The canonical config, the mean of 30 other seeds | 40.0 / 33.7 / 26.3 | 27.1 / 38.0 / 34.9 |
| The canonical config, the range over those 30 seeds | kindergarten 38.7–42.8 | kindergarten 24.7–28.9, high school 31.7–37.9 |

### 13.3 Downstream consistency

- **Nothing in the totals changes:** the children intercept, the calibration ranges, both
  invariants of §5 and the recovery test are untouched.
- **K1 re-verifies the reference shares with the code.** They change from 0.225 / 0.385 / 0.390
  only if the five-seed mean of a realized share (1,000 neighborhoods, rate 9, seeds
  42 / 7 / 11 / 2026 / 123) is more than 1 point from 27 / 38 / 35.

### 13.4 The config schema (`cohort` section)

```yaml
cohort:
  room_coef: 0.20                # was 0.30
  daycare_coef: -0.20
  median_age_coef: 0.25
  household_size_coef: 0.05      # was 0.15
  planned_school_coef: -0.25     # new: a new, growing neighborhood holds younger children
  building_effect_sd: 0.20
  kindergarten_lifecycle_slope: -1.0
  highschool_lifecycle_slope: 1.1
  # The reference apartment's probabilities (theta = 0: 4 rooms, no daycares, median age 31,
  # household size 3.0, no planned school). The population's split is about 27 / 38 / 35%.
  reference_shares:
    kindergarten: 0.225          # was 0.40
    elementary: 0.385            # was 0.35
    highschool: 0.390            # was 0.25
```

- **Removed:** `room_age_positive_interaction_coef`. **Added:** `planned_school_coef`
  (`total_children` has a field of the same name; the sections are separate).
- **No new validation:** unknown keys are already rejected, and the shares are already checked
  for their labels, signs and sum.
- **Code** (`CohortCompositionSimulator` in `src/student_simulator/outcomes.py`): the lifecycle
  features lose `rooms_median_age_positive_interaction` and gain `school_planned`, the same dummy
  the total-children design builds; the coefficient map follows; the docstring of
  `sample_cohorts` names the planned school.
- **Removed as unused (R28):** `positive_part` and `positive_part_interaction` in
  `src/student_simulator/features.py`, their exports in `src/student_simulator/__init__.py` and
  their test in `tests/unit/test_transforms.py`. The simulator never called them; the bonus used
  `np.maximum` directly.

### 13.5 The tests

**New statistical tests** (`tests/validation/test_cohort_statistics.py`, in the form of
`test_children_statistics.py`: 1,000 neighborhoods, rate 9, a fixed seed, the stages through the
cohorts; realized shares; shapes and signs only). The numbers are realized shares over the
consult's five seeds:

| Test | Assertion | Today | New |
|---|---|---|---|
| The level | kindergarten in 0.24–0.30, elementary in 0.35–0.41, high school in 0.32–0.38 | .40 / .34 / .26 | .27 / .38 / .35 |
| A planned school holds younger children | planned minus the others: kindergarten over +0.04 and high school under −0.04, overall and where the median age is 28–34 | +0.01 to +0.02; −0.01 to −0.02 | +0.07 to +0.09; −0.09 |
| Large households tilt to the young | kindergarten where household size is over 4.5, minus the 3.0–3.45 band, over 0.02 | −0.003 to −0.015 | +0.039 to +0.051 (about +0.012 at 0.10) |
| The room gap is moderate | kindergarten at 3 rooms minus 6 rooms in 0.08–0.22 (not 0.24: today's 0.30 gives 0.242, a margin of 0.002), and falling with every room | 0.295–0.310 | 0.171–0.176 |
| Older areas hold older children (guard) | kindergarten falls over six median-age bands, with a gap over 0.06 | 0.095–0.119 | 0.125–0.141 |
| Building size has no effect (guard) | kindergarten in buildings of 60 or more apartments, minus the smaller ones, under 0.03 in size | 0.000 to +0.003 | −0.007 to 0.000 |
| Buildings differ (guard) | the SD of the kindergarten share over buildings with 20 or more children in 0.07–0.14 | 0.113–0.115 | 0.104–0.107 |

The first four fail on today's model; the three guards pass on both.

**Unit tests:**
- `tests/unit/test_design.py`: the two column lists become `rooms_centered`,
  `daycare_saturation`, `median_age_scaled`, `household_size_scaled`, `school_planned`; the
  positive-quadrant test is replaced by one on the dummy (1 for planned, 0 for existing and
  none).
- `tests/unit/test_cohort_aggregation_stage.py`:
  - the scores of two apartments that differ only in the planned school differ by −0.25;
  - the reference apartment with a zero building effect gets exactly the reference shares;
  - a planned school raises the kindergarten probability and lowers the high-school one.
- `tests/unit/test_config.py`: `cohort.room_age_positive_interaction_coef` is rejected as an
  unknown key; a config without `cohort.planned_school_coef` is rejected.

**Unchanged and still required:** the existing cohort unit tests (the sums, the zero totals, the
extreme scores, the RNG convention), `test_children_statistics.py`, the calibration ranges, the
invariants and the recovery test.

**Characterization:** the EDA fixture is regenerated in K2. The row and split pins are expected
to stay (the building counts and totals do not change); K2 measures them.

### 13.6 Effects on the benchmark

- **Kindergarten becomes the rarest target.** On the canonical config at seed 42 (250 buildings)
  the mean count per building is 8.7 / 12.7 / 11.7 (today 13.3 / 11.1 / 8.7), and the buildings
  with fewer than 3 in a cohort are 18% / 5% / 5% (today 5% / 6% / 16%). No cohort is rarer than
  high school is today. The benchmark fits were not rerun.
- **`school_status` now has a ground truth in the split,** next to its small one in the total.
- **The room mix carries less of the split** (a 17-point kindergarten gap, not 30) **and
  household size more** (22% to 31% kindergarten; flat today).
- **The median-age profile steepens a little** (kindergarten 33% to 19% against 43% to 31%),
  because household size no longer cancels it.
- **The rooms × median-age interaction of the composition models loses its ground truth.**
  `docs/FEATURE_TRANSFORMATIONS.md` is revised at the reruns (R9).
- **Building totals do not change.**

### 13.7 Leads, not in this step

- **A building-size term:** reality is ambiguous (towers are newer, but renewal towers return
  older owners), and the type is hidden (R12).
- **An existing-school term:** existing is already 1–2 points more kindergarten than none through
  household size and median age, and no target contradicts that.
- **Rooms at 0.15:** a 13-point gap, the centre of the target.
- **The large-household tilt is a Haredi effect.** Arab towns sit near the national split; the
  model has one household-size axis and cannot tell them apart.
- **Shares by daycare count** were not profiled under the new model (today: kindergarten 35%
  with none, 42% with 5–7).

### 13.8 Step 4 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| K0 | This plan committed on `feat/realistic-cohorts` | user | no | |
| K1 | The cohort model: the config and the score (13.1, 13.4), the helpers' removal, the unit, config and statistical tests (13.5), a check script against 13.2 on five seeds with 13.3's rule | Opus 5.5 | yes | yes |
| K2 | Regenerate the EDA fixture and measure the pins; the full test suite; update the docs that describe the cohort step | Sonnet 5.5 | no | yes |
| K3 | An independent review of the whole step against §13, with a mutation check of the new tests (C5's form), then the PR description | Fable 5.2 | is the review | yes |

Why these models: K1 changes the source, the schema and the tests together, and gets an
independent review. K2 is mechanical and follows C4's scripts. K3 is the one read not anchored
on the implementation. The step has no separate level sub-task (step 3's C3): the reference
shares are checked inside K1, because nothing in the totals moves.

**K1. Done when:**
- [x] `cohort` and `CohortSettings` follow 13.4; the two helpers and their test are gone.
- [x] The score follows 13.1; the RNG order is unchanged; the building totals at 150
      neighborhoods, rate 9, seeds 42 and 7 equal `main`'s.
- [x] The unit, config and statistical tests of 13.5 pass.
- [x] A check script prints 13.2's tables on the five seeds; the reference shares change only by
      13.3's rule.
- [x] Review findings reproduced and fixed.

**K2. Done when:**
- [x] The EDA fixture is regenerated, and each diff is explained in 13.10 (expected: the config
      hash, the dataset hash, the cohort summaries; not the total's).
- [x] The pins are measured; the full test suite passes (output shown).
- [x] `docs/SIMPLIFIED_MODEL_PLAN.md`'s cohort step follows 13.1 and 13.4, and `docs/README.md`'s
      row for this plan is current; `docs/archive/` stays as it is; the docs that wait for the
      reruns (R9) are listed.

**K3. Done when:**
- [x] The step is reviewed against 13.1–13.5 as a new reader; each finding is reproduced, then
      fixed.
- [x] Each new test fails under its own mutation: today's values; the planned-school coefficient
      0; household size 0.10 and 0.15; rooms 0.30; reference shares 0.27 / 0.38 / 0.35. The
      restored bonus is expected to fail nothing; that is recorded.
- [x] The PR description is printed in the chat.

### 13.9 Session prompts

**The opening:**

```text
We are making the simulator realistic, step 4 (the cohort split), on branch
feat/realistic-cohorts. Read docs/SIMULATOR_REALISM_PLAN.md first: §1 decisions (R25–R30 are
this step's), §13 the step (13.1 the model, 13.3 downstream, 13.4 the config, 13.5 the tests,
13.8 your sub-task, 13.10 the record), and 12.10 for how step 3's sub-tasks were recorded.
Rules: do only this sub-task; the plan's values are decided (do not re-derive them; if one fails
a check, stop and show the evidence); scripts and their outputs go in .mlflow-check/realism/
(git-ignored) and run with ~/.venvs/age-group-prediction/bin/python; static checks (ruff, mypy
with --cache-dir in that folder) before the tests; run each check once; do not commit. At the
stop: show the diff and the test output, tick the sub-task's "done when" boxes and add its entry
to 13.10, write the commit message in a text block (no Co-Authored-By line), and print the next
sub-task's prompt (this opening, a blank line, its text) in one code block, naming the model to
select.
```

| Sub-task | Text after the opening |
|---|---|
| K1 | `Implement K1: the cohort model's config and score (13.1, 13.4), the removal of the two positive-part helpers, the unit, config and statistical tests (13.5) and a check script against 13.2's tables on five seeds, with 13.3's rule for the reference shares. Run an independent review subagent before the stop.` |
| K2 | `Implement K2: regenerate the EDA fixture and measure the pins, run the full test suite, and update the docs that describe the cohort step.` |
| K3 | `Implement K3: review the whole step against §13 as a new reader; reproduce each finding before fixing it; run a mutation check of the new tests; then write the PR description.` |

After the PR is merged: merge `main` into `docs/project-summary` and start the summary's S1c.4.

### 13.10 Record

#### Planning (2026-11-25, Fable 5.2)
- **Source:** the S1c.3 analysis and the user's decision (R25), with the scope it set: the level,
  a planned-school term, the bonus dropped, the household-size and room coefficients re-checked.
- **Runs:** in memory only (plan mode); no script was saved. K1 writes the check script.
- **The session's candidates** (seed 42, the reference shares re-solved for each): rooms
  0.20 / 0.25 / 0.30, household size 0.05 / 0.075 / 0.10, planned school −0.20 / −0.30 / −0.40.
- **The Fable consult** (independent, its own draws on five seeds; it reproduced the S1c.3
  numbers on seed 42):
  - its targets are 13.2's last column; the large-household tilt is a Haredi effect only;
  - rooms 0.20 (0.15 also defensible), household size 0.05, planned school −0.25, reference
    shares 0.225 / 0.385 / 0.390 (solved: 0.2256 / 0.3841 / 0.3903);
  - no building-size term and no existing-school term; the median-age and daycare terms, the
    slopes and the building effect's SD stay;
  - the tests of 13.5 and the rarest-cohort numbers of 13.6.
- **Two departures from the scope,** found by the session and the consult independently:
  - **The reference shares are not 27 / 38 / 35.** S1c.3's "28 / 37 / 36 realized" held for
    today's other values; the planned-school term and the lower household-size coefficient move
    the level to 31.7 / 37.1 / 31.2.
  - **Household size is +0.05, not about +0.10.** S1c.3's estimate was made before the level was
    re-centred; at +0.10 the top band is at the national average.
- **The user's choices** (asked with the measurements): household size +0.05, rooms +0.20,
  planned school −0.25.
- **Chosen in the session:** the two unused helpers go with the bonus (R28).
- **Not run:** the code itself; the benchmark fits; the EDA fixture; shares by daycare count
  under the new model.

#### K1 (2026-11-25, Opus 5.5; review Opus 5.5)
- **Config** (`configs/simulation.yml`, `CohortSettings`): `room_coef` 0.20,
  `household_size_coef` 0.05 (it gained the section's missing comment line),
  `planned_school_coef` −0.25 (new), reference shares 0.225 / 0.385 / 0.390 with 13.4's comment;
  `room_age_positive_interaction_coef` removed. No new validation.
- **Code:** the lifecycle features lose `rooms_median_age_positive_interaction` and gain
  `school_planned` (last), built like the total-children dummy; the coefficient map follows, and
  `sample_cohorts`'s docstring names the planned school. The RNG order is untouched.
  `positive_part` and `positive_part_interaction` are gone from `features.py`, the package exports
  and `test_transforms.py`. `docs/MODULE_REFERENCE.md`'s `features.py` row drops them and gains the
  missing `log_household_size_excess`; the export count is corrected to 29 (it read 27, against 31
  on `main`).
- **Check** (`.mlflow-check/realism/k1_cohort_check.py`, output `k1_cohort_check_output.txt`;
  `main` exported to `k1_main/` and loaded as `student_simulator_main`).
  - At 150 neighborhoods, rate 9, seeds 42 and 7: every non-cohort dataset column, the
    per-building totals, both building-effect columns and the neighborhood effects equal `main`'s
    (all True); only the cohort counts differ.
  - 13.2's tables on seeds 42 / 7 / 11 / 2026 / 123 reproduce within a point everywhere, for
    today and new. Seed 42, expected (realized) %:

  | Seed 42 | Today | New | 13.2 (new) |
  |---|---|---|---|
  | Overall | 40.1 / 33.6 / 26.3 | 27.0 / 38.1 / 34.9 (27.1 / 38.1 / 34.8) | 26.7–27.1 / 38.0–38.1 / 34.8–35.3 |
  | Household size under 2.25 / over 4.5 | 38 / 34 / 29; 39 / 34 / 27 | 22 / 37 / 42; 31 / 39 / 30 | 22 / 37 / 42; 31 / 39 / 30 |
  | Kindergarten at 3 / 4 / 5 / 6 rooms | 52.7 / 42.7 / 32.0 / 22.4 | 34.6 / 28.2 / 22.4 / 17.4 | 35 / 28 / 22 / 17 |
  | Planned against the others at its age mix | 41.1 / 33.4 / 25.4 against 40.1 / 33.6 / 26.2 | 33.6 / 38.5 / 27.8 against 25.8 / 38.1 / 36.1 | 34 / 39 / 28 against 26 / 38 / 36 |
  | Kindergarten gap inside each age band | −1.5 to 1.8 | 5.8 to 8.6 | 5.8–8.7 |
  | Kindergarten, median age under 24 to over 38 | 43.2 to 31.2 | 32.9 to 18.8, falling in every band | 33 to 19 |
  | Kindergarten, existing against none | 40.0 against 39.2 | 25.7 against 24.1 | 26 against 24 |
  | 60 or more apartments minus smaller | +0.21 points | −0.21 (five seeds −0.62 to −0.21) | −0.7 to 0 |
  | SD of a building's expected kg share (features only) | 0.085 (0.053) | 0.078 (0.054) | 0.078 (0.054) |
  | Median age planned / existing / none | 29.8 / 30.1 / 32.2 | same | 29.8 / 30.1 / 32.2 |

  - The seven assertions on all five seeds: today fails the first four and passes the three
    guards; new passes all seven (planned-school gap +0.079 to +0.087 overall, +0.070 to +0.085 at
    median age 28–34; household tilt +0.039 to +0.051; room gap 0.171–0.176; age gap 0.125–0.141;
    building size −0.007 to 0.000; building SD 0.104–0.107).
  - **13.3's rule:** the five-seed mean realized share is 27.0 / 38.1 / 35.0 (−0.02 / +0.06 /
    −0.04 points): KEEP; the reference shares stay 0.225 / 0.385 / 0.390.
  - Smaller draws, new: 26.7 / 38.5 / 34.8, 27.6 / 38.3 / 34.1 and 26.5 / 38.2 / 35.4 at 150
    neighborhoods (seeds 42 / 7 / 11); 26.3 / 38.5 / 35.2 on the canonical config at seed 42;
    seeds 0–29 mean 27.1 / 38.1 / 34.8, kindergarten 24.7–28.9, high school 31.7–37.9. Today's
    column matches 13.2's to the decimal.
- **Band edges** (13.5 gives none for median age): 24, 28, 31, 34, 38, chosen in K1; they
  reproduce 13.5's numbers. The household-size bands are 12.10's (2.25 … 4.5).
- **The room-gap edge is 0.22, not 0.24** (user): today's coefficient gives 0.242, a margin of
  0.002 above 13.5's edge; the new model gives 0.171–0.176. K3's mutation of rooms 0.30 now fails
  with room to spare.
- **Tests:**
  - `tests/validation/test_cohort_statistics.py` (new, seed 42): the seven tests of 13.5, the
    plan's numbers as literals, realized shares from `simulate_stages`.
  - `test_cohort_aggregation_stage.py`: the reference apartment gets 0.225 / 0.385 / 0.390 (no
    school and an existing one); a planned school moves the score by −0.25 and the split younger;
    after the review, each of the five score terms against 13.1 written as literals.
  - `test_config.py`: the removed bonus is rejected as an unknown key; a config without
    `cohort.planned_school_coef` is rejected. `test_design.py`: the column lists end in
    `school_planned`; the positive-quadrant test is replaced by one on the dummy.
  - Results: 101 passed and 1 failed on the ten files (`k1_pytest_output.txt`). The failure was
    the missing-field test's own precondition: `tower_planned_school_coef:` also contains the
    searched text; it now counts `"\n  planned_school_coef:"` (1 passed,
    `k1_pytest_config_fix.txt`). 58 passed after the review (`k1_pytest_after_review.txt`).
- **Static checks** (`k1_static_checks.txt`): no new findings. Pre-existing: ruff's import
  sorting (`__init__.py`, `config.py`, `test_cohort_aggregation_stage.py`, `test_transforms.py`),
  the unsorted `__all__`, `typing` imports (`config.py`, `features.py`), an unused import in
  `test_cohort_aggregation_stage.py`, the format of six older files, and mypy's four errors in
  `config.py`.
- **Review** (independent, Opus 5.5; mutated copies of the tree, `k1_review/`): no bugs; the score
  equals 13.1 to 1e-16, the RNG order and the five-seed level agree with the check.
  - Each finding was reproduced (`.mlflow-check/realism/k1_repro/`), then fixed:
    - **Household size was not pinned from below:** at coefficients 0 and −0.05 every test
      passed (the tilt is +0.080 and +0.128: the direct term leans older, and the young tilt comes
      through median age and daycares). Fixed by the score-term unit test, which fails at
      household size 0 and −0.05, rooms 0.25, daycares 0, planned school 0 and median age 0.
    - **Rooms 0.25 and daycares 0 were loosely pinned:** closed by the same test.
    - Nits: the missing comment line above `household_size_coef`; the module reference's export
      count and its missing `log_household_size_excess`.
  - Left as it is: the missing-field test removes the literal line `planned_school_coef: -0.25`,
    so a changed value breaks its precondition rather than its claim; the other config tests edit
    the text the same way.
  - Restoring the bonus fails only the two column-list tests, as 13.8 expects for K3.
- **Not run:** the characterization tests (their fixture is stale until K2) and the full suite
  (K2). `docs/SIMPLIFIED_MODEL_PLAN.md` still describes the bonus (K2).

#### K2 (2026-11-25, Sonnet 5.5)
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`), regenerated by
  `.mlflow-check/realism/k2_regenerate_eda_fixture.py` after it reproduced the old file byte for
  byte. Sanity step: `main`'s code (`k1_main/` export, `k2_old_sanity.py`) also reproduces the
  committed fixture exactly (`k2_old_sanity_output.txt`). 5 fields changed, 46 did not
  (`k2_fixture_diff.txt`):
  - `config.content_sha256`: `configs/simulation.yml` changed (K1);
  - `final_dataframe.sha256` and the two summary hashes (`cohort_share_describe_sha256`,
    `feature_target_correlations_sha256`): the cohort counts changed;
  - `summaries.targets` (against step 3's fixture):

    | Target | Mean | SD | Max | Zero share | Median |
    |---|---|---|---|---|---|
    | Kindergarten | 13.56 → 9.11 | 12.3 → 8.9 | 97 → 81 | 2.5% → 3.7% | 10 → 6 |
    | Elementary | 11.48 → 13.11 | 10.6 → 12.0 | 95 → 106 | 1.9% → 1.8% | 9 → 10 |
    | High school | 9.07 → 11.87 | 9.4 → 11.5 | 96 → 104 | 3.2% → 1.2% | 6 → 9 |
    | Total | unchanged (34.10, 30.05, 265, 0.3%) | | | | |

    Kindergarten becomes the rarest target, as 13.6 says.
  - **Not changed:** `final_dataframe.shape` (1523 rows), the building-count statistics and the
    total's summary (byte-identical); the totals are drawn before the split. All nine quality
    checks are still true.
- **Pinned counts**, measured (`k2_measure_pins.py`): **none changed**. Rows 1523 (seed 42) and
  1564 (seed 7), split 913/305/305, `n_train_val` 1218, wrong second share 974/244/305, whole
  table to the second call 1142/381/305. No test file needed an edit.
- **Full suite**, no marker filter (the pyproject has no `addopts`; slow, calibration and
  notebook tests included): 1546 passed, 1 skipped, 1 xfailed, 13 warnings, in 11 min 18 s
  (`k2_pytest_output.txt`). No source or test file changed in K2, so no static check ran. The
  NUTS recovery test emits the same `RuntimeWarning` as before (worst R-hat 1.086) and passes;
  the other warnings are mlflow's integer-schema hint.
- **Docs:** `docs/SIMPLIFIED_MODEL_PLAN.md` follows 13.1 and 13.4:
  - Step 5 (cohort composition): the score with 0.20 rooms, −0.20 daycares, 0.25 median age
    (centred at 31), 0.05 household size (centred at 3.0, per 0.75), −0.25 planned school; the
    reference shares 0.225 / 0.385 / 0.390 with the population's 27 / 38 / 35%; the bonus and its
    explanation removed; the school paragraph now separates an existing school (no effect) from a
    planned one; the coefficient table.
  - The predictor table's school-status row, the `target_cohort_shares` row, the stale-sections
    note (Step 5 is now current), and the statistical-check rows (the reference composition, the
    two interaction rows replaced by the planned-school and the rooms / median-age rows).
  - `docs/README.md`: the row for this plan says step 4 is planned and implemented in §13.
  - `docs/archive/` is untouched.
- **Still stale until the reruns (R9), left as they are:**
  - In `docs/SIMPLIFIED_MODEL_PLAN.md`: the neighborhood section, the SES² line, and the
    statistical-check ranges for mean children and zero share.
  - A grep of `README.md`, `notebooks/`, `docs/` for `room_age_positive_interaction`,
    `positive_part`, `rooms_median_age_positive` and the old 0.40 / 0.35 / 0.25 shares finds only
    `docs/SIMULATOR_WHITE_BOX_PLAN.md` (a historical record) and the config test that checks the
    removed key is rejected.
  - `docs/FEATURE_TRANSFORMATIONS.md` (the room share × median age term as the lifecycle ground
    truth), `HYPERPARAMETER_TUNING.md`, `INDEPENDENT_COHORT_MODELS.md`, `MLFLOW_RUNS.md`,
    `PARAMETER_REFERENCE.md`, `DATA_GENERATION_PLAN.md` still hold numbers or mechanisms from the
    earlier simulator; they are redone at the reruns.

#### K3 (2026-11-25, Fable 5.2)
The whole step (`git diff main...HEAD`, 15 files) read against 13.1–13.5.
- **No defect in the model, the config or the tests.**
  - The score has 13.1's five terms and the building effect; the dummy is the total-children
    design's; the softmax and the RNG order (one effect per building, then one multinomial per
    apartment) are untouched.
  - `cohort` and `CohortSettings` match 13.4: the bonus field is gone, `planned_school_coef` is
    required, no new validation.
  - The two helpers are gone from `features.py`, the exports (29 names) and `test_transforms.py`.
    A grep of the source, tests, configs, notebooks and docs for their names, the bonus field
    and its column finds only the config test that rejects the removed key and the historical
    records (this plan, `SIMULATOR_WHITE_BOX_PLAN.md`).
  - Each test of 13.5 exists and asserts 13.5's literals (the room gap's upper edge is K1's
    0.22).
- **The step's claims, measured** (`.mlflow-check/realism/k3_review_check.py`, part 0; output
  `k3_review_check_output.txt`; `main` exported by `git archive` to `k3_main/`):
  - On the canonical config at seeds 42 and 7 (250 and 230 buildings), every per-apartment
    column other than the three cohort counts equals `main`'s, the totals and the cohort
    building effect included; only the cohort counts differ.
  - 13.6's numbers at seed 42 reproduce: realized shares 26.3 / 38.5 / 35.2 (`main`
    40.3 / 33.5 / 26.2), mean per building 8.7 / 12.7 / 11.7 (`main` 13.3 / 11.1 / 8.6; 13.6
    says 8.7), buildings with fewer than 3 in a cohort 18% / 5% / 5% (`main` 5% / 6% / 16%).
  - 13.1's mean score, weighted by children on the statistical tests' draw: −0.135 (rooms
    +0.048, daycares −0.117, median age −0.041, household size +0.028, planned school −0.051;
    18.8% of the neighborhoods have a planned school).
- **Does each new test fail under its own mutation?** Parts 1 and 2 of the same script.
  - **The statistical tests**, called on their own draw under a config override (1,000
    neighborhoods, rate 9, seed 42; 7 tests, 8 cases):

    | Mutation | Tests that fail |
    |---|---|
    | none (the config) | 0 |
    | today's values (rooms 0.30, household size 0.15, planned school 0, shares 0.40 / 0.35 / 0.25; no bonus) | 4: the level (.402 / .338 / .260), a planned school (both cases, +0.010), large households (−0.013), the room gap (0.295) |
    | `planned_school_coef` 0 | a planned school (both cases; kindergarten +0.011) |
    | `household_size_coef` 0.10 | large households (+0.008) |
    | `household_size_coef` 0.15 | large households (−0.020) |
    | `room_coef` 0.30 | the room gap (0.242) |
    | reference shares 0.27 / 0.38 / 0.35 | the level (.316 / .372 / .312) |
    | the bonus restored (+0.12, a patch of `compute_theta`; no override can restore it) | 0, as 13.8 expects (shares .267 / .380 / .353, room gap 0.177) |
    | today's model exactly (today's values and the bonus) | the same 4 (room gap 0.304) |

    The three guards pass under every row.
  - **The unit and config tests** read the config file, so each mutation is a source edit on a
    copy of the tree (`test_cohort_aggregation_stage.py`, `test_design.py`, `test_config.py`;
    64 pass unmutated):

    | Source mutation | Tests that fail |
    |---|---|
    | the planned-school entry removed from the coefficient map | the score terms; a planned school lowers the score |
    | the dummy built from `"existing"` | 5: the reference shares (existing), the score terms, a planned school lowers the score, the dummy test, the transform-flow test |
    | `household_size_coef` −0.05 in the YAML | the score terms |
    | the bonus restored as a feature column (+0.12) | the two column-list tests |
    | the bonus restored inside `compute_theta` (+0.12, no column) | none (the documented case) |
    | `planned_school_coef` optional with a default in `CohortSettings` | the missing-field config test |
    | extra: the removed bonus field accepted again in `CohortSettings` | the removed-key config test |
    | extra: reference shares 0.27 / 0.38 / 0.35 in the YAML | the reference shares (2) |
    | extra: `planned_school_coef` 0 in the YAML | the score terms; a planned school lowers the score; the missing-field test (its precondition, K1's note) |

  Every mutation except the restored bonus fails at least one test, so no test body is changed.
  The bonus is zero wherever the score-term test moves one term at a time (it needs more than 4
  rooms and a median age over 31 together), and at +0.12 it moves no statistical test.
- **Fixed** (docs only):
  - This plan's status header said the next sub-task is K3.
  - 13.1 said the mean score is about −0.15; measured −0.135, so it now says about −0.14.
  - `docs/SIMPLIFIED_MODEL_PLAN.md`: the stale-sections note still opened with "the neighborhood
    and outcome sections ... are stale" although both outcome steps are now current, and its §5
    defines $Age_{10}$ with 37 and $HH_{0.5}$ with 2.6 while Step 5 centres at 31 and at 3.0 per
    0.75. The note now names the neighborhood section and §5's two definitions as the stale
    parts and says Step 5 states its own centring.
- **Checked, left:**
  - 13.6's "today" high-school mean per building (8.7) is 8.6 on the code's realized draw; the
    new model's numbers match.
  - 13.2's canonical-config mean over 30 seeds (27.1 / 38.0 / 34.9) against K1's realized
    27.1 / 38.1 / 34.8: within 0.1 point.
  - The restored bonus is not pinned by a test (above). A sixth apartment in the score-term test
    with 6 rooms and median age 41 (score 0.65) would pin it; 13.8 records the case as expected,
    so the test is not changed.
  - 13.8's K0 cell is empty, as 12.8's C0 cell is.
- **Static checks:** on the step's 9 source and test files, ruff reports 8 findings (import
  order, the unsorted `__all__`, two `typing` imports, one unused import), the same 8 as on
  `main`'s versions of those files; mypy the same 4 as K1, in `config.py`.
- **Tests:** none rerun: K3 changed no source, config or test body, and K2's run gave 1546
  passed, 1 skipped, 1 xfailed. The unmutated copy of the tree gives 64 passed on the three unit
  files (the script's first row).

## 14. Step 5: the household-size reference

Decided on 2026-11-29 in `docs/NEXT_PHASE_PLAN.md` (A0.2, topic T2): the reference of household
size becomes its mean, 3.18. Until now it was 3.0, the household size of the SES-0, age-31
neighborhood; the mean is higher because the squared SES term adds $0.18\,E[S^2]$. Decisions
R31–R35 (§1). The step reopens R8, R19, R24 and R26 only in their numbers: each rule stays.

### 14.1 The model

One reference moves. Every constant that is stated "at the reference" is re-solved so that the
model is the same (R33), then rounded to its field's precision (R35).

| # | Where the reference acts | Today (3.0) | New (3.18) | Exact re-solve |
|---|---|---|---|---|
| 1 | Household size (`neighborhood.py`) | $3.0 - 0.06\,(M - 31) - 0.20\,S + 0.18\,S^2 + \varepsilon$ | $3.18 - 0.06\,(M - 31) - 0.20\,S + 0.18\,(S^2 - 1) + \varepsilon$ | the same values, bit for bit |
| 2 | Daycare log-rate, $+0.30\,(H - \text{ref})$ | intercept 1.02 | **1.07** | 1.0740 |
| 3 | School shares at the reference (existing / planned / none); the existing weight is $\times\, e^{0.8\,(H - \text{ref})}$ | 0.55 / 0.20 / 0.25 | **0.585 / 0.185 / 0.230** | 0.5853 / 0.1843 / 0.2304 |
| 4 | Room tilt, $0.10\,(H - \text{ref})/0.75$ | base shares 0.30 / 0.41 / 0.24 / 0.05 | the same | 0.2963 / 0.4098 / 0.2428 / 0.0512 |
| 5 | The count, $1.0 \cdot \log\dfrac{H - 1.7}{\text{ref} - 1.7}$ | intercept −0.89; divisor 1.3 | intercept **−0.74**; divisor 1.48 | −0.7409 |
| 6 | Crowding, $-0.15\,(r - 4)\,\log\dfrac{H - 1.7}{\text{ref} - 1.7}$ | room effects 0.45 / 0.80 / 0.95 | **0.43 / 0.76 / 0.89** | 0.4305 / 0.7611 / 0.8916 |
| 7 | Cohort score, $0.05\,(H - \text{ref})/0.75$ | reference shares 0.225 / 0.385 / 0.390 | **0.222 / 0.384 / 0.394** | 0.2218 / 0.3840 / 0.3942 |
| 8 | The two transforms (`scale_household_size`, `log_household_size_excess`) | reference 3.0 | reference 3.18; the scale 0.75 and the childless size 1.7 stay | |
| 9 | The config cross-check `features.household_size_reference == neighborhood.household_size_baseline` (R8) | 3.0 = 3.0 | 3.18 = 3.18; the code does not change | |

- **The re-solve.** With $d = 0.18$ and $c = \log(1.48 / 1.3) = 0.1297$:
  - daycares: $+0.30\,d$;
  - school: the existing weight $\times\, e^{0.8 d}$, then the three renormalized;
  - room base shares: $\times\, e^{(0.10\,d / 0.75)\,(r - 4)/2}$, renormalized;
  - the intercept: $+\,c + 0.15\,c$. The reference room is 3 and the crowding term centres rooms
    at 4, so the 3-room apartment carries $0.15\,c$ of it;
  - the effect of $r$ rooms: $-\,0.15\,c\,(r - 3)$;
  - cohort shares: kindergarten $\times\, e^{-1.0 \cdot 0.012}$, high school
    $\times\, e^{1.1 \cdot 0.012}$, renormalized (the score shifts by $0.05\,d/0.75 = 0.012$).
- **Why the room effects move.** They are multipliers against 3 rooms *at the reference household
  size*. At 3.18 the crowding term has already narrowed them a little.
- **The generator in code (R32).** The SES-0 level is computed first,
  `household_size_baseline − household_size_ses_quadratic_coef × (ses_mean² + ses_sd²)`
  $= 3.18 - 0.18 \cdot 1.0$, which is exactly 3.0 in floating point; then today's terms in today's
  order. Written as $0.18\,(S^2 - 1)$ the draw differs in the last bit (up to $8.9 \cdot 10^{-16}$)
  in about 40% of the rows.
- **What the baseline means now.** The mean household size, while `ses_mean` is 0 (the linear SES
  term and the age path are not centred). The SES-0, age-31 neighborhood has 3.00; that level moves
  if `ses_sd` is changed. As drawn, the mean is 3.176 (200,000 neighborhoods): the SES clip gives
  $E[S^2] = 0.982$, not 1.
- **What the reference neighborhood is now.** The two means: median age 31, household size 3.18.
  It is not a point on the generator's noise-free line. The tower odds and the room tilt still read
  SES 0 as their reference.
- **RNG order unchanged.** With the exact values every draw is the same. With the rounded values
  the daycare rate differs slightly, some Poisson draws consume the stream differently, and a seed
  gives a different population from the same distribution.
- **Not on the modeling side.** `src/age_group_prediction`, the notebooks, `checks/` and
  `configs/modeling.toml` hold no household-size reference (`CenterByReferencePoint(0.0)` is SES;
  the candidate of `NEXT_PHASE_PLAN.md` Q6 centres at 1.0).

### 14.2 Calibration

Scripts `.mlflow-check/realism/s5_resolve.py` and `s5_rounded.py` (shared code `s5_common.py`);
outputs `s5_resolve.out`, `s5_rounded.out`. They patch the household-size draw in memory. The
benchmark is 150 neighborhoods at rate 9, seeds 42 and 0–29.

| Quantity | Today | Exact re-solve | Rounded (R35) |
|---|---|---|---|
| Data against today's, 4 draws (canonical seed 42; benchmark seeds 42 / 7 / 11) | | neighborhoods, buildings and apartments equal | a new population per seed |
| Children per apartment, 31 seeds | 0.8788 (SD 0.043, 0.820–0.991) | the same | 0.8739 (SD 0.041, 0.810–0.985) |
| The intercept that centres 0.875 | −0.894 | −0.745 | −0.739, so −0.74 stays |
| Seeds 42 / 7 / 11 | 0.845 / 0.958 / 0.868 | the same | 0.849 / 0.912 / 0.865 |
| Cohort split, 31 seeds | 26.9 / 38.1 / 35.0 | the same | 26.9 / 38.2 / 34.9 |
| Daycares per neighborhood | 3.01 | the same | 3.00 |
| School existing / planned | 0.565 / 0.185 | the same | 0.566 / 0.185 |
| Mean rooms | 4.010 | the same | 4.003 |
| Canonical config, 31 seeds: mean; zero share; oracle recovery | 0.777–0.961; 0.490–0.547; at most 0.17 | the same | 0.763–0.974; 0.484–0.557; at most 0.146 |

**The rounding's own effect** (the consult; rounded against exact on the same populations,
1,000 neighborhoods, rate 9, seeds 42 / 7 / 11):

| Rounded alone | Effect on the mean |
|---|---|
| Room base shares kept at two decimals | −0.29% (room mix +0.4 / 0.0 / −0.3 / −0.1 points for 3 / 4 / 5 / 6 rooms) |
| Intercept −0.74 | +0.09% |
| Room effects 0.43 / 0.76 / 0.89 | −0.07% |
| Daycare 1.07 | within ±0.02% |
| School shares | 0.00% |
| All together | −0.26% to −0.30% |
| All together, on the split (5.2: the cohort shares alone give +0.03 / −0.01 / −0.02; the kept base shares +0.05 / +0.01 / −0.06) | +0.07 / 0.00 / −0.08 points |

The 31-seed mean falls by 0.005; about half is the rounding and half the new draws (the standard
error of a 31-seed mean is 0.0074).

**Candidates not taken:**
- **The exact values in the config:** identical data, but 14 values of 16 digits each.
- **The old round values with only a new intercept** (0.45 / 0.80 / 0.95, 1.02, the old shares):
  the 31-seed mean is 0.897 at −0.74 (centring −0.76), 6-room apartments hold 1.335 children
  against 1.208 (seed 42), and daycares fall by 5%. It is a model change nobody decided.
- **Cohort shares left at 0.225 / 0.385 / 0.390:** the split moves 0.4 points toward
  kindergarten (27.3 / 38.2 / 34.5).
- **Room base shares at three decimals** (0.296 / 0.410 / 0.243 / 0.051): the rounding's effect
  drops to +0.01%, but the shares lose their round values just before step 6 revises the room mix.

### 14.3 Downstream consistency

- **5.2 re-verifies with the code,** in this order:
  1. *Paired:* on populations drawn with the exact values (1,000 neighborhoods, rate 9, seeds
     42 / 7 / 11), the expected children per apartment and the expected cohort split under the
     rounded config, computed without draws from each config's own room probabilities, log mean
     and cohort probabilities, are within 0.5% and 0.5 points of the exact config's.
  2. *The level:* the 31-seed mean is in 0.865–0.885 (R24), and the realized split within 1 point
     of 27 / 38 / 35 (13.3's rule).
  On a failure 5.2 stops and shows the evidence. It does not re-centre the intercept: a constant
  left at its old value would be hidden that way.
- The calibration ranges (0.75–1.00, 0.45–0.60, tolerance 0.20) and both invariants of §5 stay.
- The 3.0 in `HOUSEHOLD_SIZE_BAND_EDGES` (`test_children_statistics.py`,
  `test_cohort_statistics.py`) is a band edge, not the reference; it stays, and the 3.0–3.45 band
  still contains the reference.
- Steps 6 and 7 start from these values. The minimum of $H$ (1.8) does not move.

### 14.4 The config schema

```yaml
features:
  # The mean household size; must equal neighborhood.household_size_baseline.
  household_size_reference: 3.18       # was 3.0

neighborhood:
  # The mean household size: at the baseline age, averaged over SES (for ses_mean = 0).
  # An SES-0 neighborhood at that age has baseline - quadratic_coef * (ses_mean^2 + ses_sd^2) = 3.0.
  household_size_baseline: 3.18        # was 3.0
  # Reverse-J in SES, on S^2 minus its mean.
  household_size_ses_quadratic_coef: 0.18
  # Poisson log-rate at the reference neighborhood: exp(1.07) ~= 2.9.
  daycare_log_intercept: 1.07          # was 1.02
  # Exact school-status shares at the reference neighborhood (H = 3.18, age 31).
  school_status_reference_shares:
    existing: 0.585                    # was 0.55
    planned: 0.185                     # was 0.20
    none: 0.230                        # was 0.25

total_children:
  intercept: -0.74                     # was -0.89
  # On log((H - 1.7) / (3.18 - 1.7)): expected children proportional to H - 1.7.
  household_size_coef: 1.0
  room_log_mean_effects:
    "4": 0.43                          # was 0.45
    "5": 0.76                          # was 0.80
    "6": 0.89                          # was 0.95

cohort:
  # The reference apartment's probabilities (theta = 0: 4 rooms, no daycares, median age 31,
  # household size 3.18, no planned school). The population's split is about 27 / 38 / 35%.
  reference_shares:
    kindergarten: 0.222                # was 0.225
    elementary: 0.384                  # was 0.385
    highschool: 0.394                  # was 0.390
```

- **No field is added or removed and no validation changes.** The baseline's bounds check passes
  (1.8 ≤ 3.18 ≤ 6.5).
- **Comments that name 3.0 or 1.3 follow:** `configs/simulation.yml:8-9, 34, 45, 52, 122, 164-165`
  and `src/student_simulator/config.py:50-51`.
- **Code:** only `NeighborhoodSimulator._sample_household_size` (R32's order) and its docstring.
  `building.py`, `features.py` and `outcomes.py` read the reference from the config and do not
  change.

### 14.5 The tests

**New tests.** The config-reading tests cannot see a constant left at its old value, so two anchor
tests state, with the earlier steps' literals, that **the SES-0, age-31 neighborhood keeps its
model**:

| Test | Assertion | Fails when |
|---|---|---|
| The SES-0 neighborhood (unit, `test_neighborhood.py`): `ses_min = ses_max = 0`, both noises 1e-9, 40,000 rows | household size 3.00; daycare mean within 0.04 of $e^{1.02} = 2.773$; school shares within 0.01 of 0.55 / 0.20 / 0.25 | the term is uncentred (3.18); the daycare intercept stays 1.02 (2.628 against the rounded config's 2.760); the school shares stay (0.513 / 0.217 / 0.270 against 0.548 / 0.203 / 0.250) |
| The count anchor (unit, `test_total_children_stage.py`): `compute_log_mu` at $H = 3.0$, age 31, no daycares, no school, zero effects | the 3-room log mean within 0.005 of −0.89; the room gaps within 0.005 of 0.45 / 0.80 / 0.95 | the intercept stays −0.89 (−1.039); the room effects stay (0.470 / 0.839 / 1.008). The rounded config gives −0.8891 and 0.4495 / 0.7989 / 0.9484 |
| The baseline is the mean (validation, `test_neighborhood_statistics.py:80`, replacing 3.0–3.4) | mean household size in 3.15–3.21 (3.169 on the test's 20,000 neighborhoods) | the term is uncentred at 3.18 (3.349); both references stay 3.0 with the centring added (2.99) |
| No SES spread (unit, exists: `test_neighborhood.py:199-226`) | with `ses_sd` and both noises at 1e-9, household size equals the baseline | the centring is a hard-coded 1 (3.0). It passes with an uncentred term, which the SES-0 test catches |

Nothing tests the `ses_mean²` part of the centring (no test sets `ses_mean`); it is recorded, not
tested.

**Tests moved to the new reference:**
- `tests/unit/test_neighborhood.py:136-144`: the replica of the draw uses R32's order (its daycare
  and school asserts are exact).
- `tests/unit/test_config.py:22-26` (the school shares) and `:30` (3.18).
- `tests/unit/test_total_children_stage.py`: `:134` and `:169-182` (the pair 3.0 / 4.3 becomes
  3.18 / 4.66, the reference and childless + 2 × (reference − childless)); the wording at
  `:33, 190, 265, 296, 344`.
- `tests/unit/test_design.py:22-23` (`:163` asserts exactly 0.0 at the reference).
- `tests/unit/test_cohort_aggregation_stage.py:211-237` (the reference apartment; the shares
  literal at `:220`; 3.75 becomes 3.93).
- `tests/unit/test_building.py:216, 230` (the wording; the tower odds ignore household size).

**Unchanged and still required:** `test_config.py:229-282` (the bounds, the cross-check from either
side, the moved pair); the school-share window of `test_neighborhood_statistics.py` (1,633
neighborhoods at 3.18, above the 500 it needs); `test_children_statistics.py`,
`test_cohort_statistics.py`, the calibration ranges, the invariants and the recovery test.

**Not a test:** the identity script `s5_identity.py` (R34).

**Characterization:** the EDA fixture and the three notebook pins change (every seed's population
does); 5.3 regenerates and measures them. They are red after 5.1 and 5.2.

### 14.6 Effects on the benchmark

- **The distributions do not move** (14.2); the dataset of every seed does, so row counts, split
  pins and the fixture's hashes change.
- **Nothing changes on the modeling side.** No feature's meaning moves; the benchmark fits were
  not rerun (R9).
- **The summary's "why subtract 3" becomes "household size against its mean".** The summary is
  updated once, after the last step (`NEXT_PHASE_PLAN.md` Q4).
- **The failure analysis reads coefficients from the config** (`NEXT_PHASE_PLAN.md` C2a), so it
  follows.

### 14.7 Leads, not in this step

- **Centring on the drawn $E[S^2]$ (0.982)** would make the mean 3.18 instead of 3.176, a
  difference of 0.003 persons, and would break R34's identity.
- **The SES-0 reference of the tower odds and the room tilt:** SES has mean 0, so it already is
  the mean.
- **Room base shares at three decimals:** step 6 decides the room mix.

### 14.8 Step 5 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| 5.0 | This plan and the design consult | Fable 5.2 | the consult | x |
| 5.1 | The identity with the exact values (R34); then the centred draw, the rounded config, the unit and config tests and the mean test (14.4, 14.5) | Opus 5.5 | a review subagent | x |
| 5.2 | The paired check and the level on 31 seeds (14.3); the validation statistics tests | Opus 5.5 | no | x |
| 5.3 | Regenerate the EDA fixture and measure the pins; the full test suite; the docs that state the moved values | Sonnet 5.5 | no | x |
| 5.4 | An independent review of the whole step against §14, with a mutation check (K3's form), then the PR text | Opus 5.5 | is the review | x |

Why these models: 5.1 changes the draw, the config and the tests together, and its identity check
is exact. 5.2 has a fixed rule and a script in C3's form. 5.3 is mechanical and follows K2's
scripts. 5.4 is the one read not anchored on the implementation.

**5.1. Done when:**
- [x] `.mlflow-check/realism/s5_identity.py`: the changed `_sample_household_size` with the exact
      values as overrides (`s5_common.exact_overrides`) gives frames whose hashes equal
      `s5_resolve.out`'s on the 4 draws, and equal `main`'s code in `s5_main/` run in the same
      script. This runs **before** the config takes the rounded values.
- [x] `configs/simulation.yml` and the comments follow 14.4; no field or validation changes.
- [x] The four new or changed tests of 14.5's table pass; the moved tests pass.
- [x] ruff and mypy as on `main`; the unit tests and `test_neighborhood_statistics.py` pass.
      Expected red until 5.3: the EDA fixture and the three notebook pins (not run here).
- [x] Review findings reproduced and fixed.

**5.2. Done when:**
- [x] `s5_level.py` prints 14.3's paired check, then the 31-seed table and the canonical config's
      ranges in C3's form (`c3_intercept_seeds.py`), each against 14.2.
- [x] Both rules of 14.3 hold, or the sub-task stopped with the evidence.
- [x] `tests/validation/` passes (output shown), with any range that moved measured and recorded.

**5.3. Done when:**
- [x] The EDA fixture is regenerated and each diff explained in 14.10; the pins are measured.
- [x] The full test suite passes (output shown).
- [x] `docs/SIMPLIFIED_MODEL_PLAN.md` follows 14.1 and 14.4; `docs/README.md`'s row is current;
      a grep of `docs/` (not `docs/archive/`) for the moved values is recorded; the docs that wait
      for the reruns (R9) and the summary (Q4) are listed.

**5.4. Done when:**
- [x] The step is reviewed against 14.1–14.5 as a new reader; each finding is reproduced, then
      fixed.
- [x] Each mutation fails a test, or the gap is recorded: the centring removed; the centring
      hard-coded 1 (with `ses_sd` moved); the daycare intercept 1.02; the school shares
      0.55 / 0.20 / 0.25; the intercept −0.89; the room effects 0.45 / 0.80 / 0.95; the cohort
      shares 0.225 / 0.385 / 0.390 (expected to fail only the literal test); both references left
      at 3.0; one reference left at 3.0.
- [x] The PR title, body, squash text, branch deletion and the commands for step 6's branch are
      printed in the chat.

### 14.9 Session prompts

**The opening** is `docs/NEXT_PHASE_PLAN.md` §8's, joined with the sub-task's text into one block.

| Sub-task | Text after the opening |
|---|---|
| 5.1 (Opus 5.5) | `Sub-task 5.1 (Opus 5.5). On feat/realistic-reference. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R8, R31–R35) and §14 (14.1 the model, 14.4 the config, 14.5 the tests, 14.8 your done-when list, 14.10 the record), .mlflow-check/realism/s5_common.py and s5_resolve.out. The plan's values are decided: do not re-derive them; if one fails a check, stop and show the evidence. Order: (1) change NeighborhoodSimulator._sample_household_size to R32's order (the SES-0 level first, then today's terms) and write and run .mlflow-check/realism/s5_identity.py: with the exact values as overrides the frames' hashes equal s5_resolve.out's on the 4 draws and equal main's code in .mlflow-check/realism/s5_main/; (2) only then put 14.4's rounded values and comments in configs/simulation.yml and config.py's docstring; (3) the tests of 14.5: the two anchor tests, the mean test, the moved tests. Static checks (ruff; mypy with --cache-dir in .mlflow-check/realism/) before the tests; run the unit tests and tests/validation/test_neighborhood_statistics.py once (the EDA fixture and the notebook pins are red until 5.3: do not run or fix them). Run an independent review subagent before the stop. Tick 5.1's boxes, add its entry to 14.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 5.2 (Opus 5.5) | `Sub-task 5.2 (Opus 5.5). On feat/realistic-reference. Read docs/SIMULATOR_REALISM_PLAN.md §14 (14.2, 14.3, 14.8, 14.10), .mlflow-check/realism/c3_intercept_seeds.py as the form, s5_common.py and s5_rounded.out. Write and run once .mlflow-check/realism/s5_level.py: first 14.3's paired check (rounded against exact on the exact values' populations, no draws), then the 31-seed benchmark table and the canonical config's ranges, each printed beside 14.2. Apply 14.3's rules; on a failure stop and show the evidence, with no re-centring. Then run tests/validation/ once. Tick 5.2's boxes, add its entry to 14.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 5.3 (Sonnet 5.5) | `Sub-task 5.3 (Sonnet 5.5). On feat/realistic-reference. Read docs/SIMULATOR_REALISM_PLAN.md §14 (14.5 characterization, 14.6, 14.8, 14.10) and 13.10's K2 entry, with .mlflow-check/realism/k2_regenerate_eda_fixture.py and k2_measure_pins.py as the form. Regenerate the EDA fixture and measure the three notebook pins with s5_ copies of those scripts; explain each diff; run the full test suite once; update docs/SIMPLIFIED_MODEL_PLAN.md and docs/README.md, record a grep of docs/ (not docs/archive/) for the moved values, and list the docs that wait for the reruns and the summary. Keep the s5_ scripts as short and plain as K2's: copy the form, change only what step 5 needs. Tick 5.3's boxes, add its entry to 14.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 5.4 (Opus 5.5) | `Sub-task 5.4 (Opus 5.5). On feat/realistic-reference. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R31–R35) and §14 as a new reader, and 13.10's K3 entry with .mlflow-check/realism/k3_review_check.py as the form. Review the whole step (git diff main) against 14.1–14.5, and also for overcomplication and readability (is each change the simplest that does the job, is the flow easy to follow); reproduce each finding before fixing it. Run the mutation check of 14.8's list on a copy of the tree in .mlflow-check/realism/, once. Then print the PR title and body, the squash title and description, the branch deletion commands and the commands to start step 6 on feat/realistic-project-type. Tick 5.4's boxes, add its entry to 14.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |

After the PR is merged: step 6 (`docs/NEXT_PHASE_PLAN.md` §3.1, sub-task 6.0, Fable 5.2), planned
here as §15.

### 14.10 Record

#### Planning, 5.0 (2026-11-29, Fable 5.2)
- **Source:** `docs/NEXT_PHASE_PLAN.md` §9, A0.2 (T2), and `.mlflow-check/realism/a0_t2.out`.
- **Runs:** in memory first (plan mode), then saved and run once: `s5_resolve.py`, `s5_rounded.py`
  with `s5_common.py`; outputs `s5_resolve.out`, `s5_rounded.out`. `main` (`e8a70dc`) exported to
  `.mlflow-check/realism/s5_main/` before any edit. No simulator file changed.
- **The identity:** with R32's order and the exact values, the neighborhoods, the buildings and
  every apartment's rooms, total and cohorts equal today's on the 4 draws; the frame hashes are in
  `s5_resolve.out`.
- **The user's choices** (two dialogs, with the measurements):
  - the rounded re-solve, against the exact values and against the old values with a new
    intercept;
  - cohort shares 0.222 / 0.384 / 0.394, against leaving 0.225 / 0.385 / 0.390;
  - room base shares kept at 0.30 / 0.41 / 0.24 / 0.05, against three decimals.
- **The Fable consult** (independent, its own computation in memory) confirmed the algebra of
  each value, the identity on the 4 draws, the 31-seed figures, the config-derived centring
  against a hard-coded 1, a new field and the drawn $E[S^2]$, and the list of code uses
  (`neighborhood.py:144, 165, 196`; `building.py:243`; `outcomes.py:206, 359`;
  `config.py:303-320`). Its eight findings, all taken:
  1. the cohort shares do not round to today's values (the draft said they did);
  2. the rounding's only systematic effect is the kept base shares, −0.29% (the table in 14.2);
  3. the band rule alone is weak (25 of 31 single seeds fall outside it, and a daycare intercept
     left at 1.02 stays inside): 5.2 checks paired first and never re-centres on its own;
  4. no test catches a constant left at its old value: the two anchor tests, and the mean test
     against the literal 3.15–3.21;
  5. `ses_sd` near zero cannot build an SES-0 neighborhood (the centring also vanishes):
     `ses_min = ses_max = 0`;
  6. R32 gives the code's order, and the baseline is the mean only at `ses_mean` = 0;
  7. the test locations 14.5 had missed;
  8. the export of `main` in 5.0, the mean test in 5.1, the expected red tests named, 5.4's
     mutation list written out.
- **Not run:** the code change itself; the paired check as a script (the consult's numbers are in
  14.2; 5.2 writes it); the test suite; the EDA fixture; the benchmark fits.

#### 5.1 (2026-11-29, Opus 5.5; review Opus 5.5)
- **Order kept (R34):**
  1. `_sample_household_size` was changed first. It computes the SES-0 level as
     `baseline − quadratic_coef × (ses_mean² + ses_sd²)`, then today's terms in today's order. The
     noise is still drawn first.
  2. Then `.mlflow-check/realism/s5_identity.py` ran once (`s5_identity.out`).
  3. Only then did the config change.
- **The identity script:**
  - It runs the changed method unpatched (`s5_common.run(..., centred=False)`) with
    `exact_overrides()`, against two references:
    - the literals of `s5_resolve.out`;
    - `main`'s code and config (`s5_main/`), run in a subprocess of the same script. An assert
      checks each side's package path.
  - On the 4 draws (seed 42 at 60 neighborhoods and rate 3; seeds 42, 7 and 11 at 150 and rate 9)
    it compares neighborhoods, buildings, the apartment columns and an all-columns apartment hash.
    Result: **16 of 16 equal, IDENTITY: PASS.**
- **Config (14.4):**
  - The values: 3.18 / 3.18, daycare 1.07, school shares 0.585 / 0.185 / 0.230, intercept −0.74,
    room effects 0.43 / 0.76 / 0.89, cohort shares 0.222 / 0.384 / 0.394. The room base shares are
    unchanged, no field was added or removed and no validation changed.
  - Comments follow 14.4 with one change of wording. The old reverse-J comment stays above the
    linear slope, and the quadratic coefficient's comment reads "The squared term acts on S^2
    minus its mean (ses_mean^2 + ses_sd^2)." This avoids two reverse-J lines in a row.
  - The `NeighborhoodSettings` docstring and the method's docstring say that the baseline is the
    mean.
- **Tests (14.5):**
  - New: the SES-0 neighborhood (`test_neighborhood.py`) and the count anchor at H = 3.0
    (`test_total_children_stage.py`), each with the earlier steps' literals. The mean test
    (`test_neighborhood_statistics.py`) now asserts 3.15–3.21.
  - Moved: the draw replica (R32's order); `test_config` (the shares, 3.18);
    `test_total_children_stage` (3.18 / 4.66 and the reference rows); `test_design`;
    `test_cohort_aggregation_stage` (3.93, the shares literal); `test_building` (3.18).
  - **One location 14.5 missed:** `test_config.py::test_invalid_probability_sum_fails` replaced the
    text `none: 0.25`, which is no longer in the config. The replace did nothing and the valid
    config did not raise. It now replaces `none: 0.230` with `none: 0.180` and asserts that the
    text changed.
- **Results:**
  - `tests/unit` + `test_neighborhood_statistics.py`: 1432 passed, 1 failed (the test above),
    1 skipped, 1 xfailed (`s5_1_pytest_output.txt`).
  - After the fix, `test_config.py`: 45 passed (`s5_1_pytest_config_fix.txt`).
  - `tests/characterization` was not run (expected red until 5.3).
- **Static checks** (`s5_1_static_checks.txt`, against `main`'s versions of the 9 files): no new
  findings.
  - ruff: 6 pre-existing findings (import sorting in `config.py`, `test_building.py` and
    `test_cohort_aggregation_stage.py`; `typing.Mapping`; two unused imports).
  - Format: the same 7 of 9 files would be reformatted on `main`, and no hunk touches a new line.
  - mypy: the same 4 errors in `config.py`.
- **Review** (independent, Opus 5.5; copies in `s5_1_review/`): no bugs and no gaps.
  - It reran the identity on a copy (PASS) and ran a negative control: with the centring removed,
    the neighborhoods hash differs.
  - Mutations, on 7 test files:

    | Mutation | Fails |
    |---|---|
    | Centring removed | the SES-0 test, the mean test, the replica |
    | Centring hard-coded 1 | the no-spread test |
    | Daycare 1.02 | the SES-0 test |
    | School shares 0.55 / 0.20 / 0.25 | the SES-0 test and `test_config` |
    | Intercept −0.89 | the count anchor |
    | Room effects 0.45 / 0.80 / 0.95 | the count anchor |
    | Cohort shares 0.225 / 0.385 / 0.390 | only the literal test (as expected) |
    | Both references 3.0 | 9 tests, among them the mean test |
    | One reference 3.0 | the cross-check |

  - Three nits, each reproduced, then fixed or decided:
    1. `s5_identity.py` re-solved from the working tree's config, so a rerun after the config
       change failed: 16 of 16 unequal (`s5_1_repro/identity_rerun_before_fix.out`). It now
       re-solves from `s5_main/configs/simulation.yml`, and the rerun passes, 16 of 16
       (`s5_identity_after_review.out`).
    2. The comment wording above: kept, as recorded.
    3. The method's docstring now says what the draw is exact against.
- **Not run:** the paired check and the 31-seed level (5.2), the other validation tests (5.2),
  the EDA fixture and the notebook pins (5.3).

#### 5.2 (2026-11-29, Opus 5.5; design check Fable 5.2)
- **The design check (Fable, before the script):** the paired design implements 14.3 rule 1.
  It made two corrections, both taken (the user chose the direct lines in the dialog):
  - The paired check holds the drawn daycares and school statuses fixed, so it does not see the
    daycare and school roundings, and the level does not catch a daycare intercept left at 1.02
    (5.0's finding 3). The script therefore prints each config's daycare rate and school
    probabilities on the fixed neighborhoods, with no draws. These are evidence, not a new rule.
  - 14.2's row "cohort shares, on the split" was the all-together split. It is relabelled.
  - Fable's scratch code: `.mlflow-check/realism/s5_2_consult/`. With the daycare and school
    draws modelled fully, the daycare rounding gives −0.017% and the school rounding −0.001%.
- **The script** `.mlflow-check/realism/s5_level.py`, run once (`s5_level.out`):
  - **0. Sanity:** the tree's config equals `main`'s config with `s5_common.ROUNDED` applied.
  - **1. The paired check:**
    - Each population (seeds 42 / 7 / 11, 1,000 neighborhoods, rate 9) is drawn once with the
      exact values. Neighborhoods, buildings and hidden effects stay fixed.
    - Each config gives its own pre-Dirichlet room probabilities, log mean and cohort
      probabilities.
  - **2. The level** on 31 seeds, then **3. the canonical config's ranges**, both with the tree's
    code and config.

| Paired, rounded against exact | Seed 42 | Seed 7 | Seed 11 | Rule |
|---|---|---|---|---|
| Mean | −0.270% | −0.271% | −0.271% | within 0.5%: pass |
| Split, points | +0.079 / +0.001 / −0.080 | +0.079 / +0.001 / −0.080 | +0.078 / +0.002 / −0.080 | within 0.5: pass |
| Room mix, points (3 / 4 / 5 / 6) | +0.38 / 0.00 / −0.27 / −0.11 | the same | the same | |
| Daycare rate (fixed neighborhoods) | −0.399% | −0.399% | −0.399% | evidence |
| School probabilities, exact → rounded | 0.5791 / 0.1876 / 0.2333 → 0.5788 / 0.1883 / 0.2329 | max per neighborhood 0.0011 | the same | evidence |
| Exact expected (capped) against realized | −0.16% | +0.11% | +0.14% | about 3 SE is 0.6% |

  - **One rounding at a time** (the same on every seed):
    - the kept base shares: −0.29%, and +0.05 / +0.01 / −0.06 points on the split;
    - the intercept: +0.087%;
    - the room effects: −0.068%;
    - the cohort shares: 0.000% on the mean, and +0.03 / −0.01 / −0.02 points on the split.
  - **The level:** the tree reproduces `s5_rounded.out`'s rounded column in all nine quantities.
    - The 31-seed mean is **0.8739** (SD 0.041, range 0.810–0.985, standard error 0.0074), inside
      0.865–0.885.
    - The split is **26.93 / 38.17 / 34.90**, within 1 point of 27 / 38 / 35.
    - The centring intercept would be −0.739, so −0.74 stays (no re-centring).
  - **The canonical config:** mean 0.763–0.974, zero share 0.484–0.557, recovery at most 0.146
    (seed 42: 0.851 / 0.506 / 0.051). All equal 14.2, and no seed is outside 0.75–1.00, 0.45–0.60
    or the 0.20 tolerance.
  - **Rules: all pass.**
- **`tests/validation/`:** 57 passed (`s5_2_pytest_validation.txt`, 8.5 min). No range moved.
  The slow NUTS recovery test emits the same `RuntimeWarning` as in N3–K2 (worst R-hat 1.086,
  effective sample size 25.7) and passes.
- **Process:** after 5.1, the user asked that every sub-task follow best practices, without
  overcomplication, with a flow and code that are easy to follow. It is now in the session opening
  (`docs/NEXT_PHASE_PLAN.md` §8) and in the 5.3 and 5.4 prompts (14.9).
- **Not run:** the EDA fixture, the notebook pins and the full suite (5.3).

#### 5.3 (2026-11-29, Sonnet 5.5)
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`):
  - First, `main`'s code (`s5_main/`, with `eda_baseline.py` copied in) reproduced the committed
    fixture exactly (`s5_old_sanity.py`, `s5_old_sanity_output.txt`), so every difference is
    step 5's.
  - `s5_regenerate_eda_fixture.py` (K2's script, new names) reproduced the old file byte for byte,
    then wrote the new one. 5 fields changed, 46 did not (`s5_fixture_diff.txt`):
  - `config.content_sha256`: `configs/simulation.yml` changed (5.1);
  - `final_dataframe.sha256`, the two summary hashes (`cohort_share_describe_sha256`,
    `feature_target_correlations_sha256`) and `summaries.targets`: a new population from the same
    distributions (14.1: the rounded daycare rate makes some Poisson draws consume the stream
    differently; 14.2 has the 31-seed comparison). Against step 4's fixture:

    | Target | Mean | SD | Max | Zero share | Median |
    |---|---|---|---|---|---|
    | Kindergarten | 9.11 → 9.22 | 8.87 → 9.34 | 81 → 98 | 3.7% → 4.3% | 6 → 7 |
    | Elementary | 13.11 → 13.05 | 11.98 → 12.08 | 106 → 109 | 1.8% → 2.4% | 10 → 10 |
    | High school | 11.87 → 11.97 | 11.50 → 11.25 | 104 → 108 | 1.2% → 1.6% | 9 → 9 |
    | Total | 34.10 → 34.24 | 30.05 → 30.17 | 265 → 292 | 0.3% → 0.3% | 26 → 26 |

    The quartiles move by at most 1.
  - **Not changed:** `final_dataframe.shape` (1523 rows), columns, dtypes and the building-count
    statistics. All nine quality checks are still true.
- **Pinned counts**, measured (`s5_measure_pins.py`): **one changed**, the rows at seed 7,
  1564 → 1561, edited in `test_hyperparameter_tuning_notebook.py` and
  `test_objective_eda_notebook.py` (the assert and its comment; ruff and format clean, as on
  `main`). Unchanged: rows 1523 at seed 42, split 913/305/305, `n_train_val` 1218, wrong second
  share 974/244/305, whole table to the second call 1142/381/305. So the building count in
  `README.md` and `FEATURE_TRANSFORMATIONS.md` stays.
- **Full suite**, no marker filter (slow, calibration and notebook tests included): 1548 passed,
  1 skipped, 1 xfailed, 13 warnings, in 11 min 36 s (`s5_pytest_output.txt`). The NUTS recovery
  test emits the same `RuntimeWarning` as in 5.2 (worst R-hat 1.086) and passes.
- **Docs:**
  - `docs/SIMPLIFIED_MODEL_PLAN.md` follows 14.1 and 14.4 (`s5_edit_simplified.py`, each old
    text matched once): the cohort shares in the parameter table, Step 5 and the statistical
    checks (0.222 / 0.384 / 0.394); household size centred at 3.18 in the room tilt and the cohort
    score; Step 4's divisor 3.18 − 1.7, intercept −0.74 and room effects 0.43 / 0.76 / 0.89, with
    the table's multipliers (0.48 children; 1.54 / 2.14 / 2.44); the stale-sections note, which
    now cites 14.1 and 14.4. The crowding ratios (about 1.8 and 3.5) stay: the re-solve keeps the
    model.
  - `docs/README.md`: the row for this plan says step 5 is planned and implemented in §14.
- **Grep** of `docs/` without `docs/archive/` for the moved values (the reference 3.0 beside
  household size or in a formula, 1.3 as a divisor, −0.89, 1.02, 0.45 / 0.80, 0.55 / 0.20,
  0.225, 0.385, 22.5%), run after the edits and before this entry (`s5_docs_grep.txt`, 94 lines):

  | File | Lines | What they are |
  |---|---|---|
  | `SIMULATOR_REALISM_PLAN.md` | 82 | the plan and the record |
  | `NEXT_PHASE_PLAN.md` | 4 | the plan and the record |
  | `SIMPLIFIED_MODEL_PLAN.md` | 2 | one stale (the school shares 0.55, 0.20, 0.25 in the neighborhood section); one unrelated (φ = 3.0) |
  | `GATE_VALIDATION_FINDINGS.md`, `MULTI_COHORT_MODELS_PLAN.md`, `TOTAL_TIMES_PROBABILITY_MODEL.md` and its plan | 6 | unrelated numbers |

- **Docs that wait for the reruns (R9), left as they are:**
  - `SIMPLIFIED_MODEL_PLAN.md`: the neighborhood section (with the baseline, the daycare
    constants and the school shares), §5's transformations, the SES² line and the
    statistical-check ranges for mean children and zero share;
  - `FEATURE_TRANSFORMATIONS.md`, `HYPERPARAMETER_TUNING.md`, `INDEPENDENT_COHORT_MODELS.md`,
    `MLFLOW_RUNS.md`, `PARAMETER_REFERENCE.md`, `DATA_GENERATION_PLAN.md` (K2's list).
- **Docs that wait for the summary update (Q4, AS1 and AS2):** `docs/PROJECT_SUMMARY.md`, only on
  `docs/project-summary`. It states the 3.0 reference and step 4's constants (the reference
  neighborhood, household size, daycares, school weights, the room tilt, the count and the cohort
  shares), and its "why subtract 3" becomes "household size against its mean" (14.6).
- **Not run:** a new grep outside `docs/`; the benchmark fits (R9).

#### 5.4 (2026-11-29, Opus 5.5)
The whole step (`git diff main`, 17 files) read against 14.1–14.5 as a new reader, and for
simplicity and readability. The session started on Sonnet 5.5 for reading only and switched to
Opus 5.5 before the review.
- **No defect in the model, the config or the tests.**
  - Each row of 14.1 is in the code: the draw (`neighborhood.py`, R32's order); daycares and
    school status against `household_size_baseline`; the room tilt (`building.py`), the count
    and crowding, and the cohort score (`outcomes.py`) against
    `features.household_size_reference`; the cross-check (`config.py`) unchanged.
  - A grep of `src`, `configs`, `tests`, `checks` and `notebooks` finds no old constant outside
    the anchor tests' deliberate literals and the 3.0 band edges (14.3).
  - The config matches 14.4, and the tests match 14.5's table and moves.
- **Measured** (`.mlflow-check/realism/s5_review_check.py`, part 0; output
  `s5_review_check_output.txt`):
  - The exact re-solve, again from `main`'s config, gives 14.1's column: 1.0740;
    0.5853 / 0.1843 / 0.2304; 0.2963 / 0.4098 / 0.2428 / 0.0512; −0.7409;
    0.4305 / 0.7611 / 0.8916; 0.2218 / 0.3840 / 0.3942.
  - `3.18 − 0.18 × 1.0 == 3.0` holds in floating point.
  - 14.5's numbers from the formulas:
    - the SES-0 daycare rate is 2.762 against 2.773 ± 0.04 (2.627 at 1.02);
    - the school shares are 0.550 / 0.201 / 0.250 (0.514 / 0.216 / 0.270 with the old shares);
    - the count anchor gives −0.8891 and 0.4495 / 0.7989 / 0.9484 (−1.0391 at −0.89;
      0.4695 / 0.8389 / 1.0084 with the old room effects).
  - The multipliers of `SIMPLIFIED_MODEL_PLAN.md` (0.48; 1.54 / 2.14 / 2.44) hold.
  - 14.10's 5.1–5.3 claims match their saved outputs (identity PASS twice, the level rules, the
    fixture diff, the seed-7 pin, the suite).
- **The mutation check** (part 1, run once): a copy of `src`, `configs`, `tests` and
  `pyproject.toml` per row in `s5_mutants/`. Each copy's own package is asserted. The six unit
  files step 5 touched and `test_neighborhood_statistics.py`, `test_children_statistics.py` and
  `test_cohort_statistics.py` run there (117 tests, about 6 s per copy):

  | Mutation | Tests that fail |
  |---|---|
  | none (control) | 0 (117 passed) |
  | the centring removed | 4: the draw replica, the SES-0 test, the reverse-J test (its mean 3.15–3.21), the children level |
  | the centring hard-coded 1 | the no-spread test (`test_reference_neighborhood_gets_the_reference_shares_and_rate`) |
  | the daycare intercept 1.02 | the SES-0 test |
  | the school shares 0.55 / 0.20 / 0.25 | 3: the SES-0 test, the typed-settings test, the probability-sum test (its replace finds no text) |
  | the intercept −0.89 | the count anchor, the children level |
  | the room effects 0.45 / 0.80 / 0.95 | the count anchor |
  | the cohort shares 0.225 / 0.385 / 0.390 | only the literal test (both cases), as 14.8 expects |
  | both references 3.0 | 9, among them the SES-0 test, the count anchor and the mean test |
  | one reference 3.0 (either side) | the cross-check: every test that loads the config (83 failed, 24 errors) |

  Every mutation fails at least one test; no gap. It agrees with 5.1's review, and the two
  validation files it adds also catch the centring and the intercept.
- **Fixed** (each reproduced first):
  1. `tests/unit/test_neighborhood.py`: two new lines (the replica's SES-0 level, the earlier
     shares loop) were over 88 characters and `ruff format --diff` rewrote both. 5.1's record says
     that no format hunk touched a new line. They are now written in the formatter's form, and
     the shares get a name (`earlier_shares`). The diff shows no hunk on a step-5 line; the file
     passes 8 of 8 (`s5_4_pytest_neighborhood.txt`).
  2. `_sample_household_size`'s docstring said the draw "equals the uncentred form at that level
     to the last bit". It now says why the order is kept: a config re-solved at the new baseline
     draws exactly the earlier household sizes.
  3. `docs/SIMPLIFIED_MODEL_PLAN.md` Step 4 showed a direct `+0.05 SES²` and a "symmetric U-shape"
     row, which has been stale since step 1 (R7, config 0.0); 5.3 had filed it under the docs that
     wait for the reruns.
     - The non-linear SES effect was measured on the tree (`s5_4_ses_shape.py`,
       `s5_4_ses_shape.out`; 1,000 neighborhoods, rate 9, seed 42). By SES bin (≤ −1.5,
       −1.5 to −0.5, −0.5 to 0.5, 0.5 to 1.5, > 1.5):
       - household size 4.52 / 3.60 / 3.02 / 2.83 / 3.01;
       - children per apartment 1.71 / 1.13 / 0.77 / 0.70 / 0.86, a reverse-J through household
         size, as `docs/PROJECT_SUMMARY.md` says (branch `docs/project-summary`).
     - The direct term is removed from the formula, and the row reads 0 with that mechanism (the
       user's choice in the dialog).
  4. This plan's status header said 5.2 awaited its commit and 5.3 was next.
- **Checked, left:**
  - `SIMPLIFIED_MODEL_PLAN.md` §2 calls SES's effect on the total "Quadratic"; that holds for the
    overall effect through household size.
  - The summary (`docs/PROJECT_SUMMARY.md`, branch `docs/project-summary`) still states step 5's
    old values: the reference 3.0 (line 62), the household-size formula (85), the daycares
    (100–103), the school weight (117), the room tilt (203, 232), the count (256–313), the cohort
    shares (354–371). They wait for AS1 (Q4), as 5.3 lists. `NEXT_PHASE_PLAN.md` §3.1 now points
    AS1 at these lists (the user).
- **Static checks:** ruff on the step's 11 Python files reports the same 6 findings as 5.1 (on
  `main`'s versions too); no new ones.
- **Tests:** only `test_neighborhood.py` was rerun (its formatting changed). The docstring and
  docs fixes change no behaviour. 5.3's full suite stands: 1548 passed, 1 skipped, 1 xfailed.

## 15. Step 6: the project type, and the room mix without its random layer

Decided on 2026-11-29 in `docs/NEXT_PHASE_PLAN.md` (A0.2, topics T1 and T3) and in 6.0's two
dialogs. Two changes to the building step:

- **The project type.** A new observed building column, urban renewal or a new area. It is the
  first driver that is not SES: SES explains 0.5% of it.
- **The room mix.** The Dirichlet layer between the expected shares and the room counts is
  removed.

Decisions R36–R43 (§1). The step rewords R12, R13 and R14. R18 and R30 (no building-type term in
the children count or the cohort split) are reopened by step 7, which gives the project type its
effects on the children; step 6 leaves them. §11's sentence "the Dirichlet concentration is kept"
is superseded by R39.

### 15.1 The model

In draw order. $j$ is a neighborhood, $b$ a building; $S$, $M$, $Z$ are SES, median age and school
status; $\tilde M = (M - 31)/10$. Rows 2, 3, 5 and 8 change; the rest are step 2's and step 3's.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | Buildings per neighborhood | $1 + \mathrm{Poisson}(\text{rate})$ (unchanged, drawn first) | |
| 2 | The plan (hidden) | $p_j \sim \mathcal N(0, 3.0^2)$ | a neighborhood is being renewed or is a new area, mostly as a whole |
| 3 | **Project type (observed)** | $P(\text{urban renewal}) = \mathrm{logistic}(1.8 + 1.0\,\tilde M_j - 2.0\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace + p_j)$; otherwise a new area | most new buildings are renewal; renewal sits in older neighborhoods; a planned school marks a new area. No SES term (R37). **Step 7 (R50, 17.1)** adds $+1.0\,\mathbb 1\lbrace Z_j = \text{existing}\rbrace$ and moves the intercept to 1.2 |
| 4 | Tower propensity, texture (hidden) | $r_j \sim \mathcal N(0, 1.0^2)$, $t_j \sim \mathcal N(0, 0.25^2)$ (unchanged) | |
| 5 | Building type (hidden) | $P(\text{tower}) = \mathrm{logistic}(-1.6 + 0.7\,S_j - 1.0\,\mathbb 1\lbrace\text{urban renewal}_b\rbrace + r_j)$ | towers need high land value; renewal keeps the texture, a new area has more towers (R38) |
| 6 | Apartments | $A_b = \mathrm{clip}(\mathrm{round}(m\,e^{t_j + e_b}),\ 8,\ 160)$, $e_b \sim \mathcal N(0, 0.15^2)$, $m = 30$ or $90$ (unchanged) | |
| 7 | Room tilt and expected shares $\boldsymbol\omega_b$ | unchanged (SES, household size, the building's size) | |
| 8 | Room counts | $(A_{b3}, \dots, A_{b6}) \sim \mathrm{Multinomial}(A_b,\ \boldsymbol\omega_b)$ | the Dirichlet layer is gone (R39) |

- **RNG order:** the building counts; $p_j$ (one normal per neighborhood); one uniform per
  building for the project type; $r_j$, then $t_j$; one uniform per building for the tower; one
  normal per building for $e_b$; one multinomial call for all the buildings.
- **The building counts do not change** for a given seed (drawn first; equal on all 31 seeds,
  `s6_level.out`). Every later draw does, so each seed gives a new population.
- **In code** (`building.py`):
  - a new `_sample_project_type(context, buildings_per_neighborhood, rng)`, called before
    `_sample_apartment_totals`, returns the boolean "is urban renewal";
  - `_sample_apartment_totals` takes it as an argument for the tower odds;
  - `sample_buildings` writes the column `project_type` right after `neighborhood_id`, as the
    strings `urban_renewal` and `new_area`;
  - `_sample_room_counts` ends with `rng.multinomial(apartment_totals, expected_probs)`; the
    per-building loop goes.
- **The override** `apartments_per_building` still replaces only the type and size draws. The
  project type is drawn before it, so the column always exists.
- **One indicator,** $\mathbb 1\lbrace\text{urban renewal}\rbrace$, in both formulas. The new area
  is the reference of the tower odds only in the sense that its term is zero: the intercept −1.6
  is the log-odds of a new-area building at SES 0.
- **The outcome stages cannot read the column.** `ApartmentSimulator.join_context` carries only
  the two ids from the building frame. Step 7 widens it; step 6 does not.
- **`aggregate_to_buildings`** passes every building column through. The column lands between the
  neighborhood columns and the room counts; only the variable name `rooms_and_n_apartments` and
  two docstrings follow.
- **The hidden type, $p_j$, $r_j$ and $t_j$ are not returned** (R12).

### 15.2 Calibration

Scripts `.mlflow-check/realism/s6_project_type.py`, `s6_room_mix.py`, `s6_level.py` (shared code
`s6_common.py`), each run once; outputs `s6_*.out`. They patch the two building draws in memory.
The real-world targets are from memory (R10).

**The project type** (20,000 neighborhoods, 199,189 buildings, rate 9, seed 2026).

| Quantity | Value | Target (confidence) |
|---|---|---|
| Urban renewal share | 64.9% | most new buildings (the user). In Israel renewal is about a quarter to a third of recent housing starts (medium); the simulated stock leans further to renewal by decision |
| By median age (under 24 to over 40, six bands) | 55.0 / 59.5 / 64.4 / 68.4 / 70.9 / 76.0% | renewal in older neighborhoods, a mild slope (the user) |
| By SES band (five) | 58.8 / 61.7 / 64.9 / 68.1 / 71.5% | no SES term; the rise is median age's (correlation with SES +0.07) |
| With a planned school / without | 46.4 / 69.1% | a planned school marks a new area (medium) |
| Neighborhoods of 8+ buildings: all new / mixed / all renewal | 10.9 / 56.1 / 33.0% | a greenfield area is all new, an old core mostly renewal (low to medium) |
| Intraclass correlation of the column | 0.56 | |
| R² on SES; on median age and the planned school; on all neighborhood features; with log size added | 0.005; 0.047; 0.047; 0.062 | a driver of its own |
| Correlation with median age / household size / size | +0.12 / −0.09 / −0.12 | |
| The exact intercepts for 65% and 15% | +1.77 and −1.57 | rounded to 1.8 and −1.6 |

**Towers and size** (the same draw; step 2's 11.2 in brackets, which predates step 3's size SDs).

| Quantity | Value |
|---|---|
| Tower share | 14.6% [15.3] |
| Tower share, new area / urban renewal | 21.2 / 11.0% |
| Tower share by SES band | 5.0 / 8.2 / 13.7 / 20.5 / 30.6% [3.6 / 7.8 / 13.8 / 22.9 / 35.4] |
| Tower share by median age | 8.5 / 11.4 / 13.5 / 16.0 / 20.3 / 22.1% [6.7 / 10.0 / 13.8 / 17.8 / 22.6 / 29.4] |
| Tower share with a planned school / without | 16.5 / 14.1% [21.4 / 13.9] |
| Tower-sized (52+) inside each SES tercile, new area / urban renewal | 14.2 / 8.0; 22.7 / 12.8; 35.0 / 19.6% |
| Tower-sized inside the middle SES tercile, by median-age tercile | 16.4 / 16.0 / 16.5% (flat: the age term is gone) |
| Neighborhoods with no tower among 10 buildings | 39% [38] |
| Size: mean, SD, median | 40.5, 25.6, 32 [40.7, 26.1, 32] |
| Mean size, new area / urban renewal | 44.7 / 38.1 |
| Clipped at 160 | 0.34% |
| Intraclass correlation of log size (the test's estimator) | 0.37 (the test asks for more than 0.30) |
| Correlation of size with SES / median age / household size | +0.16 / +0.09 / −0.09 [+0.19 / +0.14 / −0.13] |
| Mean rooms, all / new area / urban renewal | 4.001 / 3.982 / 4.014 |
| People per room where $H > 4.5$ | 1.27 [1.26] |
| 6-room share | 4.6% |

**The room mix's layer** (5,000 neighborhoods, 50,209 buildings, seed 42, today's type and size
draws).

| Quantity | Concentration 30 (today) | 100 | 300 | No layer |
|---|---|---|---|---|
| SD of the 4-room share | 0.123 | 0.100 | 0.091 | 0.087 |
| The same, buildings of 70+ apartments | 0.100 | 0.071 | 0.058 | 0.050 |
| R² of the 3-room share on the neighborhood features | 0.112 | 0.158 | 0.184 | 0.197 |
| The same, with log size | 0.152 | 0.210 | 0.243 | 0.262 |
| SD of a building's mean rooms | 0.242 | 0.208 | 0.197 | 0.189 |
| Buildings with no 6-room apartment | 33.4% | 25.3% | 22.7% | 20.9% |
| Mean rooms; 6-room share (apartment-weighted) | 4.001; 4.6% | the same | the same | the same |
| Children per apartment, 31 seeds | 0.8739 | | | 0.8746 (paired +0.0006, SE 0.0053) |
| Cohort split, 31 seeds | 26.9 / 38.2 / 34.9 | | | 26.9 / 38.1 / 35.0 |

**Is the layer essential? No.**
- *Realism:* real buildings probably vary more than a multinomial around the neighborhood's
  expected mix (one developer picks one mix), but the confidence is low, and the size term and the
  multinomial still leave a share SD of 0.05–0.09.
- *The benchmark:* without the layer the shares are still far from a function of the neighborhood
  (R² at most 0.26). They carry the same information per unit, with less spread.
- *The level:* the count is linear in the room counts and the mix stays unbiased, so the mean and
  the split do not move.
- *A higher concentration* (100, 300) sits between the two and keeps a parameter nobody can
  calibrate. Not taken.

**The level under the whole step** (`s6_level.out`; 31 seeds, 150 neighborhoods, rate 9; the
intercept at −0.74).

| Quantity | Step 5 | Step 6 |
|---|---|---|
| Children per apartment | 0.8739 (SD 0.041, 0.810–0.985) | 0.8811 (SD 0.042, 0.811–0.996) |
| Paired difference | | +0.0071 (SE 0.0049) |
| Seeds 42 / 7 / 11 | 0.849 / 0.912 / 0.865 | 0.858 / 0.908 / 0.857 |
| Zero share | 0.513 | 0.510 |
| Cohort split | 26.93 / 38.17 / 34.90 | 26.96 / 38.06 / 34.98 |
| Buildings per seed | 1498.1 | 1498.1, equal on every seed |
| Canonical config (60 neighborhoods, rate 3), 31 seeds: mean; zero share | 0.763–0.974; 0.484–0.557 | 0.744–1.009; 0.473–0.558 |

- The rise comes from the tower odds, not from the room mix: without the age term, towers (three
  times the apartments) stand more often in younger neighborhoods, which hold more children.
- On the canonical config two seeds of 31 (16 and 24) leave 0.75–1.00. The calibration test runs
  on the config's own seed, 42; 6.2 measures it.

**Candidates not taken** (`s6_project_type.out`, the last table; intercepts solved per candidate).

| Candidate | What it gives | Why not |
|---|---|---|
| 30% renewal, age slope 2.0 (the consult's pick) | by age 13 → 53%; 40% of neighborhoods all new | the user: most buildings are renewal |
| 35% renewal, age 1.5, school −1.5, plan SD 2.0 (the first draft) | 69% of neighborhoods mixed | the same; too mixed |
| 60% / 70% renewal | all-renewal neighborhoods 27.5 / 38.2% | 65% chosen: a clear majority, new areas still frequent |
| Age slope 0.5 | by age 60 → 70%, correlation with SES +0.04 | "an old neighborhood" barely visible |
| Age slope 2.0 | by age 45 → 85%, correlation with SES +0.14 | renewal clearly richer, against the user's note |
| A direct negative SES term | renewal in low-SES areas | the user: no SES term |
| A planned-school hint in the tower odds, +0.4 / +0.7 | towers with a planned school 20.7 / 23.7% against 13.6 / 12.9% | the hint already arrives through the project type (16.5 against 14.1%); the user chose the plain form |
| Tower term −1.5 | towers 25.3 / 9.4% by project type | the sign's confidence is low for Israel (pinui-binui builds towers) |
| Hidden tower effect SD 0.5 | intraclass correlation of log size 0.32 | too close to the test's 0.30; R14 stays |
| Today's tower terms kept, the project-type term added | the age term (+0.3) contradicts "renewal keeps the texture" | two terms would keep doing the column's job |

### 15.3 Downstream consistency

- **The intercept stays −0.74 (R40).** 6.2 measures, with the code, the 31-seed level and the
  paired difference against step 5 (`s5_level.out`'s per-seed values) and records them beside
  15.2. It does not re-centre. Step 7 changes the children model and re-centres on 31 seeds (R24).
- **6.2 stops and shows the evidence** if the 31-seed mean leaves 0.86–0.90, if the split is more
  than 1 point from 27 / 38 / 35, or if the canonical config at seed 42 fails a calibration range
  (0.75–1.00, 0.45–0.60, tolerance 0.20). A level that far off means a wrong draw, not this
  step's design.
- Both invariants of §5 stay. Step 5's anchor tests are untouched: they read the count at fixed
  inputs.
- Nothing in the children count or the cohort split reads the project type (15.1).

### 15.4 The config schema (`building` section)

```yaml
building:
  # Urban-renewal log-odds at the reference median age, without a planned school: about 65%
  # of new buildings are urban renewal.
  urban_renewal_log_odds_intercept: 1.8       # new
  # Renewal sits in older neighborhoods: per scaled decade of median age.
  urban_renewal_median_age_coef: 1.0          # new
  # A planned school marks a new area.
  urban_renewal_planned_school_coef: -2.0     # new
  # Hidden neighborhood plan: a neighborhood is mostly renewed or mostly new.
  urban_renewal_plan_sd: 3.0                  # new
  # Tower log-odds of a new-area building at SES 0.
  tower_log_odds_intercept: -1.6              # was -2.35
  tower_ses_coef: 0.7
  # Urban renewal keeps the texture; a new area has more towers.
  tower_urban_renewal_coef: -1.0              # new
  tower_propensity_sd: 1.0
  room_mix:
    supported_rooms: [3, 4, 5, 6]
    household_size_tilt: 0.10
    ses_tilt: 0.35
    building_size_tilt: -0.32
    room_distance_divisor: 2.0
    # Expected apartment shares before the tilts; the counts are one multinomial draw.
    base_shares: {"3": 0.30, "4": 0.41, "5": 0.24, "6": 0.05}
```

- **Removed:** `tower_median_age_coef`, `tower_planned_school_coef`,
  `room_mix.dirichlet_concentration`.
- **Validation added:** `urban_renewal_plan_sd` above 0. No sign constraints (11.4): the signs
  belong to the statistical tests.
- **The median age is scaled** with `features.median_age_reference` and `median_age_scale`, as
  the tower odds did.
- The other `building` fields do not change. `BuildingSimulator` still needs the transforms (the
  median age, and household size in the room tilt).

### 15.5 The tests

**New unit tests** (`tests/unit/test_building.py`).

| Test | Assertion | Fails when |
|---|---|---|
| The project type follows its formula | with the plan SD at 1e-9, the renewal share of four kinds of neighborhood (the reference, a planned school, median age +10, SES +1) matches the logistic formula; the SES +1 kind equals the reference | a slope is flipped or dropped; an SES term is added |
| The tower odds follow their formula (replaces the four kinds of today's test) | with the hidden effects and the size noise near zero, the tower share by project type at SES 0 and SES +1 matches the formula; median age +10 and a planned school give the same share as the reference inside a project type | the renewal term is flipped or dropped; an old term is left in |
| The replay oracle (exists; updated) | 15.1's draw order replayed with numpy equals the simulator exactly, the column included | the order, the plain multinomial or the column changes |
| The column under the override | with `apartments_per_building` set, `project_type` exists and holds only the two values | the draw sits inside the overridden branch |

**Config tests** (`tests/unit/test_config.py`): each of the three removed fields is rejected; a
zero plan SD is rejected.

**New validation tests** (`tests/validation/test_building_statistics.py`, the existing large
draw; shapes and signs, with what a mutation gave in the consult's draw).

| Test | Assertion | A mutation gives |
|---|---|---|
| Most buildings are urban renewal | the share is in 55–75% (64.9) | |
| Renewal rises with median age | across the median-age terciles (58.3 / 65.2 / 71.2) | a flipped slope falls; a dropped one is flat |
| A planned school marks a new area | inside the middle age tercile, renewal is at least 10 points lower with a planned school (48.9 against 69.2) | a dropped term: about 1 point |
| Neighborhoods are mostly one type | of the neighborhoods with 8+ buildings, at least 30% hold one type (43.3 at the test's seed; 43.9 at 2026) | a plan SD near zero: 18.4% at the test's seed (18.5 at 2026; 6.1, `s6_1_building_check.out`); the bound 30% sits 13 points from both |
| A new area has more towers | inside each SES tercile, the tower-sized share is higher in new areas (14.2 / 8.0; 22.7 / 12.8; 35.0 / 19.6) | a flipped term reverses it. A plain comparison is not enough: with the term dropped, renewal still differs through SES and median age |

**Existing tests that change.**
- `test_towers_rise_with_age_at_fixed_ses`: deleted (the relation is gone: 16.4 / 16.0 / 16.5).
- `test_a_planned_school_raises_the_tower_share`: replaced by "a new area has more towers". It
  would still pass (16.5 against 14.1), but it no longer tests a term.
- `test_the_tower_probability_follows_its_logistic_formula`: its four kinds (the table above).
- The exact column pins: `tests/unit/test_pipeline.py:41-57`, `tests/unit/test_building.py:47-55`.
- `tests/unit/test_building.py:127-210`: the replay (the new order; no Dirichlet at `:187`).

**Unchanged and still required:** the size tests (bounds, skew, mean 36–45, median 28–36, the
intraclass correlation above 0.30, the tower-sized share 8–22%), the tower share across the SES
terciles, the room-mix tests (mean rooms across the SES quintiles, people per room above 1.15,
the 6-room share under 8%, fewer rooms in tower-sized buildings inside each SES tercile), the
calibration ranges and the invariants.

**Characterization** (6.3a): the EDA fixture (`final_dataframe.columns`, `dtypes`, `shape`
16 → 17 columns, every hash) and `tests/characterization/eda_baseline.py` (`STRING_COLUMNS`
takes `project_type`; the column stays out of the neighborhood-constant check). The three
notebook pins are measured; the row counts should hold (the building counts do). Red after 6.1.

### 15.6 Effects on the benchmark, and the modeling side

- **A tenth feature, almost independent of the other nine** (R² 0.06). In step 6 it tells the
  models little about the children directly: it shifts the tower odds, so it relates to size
  (correlation −0.12). Its marginal relation to the children is real all the same, because
  renewal sits in older neighborhoods without a planned school. Notebook 01's text says that the
  direct effect arrives with step 7, and step 7's tests condition on the features.
- **`n_apartments`** depends a little less on SES and median age (+0.16 and +0.09, from +0.19 and
  +0.14).
- **Room shares** vary less between buildings (the 4-room share's SD 0.123 → 0.087) and follow
  the neighborhood more (R² 0.11 → 0.20). They remain the realized shares of the building.
- **Every seed's population changes;** the distributions of the children do not (15.2).
- **The stored results go stale:** a new config hash, so a new study folder; notebook 04's guard
  refuses the old store. Expected: the rerun is part B (`NEXT_PHASE_PLAN.md` §4), and nothing is
  rerun in this step (R9).

**The modeling side (R41), sub-task 6.3b.** Measured by an exploration of the tree:

| Where | What changes |
|---|---|
| Notebooks 02, 03, 04 | `X` already takes the column (the frame minus ids and targets). But `FeatureTransformer` drops every column no plan names (`remainder="drop"`), silently. So: a second `OneHot` plan for (`urban_renewal`, `new_area`) in the plans cell (`02:388-424`, `03:476-512`, `04:540-576`), and that plan added to each of the 12 feature variants of the next cell (36 lines; the school plan cannot be reused, its categories are fixed and plan names are unique). 03's and 04's cells must stay equal as text, and 02 must declare the same transformers as 03 (the pin tests) |
| Notebook 01 | the feature lists (`:173-186`), a count plot and a target summary beside school status's (`:466-490`, `:550-580`), the dummies (`:1064-1075`), the handoff list and table (`:2372-2447`), one sentence on step 7 |
| `src/age_group_prediction` | nothing. SHAP and permutation importance work per raw column and show the project type as one feature. Exact SHAP goes from 512 to 1,024 evaluations per row |
| The old stack | `ModelingSchema` (`modeling_config.py:740-779`) keeps its nine features; `build_modeling_table` drops the new column. Not extended (R41): about nine test files with hand-built tables would change for a stack only tests use |
| `checks/check_store.py` | nothing: its counts are per model and cohort |
| Docs | `FEATURE_TRANSFORMATIONS.md` (the feature tables and §8's code), `MODEL_INSPECTION.md` ("nine columns: 512", the timing), `HYPERPARAMETER_TUNING.md:133` |
| A check for 6.3b | with an intraclass correlation of 0.56 a small fold can hold one project type only; 6.3b fits one GLM variant on such a fold and records what happens |

### 15.7 Leads, not in this step

- **A project-type term in the room mix** (renewal apartments smaller, or the earlier idea that
  renewal moves families into larger ones): low confidence either way (A0.2). Today renewal has
  slightly more rooms (4.014 against 3.982), through its smaller buildings.
- **Renewal in low-SES areas** (the user's note): needs a direct SES term (R37).
- **Pinui-binui towers:** in Israel much of today's renewal is tower-heavy; the −1.0 is a mild
  form of "renewal keeps the texture". If step 7's analysis wants it, a third project type would
  be the honest form, not a sign change.
- **The young population of a new area is not the neighborhood's own** (the user): the median age
  describes the people already there. Step 7 gives new-area buildings their young families
  directly, in the count and the cohort split.
- **The planned-school term of the tower odds:** dropped; it returns only if the project type
  proves too weak a carrier.

### 15.8 Step 6 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| 6.0 | This plan and the design consult | Fable 5.2 | the consult | x |
| 6.1 | The config (15.4), the project-type draw, the tower odds and the multinomial (15.1), the unit and config tests (15.5), a check script against 15.2 | Opus 5.5 | a review subagent (Fable 5.2) | x |
| 6.2 | The level on 31 seeds with the paired difference (15.3); the validation statistics tests (15.5) | Opus 5.5 | no | x |
| 6.3a | Regenerate the EDA fixture and measure the pins; the full test suite; the simulator docs | Sonnet 5.5 | no | x |
| 6.3b | The column on the modeling side (15.6): notebooks 01–04, their pin tests, the three docs, the one-type fold check | Opus 5.5 | no | x |
| 6.3c | One `OneHot` over both categoricals, `drop` optional (R43): src, its unit tests, notebooks 02–04 and a drop pin, the docs | Opus 5.5 | no (Fable 5.2 reviewed the design) | x |
| 6.4 | An independent review of the whole step against §15, with a mutation check, then the PR text | Opus 5.5 | is the review | x |

Why these models: 6.1 changes the draw order, the config and the oracle together. 6.2 has fixed
rules and a script in `s5_level.py`'s form. 6.3a is mechanical and follows 5.3's scripts. 6.3b
edits three notebooks whose cells are pinned against each other, so a missed line is silent. 6.4
is the one read not anchored on the implementation.

**6.1. Done when:**
- [x] `configs/simulation.yml` and `BuildingSettings` / `RoomMixSettings` follow 15.4.
- [x] `BuildingSimulator` draws 15.1 in its RNG order; the building counts at seeds 42 and 7
      (150 neighborhoods, rate 9) equal `main`'s.
- [x] The unit and config tests of 15.5 pass; ruff and mypy as on `main`.
- [x] `.mlflow-check/realism/s6_1_building_check.py` prints 15.2's project-type and tower tables
      from the simulator itself, beside 15.2's numbers, and sets the bound of the one-type test.
- [x] Review findings reproduced and fixed. Expected red until 6.2 and 6.3: the validation
      tests that change, the EDA fixture, the notebook pins (not run here).

**6.2. Done when:**
- [x] `s6_2_level.py` prints the 31-seed level beside 15.2 and the paired difference against
      `s5_level.out`, then the canonical config at seed 42 and on the 31 seeds.
- [x] 15.3's stop rules hold, or the sub-task stopped with the evidence. No re-centring.
- [x] The validation tests of 15.5 are written and `tests/validation/` passes (output shown).

**6.3a. Done when:**
- [x] The EDA fixture is regenerated and each diff explained in 15.10; the pins are measured.
- [x] The full test suite passes except the notebook tests that wait for 6.3b, which are named.
- [x] `docs/SIMPLIFIED_MODEL_PLAN.md` and `docs/PARAMETER_REFERENCE.md` follow 15.1 and 15.4; a
      grep of `docs/` (not `docs/archive/`) for the removed fields is recorded.

**6.3b. Done when:**
- [x] Notebooks 02, 03 and 04 declare the project-type plan in every feature variant; 01 shows
      the column (15.6). No notebook is run with a click and nothing is logged.
- [x] The notebook pin tests and the full suite pass (output shown).
- [x] The three docs follow; the one-type fold check is recorded.

**6.3c. Done when** (R43; the design reviewed by Fable 5.2 against the code, 2026-11-30):
- [x] `transforms.py`: `OneHot(categories: dict[str, tuple[str, ...]], drop: Literal["first"] |
      None = None)`; its validator: a non-empty mapping, at least one level per column, unique
      levels; `build()` gives `OneHotEncoder(categories=[...per column...], drop=self.drop,
      sparse_output=False, handle_unknown="error")`. `reference_category`, `ordered_categories`,
      `unknown_policy`, `UnknownCategoryPolicy` and `_SKLEARN_HANDLE_UNKNOWN` (with its comment)
      are gone.
- [x] `transformer.py`: `validate()` refuses a one-hot plan applied to other columns than
      `list(categories)`, in that order, naming both; one sentence each in `validate()`'s and
      `Plan`'s docstrings (a one-hot plan names its own columns).
- [x] Unit tests (`test_feature_transforms.py`, `test_transformer_spec.py`,
      `test_feature_transformer.py`, `test_inspection_shap.py`, `test_inspection_permutation.py`):
      the constructors (`drop="first"` where a linear model is fitted); the reference test
      deleted; per `drop` setting, the names out over two columns and the reference's all-zero
      row; an unsupported `drop` rejected; the wrong-columns check over an extra, a missing and a
      swapped column, and a two-column fit that works.
- [x] Notebooks 02, 03, 04, identically: `CATEGORIES` (`school_status`: none, existing, planned;
      `project_type`: urban_renewal, new_area) and two plans in the plans cell, `one_hot_plan`
      (`drop=None`) and `one_hot_drop_first_plan`; one pair `(plan, list(CATEGORIES))` per
      variant, the trees (`tree`, `tree__ses_quadratic`) taking `one_hot_plan`, the other ten
      `one_hot_drop_first_plan`. 03 and 04 stay equal as text. The GLM and logistic design
      matrices are unchanged (the same columns in the same order).
- [x] A pin in `test_hyperparameter_tuning_notebook.py`: every LightGBM family's variant has
      `drop=None`, every other `drop="first"`.
- [x] Docs: `FEATURE_TRANSFORMATIONS.md` (§3.1's trees row: every level kept, so `none` takes one
      split; §4.6; §7; §8.0's plans and §8.1/§8.2's pairs), `HYPERPARAMETER_TUNING.md` and
      `MODEL_INSPECTION.md` (their dated examples keep their code; one note each);
      `docs/FEATURE_ENGINEERING.md` and `MODELING_GUIDE.md` are the old stack's and stay.
- [x] Static checks (ruff; mypy on the two src files with `--cache-dir` in
      `.mlflow-check/realism/`), the unit tests of the five files and the notebook pins, then
      the full suite, each once.
- [x] Recorded for part B: stored studies are not keyed on the feature transformers, so the
      LightGBM studies of the current config hash must be deleted before the rerun; 04's guard
      refuses every earlier run (the one-hot dump changed).

**6.4. Done when:**
- [x] The step is reviewed against 15.1–15.6 as a new reader, and for simplicity; each finding is
      reproduced, then fixed.
- [x] Each mutation fails a test, or the gap is recorded: the age slope flipped; the
      planned-school term dropped; an SES term added to the project type; the plan SD near zero;
      the tower's renewal term flipped; the same dropped; an old tower term (median age, the
      planned school) left in; the Dirichlet left in; the column missing under the override; the
      project-type plan missing from one feature variant of one notebook; a tree variant given
      `drop="first"`; a one-hot plan applied to its columns in another order.
- [x] The PR title, body, squash text, branch deletion and the commands for step 7's branch are
      printed in the chat.

### 15.9 Session prompts

**The opening** is `docs/NEXT_PHASE_PLAN.md` §8's, joined with the sub-task's text into one block.

| Sub-task | Text after the opening |
|---|---|
| 6.1 (Opus 5.5) | `Sub-task 6.1 (Opus 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R12-R14, R36-R42) and §15 (15.1 the model, 15.4 the config, 15.5 the tests, 15.8 your done-when list, 15.10 the record), src/student_simulator/building.py and config.py, tests/unit/test_building.py, and .mlflow-check/realism/s6_common.py (the decided draws as an in-memory patch) with s6_project_type.out. The plan's values are decided: do not re-derive them; if one fails a check, stop and show the evidence. Implement: the config schema (15.4); _sample_project_type before _sample_apartment_totals, the tower odds on SES and project type, the column project_type after neighborhood_id, the room counts as one multinomial call (15.1, its RNG order); the unit and config tests of 15.5. Write and run once .mlflow-check/realism/s6_1_building_check.py: 15.2's project-type and tower tables from the simulator, beside 15.2's numbers, the building counts at seeds 42 and 7 against main's, and the one-type share with the plan SD near zero. Static checks (ruff; mypy with --cache-dir in .mlflow-check/realism/) before the tests; run tests/unit once (the validation tests that change, the EDA fixture and the notebook pins are red until 6.2 and 6.3: do not run or fix them). Run an independent review subagent before the stop. Tick 6.1's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 6.2 (Opus 5.5) | `Sub-task 6.2 (Opus 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §15 (15.2, 15.3, 15.5's validation tests, 15.8, 15.10), .mlflow-check/realism/s5_level.py as the form, s5_level.out and s6_level.out. Write and run once .mlflow-check/realism/s6_2_level.py: the 31-seed benchmark level beside 15.2, the paired difference against step 5's per-seed values, then the canonical config at seed 42 and on the 31 seeds. Apply 15.3's stop rules; no re-centring (R40). Then write the validation tests of 15.5 in tests/validation/test_building_statistics.py (delete and replace the two that 15.5 names) and run tests/validation/ once. Tick 6.2's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 6.3a (Sonnet 5.5) | `Sub-task 6.3a (Sonnet 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §15 (15.5 characterization, 15.6, 15.8, 15.10) and 14.10's 5.3 entry, with .mlflow-check/realism/s5_regenerate_eda_fixture.py and s5_measure_pins.py as the form. Add project_type to STRING_COLUMNS in tests/characterization/eda_baseline.py; regenerate the EDA fixture and measure the three notebook pins with s6_ copies of those scripts; explain each diff; run the full test suite once and name the notebook tests that wait for 6.3b; update docs/SIMPLIFIED_MODEL_PLAN.md and docs/PARAMETER_REFERENCE.md, and record a grep of docs/ (not docs/archive/) for the three removed fields. Keep the s6_ scripts as short and plain as step 5's. Tick 6.3a's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 6.3b (Opus 5.5) | `Sub-task 6.3b (Opus 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §15 (15.6's modeling-side table, 15.8, 15.10), the plans cell and the feature-variants cell of notebooks/02_objective_eda.py, 03_hyperparameter_tuning.py and 04_model_inspection.py, tests/characterization/test_hyperparameter_tuning_notebook.py and test_model_inspection_notebook.py (the cross-notebook pins), and notebooks/01_eda.py where it handles school_status. Declare a second OneHot plan for project_type (urban_renewal, new_area) and add it to every feature variant, identically in 02, 03 and 04; show the column in 01 beside school status, with one sentence that its direct effect on the children arrives in step 7. Do not extend ModelingSchema (R41). Do not click any notebook button and log nothing. Write and run once .mlflow-check/realism/s6_3b_one_type_fold.py: one GLM variant fitted on a fold that holds one project type only; record what happens. Static checks, then the notebook pin tests and the full suite once. Update FEATURE_TRANSFORMATIONS.md, MODEL_INSPECTION.md and HYPERPARAMETER_TUNING.md. Tick 6.3b's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 6.3c (Opus 5.5) | `Sub-task 6.3c (Opus 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R43) and §15 (15.8's 6.3c list, 15.10's 6.3b entry), src/age_group_prediction/feature_engineering/transforms.py (OneHot) and transformer.py (Plan, FeatureTransformer.validate), the OneHot tests in tests/unit/ (test_feature_transforms, test_transformer_spec, test_feature_transformer, test_inspection_shap, test_inspection_permutation), and the plans and feature-variants cells of notebooks 02, 03 and 04 with their pin tests. Implement R43 as 15.8's 6.3c list says: one OneHot with a column-to-levels mapping and an optional drop, the order check in validate(), the unit tests, the two plans in the notebooks (trees drop=None, the rest drop='first'), the drop pin, the docs. Do not touch the old FeatureSpec stack. Do not click any notebook button and log nothing. Static checks, then the touched unit tests and the notebook pins, then the full suite, each once. Tick 6.3c's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 6.4 (Opus 5.5) | `Sub-task 6.4 (Opus 5.5). On feat/realistic-project-type. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R36-R43) and §15 as a new reader, and 14.10's 5.4 entry with .mlflow-check/realism/s5_review_check.py as the form. Review the whole step (git diff main) against 15.1-15.6, and also for overcomplication and readability; reproduce each finding before fixing it. Run the mutation check of 15.8's list on copies of the tree in .mlflow-check/realism/, once. Then print the PR title and body, the squash title and description, the branch deletion commands and the commands to start step 7 on its branch. Tick 6.4's boxes, add its entry to 15.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |

After the PR is merged: merge `main` into `docs/project-summary`, then step 7
(`docs/NEXT_PHASE_PLAN.md` §3.1, sub-task 7.0, Fable 5.2), planned here as §16.

### 15.10 Record

#### Planning, 6.0 (2026-11-29, Fable 5.2)
- **Source:** `docs/NEXT_PHASE_PLAN.md` §9, A0.2 (T1, T3), `.mlflow-check/realism/a0_t1.out` and
  `a0_t3.out`.
- **Runs:** in memory first (plan mode), then saved and run once: `s6_room_mix.py`,
  `s6_project_type.py`, `s6_level.py` with `s6_common.py`; outputs `s6_*.out`. The saved runs
  agree with the in-memory ones. No simulator file changed.
- **The user's choices** (two dialogs, with the measurements):
  - *Round 1.* The tower odds: SES and the project type, with or without a planned-school hint
    (left open). The project type: most buildings are urban renewal; a new area attracts a young
    population that is not the neighborhood's own; renewal is the old, perhaps low-SES
    neighborhood; no SES relation if possible. The intercept stays, step 7 re-centres. The
    notebooks in step 6, the old stack untouched.
  - *Round 2.* 65% renewal (against 60 and 70); the age slope 1.0 (against 0.5, 2.0 and a
    negative SES term); the tower odds without the hint (against +0.4 and +0.7).
- **The modeling-side cost** (an exploration of the tree): 15.6's table.
- **The Fable consult** (independent, its own computation in memory; it worked at a 30% renewal
  share, before the user's round 1). Its findings:
  1. The room-mix numbers reproduce; the layer is not essential; the vectorized multinomial is
     the right code. Taken (R39).
  2. Removing the layer alone needs no re-centring (0.8746 against 0.8739). Confirmed by
     `s6_room_mix.out`.
  3. The tower change, not the room mix, lifts the level (0.885 at its 30% design). At the
     decided 65% design the level is 0.881, inside the band; the user keeps −0.74 (R40).
  4. A building-level draw with a strong neighborhood effect, plan SD 3.0: taken. A
     neighborhood-level column would compete with the hidden neighborhood effect on 150 units; a
     column that varies inside neighborhoods can explain part of the building effect in step 7.
     Its share (30%) and slope (2.0) were not taken: the user decided otherwise.
  5. The tower odds on SES and the project type alone, the term −1.0 and not −1.5 (the sign's
     confidence is low for Israel), the hidden effect kept at SD 1.0: taken (R38).
  6. No room-mix and no size term for the project type: taken (R42).
  7. The draw order, `_sample_project_type` before the totals, the field names: taken (15.1,
     15.4).
  8. The tests, and that a plain new-against-renewal tower comparison does not see a dropped
     term: taken (15.5).
  9. The column is not marginally uninformative; the notebooks' one-hot plan is hard-coded; a
     small fold can hold one type: taken (15.6).
  10. The decisions reopened and 11.2's rows that must be rewritten: taken (§1, 15.2).
- **Differences recorded:**
  - The first in-memory run printed an intraclass correlation of log size of 0.45 for today; that
    was the plain between-over-total ratio. The test's ANOVA estimator gives 0.37–0.38, as the
    consult found.
  - The consult's level of 0.885 belongs to its 30% design.
- **Summary text this step moves, for AS1** (`docs/PROJECT_SUMMARY.md` on
  `docs/project-summary`, line numbers at `a74682c`):
  - the overview of section 2 (`:35`): a building's form, now after its project type;
  - 2.2's hidden neighborhood values (`:145-147`): a third one, the plan; the tower propensity's
    wording ("towers come with renewal or new-construction plans");
  - 2.2's building type (`:158-176`): the tower odds, their reference neighborhood and the three
    multipliers ($e^{0.3}$ per ten years and $e^{0.7}$ with a planned school go; the renewal
    term comes); a new paragraph for the project type and its formula;
  - 2.2's room tilt (`:215-217`): unchanged formula; the sentence on towers and SES still holds;
  - 2.2's room draw (`:235-242`): the Dirichlet paragraph and formula become one multinomial;
  - 2.3's last sentence on a building-size term (`:389`: "new towers draw young families, while
    renewal towers bring older owners"): now stated by a column; step 7 rewrites it;
  - 2.5's column table (`:441-458`): the new column, 16 → 17 columns;
  - section 3: a "Project type" entry in 3.2 beside "School status" (`:529`); the feature count
    wherever it says nine;
  - section 4.4's placeholder is Model 3's Dirichlet-multinomial, unrelated: it stays.
- **Not run:** the code change; the test suite; the EDA fixture; the canonical config at seed 42
  under the decided model (6.2); the one-type test's bound at 65% (6.1); the benchmark fits (R9).

#### 6.1 (2026-11-29, Opus 5.5; review Fable 5.2)
- **Code:** `configs/simulation.yml` and `BuildingSettings` / `RoomMixSettings` follow 15.4 (the
  three fields removed, `urban_renewal_plan_sd` above 0). `building.py`: `_sample_project_type`
  before `_sample_apartment_totals`, which takes `is_urban_renewal` for the tower odds; the column
  `project_type` after `neighborhood_id`; the room counts as one `rng.multinomial` call. RNG order
  as 15.1 and `s6_common.py`'s patch. `pipeline.py`: `building_columns`, one docstring;
  `features.py`: one docstring.
- **Tests:** 15.5's unit and config tests. The project-type and tower formula tests, the replay
  in 15.1's order with the column, the contract and pipeline column pins. The column under the
  override is two assertions in `test_building_exact_overrides_are_respected`, not a new test.
  The tower test makes the project type a fair coin (its three terms at 0), so each kind × type
  cell holds about 5,000 buildings. Config: the three removed fields rejected, a zero plan SD
  rejected.
- **Check** (`.mlflow-check/realism/s6_1_building_check.py`, run once, `.out`; the simulator
  itself, no patch; 20,000 neighborhoods, 199,189 buildings, seed 2026):
  - every observable row of 15.2's two tables equals 15.2. The one exception is the middle
    median-age tercile, 65.3 against 65.2 (the boundary values are left out; 6.0 used `pd.qcut`);
  - the tower type is hidden, so the tower shares are the mean of the simulator's own tower
    probabilities: 14.7% (15.2: 14.6), new area / renewal 21.3 / 11.1, by SES band
    4.8 / 8.3 / 13.7 / 20.8 / 30.6, planned school / not 16.7 / 14.2; no tower among 10, expected
    38% (39). All within 0.3 points;
  - the building counts at seeds 42 and 7 (150 neighborhoods, rate 9) equal `main`'s code
    (`git archive main` in `s6_main/`, a subprocess): 1523 and 1561, per neighborhood;
  - neighborhoods of 8+ buildings holding one type: 43.9% / 43.3% (seed 2026 / the validation
    seed 20,261,125) at plan SD 3.0; 18.5% / 18.4% at SD 1e-9. The 6.2 test's bound stays at 30%
    (15.5).
- **Static checks:** ruff check: no new findings; ruff format: two new findings fixed (the
  remaining ones are `main`'s, on lines the change does not touch). mypy (`--cache-dir` in
  `.mlflow-check/realism/`): 4 errors in `config.py`, all on lines the change does not touch.
- **Tests:** `tests/unit` once: 1427 passed, 1 skipped, 1 xfailed
  (`s6_1_pytest_output.txt`). After the review fixes, `tests/unit/test_building.py`: 7 passed
  (`s6_1_pytest_after_review.txt`). Not run: `tests/validation/` (6.2), the EDA fixture and the
  notebook pins (6.3).
- **Review** (Fable 5.2 at the user's request, independent, 14 mutations on a copy in
  `.mlflow-check/realism/s6_1_review/fable/`): no bugs; every 15.5 mutation is caught except an
  SES term of 0.1 in the project type (0.3 is caught). Fixed: the project-type test runs at
  intercept 0, where the logistic slope is 0.25 rather than 0.12; a comment restored on the
  `np.repeat` alignment in `_sample_apartment_totals`; the replay uses `_logistic`; one docstring
  re-wrapped; one test comment clarified. Not changed: the override assertion (4 buildings; the
  replay covers the values); the replay's 3 neighborhoods (the formula tests guard the dropped
  terms). For 6.3a: `docs/SIMPLIFIED_MODEL_PLAN.md:61-62` still lists the two tower fields.

#### 6.2 (2026-11-29, Opus 5.5)
- **Script:** `.mlflow-check/realism/s6_2_level.py`, run once, output `s6_2_level.out`. All of
  15.3's rules pass; no re-centring (R40).
  - *Step 5 per seed:* `s5_level.out` holds only the aggregates, so step 5 is redrawn with
    `main`'s code (`s6_main/`, a subprocess). It reproduces `s5_level.out`: mean 0.8739, SD 0.0412,
    split 26.93 / 38.17 / 34.90.
  - *The level, the tree's code* (benchmark, 31 seeds): mean 0.8811 (SD 0.0424, 0.811–0.996), zero
    share 0.510, split 26.96 / 38.06 / 34.98, seeds 42 / 7 / 11 at 0.858 / 0.908 / 0.857. These equal
    15.2 (`s6_level.out`), so the code equals 6.0's in-memory patch. Paired against step 5:
    +0.0071 (SE 0.0049). The building counts are equal on every seed.
  - *The canonical config:* seed 42 has mean 0.819, zero share 0.525 and oracle recovery 0.071,
    all inside the calibration ranges. Over the 31 seeds the mean runs 0.744–1.009, with seeds 16
    and 24 outside 0.75–1.00 (as 15.2 expected); zero share 0.473–0.558; recovery at most 0.157.
- **The new tests' statistics** on their draw (seed 20,261,125, 20,000 neighborhoods, rate 9), as
  decided and under 15.5's mutations (config overrides):

  | Variant | Renewal % | By age tercile | Last − first | Planned gap | One type % | Tower gap per SES tercile |
  |---|---|---|---|---|---|---|
  | decided | 65.6 | 57.9 / 66.0 / 72.8 | +15.0 | +20.9 | 43.3 | +6.3 / +10.9 / +14.3 |
  | age slope flipped | 65.7 | 70.8 / 66.0 / 60.2 | −10.6 | +20.9 | 42.6 | +7.0 / +11.1 / +15.3 |
  | age slope dropped | 65.8 | 64.6 / 66.0 / 66.8 | +2.2 | +20.9 | 42.2 | +6.7 / +10.9 / +14.8 |
  | planned term dropped | 69.6 | 62.7 / 70.3 / 75.7 | +13.1 | −0.9 | 44.6 | +6.1 / +10.9 / +14.4 |
  | plan SD 1e-9 | 77.0 | 66.4 / 77.6 / 86.9 | +20.5 | +41.4 | 18.4 | +6.3 / +10.4 / +12.8 |
  | tower term flipped | 65.6 | 57.9 / 66.0 / 72.8 | +15.0 | +20.9 | 43.3 | −12.1 / −15.5 / −19.3 |
  | tower term dropped | 65.6 | 57.9 / 66.0 / 72.8 | +15.0 | +20.9 | 43.3 | −0.1 / +0.5 / −0.7 |

- **Margins set from the table**, each between the decided value and the mutated one:
  - *Renewal rises with median age:* increasing, and last minus first at least 8 points. A dropped
    slope still rises (+2.2; a planned school is more common in younger neighborhoods), so 15.5's
    plain form would not catch it.
  - *A new area has more towers:* the gap is at least 3 points in each SES tercile. With the term
    dropped the gaps sit within a point of zero, so a plain `>` would catch the mutation only by
    chance.
  - *Planned school:* 10 points (decided +20.9, dropped −0.9). *One type:* 30% (43.3 against
    18.4). *Renewal share:* 55–75%.
- **Tests** (`tests/validation/test_building_statistics.py`):
  - deleted `test_towers_rise_with_age_at_fixed_ses`;
  - replaced `test_a_planned_school_raises_the_tower_share` with `test_a_new_area_has_more_towers`;
  - added `test_most_buildings_are_urban_renewal`, `test_renewal_rises_with_median_age`,
    `test_a_planned_school_marks_a_new_area` and `test_neighborhoods_are_mostly_one_type`.
  - Ruff as on `main` (one new format finding fixed).
- **`tests/validation/`** once: 60 passed in 8.6 minutes (`s6_2_pytest_output.txt`; step 5: 57). The
  Bayesian recovery tests print diagnostics warnings (R-hat, ESS); they pass.
- Next: 6.3a (Sonnet 5.5).

#### 6.3a (2026-11-30, Sonnet 5.5; plan review Fable 5.2)
- **Plan review** (the user's ask, before any change; read-only): it found that `s6_main/` had no
  `tests/characterization`, so the old-fixture check would have failed, and several places the
  doc edits missed. All taken.
- **EDA fixture** (`tests/characterization/fixtures/eda_jupyter_baseline.json`):
  - First, `main`'s code (`575ba0e`; `s6_main/`, with `main`'s `eda_baseline.py` added)
    reproduced the committed fixture exactly (`s6_old_sanity.py`, `s6_old_sanity_output.txt`),
    so every difference is step 6's.
  - `eda_baseline.py`: `project_type` is in `STRING_COLUMNS`. It stays out of the
    neighborhood-constant check.
  - `s6_regenerate_eda_fixture.py` (step 5's script, new names) reproduced the old file byte for
    byte, then wrote the new one. 8 flattened fields changed, 44 did not (`s6_fixture_diff.txt`):
  - `config.content_sha256`: `configs/simulation.yml` changed (6.1);
  - `final_dataframe.columns`, `shape` (16 → 17 columns, with the EDA's own
    `n_children_total`; the dataset goes from 15 to 16) and `dtypes.project_type` (new,
    `string`): the new column;
  - `final_dataframe.sha256`, `cohort_share_describe_sha256`,
    `feature_target_correlations_sha256` and `summaries.targets`: a new population. Every draw
    after the building counts moves (15.1), and the tower odds and the room draw changed. 15.2
    has the 31-seed comparison. Against step 5's fixture:

    | Target | Mean | SD | Max | Zero share | Median |
    |---|---|---|---|---|---|
    | Kindergarten | 9.22 → 9.43 | 9.34 → 9.42 | 98 → 105 | 4.3% → 4.9% | 7 → 7 |
    | Elementary | 13.05 → 13.24 | 12.08 → 11.72 | 109 → 141 | 2.4% → 1.4% | 10 → 10 |
    | High school | 11.97 → 11.87 | 11.25 → 10.51 | 108 → 124 | 1.6% → 1.6% | 9 → 9 |
    | Total | 34.24 → 34.54 | 30.17 → 29.43 | 292 → 355 | 0.3% → 0.0% | 26 → 27 |

    The quartiles move by at most 1. The maxima are single buildings.
  - **Not changed:** 1523 rows, the other columns and dtypes, and the building-count statistics
    (the counts are drawn first). All nine quality checks are still true.
- **Pinned counts** (`s6_measure_pins.py`): **none changed**: rows 1523 and 1561 (seeds 42 and
  7), split 913/305/305, `n_train_val` 1218, wrong second share 974/244/305, whole table to the
  second call 1142/381/305. No notebook assert moved.
- **Full suite**, no marker filter, once: 1556 passed, 1 skipped, 1 xfailed, 13 warnings, in
  10 min 36 s (`s6_pytest_output.txt`; step 5: 1548 passed). The NUTS recovery warning is step
  5's (worst R-hat 1.086).
  - **No notebook test waits for 6.3b:** all of them pass. They cannot see the missing plan,
    because `FeatureTransformer` drops the undeclared column silently (15.6). So 6.3b's own
    check is that every feature variant names the plan.
- **Docs** (`s6_edit_docs.py`, each old text matched once; then one paragraph rewrapped):
  - `docs/SIMPLIFIED_MODEL_PLAN.md` follows 15.1 and 15.4: the config table; §4's building
    table; Step 2 (the plan, the project type, the tower odds, the draw order, what the
    apartment-count override skips); Step 3's single multinomial; one line each in §2, §7 and
    §9's Stage 3 (no term in the children count or the cohort split; Stage 3's per-project
    design is still future work); the stale-sections note.
  - `docs/PARAMETER_REFERENCE.md` describes the future model, so it got short notes only (the
    user's choice), at §5.2 and §6.4, pointing here. Its values stay.
  - This plan's step 6 status header, which still said 6.1 was next.
- **Grep** of `docs/` without `docs/archive/`, after the doc edits and before this entry
  (`s6_docs_grep.txt`):
  - the three removed fields: only this plan (8 lines: steps 2 and 3, and 15.4) and
    `NEXT_PHASE_PLAN.md` (1, A0.2's finding). None in `SIMPLIFIED_MODEL_PLAN.md`;
  - other mentions of a Dirichlet or the old tower terms are unrelated: the cohort split's
    Dirichlet-multinomial remark in `SIMPLIFIED_MODEL_PLAN.md`; the future-model docs
    (`PARAMETER_REFERENCE.md`, including §6.4's own 45, `DATA_GENERATION_PLAN.md`,
    `PROBLEM_DEFINITION.md`, `legacy/`); the Bayesian model's and Model 2's docs, plans and
    audit records; `SIMULATOR_WHITE_BOX_PLAN.md` (a past plan).
- **Docs that wait for 6.3b:** `FEATURE_TRANSFORMATIONS.md`, `MODEL_INSPECTION.md`,
  `HYPERPARAMETER_TUNING.md` (15.6).
- **Docs that wait for the reruns (R9):** 5.3's list stands (`SIMPLIFIED_MODEL_PLAN.md`'s
  neighborhood section, §5 and statistical-check ranges among them).
- **Docs that wait for the summary update (AS1):** `docs/PROJECT_SUMMARY.md`, by 6.0's list.
- **Leads:** for 6.3b, `PLOT_INVENTORY` in `eda_baseline.py` lists
  `school_status_frequency`; if notebook 01's project-type plot belongs there, the fixture
  changes again. For 6.4, `docs/README.md`'s row for this plan stops at step 5.
- **Static checks:** ruff check passes on `eda_baseline.py`; the format findings equal
  `main`'s, none on the changed line.
- Next: 6.3b (Opus 5.5).

#### 6.3b (2026-11-30, Opus 5.5; plan review Fable 5.2)
- **Plan review** (the user's ask, read-only, Fable 5.2): all 14 findings taken. Among them: one
  table and a crosstab in 01 rather than four outputs; the guard test's name; the stale
  "only building-level" statements in `FEATURE_TRANSFORMATIONS.md`; the doc examples stamped as
  run keep their code.
- **The user's choices** (the dialog): the reference `urban_renewal`; one guard test; the dated
  example of `MODEL_INSPECTION.md` kept, its prose notes the ten columns; notebook 01 shows why
  the column belongs in the models, through its relation to size, the room mix and the other
  features. `PLOT_INVENTORY` in `eda_baseline.py` is left as it is: it is a semantic-only record
  of the old Jupyter baseline, and no test reads it against 01.
- **Notebooks 02, 03, 04** (`s6_3b_edit_notebooks.py`, each match counted):
  - `one_hot_project_type_plan` (`OneHot(("urban_renewal", "new_area"), reference
    "urban_renewal")`) is in the plans cell, and its pair follows the school pair in all 12
    feature variants;
  - 03's and 04's cells are equal as text;
  - 04's SHAP comment says ten columns.
- **Notebook 01:**
  - the categorical list takes the column, which feeds the unique counts;
  - two count plots in one figure, and a target summary by project type;
  - a new cell, "what it relates to": a table and a crosstab, with the reading and the sentence
    on step 7;
  - the conditional models' dummies come from both categoricals;
  - the handoff list and its table each take a row.
- **The guard test** (`test_every_feature_variant_declares_every_feature`): every candidate of
  03 declares every column of `X`, except `n_apartments` for the GLMs. It was written first and
  failed at its assert (`s6_3b_guard_before.txt`). 02 and 04 are covered through the pins.
- **`s6_3b_eda_project_type.py`** (01 run once as a script; `.out`): the notebook runs end to
  end.
  - *Renewal / new area:*

    | | Renewal | New area | Correlation with new area |
    |---|---|---|---|
    | `n_apartments` | 38.1 | 44.1 | +0.114 |
    | median age | 31.1 | 29.9 | −0.106 |
    | SES | 0.00 | −0.16 | −0.091 |
    | children per apartment | 0.868 | 0.922 | +0.049 |
    | kindergarten share | 0.254 | 0.268 | +0.053 |

  - *Other correlations:* the room shares are within ±0.05, and every other row of the table is
    smaller still in magnitude.
  - *New-area share by school status:* none 24.3%, planned 54.9%, existing 35.1%.
- **`s6_3b_one_type_fold.py`** (the notebooks' table, 1523 rows; run once; `.out`):
  - *The real folds:* the random folds always hold both types; the smallest minority count in a
    validation fold is 58.
  - *One-type neighborhoods:* 42.0% of them hold one type only, which matters for a grouped split.
  - *The fits:* `glm_base` with the plan, as a Poisson GLM of the total with the exposure.

    | Fitted on | Rows | New-area coefficient | Deviance: renewal | Deviance: new area | Deviance: all |
    |---|---|---|---|---|---|
    | all | 913 | 0.0062 | 6.142 | 7.429 | 6.576 |
    | renewal only | 583 | 0.0000 | 6.143 | 7.363 | 6.555 |
    | new area only | 330 | 0.0000 | 6.205 | 7.584 | 6.671 |

  - *What happens:* nothing raises. A constant dummy gets coefficient 0 under the L2 penalty, and
    the intercept carries the level. On all rows the coefficient is near 0, as step 6's simulator
    has no direct term.
- **Docs:**
  - `FEATURE_TRANSFORMATIONS.md` (`s6_3b_edit_feature_doc.py`, 20 edits, each matched once):
    §3.1, §4.6 (retitled; the reference), §5 (the columns, a "why it is in" bullet, the dummy
    count), §6.1 (the building level, consequences 1 and 3), §7 (a row; the interactions row),
    §8.0's plan, and §8.1's and §8.2's pairs. The reference statistics are pre-realism and are
    left as they were;
  - `HYPERPARAMETER_TUNING.md` (stamped as run): a note under the candidates, with no code
    change;
  - `MODEL_INSPECTION.md`: a note on the ten columns (1,024 evaluations per row).
- **Static checks** (`s6_3b_static_checks.out`, findings on changed lines only):
  - ruff check: RUF059 fixed (an unused figure); PLR1711 (the bare `return` marimo writes in
    every cell) is left, as on `main`;
  - ruff format: the new lines were fixed; the remaining hunks are `main`'s lines.
- **Tests:**
  - the two notebook pin files: 58 passed (`s6_3b_pins_output.txt`);
  - the full suite, once: 1557 passed, 1 skipped, 1 xfailed, in 11 min 20 s
    (`s6_3b_pytest_output.txt`; 6.3a: 1556, plus the guard test).
- **Leads for 6.4:**
  - only the L2 Poisson was checked. At `alpha=0`, under a grouped split, the NB2 fit (a
    statsmodels fit without a penalty) would see an all-one dummy exactly collinear with the
    intercept;
  - the mutation "the plan missing from one variant" is now caught by the guard test (03) or the
    pins (02, 04).
- Next: 6.3c (Opus 5.5): one `OneHot` with an optional `drop` (R43, decided after 6.3b).

#### 6.3c (2026-11-30, Opus 5.5; design and code reviews Fable 5.2)
- **Design** (the user, after 6.3b: `drop="first"` optional, one plan for one-hot). Fable 5.2
  read it against the code, and the user chose in the dialog (R43):
  - a mapping of columns to levels with `drop`, over one-column `OneHot`s (4 plans, 2 pairs per
    variant);
  - `unknown_policy` removed;
  - a sub-task of its own;
  - a drop pin.
- **src:**
  - `OneHot(categories: dict[str, tuple[str, ...]], drop: Literal["first"] | None = None)`: the
    first level is the reference, and an unknown level raises. `reference_category`,
    `ordered_categories`, `unknown_policy`, `UnknownCategoryPolicy` and `_SKLEARN_HANDLE_UNKNOWN`
    are gone.
  - `Plan.check_columns` (called by `FeatureTransformer.validate()`) refuses a one-hot plan
    applied to other columns than its mapping's, or in another order.
- **Notebooks 02, 03, 04** (`s6_3c_edit_notebooks.py`, each match counted):
  - `CATEGORIES` and two plans, `one_hot_plan` (every level) and `one_hot_drop_first_plan`;
  - one pair `(plan, list(CATEGORIES))` per variant: the 2 trees take the first plan, the 10
    linear variants the second;
  - 03 and 04 equal as text;
  - the linear design matrices unchanged (Fable: the same columns, in the same order).
- **Tests:**
  - `test_feature_transforms.py`: the mapping's validation, an unsupported `drop`, the names and
    rows per `drop` setting over two columns (not in alphabetical order), an undeclared level;
  - `test_transformer_spec.py`: a two-column fit, and the wrong columns (extra, missing, swapped)
    under the spanning-rules header;
  - `test_feature_transformer.py`: every level kept by default;
  - the two inspection tests: the constructor;
  - the pin `test_the_trees_keep_every_level_and_the_linear_models_drop_the_reference`.
- **Docs** (`s6_3c_edit_docs.py`, `s6_3c_edit_docs_review.py`):
  - `FEATURE_TRANSFORMATIONS.md`: §3.1's trees row, §4.6, §7, §8's vocabulary row and a rule,
    §8.0's plans, §8.1's and §8.2's pairs;
  - `HYPERPARAMETER_TUNING.md` and `MODEL_INSPECTION.md`: their dated examples keep their code,
    with one note each after it.
- **Code review** (Fable 5.2, read-only, before any test run): no bugs. Taken:
  - the tests moved under the right header;
  - the inspection note moved to its example;
  - the comments' wording (only swapped columns that share levels are silent);
  - the column-order test;
  - the doc wording;
  - an unused assert and import removed.

  Fable proposed a module-level helper for the column check; it became `Plan.check_columns`, the
  logic under its class.
- **Static checks** (`s6_3c_static_checks.out`): ruff check found nothing on changed lines.
  `ruff format` was run on the three files whose only hunks were the change's own. mypy on the
  two src files: no issues. Rechecked after the review's fixes. 6.3b's filter script was reused,
  so its raw ruff files now hold 6.3c's run.
- **Tests:**
  - the five unit files and the two notebook pin files: 275 passed, 1 skipped, 1 xfailed
    (`s6_3c_targeted_output.txt`);
  - the full suite, once: 1564 passed, 1 skipped, 1 xfailed, in 11 min 5 s
    (`s6_3c_pytest_output.txt`; 6.3b: 1557, plus 7 tests).
- **For part B:** stored studies are not keyed on the feature transformers. The LightGBM studies
  of the current config hash must be deleted before the rerun. 04's guard refuses every earlier
  run, because the one-hot dump changed. With every level kept, LightGBM's `colsample_bytree`
  samples from 13 columns (14 with the SES square), two of them redundant.
- **For 6.4:** two more mutations in 15.8's list: a tree variant given `drop="first"`, and a
  one-hot plan applied in another order.
- Next: 6.4 (Opus 5.5).

#### 6.4 (2026-11-30, Opus 5.5; plan review Fable 5.2)
The whole step (`git diff main`, 30 files) read against 15.1–15.6 and R36–R43 as a new reader, and
for simplicity and readability. Fable 5.2 reviewed the review plan (the user's rule): the pass
criterion names the intended test, row 12 swaps every linear pair, the anchors are written out, the
fixes go before the copies, R43 in two places.
- **No defect in the model, the config, the tests or the notebooks.**
  - `building.py` follows 15.1 and its RNG order; the column is written outside the override
    branch; the old tower terms and the Dirichlet loop are gone. The config matches 15.4, the
    tests 15.5 and 6.2's margins, the pipeline 15.1's last bullets.
  - `OneHot`, `Plan.check_columns`, the two plans and the drop pin match R43; the variants cell is
    identical in 02, 03 and 04.
- **Fixed** (each reproduced first):
  1. `pipeline.py`: 6.1's rewrap left a docstring line of 101 characters (`main`'s file has none
     over 88). Re-wrapped.
  2. `building.py`: the context comment said "shared by both stages"; three draws read it now.
  3. `docs/README.md`: the realism plan's row stopped at step 5 (6.3a's lead). Step 6 added.
  4. This plan: the status header said "Next: 6.4", and it and §15's intro said R36–R42.
- **Checked, left:** 01's `pd.get_dummies(drop_first=True)` drops the alphabetical first level
  (`new_area`, as `existing` for school), only in the EDA's conditional model; the override
  assertion is a subset check (the replay covers the values); the dated doc examples keep their run
  code (6.3b, 6.3c).
- **Static checks:** ruff check passes on the two fixed files; `ruff format` on `building.py`
  reports only `main`'s lines (`s6_4_fmt_main.txt` against `s6_4_fmt_new.txt`).
- **The mutation check** (`.mlflow-check/realism/s6_4_review_check.py`, run once after the fixes;
  output `s6_4_review_check_output.txt`): a copy of `src`, `configs`, `tests`, `notebooks` and
  `pyproject.toml` per row in `s6_mutants/`; both packages asserted inside each copy. Two groups:
  SIM (`test_building`, `test_config`, `test_pipeline`, `test_building_statistics`, 77 tests,
  about 3 s) and MOD (the three one-hot unit files and the three notebook pin files, 245 tests,
  about 65 s). The pass criterion is that the intended test fails; the replay fails most simulator
  rows by construction and does not count alone.

  | Mutation | Tests that fail |
  |---|---|
  | none (control), SIM / MOD | 0 (77 passed) / 0 (243 passed, 1 skipped, 1 xfailed) |
  | 1. the age slope flipped | the project-type formula; renewal rises with median age |
  | 2. the planned-school term dropped | the formula; a planned school marks a new area; the replay |
  | 3. an SES term of 0.1 in the project type | the formula (6.1's hardest case, now caught) |
  | 4. the plan SD near zero | mostly one type; the renewal share (77% > 75%) |
  | 5. the tower's renewal term flipped | the tower formula; a new area has more towers; the size and tower-share tests; the replay |
  | 6. the same dropped | the tower formula; a new area has more towers; the size and tower-share tests |
  | 7a. the old median-age tower term left in | the tower formula |
  | 7b. the old planned-school tower term left in | the tower formula; the replay |
  | 8. the Dirichlet left in | the replay |
  | 9. the column missing under the override | `test_building_exact_overrides_are_respected` |
  | 10. the tree's one-hot pair removed (02, 03, 04) | every variant declares every feature; the drop pin (the pair also held `school_status`) |
  | 11. the SES-quadratic tree given `drop="first"` (02, 03, 04) | the drop pin |
  | 12. the ten linear pairs in another order (02, 03, 04) | 12 errors: 04's tests whose shared fixture fits the models |
  | 13. the order check removed | the extra, missing and swapped cases of `test_transformer_spec.py` |

  - **No gap.**
  - The notebook rows edit all three notebooks alike, so the cross-notebook pins stay quiet and
    only the semantic tests can catch them.
  - Row 12's error text was not kept (the script prints the test ids). The fixture fits the
    linear models, and the swap is refused at `validate()`.
  - Rows 1, 3, 6 and 7a leave the replay passing (its 3 neighborhoods, kept in 6.1); the formula
    tests carry them, as 6.1 expected.
- **Tests:** none rerun; the fixes are a comment and a docstring. The control rows cover the tree
  as it will be committed. 6.3c's full suite stands: 1564 passed, 1 skipped, 1 xfailed.
- The PR text is printed in the chat. Next: the PR; after the merge, merge `main` into
  `docs/project-summary`, then 7.0 (Fable 5.2), planned here as §16.

## 16. Step 7: the project type's effects on the children, and less hidden noise

Decided on 2026-11-29 in `docs/NEXT_PHASE_PLAN.md` (A0.2, topics T1 and T4) and on 2026-11-30 in
7.0's two dialogs. Branch `feat/realistic-children-noise`. Two changes to the outcome stages:

- **The project type gets its direct effects.** A new-area building holds more and younger
  children than an urban-renewal one at the same features.
- **Less hidden noise.** The three hidden effects shrink by about 0.7, so the features explain
  83% of the variance of a building's total, from 72%.

Decisions R44–R49 (§1). The step reopens R18 and R30 (the hidden SDs; a building-level term),
and the values of R26 and R35 (the reference shares, the intercept). It fulfils R36 and R40.

### 16.1 The model

$N_b = 1$ where building $b$ is in a new area, 0 in urban renewal. Everything else is §12's and
§13's.

| # | Variable | Formula | Why |
|---|---|---|---|
| 1 | Hidden effects of the count | $u_b \sim \mathcal N(0, 0.18^2)$, $w_j \sim \mathcal N(0, 0.14^2)$ | were 0.25 and 0.20 |
| 2 | Log expected count | $\log\mu_i = -0.81 + \rho_{r_i} + x_j - 0.15\,(r_i - 4)\,x_j + \text{daycare, school and median-age terms} + 0.20\,N_b + u_b + w_j$ | a new area draws young families; a renewal building returns part of its apartments to older owners. $e^{0.20} \approx 1.22$: renewal holds 18% fewer children |
| 3 | Count | $n_i = \min(\mathrm{NB2}(\mu_i,\ \phi = 3),\ 10)$ | unchanged |
| 4 | Hidden effect of the split | $v_b \sim \mathcal N(0, 0.15^2)$ | was 0.20 |
| 5 | Score | $\theta_i = 0.20\,(r_i - 4) - 0.20\,(1 - e^{-D_j/3}) + 0.25\,\tilde M_j + 0.05\,\tilde H_j - 0.25\,P_j - 0.30\,N_b + v_b$ | a positive score means older children; a new area's families are young |
| 6 | Probabilities | the softmax of $\log 0.186 - 1.0\,\theta_i$, $\log 0.371$, $\log 0.443 + 1.1\,\theta_i$ | the form is unchanged; the three shares move |
| 7 | Counts | a multinomial of the apartment's total | unchanged |

- **The reference apartment sits in an urban-renewal building** (R44): the majority type and the
  reference level of the models' one-hot. The intercept is the log expected count of a 3-room
  apartment there; the reference shares are the probabilities of a 4-room apartment there.
- **RNG order unchanged:** the building effects, the neighborhood effects, one NB2 draw per
  apartment; one cohort effect per building, one multinomial per apartment. Every draw up to the
  apartments is the same for a seed, so the buildings, their project types and their rooms do
  not change; the children do.
- **No interaction** of the project type with any feature, and no change to the school terms
  (R49).
- **In code:**
  - `ApartmentSimulator.join_context` selects `["building_id", "neighborhood_id",
    "project_type"]` from the building frame. The list stays explicit: no other building column
    reaches the outcome stages.
  - `outcomes.py`: a design column `new_area` (`project_type == "new_area"`, as a float) in
    `build_design_matrix` and in `_build_lifecycle_features`; one entry in each
    `_feature_coefficients`; the term lists in the docstrings of `sample_total_children` and
    `sample_cohorts`.
  - `pipeline.py`, `building.py` and `aggregate_to_buildings` do not change.

### 16.2 Calibration

Scripts `.mlflow-check/realism/s7_budget.py` and `s7_level.py` (shared code `s7_common.py`), each
run once; outputs `s7_*.out`. The two terms are an in-memory patch; with both at zero the patched
simulator is today's. "Explained" is the variance over buildings of the expected count given the
features, over the variance of the count; the features include the room counts and the project
type; the cap is ignored. The real-world targets are from memory (R10).

**T4 re-measured on the simulator after step 6** (1,000 neighborhoods, rate 9, seed 42: 10,050
buildings, 406,169 apartments). The component columns are shares of the noise.

| Target | Explained | Realized | Building effect | Neighborhood effect | Cohort effect | NB2 draw | Multinomial |
|---|---|---|---|---|---|---|---|
| Total | 72.3% (A0.1: 70.7%) | 72.5% | 48% | 31% | | 19% | |
| Kindergarten | 65.0% | 64.9% | 29% | 19% | 19% | 12% | 19% |
| Elementary | 68.3% | 68.4% | 40% | 25% | 1% | 16% | 18% |
| High school | 60.8% | 61.1% | 31% | 20% | 17% | 14% | 16% |

Noise per building: 0.40 of the expected count. By project type, with no term: 0.89 children per
apartment in renewal against 0.93 in a new area, kindergarten 26% against 28%.

**The count's hidden SDs** (explained share of the total; the level held; the noise split at a
count term of +0.20).

| Building / neighborhood SD | No term | Term +0.20 | Building / neighborhood / NB2 | Noise per building |
|---|---|---|---|---|
| 0.25 / 0.20 (today) | 72.3% | 73.7% | 49 / 31 / 19% | 0.41 |
| 0.20 / 0.15 | 79.5% | 80.7% | 46 / 26 / 27% | 0.35 |
| **0.18 / 0.14** | 81.6% | **82.7%** | 42 / 26 / 31% | 0.33 |
| 0.20 / 0.10 (the consult) | 82.0% | 83.1% | 54 / 13 / 32% | 0.33 |
| 0.15 / 0.15 | 83.0% | 84.1% | 32 / 32 / 34% | 0.32 |
| 0.15 / 0.12 | 84.8% | 85.8% | 37 / 24 / 39% | 0.31 |
| 0.12 / 0.10 | 87.5% | 88.4% | 30 / 21 / 49% | 0.28 |

The terms add about one point; the SDs do the work.

**The two terms** (SDs 0.18 / 0.14 / 0.15; split as kindergarten / elementary / high school).

| Quantity | No term | Decided | Target (confidence) |
|---|---|---|---|
| Children per apartment, renewal / new area | 0.89 / 0.93 | 0.81 / 1.05 (ratio 0.78; 0.82 at fixed features) | renewal lower: a third to a half of a pinui-binui building returns to older owners (sign medium-high, size low) |
| Split, renewal | 26 / 38 / 36 | 22.1 / 37.4 / 40.5 | older (medium-high; size low) |
| Split, new area | 28 / 38 / 34 | 33.0 / 38.7 / 28.3 | a new neighborhood is young: kindergarten 38–45% of ages 3–18 in a Harish-type area (sign high; size low-medium) |
| Split, new area with a planned school (13% of apartments) | 34 / 39 / 28 | 38.5 / 38.4 / 23.1 | the brand-new neighborhood |
| Split, renewal without a planned school | 25 / 38 / 37 | 21.3 / 37.2 / 41.5 | |
| Planned school minus the others, kindergarten / high school | +7.9 / −8.5 points | +10.5 / −11.1 | +6 to +10 (low-medium); see 16.7 |
| Explained: total / kindergarten / elementary / high school | 72 / 65 / 68 / 61% | 82.7 / 78.5 / 78.2 / 70.3% | the total in 80–85% (the user) |

**Re-centring** (`s7_level.out`; 31 seeds, 150 neighborhoods, rate 9).

| Quantity | Today | Decided |
|---|---|---|
| Intercept | −0.74 | exact −0.808, rounded **−0.81** |
| Reference shares | 0.222 / 0.384 / 0.394 | exact 0.1860 / 0.3711 / 0.4429, rounded **0.186 / 0.371 / 0.443** |
| Children per apartment | 0.8811 (SD 0.042, 0.811–0.996) | 0.8714 (SD 0.042, 0.803–0.987) |
| Seeds 42 / 7 / 11 | 0.858 / 0.908 / 0.857 | 0.856 / 0.893 / 0.841 |
| Zero share | 0.510 | 0.509 |
| Cohort split | 26.96 / 38.06 / 34.98 | 27.01 / 38.01 / 34.98 |
| Explained share of the total, realized per seed | 71.8% (67.1–76.9) | 81.9% (77.6–85.3) |
| Buildings per seed | | equal on every seed |
| Canonical config (60 neighborhoods, rate 3), 31 seeds: mean; zero share | 0.744–1.009; 0.473–0.558 | 0.745–1.002; 0.468–0.550 |
| Canonical config at seed 42: mean; zero share | 0.819; 0.525 | 0.806; 0.522 |

- The shares are solved on the 31 seeds pooled. On the 1,000-neighborhood draw alone they come
  out 0.1835 / 0.3703 / 0.4462; both give 27.0 / 38.0 / 35.0 within 0.1 point.
- On the canonical config seeds 16 and 24 leave 0.75–1.00, as before the step. The calibration
  test runs on seed 42.

**The statistical tests' numbers** (`s7_level.out`, section 4; 1,000 neighborhoods, rate 9,
seed 42, realized).

| Quantity | Decided | Today | Both terms flipped | Building SD left 0.25 | Neighborhood SD left 0.20 | Cohort SD left 0.20 |
|---|---|---|---|---|---|---|
| Explained share of the total | 0.828 | 0.725 | 0.803 | 0.776 | 0.791 | 0.828 |
| Inside mixed neighborhoods (526): log ratio of children per apartment, new over renewal | +0.209 | +0.007 | −0.200 | | | |
| The same: kindergarten share, new minus renewal | +0.090 | +0.011 | −0.065 | | | |
| The same: high-school share | −0.106 | −0.007 | +0.093 | | | |
| New area with a planned school: kindergarten / high school | 0.393 / 0.225 | 0.339 / 0.274 | 0.209 / 0.419 | | | |
| Kindergarten, buildings of 60+ apartments minus smaller | +0.020 | +0.002 | −0.013 | | | |
| The same inside renewal / inside a new area | −0.001 / −0.003 | −0.003 / −0.004 | | | | |
| SD of a building's kindergarten share (20+ children) | 0.112 | 0.105 | 0.092 | 0.110 | 0.111 | 0.117 |
| Mean; zero share; at the cap | 0.893; 0.500; 0.045% | 0.902; 0.503; 0.066% | | | | |

**Candidates not taken.**

| Candidate | What it gives | Why not |
|---|---|---|
| SDs 0.20 / 0.10 (the consult's pick) | 83.1%, the same share; neighborhood effect 13% of the noise | it also changes the balance between the two effects, on an argument about random and grouped splits that no model run supports. 0.18 / 0.14 / 0.15 is one rule: every hidden effect times about 0.7 |
| SDs 0.20 / 0.15 | 80.7%; 77.0–81.1% on the consult's five benchmark-size draws | the bottom of the target |
| SDs 0.15 / 0.15; 0.15 / 0.12 | 84.1%; 85.8% | the top of the target and above it |
| Count term +0.10 | 0.85 against 0.99 children per apartment | close to what median age and school status already give |
| Count term +0.25 (the consult's pick), +0.30 | 0.80 against 1.07; 0.78 against 1.10 | the user: 18% fewer |
| Cohort term −0.20 | renewal 23 / 38 / 39, new area 31 / 39 / 30 | milder than the planned-school term |
| Cohort term −0.40 | new area with a planned school 40 / 38 / 22; renewal 21% kindergarten | the strongest term of the split |
| Cohort SD kept at 0.20; 0.10 | kindergarten 76%, high school 68%; 80% and 72% | the user: all three effects shrink alike |
| The indicator 1{urban renewal} | the same model, intercept about −0.61 | the reference would be the minority type and not the models' reference level |
| The cohort's planned-school term at −0.20 | planned gap +9.0 / −9.7 points (the in-memory run) | 16.7 |
| An interaction with the planned school; a third project type; a higher $\phi$ | | overcomplicated; $\phi$ stays (A0.2) |

### 16.3 Downstream consistency

- **The intercept is −0.81 and the reference shares are 0.186 / 0.371 / 0.443** (R48).
- **7.2 re-runs the 31 seeds with the code.** The patch keeps the RNG order, so each seed's mean,
  zero share and split must equal `s7_level.out`'s per-seed table to its four printed decimals.
  Any difference stops the sub-task with the evidence: it means the code and the plan disagree.
- **7.2 also stops** if the canonical config at seed 42 fails a calibration range (0.75–1.00,
  0.45–0.60, the recovery tolerance 0.20). There is no automatic re-centring.
- **Step 5's count anchor is re-stated.** At household size 3.0, age 31, with no daycare or
  school, a 3-room apartment in an urban-renewal building has a log mean of −0.96: the household
  term plus the crowding term at 3 rooms, −0.81 + 1.15 · log(1.30 / 1.48) = −0.959. It was −0.89
  at the intercept −0.74. The room gaps 0.45 / 0.80 / 0.95 stay. (Corrected in 7.1: the first
  text, −0.94, left out the crowding term.)
- Both invariants of §5 stay.

### 16.4 The config schema

```yaml
total_children:
  # Reference 3-room apartment in an urban-renewal building: log expected count.
  intercept: -0.81                 # was -0.74
  # A new area draws young families; urban renewal holds exp(-0.20) = 18% fewer children.
  new_area_coef: 0.20              # new
  building_effect_sd: 0.18         # was 0.25
  neighborhood_effect_sd: 0.14     # was 0.20

cohort:
  # A new area's children are younger.
  new_area_coef: -0.30             # new
  building_effect_sd: 0.15         # was 0.20
  # The reference apartment's probabilities (theta = 0: 4 rooms, no daycares, median age 31,
  # household size 3.18, no planned school, an urban-renewal building). The population's split
  # is about 27 / 38 / 35%.
  reference_shares:
    kindergarten: 0.186            # was 0.222
    elementary: 0.371              # was 0.384
    highschool: 0.443              # was 0.394
```

- **Added:** `new_area_coef` in `TotalChildrenSettings` and in `CohortSettings`, required, with no
  sign constraint (the signs belong to the statistical tests).
- **No field removed, no new validation.** Every other field keeps its value.

### 16.5 The tests

**New unit tests.**

| Test | Assertion | Fails when |
|---|---|---|
| The join carries the project type (`test_apartment_stage.py`) | the context's building columns are the two ids and `project_type`; a planted extra building column stays out | the column is not joined; every building column is merged |
| The dummy (`test_design.py`) | `new_area` is 1 for `new_area` and 0 for `urban_renewal`, in both designs | the indicator is inverted |
| The count term (`test_total_children_stage.py`) | two apartments that differ only in the project type differ by +0.20 in the log mean | the sign is flipped, the term dropped, the wrong indicator used |
| The cohort term (`test_cohort_aggregation_stage.py`) | their scores differ by −0.30; the kindergarten probability is higher and the high-school one lower in the new area | the same, in the cohort stage |
| The reference apartment | in an urban-renewal building it gets exactly 0.186 / 0.371 / 0.443; in a new area it does not | the wrong reference level |

**Config tests** (`test_config.py`): a config without `total_children.new_area_coef` or without
`cohort.new_area_coef` is rejected.

**New validation tests** (1,000 neighborhoods, rate 9, seed 42, as the two existing files; the
numbers are 16.2's last table).

| Test | Assertion | Decided | A mutation gives |
|---|---|---|---|
| A new area holds more children (`test_children_statistics.py`) | inside the neighborhoods that hold both project types, the log ratio of children per apartment, new over renewal, is in 0.10–0.30 | +0.209 | no term +0.007; flipped −0.200. A plain comparison would not do: renewal differs without a term (0.88 against 0.93) |
| The features explain most of the total | 1 − mean((C − E[C given the features])²) / Var(C) over the buildings is in 0.81–0.88, the expectation from the simulator's own log mean with the effects at zero | 0.828 | the building SD left at 0.25: 0.776; the neighborhood SD left at 0.20: 0.791; today 0.725 |
| A new area holds younger children (`test_cohort_statistics.py`) | inside mixed neighborhoods, the kindergarten share is over 0.04 higher and the high-school share over 0.04 lower in new-area buildings | +0.090 / −0.106 | no term +0.011 / −0.007; flipped −0.065 / +0.093 |
| The youngest corner is not extreme | a new area with a planned school: kindergarten under 0.45, high school over 0.18 | 0.393 / 0.225 | a doubled cohort term |

**Existing tests that change.**
- `tests/unit/test_design.py`: the three exact column lists gain `new_area`; the hand-built
  building frames gain the column (also in `test_cohort_aggregation_stage.py`,
  `test_total_children_stage.py`, `test_apartment_stage.py`).
- `tests/unit/test_cohort_aggregation_stage.py`: the share literal (`:220`) and the
  one-apartment-per-term table with its formula comment (`:224-238`).
- `tests/unit/test_total_children_stage.py:188-201`: the count anchor (16.3); its helper
  `_one_neighborhood_context` takes a project type.
- `tests/validation/test_cohort_statistics.py`, `test_building_size_has_no_effect`: the bound
  0.03 is asserted inside each project type (−0.001 and −0.003). Overall the gap is now +0.020,
  because new areas hold more of the large buildings and younger children.
- `tests/validation/helpers.py:104-118`: the recovery's hand-written `expected` dict gains
  `new_area`. It is silent if forgotten: the errors loop over its own keys.

**Unchanged and still required:** the level tests, small households, proportionality, crowding,
the cap, the planned school, large households, the room gap, older areas, "buildings differ"
(0.112, range 0.07–0.14), the calibration ranges, the invariants, the recovery tolerance.

**A recorded gap:** no statistical test separates a cohort SD of 0.20 from 0.15 ("buildings
differ" gives 0.117 against 0.112, inside one range). The value is carried by the config and by
the per-seed identity of 16.3.

**Characterization** (7.3): the EDA fixture is regenerated (the columns do not change; the
children do); the three notebook pins are measured (the building counts hold).

### 16.6 Effects on the benchmark, and the modeling side

- **`project_type` now has a ground truth:** a main effect of +0.20 on the log count, which a
  log-link GLM estimates directly as the `project_type_new_area` coefficient, and a shift of the
  split toward kindergarten.
- **It is a kindergarten feature.** At the same features a new-area apartment holds about 1.7
  times the kindergarten children of a renewal one and about 0.9 times the high-school children:
  the two terms nearly cancel there. High school stays the least explained target (70%).
- **Less noise to hide behind:** the features explain 83% of the total (72%) and 78 / 78 / 70% of
  the cohorts (65 / 68 / 61%). A model's error now says more about the model.
- **The seed's level:** 0.856 children per apartment at seed 42 (0.858 today).
- **The stored results go stale** (a new config hash). The rerun is part B; nothing is rerun in
  this step (R9).
- **The modeling side needs no code change:** notebooks 02–04 already declare the column (R41,
  R43). **No project-type interaction is added to the models** (R49): the simulator's term is a
  main effect. The texts that say "step 7 gives it its direct effect" or "step 7 decides" are
  updated in 7.3 (16.8).

### 16.7 Leads, not in this step

- **The planned-school gap** in kindergarten is +10.5 points, just past step 4's target of +6 to
  +10: a planned school and a new area often coincide and their effects add. Lowering the
  cohort's planned-school term to −0.20 gives +9.0 and reopens R27. The user: the school terms
  stay; the reading (a brand-new neighborhood) is the intended one.
- **Renewal holds only slightly more teenagers in absolute terms** (a new area's high-school
  count is about 0.9 times renewal's at the same features); a clear surplus would need a smaller
  count term or a larger cohort term.
- **The zero share** stays 0.50 against about 0.60 (R18's open item).
- **The explained share is mostly exposure** (`n_apartments`); the noise of a per-apartment rate
  is a different number, for part C's noise floor (C2a).
- **42% of neighborhoods hold one project type**, so the term is identified from the mixed ones
  and from contrasts between neighborhoods.
- 15.7's leads stand (a room-mix term, renewal in low-SES areas, pinui-binui towers).
- **Added after 7.3b:** urban renewal is likelier where a school exists, no longer a lead (§17).

### 16.8 Step 7 sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| 7.0 | This plan and the design consult | Fable 5.2 | the consult; a plan review | x |
| 7.1 | The config (16.4), `join_context` and the two design columns (16.1), the unit and config tests and the existing unit tests that change (16.5), a check script against 16.2 | Opus 5.5 | a review subagent | x |
| 7.2 | The 31 seeds with the code against `s7_level.out` (16.3); the validation tests (16.5) | Opus 5.5 | no | x |
| 7.3 | Regenerate the EDA fixture and measure the pins; the full test suite; the docs and notebook 01's text | Sonnet 5.5 | no | x |
| 7.3b | The user runs notebook 01 and reads it, after 7.3's commit and before 7.4 | the user (Sonnet 5.5 helps, in 7.3's session) | no | x (stopped at a decision; the notebook is read again in 7.3f) |
| 7.3c | Plan the existing-school term of the renewal odds (the user's 7.3b decision; reopens R37) | Fable 5.2 | in the plan | x |
| 7.3d | The existing-school term: the config, the code, the tests, the check against the plan (17.7) | Opus 5.5 | a review subagent | x |
| 7.3e | The EDA fixture and pins, notebook 01's cell, the docs, the full suite (17.7) | Sonnet 5.5 | no | x |
| 7.3f | The user runs notebook 01 again and checks the sections 17.7 names | the user | no | x |
| 7.4 | An independent review of the whole step against §16 and §17, with a mutation check, then the PR text | Opus 5.5 | is the review | x |

Why these models: 7.1 changes the join, two designs and many hand-built test frames together.
7.2 has a fixed identity rule and tests with measured bounds. 7.3 is mechanical and follows
6.3a's scripts. 7.4 is the one read not anchored on the implementation.

**7.1. Done when:**
- [x] `configs/simulation.yml`, `TotalChildrenSettings` and `CohortSettings` follow 16.4, with
      the intercept −0.81 and the shares 0.186 / 0.371 / 0.443.
- [x] `join_context` and `outcomes.py` follow 16.1; ruff and mypy as on `main`.
- [x] The new unit and config tests of 16.5 pass, and the existing unit tests that change are
      updated; `tests/unit` passes (output shown).
- [x] `.mlflow-check/realism/s7_1_outcome_check.py` prints, from the simulator itself at seed 42
      (1,000 neighborhoods, rate 9), children per apartment and the split by project type
      beside 16.2's numbers.
- [x] Review findings reproduced and fixed. Expected red until 7.2 and 7.3: the validation tests
      that change, the EDA fixture, the notebook pins (not run here).

**7.2. Done when:**
- [x] `s7_2_level.py` prints the per-seed table of the 31 seeds from the code beside
      `s7_level.out`'s, and the canonical config at seed 42.
- [x] 16.3's rules hold, or the sub-task stopped with the evidence. No re-centring.
- [x] The validation tests of 16.5 are written, with `new_area` in the recovery's `expected`
      dict and the building-size guard inside each project type; `tests/validation/` passes
      (output shown).

**7.3. Done when:**
- [x] The EDA fixture is regenerated and each diff explained in 16.10; the pins are measured.
- [x] The full test suite passes (output shown).
- [x] The docs follow 16.1 and 16.4:
      - `docs/SIMPLIFIED_MODEL_PLAN.md`: the two formulas and every old value (the SDs 0.25,
        0.20, 0.20, the intercept, the reference shares);
      - `docs/FEATURE_TRANSFORMATIONS.md` (`:590-594`, `:722`, `:851-852`): the project type has
        a direct effect; no interaction is added (R49);
      - `notebooks/01_eda.py` (`:658-665`, `:2536`): the same two statements;
      - `docs/PARAMETER_REFERENCE.md`: its pointer names §16.
- [x] A grep of `docs/` (not `docs/archive/`, not the two plans) and `notebooks/` for "step 7"
      and for the old values is recorded.

**7.3b (the user). Done when:**
- [ ] Notebook 01 is run on the clean tree and read against 7.3's chat checklist; the result is
      recorded in 16.10.
- [ ] `git status --short notebooks/` is empty afterwards.

**7.4. Done when:**
- [x] The step is reviewed against 16.1–16.6 and 17.1–17.6 as a new reader, and for simplicity;
      each finding is reproduced, then fixed.
- [x] Each mutation fails a test, or the gap is recorded: the count term's sign flipped; the same
      dropped; the cohort term's sign flipped; the same dropped; the indicator inverted; the
      column not joined; every building column joined; the building SD left at 0.25; the
      neighborhood SD left at 0.20; the cohort SD left at 0.20 (16.5's recorded gap); `new_area`
      missing from the recovery's `expected` dict.
- [x] The same for §17's mutations: the existing-school term dropped; flipped; put on the
      planned indicator; the intercept left at 1.8; the planned term at −0.5.
- [x] `docs/README.md`'s row for this plan names steps 6 and 7 (7.3's lead).
- [x] The PR title, body, squash text, branch deletion and the commands for the next branch are
      printed in the chat.

### 16.9 Session prompts

**The opening** is `docs/NEXT_PHASE_PLAN.md` §8's, joined with the sub-task's text into one block.

| Sub-task | Text after the opening |
|---|---|
| 7.1 (Opus 5.5) | `Sub-task 7.1 (Opus 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R44-R49) and §16 (16.1 the model, 16.3, 16.4 the config, 16.5 the tests, 16.8 your done-when list, 16.10 the record), src/student_simulator/outcomes.py, apartment.py (join_context) and config.py, tests/unit/test_design.py, test_total_children_stage.py, test_cohort_aggregation_stage.py and test_apartment_stage.py, and .mlflow-check/realism/s7_common.py (the decided terms as an in-memory patch) with s7_level.out. The plan's values are decided: do not re-derive them; if one fails a check, stop and show the evidence. Implement: the config schema and values (16.4); join_context carrying project_type by name; the design column new_area in both outcome stages with its coefficient (16.1); the new unit and config tests and the existing unit tests that change (16.5: the column lists, the share literal and term table, the join's columns, the count anchor at -0.96, the hand-built building frames). Write and run once .mlflow-check/realism/s7_1_outcome_check.py: children per apartment and the split by project type at seed 42 (1,000 neighborhoods, rate 9) beside 16.2's numbers. Static checks (ruff; mypy with --cache-dir in .mlflow-check/realism/) before the tests; run tests/unit once (the validation tests that change, the EDA fixture and the notebook pins are red until 7.2 and 7.3: do not run or fix them). Run an independent review subagent before the stop. Tick 7.1's boxes, add its entry to 16.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 7.2 (Opus 5.5) | `Sub-task 7.2 (Opus 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §16 (16.2's last two tables, 16.3, 16.5's validation tests, 16.8, 16.10), .mlflow-check/realism/s6_2_level.py as the form, s7_level.py and s7_level.out. Write and run once .mlflow-check/realism/s7_2_level.py: the 31 seeds (150 neighborhoods, rate 9) from the code, each seed's mean, zero share and split beside s7_level.out's per-seed table, then the canonical config at seed 42. Apply 16.3's rules: any difference from the table, or a failed calibration range, stops the sub-task with the evidence; no re-centring. Then write the validation tests of 16.5 (two in test_children_statistics.py, two in test_cohort_statistics.py, the building-size guard inside each project type, new_area in the expected dict of tests/validation/helpers.py) and run tests/validation/ once. Tick 7.2's boxes, add its entry to 16.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 7.3 (Sonnet 5.5) | `Sub-task 7.3 (Sonnet 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §16 (16.1, 16.4, 16.5 characterization, 16.6, 16.8's 7.3 list, 16.10) and 15.10's 6.3a entry, with .mlflow-check/realism/s6_regenerate_eda_fixture.py and s6_measure_pins.py as the form. Regenerate the EDA fixture and measure the three notebook pins with s7_ copies of those scripts; explain each diff; run the full test suite once. Update the docs and notebook 01's text exactly as 16.8's 7.3 list says (the project type has a direct effect of +0.20 on the log count and -0.30 on the cohort score; no interaction is added on the modeling side); do not click any notebook button and log nothing. Record a grep of docs/ (not docs/archive/, not the two plan documents) and notebooks/ for "step 7" and the old values. Keep the s7_ scripts as short and plain as step 6's. Tick 7.3's boxes, add its entry to 16.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 7.4 (Opus 5.5) | `Sub-task 7.4 (Opus 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R44-R51), §16 and §17 as a new reader, and 15.10's 6.4 entry with .mlflow-check/realism/s6_4_review_check.py as the form. Review the whole step (git diff main) against 16.1-16.6 and 17.1-17.6, and also for overcomplication and readability; reproduce each finding before fixing it. Read 16.10's 7.3b entry and 17.9's 7.3f entry (my own runs of notebook 01) and review whatever they changed; if your fixes change notebook 01 or the simulator, name the sections of the notebook I must check again before the PR. Run the mutation check of 16.8's list (§17's mutations included) on copies of the tree in .mlflow-check/realism/, once. Then print the PR title and body, the squash title and description, the branch deletion commands and the commands for the next task (merge main into docs/project-summary, then AS1). Tick 7.4's boxes, add its entry to 16.10 and a line to docs/NEXT_PHASE_PLAN.md §9.` |

After the PR is merged: merge `main` into `docs/project-summary`, then the summary update
(`docs/NEXT_PHASE_PLAN.md` §3.1, AS1 and AS2), then part B.

### 16.10 Record

#### Planning, 7.0 (2026-11-30, Fable 5.2)
- **Source:** `docs/NEXT_PHASE_PLAN.md` §9, A0.2 (T1, T4), `.mlflow-check/realism/a0_t4.out`.
- **Runs:** in memory first (plan mode), then saved and run once: `s7_budget.py`, `s7_level.py`
  with `s7_common.py`; outputs `s7_*.out`. The saved runs agree with the in-memory ones (72.3%
  today, 82.7% decided). No simulator file changed.
  - In `s7_budget.out`'s section 5 the cohort SD column is rounded to one decimal: its rows are
    0.20, 0.15, 0.10.
  - The first in-memory estimate of the reference shares (0.184 / 0.370 / 0.446) was solved on
    one 1,000-neighborhood draw; the decided values are solved on the 31 seeds pooled.
- **The user's choices** (two dialogs, with the measurements):
  - *Round 1.* The count's SDs 0.18 / 0.14 (against 0.20 / 0.15, 0.15 / 0.15, 0.15 / 0.12);
    renewal 18% fewer children (against 10% and 26%); the cohort term 0.30 (against 0.20 and
    0.40); the cohort SD 0.15 (against 0.20 and 0.10).
  - *Round 2.* The new-area terms, with the reference in an urban-renewal building. The SD pair
    against the consult's 0.20 / 0.10: left to the session ("the one you can defend"); 0.18 /
    0.14 kept, for the one-rule reason in 16.2. The planned-school term: the user asked whether
    the school terms should change and whether it matters, wanting an interpretable model that
    is not overcomplicated; no school term changes (16.7).
- **The Fable consult** (independent, its own computation in memory, not given the session's
  numbers). Its findings:
  1. The budget after step 6: 72.3% for the total, 65.0 / 68.3 / 60.8% for the cohorts, the
     same noise split. Agrees with `s7_budget.out`.
  2. Two main effects on one dummy, no interaction: taken (R44). The cohort term −0.30: taken
     (R46). Its count term +0.25: not taken, the user chose +0.20 (R45).
  3. The indicator 1{new area}, the reference in urban renewal: taken (the user).
  4. SDs 0.20 / 0.10: not taken (16.2). The cohort SD 0.15: taken (R47).
  5. The planned-school gap grows; lowering the term is a lead: taken (16.7).
  6. The code (the explicit join list, the design column, the field names) and the tests with
     their mutations, the mixed-neighborhood form among them: taken (16.1, 16.5).
     `test_building_size_has_no_effect` loses its margin (+0.019 of 0.03): rewritten inside a
     project type.
  7. Not added: an interaction with the planned school, a third project type, a guard on
     unknown `project_type` strings.
- **The plan review** (Fable 5.2, before approval): ten findings, all taken. Among them: step 5's
  count anchor test moves and must be re-stated (16.3); the existing tests that change, with
  their lines (16.5); no test catches the cohort SD (16.5's recorded gap); the explained-share
  bound must fail with each count SD left old, which moved it from 0.78 to 0.81
  (`s7_level.out`: 0.776 and 0.791); the modeling side's "step 7 decides" is decided here (R49);
  7.2's rule is an identity with `s7_level.out`.
- **Summary text this step moves, for AS1** (`docs/PROJECT_SUMMARY.md` on
  `docs/project-summary`, line numbers at `22283d1`):
  - 2.3's hidden effects of the count (`:268-279`): the SDs 0.25 and 0.20 and their multipliers
    $e^{0.25}$ and $e^{0.20}$ become 0.18 and 0.14;
  - 2.3's count formula and its reference apartment (`:304`): the new-area term; the reference
    sits in an urban-renewal building; the intercept −0.81;
  - 2.3's cohort effect (`:338-343`): the SD 0.15; the score (`:349-350`): the new-area term;
    the reference shares 0.186 / 0.371 / 0.443 wherever the three are given;
  - 2.3's last sentence (`:389`: "no building-size term (new towers draw young families, while
    renewal towers bring older owners)"): the project type now carries that relation;
  - 2.4 (`:426`): $\mathbb E[e^{u_b + w_j}] = e^{(0.18^2 + 0.14^2)/2} \approx 1.026$, not 1.053;
    the noise paragraph (`:438`): the features explain about 83% of a building's total;
  - section 3.2's project-type entry (6.0's list): it has a direct effect on the count and on
    the split.
- **Not run:** the code change; the test suite; the EDA fixture; the benchmark fits (R9).

#### 7.1 (2026-11-30, Opus 5.5; review Fable 5.2): stopped before the code
- **The check that failed:** 16.3's re-stated count anchor, −0.94. At household size 3.0 the
  crowding term −0.15 · (r − 4) · x is not zero (x = log(1.30 / 1.48) = −0.1297), so a 3-room
  apartment's log mean is the intercept + 1.15 · x.

  | Intercept | Without crowding | With crowding (the code) |
  |---|---|---|
  | −0.74 (step 5) | −0.870 | −0.889, today's test literal −0.89 |
  | −0.81 (step 7) | −0.940 (16.3's first text) | **−0.959** |

  16.3's own "was −0.89" included the crowding term; its new formula did not. At the test's
  tolerance, 0.005, −0.94 misses by 0.019. The room gaps 0.45 / 0.80 / 0.95 hold.
- **The user's choices:** stop 7.1, then fix the plan in this session.
- **Fixed:** 16.3 and the 7.1 prompt in 16.9 now say −0.96. No model value changes (R44–R49).
- **The Fable review** (independent, with the repo's own feature functions) confirmed the numbers
  above. It also checked §16's other derived numbers, and all hold: e^0.20 = 1.221 and 18%, the
  alternative intercept −0.61, e^((0.18² + 0.14²)/2) = 1.026, the softmax at θ = 0 giving
  0.186 / 0.371 / 0.443, and the kindergarten ratio 1.75 ("about 1.7").
- **For the rerun:** the cardinality test's building frame (`test_apartment_stage.py`) also needs
  `project_type`, because the by-name selection raises KeyError before MergeError. So does the
  frame at `test_design.py:110`.
- **Not run:** any code change, the check script, the static checks, the tests. 7.1's boxes in
  16.8 stay unticked.

#### 7.1 (2026-11-30, Opus 5.5; review Fable 5.2): done
- **Code:** `configs/simulation.yml`, `TotalChildrenSettings` and `CohortSettings` follow 16.4
  (`new_area_coef` after `rooms_household_interaction_coef` and after `planned_school_coef`).
  `join_context` selects the two ids and `project_type` by name. `outcomes.py`: the column
  `new_area` last in both designs and both coefficient maps, the order of 16.1's formula; three
  docstrings. The indicator is a local `is_new_area`, not one wrapped expression: the wrapped
  form is what `ruff format` would rewrite.
- **Not bit-identical to the patch, identical in draws:** the term is summed before the hidden
  effects (the patch added it after them).
- **Tests:** 16.5's unit and config tests.
  - The dummy in both designs (`test_design.py`).
  - The count term +0.20 (`test_total_children_stage.py`); the anchor −0.96 with 16.3's formula
    in its comment; `_one_neighborhood_context` takes `project_type`, urban renewal by default.
  - The cohort term −0.30, mirroring the planned-school test; the term table's seventh row; the
    share literal 0.186 / 0.371 / 0.443 (`test_cohort_aggregation_stage.py`).
  - The join's exact column list with `project_type` and a planted `n_apartments` that stays out
    (`test_apartment_stage.py`).
  - A missing `new_area_coef` rejected in either section (`test_config.py`).
  - Every hand-built building frame gains `project_type`.
- **16.5's reference-apartment row:** the reference test asserts the shares in urban renewal. A
  new area misses them because its θ is −0.30 (the term table's seventh row), so no separate
  assertion was added.
- **Check** (`.mlflow-check/realism/s7_1_outcome_check.py`, run once, `.out`; the simulator
  itself at seed 42, 1,000 neighborhoods, rate 9, 406,169 apartments). Equal to `s7_level.out`
  section 4 to four decimals:

  | Quantity | Value |
  |---|---|
  | Mean | 0.8930 |
  | Zero share | 0.5004 |
  | Children per apartment, renewal / new area | 0.8046 / 1.0304 |
  | New area with a planned school, kindergarten / high school | 0.3931 / 0.2252 |

  The split by project type, realized against 16.2's expected (shares solved on this one draw,
  so close, not equal):

  | Project type | Realized | 16.2 |
  |---|---|---|
  | Renewal | 22.3 / 37.3 / 40.4 | 22.1 / 37.4 / 40.5 |
  | New area | 33.2 / 38.9 / 27.9 | 33.0 / 38.7 / 28.3 |
- **Static checks** (`s7_1_static_checks.out`):
  - ruff check: 5 findings, all in import blocks the change does not touch; `main`'s copies of
    the same files give 7.
  - ruff format: the only new findings were the two indicator lines, fixed as above.
  - mypy (`--cache-dir` in `.mlflow-check/realism/`): no issues in 28 files.
- **Tests:** `tests/unit` once: 1438 passed, 1 skipped, 1 xfailed (`s7_1_pytest_output.txt`).
  After the review fix, `test_total_children_stage.py`: 16 passed; ruff format on the two
  touched files: nothing on the changed lines (`s7_1_after_review.txt`).
- **The review** (Fable 5.2, independent; mutations as in-memory monkeypatches in
  `.mlflow-check/realism/s7_1_review/`). No must-fix.
  - Every mutation in 16.5's "Fails when" column fails a test: either term's sign flipped or
    dropped, either indicator inverted, the column not joined, every building column merged.
  - Taken: the helper's docstring rewritten (its closing quotes sat on the text line).
  - Not taken: an assertion that a new area misses the reference shares (see the row above);
    the indicator as one wrapped expression (see the code bullet).
- **Expected red until 7.2 and 7.3 (not run):** the validation tests that change, the EDA
  fixture, the notebook pins.

#### 7.2 (2026-11-30, Opus 5.5)
- **Identity** (`.mlflow-check/realism/s7_2_level.py`, run once, `.out`). The tree's code on the
  31 benchmark seeds (150 neighborhoods, rate 9) prints its per-seed table with `s7_level.py`'s
  expression. All 32 lines (the header and 31 seeds) equal `s7_level.out`'s, character for
  character: the code and the plan agree.
- **The canonical config at seed 42:**

  | Quantity | Value | Rule |
  |---|---|---|
  | Mean | 0.806 (s7_level.out 0.806) | 0.75–1.00 |
  | Zero share | 0.522 (0.522) | 0.45–0.60 |
  | Recovery, max error | 0.113 | at most 0.20 |
  | Recovery, `new_area` error | 0.011 | |

  All rules pass; no re-centring.
- **`tests/validation/helpers.py`:**
  - `new_area` is in the recovery's `expected` dict. It went in before the script, so the
    script's recovery covers the term.
  - `in_mixed_neighborhoods` is a public helper for both statistics files.
- **New validation tests** (1,000 neighborhoods, rate 9, seed 42; the bounds are 16.5's):

  | Test | Bound | Decided (16.2) |
  |---|---|---|
  | `test_a_new_area_holds_more_children` | log ratio in 0.10–0.30 | +0.209 |
  | `test_the_features_explain_most_of_the_total` | 0.81–0.88 | 0.828 |
  | `test_a_new_area_holds_younger_children` | kindergarten > +0.04, high school < −0.04 | +0.090 / −0.106 |
  | `test_the_youngest_corner_is_not_extreme` | kindergarten < 0.45, high school > 0.18 | 0.393 / 0.225 |

  - The explained share is `s7_level.py`'s `realized_explained`. Each apartment's expected count
    is `compute_log_mu` with the hidden effects at zero, times their mean multiplier
    exp((sd_b² + sd_n²) / 2) from the config. The sums are per building, with the variance at
    ddof 0. Before the run, the Fable plan review recomputed 0.828 on this draw.
  - `test_building_size_has_no_effect` is parametrized over the two project types, with the
    bound 0.03 inside each.
  - The module docstrings name the new tests.
- **Static checks** (`s7_2_static_checks.out`):
  - The script: four ruff findings (three unused `noqa`, one format), fixed by hand.
  - `helpers.py`: two `ruff format` findings, on lines this change does not touch.
  - The two test files: clean.
- **Tests:** `tests/validation/` once: 65 passed, 7 warnings, in 8 min 13 s
  (`s7_2_pytest_output.txt`). The warnings come from tests outside step 7: one Bayesian
  convergence diagnostic (`test_bayesian_recovery.py`) and six MLflow schema hints
  (`test_tracking_real_models.py`).
- **Not run:** the full suite, the EDA fixture, the notebook pins (all 7.3).

#### 7.3 (2026-11-30, Sonnet 5.5; plan review Fable 5.2)
- **Plan review** (read-only, before approval): six findings, all taken (the doc symbol
  `NewArea_b`, narrower grep patterns, the old-code check's paths, the expected field count, the
  new-area share as approximate, a miscount).
- **EDA fixture:** first, `main`'s code and config (`2ebd412`; `s7_main/`) reproduced the
  committed fixture (`s7_old_sanity_output.txt`), so every difference is step 7's.
  `s7_regenerate_eda_fixture.py` reproduced the old file byte for byte, then wrote the new one:
  5 fields changed, 47 unchanged (`s7_fixture_diff.txt`).
  - `config.content_sha256`: `configs/simulation.yml` changed (7.1).
  - `final_dataframe.sha256`, `cohort_share_describe_sha256`,
    `feature_target_correlations_sha256` and `summaries.targets`: other children. The draws up to
    the apartments are the same (16.1); the intercept, the new-area terms, the hidden SDs and the
    reference shares changed. Against step 6's fixture:

    | Target | Mean | SD | Max | Zero share | Median |
    |---|---|---|---|---|---|
    | Kindergarten | 9.43 → 9.49 | 9.42 → 10.63 | 105 → 138 | 4.9% → 5.0% | 7 → 7 |
    | Elementary | 13.24 → 13.17 | 11.72 → 11.23 | 141 → 120 | 1.4% → 1.3% | 10 → 10 |
    | High school | 11.87 → 11.79 | 10.51 → 9.78 | 124 → 98 | 1.6% → 1.2% | 9 → 9 |
    | Total | 34.54 → 34.46 | 29.43 → 28.77 | 355 → 327 | 0.0% → 0.1% | 27 → 27 |

    The means hold (the re-centring) and the quartiles move by at most 1. The maxima are single
    buildings. The wider kindergarten and narrower high-school spread fit new areas, whose
    buildings are larger on average, now holding younger children (a reading, not tested).
  - **Not changed:** 1523 rows, the shape, columns and dtypes, and the other 47 fields. All
    quality checks are true.
- **Pinned counts** (`s7_measure_pins_output.txt`): none changed (rows 1523 and 1561, split
  913/305/305, `n_train_val` 1218, 974/244/305, 1142/381/305). No notebook assert moved.
- **Notebook 01's project-type table** (`s7_eda_project_type.out`; the notebook as a script, no
  button, nothing logged), step 6 → step 7, renewal / new area: children per apartment
  0.868 / 0.922 → 0.796 / 1.019; kindergarten share 0.254 / 0.268 → 0.212 / 0.325; high school
  0.364 / 0.349 → 0.409 / 0.286. The correlations with the new area are now 0.22, 0.42 and −0.39,
  so "the correlations above are small" is now said of the building and neighborhood columns only
  (at most 0.11). New-area share of apartments: 0.393.
- **Docs** (`s7_edit_docs.py`, each old text matched once; then one paragraph rewrapped):
  16.8's list. `PARAMETER_REFERENCE.md`'s project-type note names §15 and §16.
- **Grep** (`s7_docs_grep.txt`; `docs/` without `archive/` and the two plans, and
  `notebooks/*.py`): no old intercept or old project-type phrase is left. The other hits are
  unrelated: other plans' own "Step 7" and notebook 01's own heading; SDs this step does not
  change (household size, tower texture); the future model's parameters; measured results.
- **Static checks** (`s7_3_static_checks.out`): on notebook 01, the ruff findings (32) and the
  format diff lines equal `main`'s. The ignored `s7_` scripts keep style findings (the form of
  step 6's). `git diff --check` is clean.
- **Full suite**, no marker filter, once: 1574 passed, 1 skipped, 1 xfailed, 13 warnings, in
  11 min 34 s (`s7_3_pytest_output.txt`; step 6: 1556 passed). The NUTS recovery warning is step
  5's (worst R-hat 1.086).
- **Added, the user's ask:** 7.3b, the user's own run of notebook 01, before 7.4. A Fable consult
  put it after 7.4; the user asked for it before the Opus review, so that 7.4 also reviews any
  fix from it. If 7.4 changes notebook 01 or the simulator, the user checks those sections again.
- **Leads:** for 7.4, `docs/README.md`'s row for this plan stops at step 6. For 7.3b, notebook
  01's fixed finding "Mean room shares vary little across building-size bins", left to be checked
  at the reruns (R9).
- Next: 7.3b (the user).

#### 7.3b (2026-11-30): the user's notes and a decision (the run is not finished)
- **Note 1:** should urban renewal not hold more children per apartment than a new area, as towers
  (new areas) have smaller apartments? Measured (`s7_3b_project_type_questions.out`, the EDA
  population, seed 42): rooms per apartment 3.962 new area against 3.994 renewal; buildings of 60+
  apartments 20.5 against 9.9%. The room gap is about 1% in the count; the direct term (R45) is
  +22%. The session and a Fable consult would keep the direction. The decision below does not
  change it.
- **Note 2:** should a new area hold more `none` and `planned` than `existing`, and more `none`
  than renewal? School status inside each project type (new area / renewal): existing 54.8 /
  56.9%, none 17.4 / 30.3%, planned 27.8 / 12.8% (547 / 976 buildings). Notebook 01's table is
  the other way round (each school status sums to 1).
  - The renewal odds (R37) have no term that separates `existing` from `none`. `none`
    neighborhoods are older (median age 33.75 against 29.98 for existing).
  - **The Fable consult** (memory, not sources): fewer `existing` in new areas is the realistic
    expectation and the simulator's weak point (medium confidence); more `none` in new areas than
    in renewal is not supported (low to medium). Its estimate, not measured: the age path gives
    only 4-5 of the 11 points between the `none` and `existing` rows, the rest this seed. Its
    simplest form: an existing-school term in the renewal log-odds (about +0.5 to +1.0), the
    intercept re-solved to hold 65%. It advised a lead, not a change now, as did the session.
- **The user's choice** (dialog): **change the simulator now.** Renewal becomes more likely where
  a school exists. It reopens R37, and needs a plan, a recalibration, and updates to the tests,
  the EDA fixture and the docs before 7.4. Next: 7.3c, the plan (Fable 5.2).

#### 7.3c (2026-11-30, Fable 5.2): the plan of the existing-school term
- **Written:** §17 (R50, R51), the sub-tasks 7.3d–7.3f in 16.8, 7.4's wider list and prompt.
- **Runs:** in memory first (plan mode), then saved and run once:
  `.mlflow-check/realism/s7_3c_school_term.py` and `s7_3c_level.py` with `s7_3c_common.py`;
  outputs `.out`. The saved runs equal the in-memory ones. No simulator file changed.
- **The measurement the user asked for first:** on 199,189 buildings the renewal share is 68.5%
  where a school exists and 70.7% where none: a gap of 2.2 points, not seed 42's 11 and not the
  consult's 4–5. One notebook-size seed moves the gap by 6.3 points (SD), so the term changes
  the expectation and not every seed's table (17.2).
- **The user's choices** (two dialogs, with the measurements): the term +1.0 with the intercept
  1.2 (against +0.5 and +1.5); notebook 01 shows both tables, titled; asked whether the EDA
  needs other analyses, the session advised no new section, and the user took one number and
  one sentence (17.6).
- **The plan review** (Fable 5.2, independent, before approval; it re-ran the building stage at
  the test's seed and reproduced +9.6 / −0.3 / −11.7). Nine findings, eight taken:
  - the planned-school test would lose power, so it compares planned with `none` (17.5);
  - the renewal range narrows to 60–70%, which catches the intercept left at 1.8;
  - the kindergarten planned-school gap added to 17.2; `BuildingSettings`, the "with no school"
    wording and 15.1's pointer named; the notebook's number gets its denominator and 7.3e
    measures the sentence's SD; the patch sums in the code's order;
  - not taken: a shorter candidates table (17.2 is the record of what was not chosen).
- **Summary text this moves, for AS1:** `docs/PROJECT_SUMMARY.md` at `22283d1` has no renewal
  formula yet; step 6's list (15.10) adds it. It must be 17.1's formula, with the intercept 1.2.
- **Not run:** any code change, the tests, the EDA fixture.
- Next: 7.3d (Opus 5.5).

#### 7.4 (2026-11-30, Opus 5.5; plan review Fable 5.2)
The whole step (`git diff main`, 22 files) read against 16.1–16.6, 17.1–17.6 and R44–R51 as a new
reader, and for simplicity and readability. Fable 5.2 reviewed the review plan (the user's ask):
rows 12–13 edit the code (the formula test and the replay read the coefficient from the config,
so a YAML edit moves the expectation too), every edit written out, 5a and 5b anchored on their
unique lines, the docstring numbers checked against 17.2, a pass rule for rows 10 and 11.
- **No defect in the model, the config or the tests' bounds.** `outcomes.py`, `apartment.py`,
  `building.py`, `config.py` and the YAML follow 16.1, 16.4, 17.1 and 17.4; the tests follow 16.5
  and 17.5; the docs follow 16.8's 7.3 list and 17.6.
- **Fixed** (each reproduced first):
  1. Five numbers in step 7's validation docstrings quoted §16's draw, from before §17.
     `.mlflow-check/realism/s7_4_findings.py` (run once, `.out`) builds the two fixtures' draws
     and prints, from the code, 17.2's values: log ratio +0.193 (was +0.209), explained 0.830
     (0.828), large minus small −0.007 / +0.003 inside renewal / a new area (−0.001 / −0.003)
     and +0.021 overall (+0.020), the youngest corner 0.382 / 0.231 (0.393 / 0.225). The
     docstrings now give these and cite 17.2.
  2. Notebook 01, section 5's project-type cell (the lead of 7.3e and 7.3f): "its correlations
     with ... the cohort shares above are larger" was false for elementary (0.087, below
     `n_apartments`' 0.130; `s7_3e_eda_project_type.out`). The user chose the fix: "the
     kindergarten and high-school shares". Text only.
  3. The recovery's `expected` dict could miss a term with no test failing (16.5). The user chose
     the fix: `run_recovery_checks` asserts that its keys equal the design's columns, in order.
  4. `docs/README.md`: the plan's row names step 7 (§16, §17, R44–R51, 7.0–7.4).
  5. This plan's status header.
- **Checked, left:** the replay test still passes rows 12–14 (17.9's Fable lead; it predates the
  step, and the formula test fails all three); the formula test lists planned before existing; the
  two-line `is_new_area` form.
- **Static checks** (`s7_4_static_checks.out`): on `helpers.py`, the two validation files and
  notebook 01 the ruff findings and format hunks equal `HEAD`'s (0/0, 0/0, 0/0, 32/32; 2/2, 0/0,
  0/0, 39/39). `git diff --check` is clean. The two scripts pass ruff check.
- **The mutation check** (`.mlflow-check/realism/s7_4_review_check.py`, run once after the fixes;
  output `s7_4_review_check_output.txt`): a copy of `src`, `configs`, `tests`, `notebooks` and
  `pyproject.toml` per row in `s7_mutants/`, the packages asserted inside each copy. CHILD: the
  outcome stages' unit files, `test_config`, the children, cohort and recovery validation files
  (113 tests, about 7 s). BLD: 6.4's SIM (80 tests, about 3 s). The pass criterion is that the
  intended test fails.

  | Mutation | Tests that fail |
  |---|---|
  | none (control), CHILD / BLD | 0 (113 passed) / 0 (80 passed) |
  | 1. the count term flipped | its unit term; a new area holds more children; the explained share; the level |
  | 2. the same dropped | its unit term; a new area holds more children |
  | 3. the cohort term flipped | the term table; its unit term; a new area holds younger children; the level; the planned school (both) |
  | 4. the same dropped | the term table; its unit term; a new area holds younger children; the level |
  | 5a. the indicator inverted, count design | the dummy; its unit term; the count anchor; a new area holds more children |
  | 5b. the same, cohort features | the dummy; the reference shares (both); the term table; its unit term; a new area holds younger children |
  | 6. the column not joined | the join's columns, and 51 others (KeyError) |
  | 7. every building column joined | the join's columns (the planted `n_apartments`) |
  | 8. the building SD left at 0.25 | the explained share |
  | 9. the neighborhood SD left at 0.20 | the explained share |
  | 10. the cohort SD left at 0.20 | none: 16.5's recorded gap |
  | 11. `new_area` missing from the `expected` dict | the recovery (fix 3) |
  | 12. the existing-school term dropped | the formula; renewal likelier where a school exists; the renewal share |
  | 13. the same flipped | the same three |
  | 14. the same on the planned indicator | the formula; renewal likelier where a school exists |
  | 15. the renewal intercept left at 1.8 | the renewal share |
  | 16. the planned term at −0.5 | a planned school marks a new area |

  - **One gap, the recorded one** (row 10).
  - On rows 1–4 `test_a_config_without_a_new_area_coef_is_rejected` also fails: the YAML line it
    removes has changed. Not counted.
- **Tests:** the control rows are the fixed tree's run; the fixes are comments, one notebook
  sentence and the one assert, which the CHILD control covers (`test_recovery` passes). 7.3e's
  full suite stands: 1575 passed, 1 skipped, 1 xfailed.
- **The user checks again before the PR:** notebook 01, section 5, the project-type cell's text.
- The PR text is printed in the chat. Next: the PR; after the merge, merge `main` into
  `docs/project-summary`, then AS1 (Opus 5.5).

## 17. Step 7, added: urban renewal is likelier where a school exists

Decided on 2026-11-30 by the user in 7.3b (16.10) and in 7.3c's dialogs. Branch
`feat/realistic-children-noise`, before 7.4. One change to the building step: the urban-renewal
log-odds get a term for an existing school. Decisions R50 and R51 (§1); the step reopens R37.

### 17.1 The model

$$P(\text{urban renewal}) = \mathrm{logistic}(1.2 + 1.0\,\tilde M_j + 1.0\,\mathbb 1\lbrace Z_j = \text{existing}\rbrace - 2.0\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace + p_j)$$

- **The new term, +1.0:** renewal happens in built neighborhoods, which have their school; a new
  area gets its school later (the consult: medium confidence in the sign, low in the size).
- **`none` is the reference level** of the school status: the intercept 1.2 is the log-odds at
  the reference median age with no school. It was 1.8.
- **Unchanged:** the age slope, the planned term, the plan $p_j \sim \mathcal N(0, 3.0^2)$, no
  SES term, and every other row of 15.1.
- **RNG order unchanged:** the term adds no draw. The building counts are equal for a seed; a
  building whose type flips changes, and so does everything drawn after it.
- **In code:** `_sample_project_type` (`building.py`) reads the school status once into a local
  and sums, in this order: the intercept, the age term, the existing term, the planned term, the
  plan. The docstring names the new term. Nothing else in `src` changes but the config field.

### 17.2 Calibration

Scripts `.mlflow-check/realism/s7_3c_school_term.py` and `s7_3c_level.py` (the patch in
`s7_3c_common.py`), each run once; outputs `.out`. With the term at 0 the patched simulator is
today's.

**School status by project type today** (20,000 neighborhoods, 199,189 buildings, rate 9, seed
2026).

| | Existing | None | Planned |
|---|---|---|---|
| Urban-renewal share of each status | 68.5% | 70.7% | 46.4% |
| Status inside urban renewal | 60.5% | 26.3% | 13.2% |
| Status inside a new area | 51.6% | 20.2% | 28.2% |

- The gap between `none` and `existing` is 2.2 points: the age path (`none` areas are 1.8 years
  older). Seed 42 showed 11 (75.7 against 64.9%); 7.3b's consult estimated 4–5 without measuring.
- **One notebook-size seed is noisy.** Over the 31 benchmark seeds the gap "existing minus none"
  has an SD of 6.3 points. So the term moves the expectation, not every seed's table: at +1.0
  the gap is positive on 25 of 31 seeds, and on seed 42 the two shares tie (68.0 / 68.0%). The
  column shares show the term on every seed (existing in renewal minus in a new area: positive
  on 31 of 31).

**The candidates** (the same draw; each intercept solved for 65% in expectation, then one
decimal: exact 1.472, 1.199, 0.932).

| Quantity | Today | +0.5, 1.5 | **+1.0, 1.2** | +1.5, 0.9 |
|---|---|---|---|---|
| Renewal share | 64.9% | 64.8% | **64.4%** | 64.1% |
| Renewal share of existing / none / planned | 68.5 / 70.7 / 46.4 | 70.4 / 67.5 / 43.4 | **72.3 / 64.3 / 40.1** | 74.1 / 61.1 / 36.9 |
| Inside renewal: existing / none / planned | 60.5 / 26.3 / 13.2 | 62.4 / 25.2 / 12.4 | **64.4 / 24.1 / 11.5** | 66.4 / 23.0 / 10.6 |
| Inside a new area | 51.6 / 20.2 / 28.2 | 48.1 / 22.3 / 29.6 | **44.7 / 24.2 / 31.1** | 41.4 / 26.2 / 32.4 |
| Middle age tercile: existing minus none | −2.0 | +3.1 | **+8.3** | +13.6 |
| The same: none minus planned | 21.7 | 21.9 | **22.0** | 22.0 |
| Renewal by median-age tercile | 58.3 / 65.2 / 71.2 | 58.4 / 65.1 / 70.8 | **58.3 / 64.7 / 70.3** | 58.4 / 64.3 / 69.6 |
| Correlation with SES / household size | +0.07 / −0.09 | +0.07 / −0.08 | **+0.06 / −0.07** | +0.05 / −0.06 |
| R² on the neighborhood features | 0.047 | 0.058 | **0.075** | 0.096 |
| Neighborhoods of 8+: all new / mixed / all renewal | 10.9 / 56.1 / 33.0 | 11.3 / 55.5 / 33.3 | **11.6 / 55.1 / 33.2** | 12.2 / 54.3 / 33.5 |
| Tower-sized share; new area / renewal | 17.0; 23.2 / 13.7 | 17.0; 23.3 / 13.7 | **17.1; 23.3 / 13.6** | 17.1; 23.5 / 13.6 |

- **For `none`:** its renewal share falls from 70.7 to 64.3%, and it is as common in a new area
  as in renewal (24 / 24%). "More `none` in a new area" needs +1.5, which the consult did not
  support.
- **Not taken:** +0.5 (on a notebook-size seed the gap is positive half the time); +1.5 (the
  line above); a lower planned term (a second change, not asked: against `none` its gap is
  unchanged, 22 points); an SES term (R37).

**Downstream at +1.0** (`s7_3c_level.out`; 31 seeds, 150 neighborhoods, rate 9; the children
tests' draw of 1,000 neighborhoods at seed 42).

| Quantity | Today | Decided | Rule |
|---|---|---|---|
| Children per apartment, 31 seeds | 0.8714 | 0.8737 (paired +0.0023, SE 0.0026) | 0.865–0.885 |
| Cohort split | 27.01 / 38.01 / 34.98 | 26.97 / 37.98 / 35.05 | within 0.5 of 27 / 38 / 35 |
| Zero share | 0.509 | 0.508 | |
| Seeds 42 / 7 / 11 | 0.856 / 0.893 / 0.841 | 0.850 / 0.905 / 0.873 | |
| Explained share of the total (31 seeds; test draw) | 81.9%; 0.828 | 81.7%; 0.830 | 0.81–0.88 |
| Children per apartment, renewal / new area | 0.782 / 1.013 | 0.796 / 0.994 | |
| Test draw: log ratio; kindergarten and high-school gaps in mixed neighborhoods | +0.209; +0.090, −0.106 | +0.193; +0.094, −0.107 | 0.10–0.30; over 0.04; under −0.04 |
| Test draw: the youngest corner | 0.393 / 0.225 | 0.382 / 0.231 | under 0.45; over 0.18 |
| Test draw: kindergarten, large minus small, renewal / new area | −0.001 / −0.003 | −0.007 / +0.003 | within 0.03 |
| Kindergarten, planned school minus the others (test draw; 31 seeds) | +11.1; +10.2 points | +10.7; +10.9 | 16.7's lead: about unchanged |
| Canonical config at seed 42: mean; zero share | 0.806; 0.522 | 0.798; 0.527 | 0.75–1.00; 0.45–0.60 |
| Canonical config, 31 seeds: mean | 0.745–1.002 (seeds 16, 24 outside) | 0.742–0.959 (seed 11 outside) | the test runs on seed 42 |
| Buildings per seed | | equal on every seed | |

**No re-centring (R51):** the intercept −0.81 and the reference shares 0.186 / 0.371 / 0.443
stay. Towers do not move.

**On notebook 01's population** (seed 42, 150 neighborhoods, rate 9), today → decided: the
renewal share of existing / none / planned 64.9 / 75.7 / 45.1 → 68.0 / 68.0 / 39.0%; inside
renewal 56.9 / 30.3 / 12.8 → 60.8 / 27.9 / 11.3%; inside a new area 54.8 / 17.4 / 27.8 →
48.2 / 22.0 / 29.8%.

### 17.3 Downstream consistency

7.3d checks the code against the plan and does not re-centre:
- its 31-seed table (each seed's mean, zero share and split) equals `s7_3c_level.out`'s
  section 2 to the four printed decimals;
- the 31-seed mean is in 0.865–0.885 and the split within 0.5 points of 27 / 38 / 35;
- the canonical config at seed 42 passes its calibration ranges and the recovery tolerance.

Any failure stops the sub-task with the evidence.

### 17.4 The config schema (`building` section)

```yaml
  # Urban-renewal log-odds at the reference median age, with no school: about 65% of new
  # buildings are urban renewal.
  urban_renewal_log_odds_intercept: 1.2       # was 1.8
  urban_renewal_median_age_coef: 1.0
  # Renewal happens in built neighborhoods, which have their school.
  urban_renewal_existing_school_coef: 1.0     # new
  # A planned school marks a new area.
  urban_renewal_planned_school_coef: -2.0
```

`BuildingSettings` gets `urban_renewal_existing_school_coef: float`, required, with no sign
constraint. No other field changes.

### 17.5 The tests

Numbers at the building tests' draw (20,000 neighborhoods, rate 9, seed 20261125;
`s7_3c_school_term.out`, section 3).

| Test | Change | Decided | A mutation gives |
|---|---|---|---|
| `test_the_project_type_follows_its_logistic_formula` (`tests/unit/test_building.py`) | a fifth kind, an existing school, expects the intercept plus the new coefficient | | the term dropped, flipped or put on another status misses the share |
| `_replay_buildings` (the same file) | the new term in the replayed log-odds, in 17.1's order | | |
| New: `test_renewal_is_likelier_where_a_school_exists` (`tests/validation/test_building_statistics.py`) | inside the middle median-age tercile, the renewal share is at least 4 points higher with an existing school than with none | +9.6 | dropped −0.3; flipped −11.7 |
| `test_a_planned_school_marks_a_new_area` | compares planned with `none`, the reference level; the bound 0.10 stays. Against "not planned", now mostly `existing`, the new term would lend the test 7 points | +21.8 | the planned term at −0.5: +4.7 (against "not planned" +11.6, a pass); dropped −0.8 |
| `test_most_buildings_are_urban_renewal` | the range narrows from 55–75% to 60–70% | 65.1% (64.6, 65.4, 65.2 on seeds 1–3) | the intercept left at 1.8: 70.9%; the term dropped: 59.3% |

- **Unchanged and still required:** renewal rises with age (58.2 / 65.5 / 71.8), neighborhoods
  are mostly one type (44.2%), a new area has more towers (6.4 / 10.9 / 14.2), the size and
  room-mix tests, every children and cohort test (17.2's table).
- **No config test:** the field is required, like step 6's four.
- **Characterization** (7.3e): the EDA fixture is regenerated; the three notebook pins are
  measured (the building counts hold, so the row counts should).

### 17.6 Notebook 01 and the docs

- **Notebook 01's project-type cell** (`notebooks/01_eda.py:608-672`):
  - the table is retitled "Urban-renewal share of each school status (rows sum to 1)";
  - a second crosstab, "School status inside each project type (columns sum to 1)";
  - one number: of the neighborhoods with 8 or more buildings (the validation test's rule), the
    share that hold a single project type;
  - the text: renewal is likelier where a school exists; from seed to seed the gap "existing
    minus none" of the first table has an SD of about 6 points. 7.3e measures that SD on the 31
    seeds at the notebook's own population and writes the measured value.
- **Docs:**
  - `configs/simulation.yml`: 17.4's comments;
  - `docs/SIMPLIFIED_MODEL_PLAN.md`: the parameter table (`:63-66`, "with no school", the new
    row), the formula and its sentence (`:218-229`), the pointer (`:311`, names 17.1 and 17.4);
  - `docs/PARAMETER_REFERENCE.md:228`: names §17.
- **The benchmark:** the project type is a little more predictable from the neighborhood
  (R² 0.047 → 0.075) and stays a driver of its own. The stored results were already stale (16.6).
- **Not changed:** notebooks 02–04, `src/age_group_prediction`, `FEATURE_TRANSFORMATIONS.md`.

### 17.7 Sub-tasks

| # | Sub-task | Model | Review | Done |
|---|---|---|---|---|
| 7.3d | The config (17.4), the line in `_sample_project_type` (17.1), the tests (17.5), the check of 17.3 | Opus 5.5 | a review subagent | x |
| 7.3e | The EDA fixture and the pins; notebook 01's cell and the docs (17.6); the full suite | Sonnet 5.5 | no | x |
| 7.3f | The user runs notebook 01 again and checks the sections below | the user | no | x |

Then 7.4 (16.8), which also covers this section. Why these models: 7.3d is one line of model
code, but it carries the identity rule and tests with measured bounds; 7.3e is mechanical and
follows 7.3's scripts.

**7.3d. Done when:**
- [x] `configs/simulation.yml` and `BuildingSettings` follow 17.4; `_sample_project_type`
      follows 17.1; ruff and mypy as on `main`.
- [x] 17.5's five test changes are in; `tests/unit` and `tests/validation` pass (output shown).
- [x] `.mlflow-check/realism/s7_3d_level.py` prints the code's per-seed table beside
      `s7_3c_level.out`'s and the canonical config at seed 42; 17.3's rules hold, or the
      sub-task stopped with the evidence.
- [x] Review findings reproduced and fixed. Expected red until 7.3e: the EDA fixture (not run).

**7.3e. Done when:**
- [x] The EDA fixture is regenerated and each diff explained in 17.9; the pins are measured.
- [x] Notebook 01's cell and the docs follow 17.6; the sentence's SD is measured.
- [x] The full test suite passes (output shown).

**7.3f (the user). Done when:**
- [x] Notebook 01 is run on the clean tree and these sections are read again:
      - section 3: the population's size;
      - section 5: the project-type count plot, the target summaries by school status and by
        project type, the project-type cell with its two tables and the new number;
      - section 6: the correlations of the project type;
      - section 10: the findings that quote a number;
      - section 11: the pins.

      The other sections move only by seed-level amounts.
- [x] The result is recorded in 17.9; `git status --short notebooks/` is empty afterwards.

### 17.8 Session prompts

**The opening** is `docs/NEXT_PHASE_PLAN.md` §8's, joined with the sub-task's text into one block.
7.4's prompt is in 16.9.

| Sub-task | Text after the opening |
|---|---|
| 7.3d (Opus 5.5) | `Sub-task 7.3d (Opus 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §1 (R37, R50, R51) and §17 (17.1 the model, 17.3, 17.4 the config, 17.5 the tests, 17.7 your done-when list, 17.9 the record), src/student_simulator/building.py (_sample_project_type) and config.py (BuildingSettings), tests/unit/test_building.py (the formula test and _replay_buildings), tests/validation/test_building_statistics.py, and .mlflow-check/realism/s7_3c_common.py (the term as an in-memory patch) with s7_3c_level.out and s7_3c_school_term.out. The plan's values are decided: do not re-derive them; if one fails a check, stop and show the evidence. Implement: the config field urban_renewal_existing_school_coef 1.0 and the intercept 1.2 (17.4); the term in _sample_project_type, summed in 17.1's order, and its docstring; 17.5's five test changes (the formula test's fifth kind, the replay, the new validation test, the planned-school test against none, the 60-70% range). Write and run once .mlflow-check/realism/s7_3d_level.py, in the form of s7_2_level.py: the 31 seeds (150 neighborhoods, rate 9) from the code beside s7_3c_level.out's section 2, then the canonical config at seed 42; apply 17.3's rules, with no re-centring. Static checks (ruff; mypy with --cache-dir in .mlflow-check/realism/) before the tests; run tests/unit and tests/validation once each (the EDA fixture is red until 7.3e: do not run or fix it). Run an independent review subagent before the stop. Tick 7.3d's boxes, add its entry to 17.9 and a line to docs/NEXT_PHASE_PLAN.md §9.` |
| 7.3e (Sonnet 5.5) | `Sub-task 7.3e (Sonnet 5.5). On feat/realistic-children-noise. Read docs/SIMULATOR_REALISM_PLAN.md §17 (17.1, 17.2's last paragraph, 17.4, 17.6, 17.7's 7.3e list, 17.9) and 16.10's 7.3 entry, with .mlflow-check/realism/s7_regenerate_eda_fixture.py, s7_measure_pins.py and s7_eda_project_type.py as the form. Regenerate the EDA fixture and measure the three notebook pins with s7_3e_ copies of those scripts; explain each diff. Change notebook 01's project-type cell exactly as 17.6 says (the retitled table, the second crosstab, the one number, the text); measure the sentence's SD with one short script on the 31 seeds at the notebook's own population and write the measured value; run the notebook as a script to read the new tables, click no button and log nothing. Update the docs of 17.6. Static checks first, then the full test suite once. Keep the scripts as short and plain as step 7's. Tick 7.3e's boxes, add its entry to 17.9 and a line to docs/NEXT_PHASE_PLAN.md §9; then print for me the checklist of 7.3f (17.7) and the 7.4 prompt (16.9).` |

### 17.9 Record

The planning entry is 16.10's 7.3c.

#### 7.3d (2026-11-30, Opus 5.5; reviews Opus 5.5 and Fable 5.2)
- **The change** (17.1, 17.4): `urban_renewal_existing_school_coef: 1.0` in `configs/simulation.yml`
  and `BuildingSettings` (required, no constraint, between the age and planned fields); the
  intercept 1.8 → 1.2. `_sample_project_type` reads the school status once and sums the
  intercept, the age term, the existing term, the planned term and the plan, the order of
  `s7_3c_common.py`'s patch. The docstring names `none` as the reference level. 17.4's comments
  are in the YAML already, so 7.3e only checks them (17.6).
- **Identity** (`.mlflow-check/realism/s7_3d_level.py`, run once, `.out`): on the 31 benchmark
  seeds (150 neighborhoods, rate 9) all 32 lines (the header and 31 seeds) equal
  `s7_3c_level.out`'s section 2, character for character.

  | Quantity | Value | Rule |
  |---|---|---|
  | 31-seed mean | 0.8737 | 0.865–0.885 |
  | Split | 26.97 / 37.98 / 35.05 (largest miss 0.05) | within 0.5 of 27 / 38 / 35 |
  | Canonical config, seed 42: mean; zero share | 0.798; 0.527 (`s7_3c_level.out` 0.798; 0.527) | 0.75–1.00; 0.45–0.60 |
  | Recovery, max error; `new_area` error | 0.093; 0.024 | at most 0.20 |

  All rules pass; no re-centring (R51).
- **The tests** (17.5; the validation draw is 20,000 neighborhoods, rate 9, seed 20261125):

  | Test | Change | Bound | Measured |
  |---|---|---|---|
  | `test_the_project_type_follows_its_logistic_formula` | a fifth kind, an existing school, after `planned`; the SES kind stays last | logistic(0 + 1.0), atol 0.015 | passes |
  | `_replay_buildings` | the existing term between the age and planned terms | equal frames | passes |
  | `test_renewal_is_likelier_where_a_school_exists` (new) | middle median-age tercile, existing minus `none` | ≥ 0.04 | +9.6 points |
  | `test_a_planned_school_marks_a_new_area` | `none` against planned | ≥ 0.10 | +21.8 |
  | `test_most_buildings_are_urban_renewal` | 55–75% → 60–70% | | 65.1% |

- **Static checks** (`s7_3d_static_checks.out`): ruff check and the format hunks equal `main`'s
  on each of the four tracked files (0/0, 2/2, 2/2, 0/0; 3/3, 6/6, 4/4, 3/3). One format
  finding on a line of this change (the planned term's wrap) was fixed before the comparison.
  mypy (`--cache-dir` in `.mlflow-check/realism/`): the same four errors in `config.py` as
  `main`'s code, on lines this change does not touch. The script is clean. The first ruff call
  passed the file list as one name (zsh), so ruff ran again with the files spelled out.
- **Tests,** once each: `tests/unit` 1438 passed, 1 skipped, 1 xfailed, 6 warnings, in 1 min
  37 s (`s7_3d_unit_output.txt`); `tests/validation` 66 passed, 7 warnings, in 8 min 6 s
  (`s7_3d_validation_output.txt`; the warnings are 7.2's: one Bayesian diagnostic, six MLflow
  schema hints).
- **Review** (an Opus 5.5 subagent, given the diff and §17, not this session's conclusions):
  nothing that must be fixed. Its probe (`s7_3d_review/probe.py`, rerun here, `probe.out`)
  reproduced 17.5's numbers. The mutation "the existing term on the planned indicator" fails
  the new validation test (−0.3) and the formula test; the planned-school test passes it
  narrowly (+10.4). Two comments in `test_building_statistics.py` quoted old numbers, fixed with
  the probe's values (comments only, no rerun):
  - `test_renewal_rises_with_median_age`: without the age slope 1 point (was 2), with it 14
    (was 15);
  - `test_neighborhoods_are_mostly_one_type`: without the plan 22% (was 18%), with it 44% (was
    43%).

  Not taken: zeroing the existing term in the tower formula test's overrides. Its kinds hold no
  existing school, so the coin is fair, and the change is not in 17.5.
- **Second review** (Fable 5.2, at the user's ask, the same brief; `s7_3d_review_fable/probe.py`):
  nothing that must be fixed. It confirmed the code and config against 17.1 and 17.4, each of
  17.5's mutations failing a test (its table equals 17.5's), the check script unable to pass
  vacuously (32 fixed lines, `zip(strict=True)`), and every number in the comments and in this
  entry.
  - **Lead for 7.4, reproduced here** (`probe_rerun.out`): the replay test
    (`test_buildings_equal_a_replay_of_the_documented_draws`) still passes with the existing
    term dropped, flipped or moved to the planned indicator in the code; only "moved to `none`"
    fails it. Its three neighborhoods, with the plan SD at 3, leave no uniform draw between the
    two probabilities at seed 7. It guards the draw order; the formula test fails under all four
    code mutations. Not changed: it predates this step and is not in 17.5.
  - Not taken (a nit): the formula test lists planned before existing, the code sums existing
    first; the expected array follows the kinds' order.
- **Not run:** the EDA fixture and the notebook pins (`tests/characterization/`; red until 7.3e).
- Next: 7.3e (Sonnet 5.5).

#### 7.3e (2026-11-30, Sonnet 5.5; plan review Fable 5.2)
- **Plan review** (read-only, before approval): nothing blocking. Taken: static checks before
  the runs, finding and hunk counts for the notebook's ruff comparison (the lines shift), the
  new names pinned, the old heading in the grep, the exact expected test count.
- **EDA fixture** (`s7_3e_fixture_diff.txt`): the writer reproduced the old file byte for byte;
  5 fields changed, 47 unchanged. Since the old capture (`e73b125`) only 7.3d's three files
  changed in `src` and `configs`, so every difference is 7.3d's.
  - `config.content_sha256`: `configs/simulation.yml` changed.
  - `final_dataframe.sha256`, `cohort_share_describe_sha256`,
    `feature_target_correlations_sha256` and `summaries.targets`: a building whose project type
    flips changes, and so does everything drawn after it (17.1). Against 7.3's fixture:

    | Target | Mean | SD | Max | Zero share | Median |
    |---|---|---|---|---|---|
    | Kindergarten | 9.49 → 9.54 | 10.63 → 9.96 | 138 → 92 | 5.0% → 5.1% | 7 → 7 |
    | Elementary | 13.17 → 13.08 | 11.23 → 11.22 | 120 → 96 | 1.3% → 1.4% | 10 → 10 |
    | High school | 11.79 → 11.75 | 9.78 → 9.36 | 98 → 93 | 1.2% → 0.8% | 9 → 9 |
    | Total | 34.46 → 34.37 | 28.77 → 27.70 | 327 → 240 | 0.1% → 0.1% | 27 → 27 |

    The means move by at most 0.1 and the quartiles by at most 1. The maxima are single
    buildings, and the narrower SDs go with them (a reading, not tested).
  - **Not changed:** 1523 rows, the shape, columns and dtypes, and the other 47 fields. All
    quality checks are true.
- **Pinned counts** (`s7_3e_measure_pins_output.txt`): identical to 7.3's. No assert moved.
- **The sentence's SD** (`s7_3e_school_gap_sd.py`, `.out`; 31 seeds, 150 neighborhoods, rate 9):
  the gap "existing minus none" has mean +4.88 points, SD 6.38, positive on 25 of 31 seeds; seed
  42 gives −0.08. The notebook says "about 6 points". It agrees with `s7_3c_level.out`.
- **Notebook 01's cell** (17.6): the first table retitled; the new
  `school_status_by_project_type_df`; the number from `n_large_neighborhoods` and
  `single_type_share`; the text.
- **The notebook as a script** (`s7_3e_eda_project_type.out`; no button, nothing logged):
  - both school tables equal 17.2's seed 42 numbers (renewal share of existing / none / planned
    68.0 / 68.0 / 39.0%);
  - of the 122 neighborhoods with 8 or more buildings, 40% hold a single project type (the
    validation draw: 44%);
  - against 7.3's table, renewal / new area: children per apartment 0.796 / 1.019 → 0.795 /
    1.019; kindergarten share 0.212 / 0.325 → 0.215 / 0.317; high school 0.409 / 0.286 →
    0.416 / 0.292. The correlations with the new area are 0.22 (children per apartment), 0.40
    (kindergarten) and −0.40 (high school); with the building and neighborhood columns at most
    0.13 (was 0.11), median age −0.07 (was −0.11);
  - new-area share of apartments: 0.393 → 0.412.
- **Docs:** `SIMPLIFIED_MODEL_PLAN.md` (the intercept's row, the new row, the formula and its
  sentence, the pointer to 17.1 and 17.4) and `PARAMETER_REFERENCE.md` (names §17). The YAML's
  comments already follow 17.4. The grep (`s7_3e_docs_grep.txt`) finds no old formula and no
  old heading.
- **Static checks** (`s7_3e_static_checks.out`): ruff passes on the `s7_3e_` scripts. On
  notebook 01 the findings by rule and the 39 format hunks equal `HEAD`'s (32 findings; the
  `HEAD` copy, outside the source tree, adds one import-order finding). `git diff --check` is
  clean.
- **Full suite**, no marker filter, once: 1575 passed, 1 skipped, 1 xfailed, 13 warnings, in
  10 min 43 s (`s7_3e_pytest_output.txt`). The NUTS recovery warning is step 5's (worst R-hat
  1.086).
- **Lead for 7.3f and 7.4:** the cell says the correlations with "the cohort shares above are
  larger". That holds for kindergarten and high school, not for elementary (0.09; 0.05 at 7.3).
  Not changed: 17.6 does not name that sentence.
- Next: 7.3f (the user).

#### 7.3f (2026-11-30, the user; Sonnet 5.5 helps)
- **The run:** the user ran notebook 01 in edit mode on the clean tree (`654059d`), with the
  session's section-by-section guide. The user's result: **all fine**.
- `git status --short notebooks/` is empty afterwards.
- **Two corrections to 17.7's checklist,** found while writing the guide (read from the
  notebook's code):
  - section 6's correlations hold the numeric columns and the targets only; the project type's
    correlations are the last column of section 5's project-type table;
  - section 11 shows no pins; they are the tests' counts, measured in 7.3e.
- **Not changed:** the sentence of 7.3e's lead (elementary's correlation, 0.09). The guide showed
  it and offered a fix; the user answered "all fine" and did not ask for it. It stays a lead for 7.4.
- Next: 7.4 (Opus 5.5).
