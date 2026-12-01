# Handoff: the experiment notebooks, PR 7 merged (#26); the simplification review done; the MLflow runs plan complete (MLFLOW_RUNS_PLAN.md, M0–M7; the guide MLFLOW_RUNS.md); the cold read done (MLFLOW_RUNS_REVIEW.md §8) and its seven findings built (the guide, the two tests); the PR feat/mlflow-runs into main open, not merged; the logging buttons replaced by logging where each result is produced (MLFLOW_RUNS_PLAN.md §8, L1–L4, complete); the guided manual run logged and checked on a check store (the test part included: E11's look done); next the final run's SHAP values and waterfalls (MLFLOW_RUNS_PLAN.md §9, W1–W2), the check store's re-check, then the merge

**Status (2026-11-22, the tuning notebook revision, Task E: the one full run, checked and looked at in the UI; E done):**
- **The state:** branch `feat/tuning-notebook-revision`; every run names HEAD `da6afc9` (D5).
  The notebooks' md5 at HEAD: `03_hyperparameter_tuning.py` `ddee49f37337f3004896a13048587864`,
  `04_model_inspection.py` `d49ef014c566c922b8789f01a8120f3a`.
- **The check store:** the old `.mlflow-check/` (2026-11-16's 26 runs, the old search space)
  deleted by the user's choice; a fresh one in the repo (`.env` unchanged: absolute paths,
  experiment `age-group-check`), with its own `.gitignore` of `*`, so the folder and the
  copies and scripts in `.mlflow-check/e/` are ignored and `git_dirty` stays `false`.
  Everything runs inside the project (the user's rule, 2026-11-22).
- **The four clicks** (the user, `marimo edit`, every study tuned afresh: `studies/` held only
  `retired/`):
  - `03` "Tune the independent cohorts model": "Logged 8 tuning runs, skipped 0 (already
    logged)." (10:33:57–10:37:59; the studies' `seconds` sum 4.4 min);
  - `03` "Tune the total times probability model": "Logged 16 tuning runs, skipped 0 (already
    logged)." (10:39:47–10:54:27; 14.7 min; 15 min 11 s by the user's clock);
  - `04`'s read: the 24 runs' table, no stop, no guard error; best runs independent cohorts
    `lgbm_gaussian` exposure=True (`study_seed` 44, val composite RMSE 4.5858) and total times
    probability `lgbm_poisson+logistic` exposure=True (`study_seed` 42, 4.4941); the same
    families as 2026-11-16, new scores;
  - `04` "Inspect the best runs": "Logged the best runs' run: 54 metrics, 3 tables, 18
    figures."; a validation beeswarm looked at: shap's blue-to-red, categories gray (A1);
  - `04` "Evaluate on the test part": "Logged the final run: 54 metrics, 7 tables, 33 figures."
- **marimo re-saved both notebooks** (its own format, as 2026-11-16: `__generated_with` 0.24.0,
  trimmed returns, `@app.function`, an empty cell; no logic). `03`'s re-save (10:59) came
  before `04` was opened, so the first best runs' run and final run were logged with
  `git_dirty` `true`. **Redone (the user's choice):** both notebooks restored from HEAD, the two
  evaluation runs deleted permanently (`delete_run` + `mlflow gc`; their store and 71 artifact files
  kept in `.mlflow-check/e/first_eval/`), `04` reopened on the clean tree and its two buttons
  clicked again (the same two messages; the runs end 11:36:49 and 11:40:09). The redo's 108 metrics equal the
  first evaluation's exactly (the two stores compared bit for bit), and its `best.<model>` / `best.<model>.run_id`
  tags are the same: the inspection and the test evaluation are reproducible. The notebooks are
  restored from HEAD after every close. **Lesson:** restore the notebooks from HEAD before
  opening a notebook that logs (marimo re-saves on close).
- **No double logging** (§10 step 7, all recorded this time): in `04`, the best runs' logging
  cell re-run: "The best runs' run is logged: skipped."; the last cell re-run: "A final run
  exists in the experiment: nothing logged."; `03` reopened, both Tune buttons clicked (the
  stored studies loaded): "Logged 0 tuning runs, skipped 8 (already logged)." and "Logged 0
  tuning runs, skipped 16 (already logged)."
- **The store:** 26 runs, all FINISHED and active, 26 distinct `run_key`s, one study folder
  (`data=dd15b240__…__n_trials=100__n_startup_trials=10`), 0 failed trials; every run
  `git_commit` `da6afc9…`, `git_dirty` `false`.
- **`checks/check_store.py`** on a copy (`.mlflow-check/e/mlflow.db`), stages `tuning best_runs
  final`: **0 failures** (log `.mlflow-check/e/check_store.log`): 8 + 16 tuning runs, each
  `trials.csv` 100 COMPLETE; the best runs' run 3 tables, 18 figures; the final run 7 tables, 33
  figures, `test_shap_values` (1836, 13), the 10 waterfalls (independent cohorts B_001453,
  B_001396, B_001023, B_001443, B_000562; total times probability B_001453, B_001396,
  B_001443, B_001023, B_000945).
- **§9's recipe** (MLFLOW_RUNS.md l.416–559, extracted verbatim to `.mlflow-check/e/recipe_s9.py`)
  on the copy: exit 0, no "skipped" line, no `AssertionError`: the best tuning run, the best
  runs' two models and the final run's two models rebuilt, each equal to its run's metrics.
- **The final run's test scores (E11's second look, the new search space), the composite**
  (score; the difference is total times probability minus independent cohorts, with its 95%
  bootstrap interval):

  | metric | independent_cohorts | total_times_probability | difference | difference 95% CI |
  |---|---|---|---|---|
  | rmse | 4.211824624782206 | 4.160262421861526 | -0.05156220292068081 | [-0.1304858234251477, 0.027254936392255364] |
  | mae | 3.1309614363773832 | 3.07968817564347 | -0.05127326073391325 | [-0.1135219488175907, 0.008955340943872368] |
  | poisson_deviance | 2.0294524109409116 | 1.9740824443007101 | -0.05536996664020144 | [-0.11906651782629657, 0.006122063696739258] |
  | log_loss | 1.0836619483296177 | 1.078938128514191 | -0.004723819815426689 | [-0.007387914481881796, -0.0021308715465689094] |
  | wmape | 0.3884609539930312 | 0.38209943847015887 | -0.006361515522872341 | [-0.014011352228758645, 0.001068747463628878] |
  | bias | -0.3668129439275854 | -0.3870348117936885 | -0.020221867866103083 | [-0.09522290913853088, 0.05207707818958323] |

  Against 2026-11-16's table (the old space, below): RMSE 4.2263 → 4.2118 and 4.1973 → 4.1603;
  the difference -0.0290 → -0.0516. Of the composite intervals only log-loss's excludes 0.
- **The UI look** (the resume session; MLFLOW_RUNS.md §3, §7; the UI on the copy,
  `--artifacts-destination .mlflow-check/mlartifacts`, port 5001, stopped after): Model
  training, the experiment `age-group-check`; the chart view with the eye menu's all: 26 runs
  listed; a scatter of the param `best.total__num_leaves` against `val/composite/rmse`: 8 points
  (the runs whose total component is a LightGBM), the two at num_leaves 5 near 4.50 and 4.63 as
  expected, the x-axis a numeric scale (5, 6, 8 together on the left, a gap to 21, 23, 26). The
  store's 8 points (`sqlite3 -readonly` on the copy): num_leaves 23, 5, 21, 23, 6, 26, 5, 8 at
  RMSE 4.4941, 4.4993, 4.5386, 4.5832, 4.5945, 4.5980, 4.6290, 4.7444. After the look the copy
  still holds 26 FINISHED runs.
- **An independent review** of this block and the plan's Status line against the copy (read
  only; its scripts in `.mlflow-check/e/review/`) confirmed every checkable number: the counts,
  times, best runs, tags, the 108 metrics equal bit for bit (the first evaluation's
  `first_eval/mlflow.db` against the copy; the tables, JSON and `settings.json` byte-equal, the
  51 figures equal once plotly's random div ids are masked), the scatter's 8 points. It found two
  errors, fixed: four CI bounds in the test table written to 16 digits (now the stored doubles:
  rmse upper, poisson_deviance lower, log_loss upper, wmape lower), and `first_eval/`'s 72 files
  counting the store (71 artifact files). It also noted that in `test_difference.csv` every
  cohort's log-loss interval and n_elementary's Poisson-deviance interval exclude 0 as well.
- **Do not rerun `check_store.py` after a commit:** it compares `git_commit` with HEAD, and the
  runs name `da6afc9`; its 0 failures above are the record.

**Status (2026-11-21, the tuning notebook revision, Task D: the split into `03` and `04`):**
- **The split:** [TUNING_NOTEBOOK_REVISION_PLAN.md](TUNING_NOTEBOOK_REVISION_PLAN.md) Task D;
  commits D1 `9d8a24f` (design, the MLflow read probed), D2 `04565cc` (`04` up to `best_runs`),
  D3 `9e15926` (the inspection moved from `03` to `04`), D4 `eee88d9` (`03` slimmed, the checker,
  the 3-trial check), D5 (these docs).
- **`03`** (1,703 lines) tunes and logs the 24 tuning runs (two clicks); 8 experiment settings
  (a tuning run's `settings.json`: 17 settings + `study_seed`). **`04`** (3,846 lines) reads the
  24 runs from MLflow, selects each model's best run (lowest `val/composite/<selection>`, a tie to
  the lower `study_seed`), rebuilds it from `components.json` + `best_params.json`, checks it,
  then the validation inspection, the test evaluation and the two evaluation runs (two clicks);
  14 settings (an evaluation run's `settings.json`: 23).
- **The decisions:** fewer or more than 8 + 16 FINISHED tuning runs of `04`'s setup is a stop
  with the counts, not an error; the best runs' run logs 3 tables (the four runs tables dropped);
  `03` has no inspection settings; `04`'s copies of `03`'s setup are pinned by a test, and its
  guard raises a `ValueError` naming the run when the dataset inputs, the components'
  declaration or the scores (exactly) differ from the rebuild; the `notebook` tag names the
  notebook that logged the run; tests: `test_model_inspection_notebook.py` holds what moved.
- **D4's check numbers** (3 trials, scratch store `~/age-group-prediction-scratch/d4/`:
  `mlflow_D4.db`, `mlartifacts_D4`, experiment `check-d4`; `03` 39 s, `04` 96 s): `check_store.py`
  0 failures (26 FINISHED runs); against C4's store by `run_key`: 0 differences (26 runs, 598
  params, 540 metrics, 335 files, 120 of them masked: seconds, journals, figure div ids; the
  decided differences excepted); the checker on C4's store fails exactly 53, the split's
  differences (26 `git_commit`, 2 `notebook` tags, 24 `settings.json`, 1 table count: 7, not 3).
- **The docs:** `MLFLOW_RUNS.md` (§1–§4, §6, §8–§10), `HYPERPARAMETER_TUNING.md`, `README.md`,
  `MODULE_REFERENCE.md`, `MLFLOW_EXPERIMENTS_GUIDE.md`. Next: Task E, the one full run (03 two
  clicks, then 04 two), on a fresh check store.

**Status (2026-11-20, the tuning notebook revision, Task B: the LightGBM search space):**
- **The plan:** [TUNING_NOTEBOOK_REVISION_PLAN.md](TUNING_NOTEBOOK_REVISION_PLAN.md) (its Status
  line is the live one). Branch `feat/tuning-notebook-revision`; A1 `7524113` (the SHAP
  colours), B1 `9df22d9` (the space decided with measurements: Task B's table), B2 `5b3f8d7`
  (the space in `src`), B3 (these docs, the studies, Check C).
- **The space:** `max_depth` not searched (fixed `-1`); `num_leaves` 4–32 log,
  `min_child_samples` 5–40 log, `learning_rate` 0.005–0.2 log, `n_estimators` 50–200,
  `reg_alpha`/`reg_lambda` 1e-6–10 log; the other three unchanged
  ([HYPERPARAMETER_TUNING.md](HYPERPARAMETER_TUNING.md) §4).
- **The old studies** (50 journals of the old space) moved, unchanged, to
  `studies/retired/2026-11-20_lgbm-space-v1/`; `02` and `03` tune afresh on the next click.
  (Deleted on 2026-12-01, with the previous data's studies.)
- **Check C's baselines, re-recorded** (3 trials, both sharing flags off; the cv RMSE, exposure
  on / off). The 8 without LightGBM are 7.0's, unchanged; the 16 others:
  - Model 1: `lgbm_poisson` 4.6190 / 4.5403, `lgbm_gaussian` 4.5087 / 4.6285 (the deviance
    studies: 2.3571 / 2.2765, 2.2426 / 2.4171);
  - Model 2: `lgbm_poisson+logistic` 4.4967 / 4.4088, `+lgbm` 4.4000 / 4.4273;
    `lgbm_gaussian+logistic` 4.3885 / 4.4844, `+lgbm` 4.4038 / 4.6021; `poisson_glm+lgbm`
    4.5766 / 5.0575; `nb2+lgbm` 4.5455 / 5.0499. Run 0's deviance study 2.2033.
  - The runs without LightGBM: their rows in the runs and scores tables equal L5's run exactly.
- **Check C's references for C2–D4**, in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/25384ce9-321d-4e2d-bfd8-d174714c7fbc/scratchpad/b3`:
  `check_c_b3_tuning.py` (W1's script with B3's pins and A1's colours; its recording version
  `check_c_b3_tuning_recording.py`), `run_B3.sh`, `make_copy_tuning_l5.py`,
  `compare_b3.py`; `check_c_b3_tuning.pkl`, `check_c_b3_beeswarm.json`, the store
  `mlflow_B3.db` / `mlartifacts_B3` (experiment `check-b3`, 26 runs FINISHED). A fresh
  `PYTHONPYCACHEPREFIX` needs the packages compiled first (`python -m compileall` on
  site-packages), or `-W error` fails on a `SyntaxWarning` in `pyro`.
- **The test set gets a second look:** the check store's test scores (E11, the table below)
  were made with the old space; the new space gives new best models, so Task E's final run
  scores the test set again. The change is motivated by LightGBM's documentation and B1's
  measurements, not by the test scores.

**Status (2026-11-16, the guided manual run: the four clicks logged and checked; §9 planned; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, HEAD `87ac778` (L5). This change: this status and
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) §9 (planned by Fable; its status line and a note
  under decision 10). The notebooks' md5 unchanged: `03_hyperparameter_tuning.py`
  `f527e65cce15b4303fb0915f13f1b8e9`, `02_objective_eda.py` `a98d4dc4578cb884ca31b9d4dde3d992`,
  `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The check store:** `.env` names `.mlflow-check/` in the repo (absolute paths, git-ignored),
  experiment `age-group-check`. A store left from the paused run (the experiment, no run) was
  deleted by the user; the notebook created it again at 15:06.
- **The four clicks** (the user, `marimo edit`, on the user's cache: every study loaded, nothing
  tuned), read back from the store: the 8 tuning runs at 15:14:08–12 and the 16 at
  15:14:53–15:15:06, each as its study finished (**marimo's live editor runs the logging after a
  click**: the one thing no check covered); the best runs' run at 15:19:20; the final run at
  15:24:17. 26 runs, all FINISHED, 26 distinct `run_key`s, none failed or deleted.
- **Not recorded** (the user closed the notebook before reading the messages): the skip
  messages, the guard's refusal, and that a display menu does not re-run a logging cell. No
  second run was logged; §9's re-check records them.
- **marimo saved the notebook** at 15:24:18 (its own format: `__generated_with` 0.24.0, nine
  trimmed returns, `build_dataset_figures` as `@app.function`, an empty cell; no logic change).
  The runs ran HEAD's code (`git_dirty` read at the open); the user restored the file from HEAD
  (md5 `f527e65c…`).
- **`manual/check_store.py`** on a copy of the store (`manual/store_all.db` in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/1e116e6f-752d-40d8-bedc-ad034d51e94c/scratchpad`),
  stages `tuning best_runs final`: **0 failures.** Every run: `git_commit` `87ac778…`,
  `git_dirty` `false`, the 23 shared parameters. Tuning: 24 (8 + 16), one study folder, 52
  metrics, `n_complete` 100, the 6 artifacts, `train`/`val`. Best runs' run: 108 `val/…`
  metrics, 7 tables, 18 figures (8 permutation, 6 beeswarm, 4 forest/ridge), the 4 JSON;
  `best.independent_cohorts` `…family=lgbm_gaussian__use_exposure=True__share_hyperparams=True__share_feature_transformer=False__objective=rmse__seed=44`,
  `best.total_times_probability` `total_times_probability_joint__total_family=lgbm_poisson__probability_family=logistic__use_exposure=True__objective=rmse__seed=42`
  (each its model's best by `val/composite/rmse`). Final run: `final=true`, `n_train_val`, 108
  `test/…` metrics, 6 tables, 23 figures, `train_val`/`test`.
- **The final run's test scores (E11), the composite** (the real final run must reproduce them):

  | metric | independent_cohorts | total_times_probability | difference |
  |---|---|---|---|
  | rmse | 4.22628782473959 | 4.197264187294447 | -0.02902363744514247 |
  | mae | 3.1317791958497594 | 3.10181778349625 | -0.029961412353509242 |
  | poisson_deviance | 2.033815021873322 | 2.0022649729563184 | -0.031550048917003526 |
  | log_loss | 1.0831892007468973 | 1.0789887411675123 | -0.004200459579384974 |
  | wmape | 0.3885624140816433 | 0.38484507707116605 | -0.003717337010477273 |
  | bias | -0.3656160565769752 | -0.4552643090753547 | -0.08964825249837949 |
- **The user's decision (do not re-ask): option A,** the final run also logs the test SHAP
  values as a table and a small fixed set of waterfalls (not every waterfall: 2,448 files;
  not the table alone). Fable planned it: [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) §9
  (`tables/test_shap_values.csv`, each model's 5 worst test buildings' waterfalls of the total;
  7 tables, 33 figures; W1 the notebook and the tests, W2 the docs and the checker). Opus 5.5
  builds it in this session. A logging change, allowed after E11 (the user's plan of
  2026-11-15, item 3).
- **W1 built and checked** (the plan's §9 has the checks): `waterfall_figure` in its own cell,
  the display one call per model; the final run's logging cell adds `test_shap_values` and the
  10 waterfalls (`_n_worst_buildings = 5`, no menu read); the test file one new test (37) and
  the final cell's guard as a whole-word `\.value\b` (the SHAP `.values` matched the old
  substring). The notebook's md5 after W1: `03_hyperparameter_tuning.py`
  `5a3877b70faa044d41f7c6301a091cf6` (the other two unchanged). The scratchpad's references for
  the next change: `check_c_w1_tuning.pkl`, `mlflow_W1.db` / `mlartifacts_W1`. On the 3-trial
  copy, each model's 5 worst (rmse, composite): independent cohorts B_001396, B_001453,
  B_000240, B_001023, B_000102; total times probability B_001396, B_001443, B_001023,
  B_001453, B_000945 (the user's store has other models: its own buildings). Committed
  `6dd7b32`.
- **W2 built** (docs only: the guide's §1, §4, §6, §10; the plan's tick) and the scratchpad's
  `manual/check_store.py` (the final stage: 7 tables, 33 figures, `test_shap_values`, the
  waterfalls' ranks; the pre-W2 version kept as `check_store_before_w2.py`). The notebooks'
  md5 unchanged since W1.
- **The re-check, after the user commits W2:** in the UI delete the final run; reopen the
  notebook; the four clicks (skipped 8, skipped 16, the best runs skipped, the final logged
  with 7 tables and 33 figures), a menu change under each evaluation (no logging re-run), the
  last cell re-run (refused); note the messages before closing; then `check_store.py <copy>
  age-group-check final` (the final stage only: the other 25 runs name `87ac778`), the scores
  equal to the table above, the UI walk, the guide's §8 and §9.
- **Next:** W1, W2 (each stopped for review); then the check store's re-check (§9: the final
  run deleted in the UI, the four clicks again, the skips and the menus recorded,
  `check_store.py … final`, the same scores), the UI walk (the guide's §3, §7) and the guide's
  §8 and §9 by the user; then the merge and the user's plan, item 4 (the check store deleted,
  `.env` back on `.mlflow-local/`; from a clean `main`, the real logging of all three run
  kinds; the final run's test scores compared with the table above).

**Status (2026-11-16, §8 validated by Fable; L5 built, its three findings; the user commits it):**
- **The validation** (read-only, on `5256bbc`): the build matches §8 and has no defect.
  - the three commits' diffs against §8; nothing outside the logging changed;
  - the cell graph: each evaluation logging cell runs only after its click;
  - Opus's logs (all passed); `manual/check_store.py` on a copy of `mlflow_L2.db` (26 runs,
    the guide's counts);
  - three mutations on copies, each failing a rewritten test (a Tune cell that stops
    logging, a logging cell reading a `.value`, the final guard removed).
- **L5** ([MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) §8): F1 (a display menu re-ran a
  logging cell: `best_difference_df` now computed with the best runs' bootstrap,
  `val_against_test_df` with the test evaluation), F2 (the digest in two statements; "runs"
  in two comments), F3 (the counters as `if`/`else`); and the guide's new §10 (checking the
  logging, step by step). The notebook and two docs changed; no test changed.
- **The checks, each once** (`checks/run_L5.sh` to step 4, then `run_L5_rest.sh`; the copy
  script `make_copy_tuning_l5.py`, its anchors moved with F1): mypy; the test file 36; the
  non-slow suite 1423; Check B; Check C (equal to L2's run); Check D (skipped 8, skipped 16,
  the best runs skipped, the final refused); the L5 store equal to M6's; the guide's three
  blocks (§9 exact). ruff: two more bare `return`s (choice 16), no other finding.
- **The notebook's md5:** `03_hyperparameter_tuning.py` `f527e65cce15b4303fb0915f13f1b8e9`
  (the other two unchanged). It replaces the md5 in the status below and in its prompt's
  state check; HEAD there is the commit of L5.
- **Not tested by any check:** that marimo's live editor runs each logging cell after its
  click (the checks run the notebook as a script). The manual run's first click tests it.
- **Next: the manual run.** Either the guided session (the prompt in the status below), or
  alone with the guide's §10.

**Status (2026-11-16, §8 complete: L4 built, the docs; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `904c2bd` (L2 + L3). L4 changed docs only:
  [MLFLOW_RUNS.md](MLFLOW_RUNS.md) (§1's opening and table, §6's skips and guard, §8's
  sentence, the link to the plan's §8), the root `README.md` (the notebook's line; step 4 of
  "Run The Modeling Notebook"), [README.md](README.md)'s index line,
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (a note under §1's verdict table; L4 ticked;
  the status lines), [EXPERIMENT_NOTEBOOK_PLAN.md](EXPERIMENT_NOTEBOOK_PLAN.md) (the D2/D3
  note), this status. No python block of the guide changed; no check run (docs only).
- **The notebooks' md5 (unchanged since L2 + L3):** `03_hyperparameter_tuning.py`
  `9902b43a815de8d9e75623ce9ae56927`; `02_objective_eda.py`
  `a98d4dc4578cb884ca31b9d4dde3d992`; `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The repo's store** (as 2026-11-16's paused run recorded it, unchanged by every check):
  `mlflow.db` md5 `5af703e5d57843e824fd1f42314c1222`, 411 entries under `mlartifacts/`, no
  `.mlflow-local/`. The check store (`.env`: `MLFLOW_EXPERIMENT_NAME=age-group-check`) not
  created yet.
- **The scratchpad:**
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/769136fe-c768-42a9-83d4-4713a0d90200/scratchpad`
  (`58edf1e9…` copied in full with `manual/`, repointed; the pycache compiled; L1–L3's
  runners, `compare_stores.py`, the stores `mlflow_L1.db`, `mlflow_L2.db` and the pickles
  `check_c_l1_tuning.pkl`, `check_c_l2_tuning.pkl`).
- **The user's plan stands** (the 2026-11-15 status below, items 1–5; do not re-ask), with
  four clicks instead of seven. The prompt of 2026-11-15 is replaced by this one.
- **Next: the guided manual run** (Opus 5.5; the user clicks, the session guides and checks
  the store read-only). Paste:

  ```text
  Read docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top, my plan (items 1-4 of the
  2026-11-15 status) and §4 (how to work, the traps, the iCloud notes, my style);
  docs/MLFLOW_RUNS.md (the guide); the root README's "Run The Modeling Notebook";
  .env.example.
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of L4 (on 904c2bd),
  `git status` clean; the notebooks' md5 as the handoff's top status; no iCloud-offloaded
  files (the handoff's §4 check: 0). If anything differs, stop and show me the diff. Copy the
  scratchpad the handoff's top status names into yours (repoint.py: OLD and NEW set, manual/
  among its folders), compile the pycache. If that scratchpad is gone, tell me before
  rewriting anything.
  Plan first in plan mode and wait for my go. Then guide me through a complete manual run of
  the tuning notebook, logging to a check store, before I merge the PR. I click and I run the
  commands on my machine; you never run the notebook on my cache and never click for me. One
  step at a time: what to do, how long it takes, what I should see; wait for what I report and
  check it before the next step. Four clicks log every run; there is no logging button.
  1. The check store: the .env values (a store and an experiment of its own: not the root's
     mlflow.db or mlartifacts/, not .mlflow-local/; outside iCloud if that is simpler), then
     the guide's §2 script run (no run logged).
  2. The tuning runs: first say whether my cache holds the studies, so a click loads rather
     than tunes. "Tune the independent cohorts model", then "Tune the total times
     probability model": each logs its runs as its studies finish ("Logged 8 tuning runs,
     skipped 0", then 16). Then each button again: "skipped 8", "skipped 16".
  3. "Inspect the best runs": it logs the best runs' run. Then re-run only its logging cell
     (no second inspection): "The best runs' run is logged: skipped."
  4. The test part, E11's one look (my decision in the handoff): "Evaluate on the test part"
     logs the final run. Then re-run only the final run's logging cell (no second test
     evaluation): "A final run exists in the experiment: nothing logged." Record the final
     run's test/<model>/<metric>/score values.
  5. After each logging step, with my go, check the check store read-only from the scratchpad
     (manual/check_store.py on a copy of the db, its stages tuning, best_runs, final): every
     run kind's tags, parameters, metrics, artifacts and inputs, the counts and the run keys
     against the guide's §1 and §4-§6. And walk me through the UI as the guide's §3 and §7
     say, the journal's charts included.
  6. The guide's §8 and §9, run by me on the check store: §9 must rebuild all three run kinds
     exactly and skip nothing.
  If something is wrong, stop and show me the evidence with a recommendation; fix nothing
  without my go (a fix goes on this branch, before the merge; never a model, setting or
  selection change after the test part). Never write the repo root's mlflow.db or
  mlartifacts/, nor .mlflow-local/. Edit no notebook and no src file. Record what was checked,
  the store's counts and the final run's test scores in the handoff's top status, with the
  steps after the merge (my plan, item 4). Stop with a summary, the notebooks' md5 (unchanged)
  and the commit message in a copyable code block. I commit myself: never commit, no
  Co-Authored-By line, no "Generated with Claude Code", never git checkout/stash/reset/mv.
  ```

**Status (2026-11-16, §8's L2 + L3 built: no logging button; committed `904c2bd`):**
- **The state:** branch `feat/mlflow-runs`, on `fb8e50f` (L1). L2 + L3 changed
  `notebooks/03_hyperparameter_tuning.py` (the two Tune cells log each study's run as it
  finishes; the two evaluation runs logged by the cells after their clicks; the three logging
  buttons gone: four clicks instead of seven) and
  `tests/characterization/test_hyperparameter_tuning_notebook.py` (three tests rewritten);
  the status lines here and in [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (§8, L2 and L3
  ticked with their checks).
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `9902b43a815de8d9e75623ce9ae56927`
  (was `a351ef4f…`); `02_objective_eda.py` `a98d4dc4578cb884ca31b9d4dde3d992` and `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` unchanged.
- **The checks, once, all passed** (`checks/run_L2.sh` in the scratchpad below); the logged
  content equal to M6's. The repo's `mlflow.db` and `mlartifacts/` unchanged; no
  `.mlflow-local/`; the user's check store not created.
- **Next:** L4 (the docs: the guide, the README, decision 2, this status, the guided manual
  run's prompt with four clicks, the memory), in the same session, after the user's go.

**Status (2026-11-16, §8's L1 built: the names; committed `fb8e50f`):**
- **The state:** branch `feat/mlflow-runs`, on `257602a` (the §8 plan). L1 changed
  `notebooks/03_hyperparameter_tuning.py` and
  `tests/characterization/test_hyperparameter_tuning_notebook.py` (names only; the logged
  content identical), and the status lines here and in [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md)
  (§8, L1 ticked with its checks).
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `a351ef4f8d32c20158fa9af677c05f88`
  (was `7c7ab7ad…`); `02_objective_eda.py` `a98d4dc4578cb884ca31b9d4dde3d992` and `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` unchanged.
- **The checks, once, all passed** (the plan's §8, L1). The repo's `mlflow.db` and
  `mlartifacts/` unchanged; no `.mlflow-local/`; the user's check store not created.
- **The scratchpad:**
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/769136fe-c768-42a9-83d4-4713a0d90200/scratchpad`:
  `58edf1e9…` copied in full, `manual/` from `d4faa49a…`, repointed (119 files), the pycache
  compiled. New: `checks/run_L1.sh`, `check_b_l1_tuning.py`, `check_d_l1.py`,
  `compare_stores.py` (a store against a reference store by `run_key`); L1's store
  `mlflow_L1.db` / `mlartifacts_L1` and pickle `check_c_l1_tuning.pkl` (the references for L2).
- **Next:** L2 (the tuning runs logged inside the Tune cells), in the same session, after the
  user's go; then L3 and L4.

**Status (2026-11-16, the guided manual run paused; a change planned first):**
- **The user's decision:** a run is logged by the step that produces it, with no logging
  button (the common practice). It replaces decision 2 of the MLflow plan. The plan is
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) §8 (L1–L4: the names, the tuning runs logged
  inside the Tune cells, the two evaluation runs logged without a button, the docs).
  Logging code only, so it is allowed before E11's look.
- **The state:** branch `feat/mlflow-runs`, on `2ba477c`; this change is the plan's §8, its
  status line, the note under decision 2, and this status. The notebooks' md5 unchanged
  (below).
- **The manual run so far** (the plan of the status below, steps 0–1 only; nothing clicked,
  nothing logged):
  - the state verified; the user's cache holds all 24 studies, complete
    (`studies/data=dd15b240__…__n_trials=100__n_startup_trials=10/`, 100 trials each; one
    journal also holds a deleted partial study), so a Tune click loads;
  - the check store is the user's choice in `.env` (`MLFLOW_EXPERIMENT_NAME=age-group-check`;
    the store in `~/mlflow-check/`, or `.mlflow-check/` in the repo, git-ignored by the
    existing patterns); not created yet;
  - the repo's store before: `mlflow.db` md5 `5af703e5d57843e824fd1f42314c1222`, 411 entries
    under `mlartifacts/`, no `.mlflow-local/`.
- **The scratchpads:** this session's
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d4faa49a-a1dc-4f96-90f6-6fa3f0da65ca/scratchpad`
  holds the scripts only (`checks/`, `probes/`, `viewer/`, `review3/`, `review4/`,
  `guide_blocks/`, repointed; the pycache) and `manual/check_store.py` (the check store
  against the guide, per stage; read-only). The references, the project copies and the
  stores are still in the previous one (`58edf1e9…`, the status below).
- **Next: build §8** (Opus 5.5, a sub-task per approval). Paste:

  ```text
  Read docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work, the
  checks, the traps, the iCloud notes, my style); docs/MLFLOW_RUNS_PLAN.md §8 (the plan) and
  §3 (how a sub-task is done); docs/MLFLOW_RUNS.md.
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of this plan (on
  2ba477c), `git status` clean; the notebooks' md5 as the handoff's status of 2026-11-15; no
  iCloud-offloaded files (the handoff's §4 check: 0). If anything differs, stop and show me the
  diff. Copy the scratchpad 58edf1e9… (the full one) into yours, then manual/check_store.py
  from d4faa49a… (repoint.py: OLD and NEW set), compile the pycache. If a scratchpad is gone,
  tell me before rewriting anything.
  Build the plan's §8, one sub-task per approval, starting with L1 (the names; no behaviour
  change). Before each sub-task, summarize it in the chat and wait for my go. Tell me before
  editing the notebook. Static checks first, then each check once (§8's Validate). Change no
  model, setting or selection. Never write the repo root's mlflow.db or mlartifacts/, nor
  .mlflow-local/, nor my check store. Never click the test part on my cache.
  Stop after each sub-task with a file-by-file summary, the checks, the notebooks' md5 and
  the commit message in a copyable code block; tick the sub-task and update the status lines
  in the plan and at the top of the handoff. After L4, rewrite the guided manual run's prompt
  for four clicks. I commit myself: never commit, no Co-Authored-By line, no "Generated with
  Claude Code", never git checkout/stash/reset/mv.
  ```

**Status (2026-11-15, the cold read's findings built; the user commits it and opens the PR):**
- **The state:** branch `feat/mlflow-runs`; the build committed as `29d28d4` (on `e906eed`,
  the cold read), then this handoff's plan below. The build changed:
  - `tests/characterization/test_hyperparameter_tuning_notebook.py`: T1 (the tuning test
    asserts the metrics' values) and T2 (a dataset input in each of the two logging tests, a
    figure in the evaluation test; `plotly.graph_objects` imported);
  - [MLFLOW_RUNS.md](MLFLOW_RUNS.md): H1 (§3's path through the UI), H2 (`first_run` returns
    `None`, §9 rebuilds what it finds; §8's sentence), H3 (MLflow's terms, §1), H4 (the three
    corrections), H5 (a study's journal read with Optuna, end of §7); 392 → 444 lines;
  - [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) (§8 ticked, the checks), this handoff.
- **The notebooks' md5 (unchanged):** `03_hyperparameter_tuning.py`
  `7c7ab7ad53773ad757f64e55590896ec`; `02_objective_eda.py`
  `a98d4dc4578cb884ca31b9d4dde3d992`; `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The checks, once** (`review4/run_build.sh`, `run_build.log`; the review's §8.6 has the
  details), all passed: ruff and the format; the test file 36; the non-slow suite 1423; mypy;
  the guide's script run, `mlflow ui` and its three python blocks on the scratch store (§9
  exact for all three kinds); §9 on a copy without the final run (finishes, "skipped: no final
  run"); the two mutations of §8.4 each fail a new test, and a `log_figure`-only mutant fails
  the evaluation test. The repo's files, `mlflow.db` and `mlartifacts/` unchanged; no
  `.mlflow-local/`.
- **The user's plan (2026-11-15; do not re-ask):**
  1. commit this change and open the PR `feat/mlflow-runs` into `main`, **not merged yet**;
  2. **a guided manual run before the merge** (the next session, below): the user clicks every
     button of the tuning notebook on the user's cache, logging to a **check store** (a
     throwaway store and experiment, not `.mlflow-local/`, not the root's `mlflow.db` or
     `mlartifacts/`), and checks that each run kind holds what the guide says;
  3. **the test part is included:** "Evaluate on the test part" and "Log the final run" are
     clicked in the check. The user decided that this click is **E11's one look**:
     - no model, setting or selection changes after it; a problem found may change only the
       logging or the evaluation code (on this branch, before the merge);
     - the test evaluation is seeded (the refit, the bootstrap, the permutation, SHAP; §9's
       recipe rebuilt a final run's test scores exactly), so the real final run must
       reproduce the check's test scores: the check records them;
  4. then the merge; the check store deleted, `.env` back on `.mlflow-local/`; from a clean
     `main` (`git_dirty` `false`; a squash merge changes the commit, so runs logged on the
     branch would name a commit not on `main`), the real logging of all three run kinds; the
     final run's test scores compared with the check's;
  5. then the roadmap's §5 (the old stack's deletion, `tracking/` with it).
- **Next: the guided manual run** (Opus 5.5; the user clicks, the session guides and checks
  the store read-only). **Replaced 2026-11-16** by the prompt at the top (four clicks, no
  logging button); kept for the record. It read:

  ```text
  Read docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top (my plan, items 1-4) and §4
  (how to work, the traps, the iCloud notes, my style); docs/MLFLOW_RUNS.md (the guide); the
  root README's "Run The Modeling Notebook"; .env.example.
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of this handoff (on
  29d28d4, the cold read's findings built), `git status` clean; the notebooks' md5 as the handoff's top status; no
  iCloud-offloaded files (the handoff's §4 check: 0). If anything differs, stop and show me the
  diff. Copy the scratchpad the handoff's top status names into yours (repoint.py: OLD and NEW
  set), compile the pycache. If that scratchpad is gone, tell me before rewriting anything.
  Plan first in plan mode and wait for my go. Then guide me through a complete manual run of
  the tuning notebook, logging to a check store, before I merge the PR. I click and I run the
  commands on my machine; you never run the notebook on my cache and never click for me. One
  step at a time: what to do, how long it takes, what I should see; wait for what I report and
  check it before the next step.
  1. The check store: the .env values (a store and an experiment of its own: not the root's
     mlflow.db or mlartifacts/, not .mlflow-local/; outside iCloud if that is simpler), then
     the guide's §2 script run.
  2. The tuning runs and the best runs: the clicks (first say whether my cache holds the
     studies, so a click loads rather than tunes), then each button again (skipped).
  3. The test part, E11's one look (my decision in the handoff): "Evaluate on the test part",
     "Log the final run", then that button again (refused). Record the final run's
     test/<model>/<metric>/score values.
  4. After each logging step, with my go, check the check store read-only from the scratchpad
     (review3/check_guide.py is the model): every run kind's tags, parameters, metrics,
     artifacts and inputs, the counts and the run keys against the guide's §1 and §4-§6. And
     walk me through the UI as the guide's §3 and §7 say, the journal's charts included.
  5. The guide's §8 and §9, run by me on the check store: §9 must rebuild all three run kinds
     exactly and skip nothing.
  If something is wrong, stop and show me the evidence with a recommendation; fix nothing
  without my go (a fix goes on this branch, before the merge; never a model, setting or
  selection change after the test part). Never write the repo root's mlflow.db or
  mlartifacts/, nor .mlflow-local/. Edit no notebook and no src file. Record what was checked,
  the store's counts and the final run's test scores in the handoff's top status, with the
  steps after the merge (my plan, item 4). Stop with a summary, the notebooks' md5 (unchanged)
  and the commit message in a copyable code block. I commit myself: never commit, no
  Co-Authored-By line, no "Generated with Claude Code", never git checkout/stash/reset/mv.
  ```
- **The scratchpad:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/58edf1e9-66ab-4510-90cf-1ff156847685/scratchpad`
  (the previous one copied and repointed, `mlflow_M7_guide.db` pointed at its own
  `mlartifacts_M6`, the pycache compiled; `review4/` is this session's).

**Status (2026-11-15, after the cold read; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `3ac23b1` (the handoff after M7, on `d59fa47`).
  The cold read changed two docs only: [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) (§8, its
  status) and this handoff.
- **The notebooks' md5 (unchanged):** `03_hyperparameter_tuning.py`
  `7c7ab7ad53773ad757f64e55590896ec`; `02_objective_eda.py`
  `a98d4dc4578cb884ca31b9d4dde3d992`; `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The cold read** (Fable 5.2, read-only, on a copy of M6's store): the guide is correct
  against the code and the store (every count and name read back; its commands and both
  python blocks run as written), and a reader new to MLflow gets lost in two places. Seven
  findings, **all accepted by the user (do not re-ask;** the review's §8.6):
  - H1: §3 does not say to click "Model training" (the UI's default "GenAI" mode shows an
    empty traces page and no runs list), nor what a run's page holds;
  - H2: §8's and §9's blocks stop with an unpack `ValueError` on a store without a best runs'
    run or a final run (the user's store until E11): `first_run` returns `None`, the recipe
    rebuilds what it finds;
  - H3: a list of MLflow's terms at the top of §1;
  - H4: three small corrections (three variables, not four; the "Button (click after)"
    heading; §2's notes on the MLflow global and the warning filters cut to one sentence);
  - H5: a block that reads a study's journal with Optuna (its trial charts);
  - T1: the tuning test asserts the metrics' values (a mutation with wrong values passes
    today);
  - T2: a dataset input in each test and a figure in the evaluation test (a mutation
    without `log_input` and `log_figure` passes today).
- **Decisions 4 and 1 kept** (the review's §8.5, written for a reader new to MLflow): no
  logged model (revisit when code outside the notebook must predict: a pyfunc model from
  code for the final model, then the registry); no nested runs (2,400 child runs for 24
  studies; `trials.csv` and the journal give the table and the charts).
- **The checks,** each once (`review3/run_review3.sh`, `run_review3.log`): the script run, §8's
  and §9's blocks (exact), the same blocks on a store without the final run and without the
  best runs' run (both fail: H2), `check_guide.py` (the guide's counts), `journal.py` (H5),
  the two mutations (`mut_values`, `mut_inputs`: both new tests pass on each); the UI's
  screenshots in `review3/shots/`. The repo's files, its `mlflow.db` and `mlartifacts/`
  unchanged; no `.mlflow-local/`.
- **Next: one session builds the seven findings** (the guide and the test file only; one
  change, checked once), then the user's PR. Paste:

  ```text
  Read docs/MLFLOW_RUNS_REVIEW.md §8 (the findings H1-H5, T1, T2 and my decisions in §8.6),
  docs/MLFLOW_RUNS.md, and docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4
  (how to work, the checks, the traps, the iCloud notes, my style).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the cold read (on
  3ac23b1), `git status` clean; the notebooks' md5 as the handoff's top status; no
  iCloud-offloaded files (the handoff's §4 check: 0). If anything differs, stop and show me the
  diff. Copy the scratchpad the handoff's top status names into yours (repoint.py: OLD and NEW
  set, each script's S= yours; the guide store mlflow_M7_guide.db and guide.env pointed at
  your copy of mlartifacts_M6), compile the pycache. If that scratchpad is gone, tell me before
  rewriting anything.
  Plan first in plan mode and wait for my go. Then build the seven accepted findings, one
  change, checked once:
  1. T1 and T2 in tests/characterization/test_hyperparameter_tuning_notebook.py (the two tests
     test_a_tuning_run_is_logged_once_then_skipped and
     test_an_evaluation_run_logs_the_composite_and_each_best_runs_files only).
  2. The guide docs/MLFLOW_RUNS.md: H1 (§3's path through the UI), H2 (first_run returns None,
     the recipe rebuilds the run kinds it finds; §8's sentence), H3 (MLflow's terms), H4 (the
     three corrections), H5 (the journal block). Keep it short: the guide must not grow more
     than the findings ask.
  The checks, once (review3/run_review3.sh in the scratchpad is the model): ruff and the format
  on the test file, the test file, the non-slow suite, mypy; the guide's commands and every
  python block as written on the scratch store with guide.env; §9's recipe also on a copy of
  the store without its final run (it must finish and say what it skipped); the two mutations
  of the review's §8.4, each of which must now fail a new test.
  Edit no notebook and no src file; run no notebook on my cache. Never write the repo root's
  mlflow.db or mlartifacts/, nor .mlflow-local/. Tick the findings as built in the review's §8
  and update the handoff's top status. Stop with a file-by-file summary, the checks, the
  notebooks' md5 (unchanged) and the commit message in a copyable code block. I commit myself:
  never commit, no Co-Authored-By line, no "Generated with Claude Code", never
  git checkout/stash/reset/mv.
  ```
- **Then:** the user's PR `feat/mlflow-runs` into `main`. Then, when the user decides: the real
  run on the user's cache (the tuning and best runs' logging on the user's store; E11's test
  evaluation and final run, which no session runs), and the roadmap's §5 (the old stack's
  deletion, `tracking/` with it).
- **The scratchpad:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/c73241c0-b5f9-4b8e-9ec4-2806ad0534cb/scratchpad` (the previous one copied and repointed, the pycache compiled;
  `review3/` is this session's).

**Status (2026-11-15, end of M7; the user commits it and opens the PR):**
- **The state:** branch `feat/mlflow-runs`, on `3e929e9` (the second review). M7 changed:
  - `tests/characterization/test_hyperparameter_tuning_notebook.py`: G3's two tests,
    `log_tuning_run` and `log_evaluation_run` called on a `tmp_path` store;
  - [MLFLOW_RUNS.md](MLFLOW_RUNS.md) (new): the guide;
  - links: `docs/README.md`, [MODULE_REFERENCE.md](MODULE_REFERENCE.md), the root `README.md`;
  - [EXPERIMENT_NOTEBOOK_PLAN.md](EXPERIMENT_NOTEBOOK_PLAN.md): its status, the dated notes on
    E9, E10, D1e–D5, D1–D5 ticked;
  - [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (complete; M7 as built; §5's two rows),
    [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) (its status), this handoff.
- **The notebooks' md5 (unchanged):** `03_hyperparameter_tuning.py`
  `7c7ab7ad53773ad757f64e55590896ec`; `02_objective_eda.py`
  `a98d4dc4578cb884ca31b9d4dde3d992`; `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The checks** (the plan's M7 has the details), all passed in one run: the test file 36, the
  non-slow suite 1423, mypy clean, ruff and the format clean; the guide's commands on a copy of
  M6's store (the rebuild recipe exact for all three run kinds); the mutation caught by the new
  tuning test. No Check B, C or D (no notebook changed).
- **The user's choices in M7 (do not re-ask):** a run's leftover `_last_active_run_id` (MLflow's
  thread-local) accepted, the tests assert no active run and no URI left set; D1–D5 ticked.
- **In the scratchpad below** (the previous one copied and repointed, the pycache compiled):
  `checks/run_M7.sh` and `run_M7.log`; `guide.env`, `guide_blocks/` (the guide's two python
  blocks and their logs); `mlflow_M7_guide.db` (M6's store, its artifact paths pointed at this
  scratchpad's `mlartifacts_M6`); `mut_m7/`.
- **Next, before the PR (the user's request, 2026-11-15): a cold read by Fable 5.2,**
  read-only: is the guide clear to a reader new to MLflow, are the two new tests readable,
  and decision 4 (no logged model) explained against common practice. Its findings go to
  [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) §8. Switch the model to Fable 5.2 after
  committing M7, then paste:

  ```text
  Read docs/MLFLOW_RUNS.md first and cold, as its reader would: someone who runs the tuning
  notebook and is new to MLflow. Note where you get lost, what a term assumes, what a step leaves
  out. Then read docs/MLFLOW_RUNS_PLAN.md (the status, §1's decisions 1-17, M7 as built, §5),
  docs/MLFLOW_RUNS_REVIEW.md (both reviews and my decisions), and
  docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work, the checks, the
  traps, the iCloud notes, my style).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of this prompt (on
  d59fa47, M7),
  `git status` clean; the notebooks' md5 as the handoff's top status; no iCloud-offloaded files
  (the handoff's §4 check: 0). If anything differs, stop and show me the diff. Copy the scratchpad
  the handoff's top status names into yours (repoint.py: each script's S= set to yours), compile
  the pycache. If that scratchpad is gone, tell me before rewriting anything.
  Then a read-only review, planned first in plan mode; wait for my go. Three questions:
  1. The guide: can a reader new to MLflow understand the whole flow from it (what each button
     logs, where to look in the UI, how the runs are compared, how a model is rebuilt)? Is
     anything wrong against the notebook's code, missing, or longer than it needs to be? You may
     run its commands on the scratchpad's mlflow_M7_guide.db with guide.env (as
     checks/run_M7.sh does) and open mlflow ui on it, run from the scratchpad; screenshots welcome.
  2. The two new tests in tests/characterization/test_hyperparameter_tuning_notebook.py
     (test_a_tuning_run_is_logged_once_then_skipped,
     test_an_evaluation_run_logs_the_composite_and_each_best_runs_files): readable, asserting
     what matters, nothing redundant?
  3. Two decisions, explained to me (new to MLflow) against common practice, each with whether
     it is right for this project now. Do not reopen either without concrete evidence, marked
     as such.
     - Decision 4, no logged model: what logging a model (log_model, the Model Registry,
       serving) would give and what the rebuild from best_params gives, for tuning runs and
       for a final model; the old stack's no-pickle pyfunc
       (src/age_group_prediction/tracking/pyfunc_model.py).
     - Decision 1, no nested runs: a study's trials as trials.csv in its run, against a child
       run per trial under the study's run (MLflow's own Optuna examples do that): what each
       gives in the UI (comparing trials, charts), the cost (24 x n_trials runs, the skip
       rule), and what the logged journal already allows.
  Keep it short: a real finding beats a long list; say plainly what is clear enough. Write the
  findings as §8 of docs/MLFLOW_RUNS_REVIEW.md (each: location, evidence, the change, the effort,
  your recommendation), ask me about each with the interactive question tool (the options, the
  evidence, your recommendation first), and record my decisions there and in the handoff's top
  status. Edit no notebook, no test, no src file and no other doc; run no notebook on my cache.
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Stop with a
  summary, the notebooks' md5 (unchanged) and the commit message in a copyable code block. I
  commit myself: never commit, no Co-Authored-By line, no "Generated with Claude Code", never
  git checkout/stash/reset/mv.
  ```
- **Then:** the user's PR `feat/mlflow-runs` into `main`. Then, when the user decides: the real
  run on the user's cache (the tuning and best runs' logging on the user's store; E11's test
  evaluation and final run, which no session runs), and the roadmap's §5 (the old stack's
  deletion, `tracking/` with it).
- **The scratchpad:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/80e130dc-d36d-49a1-9d11-3f70ba7e51f9/scratchpad`.

**Status (2026-11-15, after the second review; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `42a1d1b` (the handoff after M6). The review
  changed three docs only: [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) (§7),
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (the status, M7's heading), this handoff.
- **The notebooks' md5 (unchanged):** `03_hyperparameter_tuning.py`
  `7c7ab7ad53773ad757f64e55590896ec`; `02_objective_eda.py`
  `a98d4dc4578cb884ca31b9d4dde3d992`; `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **The review** (Fable 5.2, read-only, on M6's store): the flow is correct, complete and
  simple enough. A model of every run kind was rebuilt from the store alone and reproduced its
  logged scores exactly. Three findings, decided (do not re-ask):
  - G1 (the guide): an evaluation run's `family` and `use_exposure` are read from
    `components/<model>.json`;
  - G2 (the guide): the columns to add in the UI's runs list; the run names stay;
  - G3 (two tests): `log_tuning_run` and `log_evaluation_run` called on a `tmp_path` store.
- **In the scratchpad below** (the previous one copied, its scripts repointed, the pycache
  compiled), new in `review2/`: `inspect_store.py` and its log; `rebuild_from_store.py` and its
  log (the recipe, run); `shots/` (six screenshots of the UI).
- **Next: one Opus 5.5 session, M7** (switch the model to Opus 5.5 after you commit the review).
  It builds G3's tests first, then the guide. No notebook is edited, so Check B, C and D are not
  rerun.

  ```text
  Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions and choices 1-17; §3;
  §4's M7 with its heading, and M1-M6 as built; §5), docs/MLFLOW_RUNS_REVIEW.md (both
  reviews and my decisions; §7 is the second), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the
  status at the top and §4 (how to work, git and the editor, the checks, the traps, the iCloud
  notes, the user's style).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the second review,
  `git status` clean; the notebooks' md5 as the handoff's top status; no iCloud-offloaded
  files (the handoff's §4 check: 0). If anything differs, stop and show me the diff. Copy the
  scratchpad the handoff's top status names into yours (repoint.py: each script's S= set to
  yours), compile the pycache. If that scratchpad is gone, tell me before rewriting anything.
  Then do M7 as its heading in the plan says, as one change: first G3's two tests (the two
  logging functions called from notebook_defs on a tmp_path store) with their mutation, then
  the guide docs/MLFLOW_RUNS.md (how to run the notebook and the MLflow UI on a scratch store,
  what each of the three run kinds holds, the skip rule and the final run's guard, the store's
  refusals, the rebuild recipe per run kind (G1), comparing the 24 runs in the UI (G2), the
  second review's §7.5 list, M0's UI notes); the links from docs/README.md,
  MODULE_REFERENCE.md and the root README.md; the dated note in EXPERIMENT_NOTEBOOK_PLAN.md;
  §5's two corrected rows; the plan's status "complete". Plan it first in plan mode (re-verify
  the facts and line numbers read-only, list the exact edits), wait for my go, implement it.
  Edit no notebook and no src file. Keep it simple, informative names, no private helpers.
  Run every check once: ruff and the format on the test file, the touched test file, the
  non-slow suite and mypy; the guide's commands as written on a scratch store (the rebuild
  recipe on the scratchpad's mlflow_M6.db, with review2/rebuild_from_store.py as the model);
  the mutation on a copy. Every check exports the four MLflow variables to the scratchpad. If
  a test call leaves an MLflow global set, or a step needs a choice the plan and the reviews
  do not make, stop and ask me with the interactive question tool (the options, the evidence,
  your recommendation first).
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
  test evaluation or "Log the final run" on my cache (E11). Stop with a file-by-file summary,
  the checks, the notebooks' md5 (unchanged), the commit message and the PR description
  (feat/mlflow-runs into main) in copyable code blocks; tick M7 and update the status lines
  in the plan and at the top of the handoff. I commit and open the PR myself: never commit,
  no Co-Authored-By line, no "Generated with Claude Code" in PR text, never git
  checkout/stash/reset/mv.
  ```
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/b8845946-63a4-4782-865e-9cde83c05ffe/scratchpad`.

**Status (2026-11-15, end of M6: the review's findings and the final run; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `3e08860` (the review). M6 changed:
  - `notebooks/03_hyperparameter_tuning.py`:
    - the MLflow cell refuses an existing experiment whose artifact location is not the
      variable's (F1), and returns `code_tags` (F6);
    - the records keep `study_seed` (F7 b); `shared_params` gains `prediction_floor` (F5 b);
    - `log_tuning_run`: `json` objects in the search space (F8), no `feature_transformer.*`
      (F9), `dataset_inputs`;
    - `log_evaluation_run` in its own cell (F4, F5 a), called by M4's cell (whose key gains the
      objective and the selection, F2) and by the final run's cell;
    - the validation-against-test cell returns `val_against_test_df` (F3);
    - the two new final run cells;
  - `tests/characterization/test_hyperparameter_tuning_notebook.py` (2 new tests, 3 adjusted);
  - [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M6 ticked and as built; §5's rows; M7's steps
    with the rebuild recipe and F1's refusal; the status);
  - [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md) (its status);
  - this handoff.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `7c7ab7ad53773ad757f64e55590896ec`
  (new); `02_objective_eda.py` `a98d4dc4578cb884ca31b9d4dde3d992`, `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **The checks** (the plan's M6 has the numbers): all passed in one run; Check D covers the 26
  runs; the mutation (Check D only, on a copy of the store) caught.
- **The next change's scripts and references** (in the scratchpad below):
  - the runner `checks/run_M6.sh`; the mutation `checks/run_mutant_M6.sh`;
  - Check B `checks/check_b_m6_tuning.py`; Check C `checks/check_c_m6_tuning.py`; Check D
    `checks/check_d_mlflow.py` (M5's kept as `check_d_mlflow_m5.py`);
  - the references `check_c_m6_tuning.pkl`, `check_c_m6_eda.pkl` (with its figures' JSON),
    `figures_m6_tuning.json`, `figures_m6_eda.json`;
  - the store `mlflow_M6.db` with `mlartifacts_M6`: a 3-trial copy's 26 runs, for the guide's
    commands. The mutant's extra final run is in `mlflow_mut_M6.db`, its artifacts in
    `mlartifacts_M6`.
- **Next: two sessions, in this order** (the user's request, 2026-11-15): a second Fable 5.2
  review of the whole flow, now that all three run kinds exist, before the final documentation;
  then one Opus 5.5 session that builds the accepted findings (if any) and M7, with one check
  run. M6 is committed as `486891a`. Commit this handoff update first: session 1's prompt
  assumes HEAD is that commit.
  1. **Session 1, Fable 5.2** (switch the model to Fable 5.2 before pasting):
     - It plans in plan mode.
     - It reviews read-only: on the code and on M6's scratch store (26 runs).
     - It puts each finding to the user, and records the decisions in
       `docs/MLFLOW_RUNS_REVIEW.md` §7.
     - It edits no notebook, test or `src` file.

     ```text
     Read docs/MLFLOW_RUNS_PLAN.md in full (§1's decisions and the user's choices 1-17, §4 M0-M6
     as built and M7 as designed, §5 the inventory), docs/MLFLOW_RUNS_REVIEW.md (the first review
     before M6, its ten findings and the user's decisions, all built in M6), then
     docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work, the checks,
     the traps, the iCloud notes, the user's style).
     Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the handoff after M6
     (on 486891a, M6),
     `git status` clean; 03's md5 7c7ab7ad53773ad757f64e55590896ec, 02's
     a98d4dc4578cb884ca31b9d4dde3d992; no iCloud-offloaded files. If anything differs, stop and
     show me the diff. Copy the scratchpad the handoff's top status names into yours
     (repoint.py: each script's S= set to yours), compile the pycache. If that scratchpad is
     gone, tell me before rewriting anything.
     Then do a second review of the whole MLflow flow, read-only, before the final docs (M7):
     plan it first in plan mode, wait for my go. Scope: every MLflow cell of
     notebooks/03_hyperparameter_tuning.py (the MLflow cell, the shared inputs, log_tuning_run
     and its button and cell, build_dataset_figures, log_evaluation_run, the best runs' and the
     final run's buttons and cells, the M5 figure functions they call), the MLflow tests in
     tests/characterization/test_hyperparameter_tuning_notebook.py, and M6's scratch store
     (mlflow_M6.db with mlartifacts_M6 in the scratchpad: a 3-trial copy's 24 tuning runs, the
     best runs' run and the final run), read with MlflowClient only. You may open `mlflow ui` on
     that store, run from the scratchpad with --artifacts-destination in it, and screenshot it.
     Judge it against MLflow's best practices (what is a parameter, a metric, a tag, an artifact,
     a dataset input; run names and keys; what a reader of the UI needs to compare runs and
     rebuild a model) and against simplicity: what can be removed or made simpler now that the
     three run kinds exist, what is repeated, what nothing reads; then completeness against §5,
     and what M7's guide must say. Keep it short: a real finding beats a long list; say plainly
     when the code is simple enough. Do not reopen my decisions (1-17, the first review's)
     without concrete evidence, marked as such.
     Write the findings as §7 of docs/MLFLOW_RUNS_REVIEW.md (each: location, evidence, the
     change, the effort, the decision it touches, your recommendation), then ask me about each
     with the interactive question tool (the options, the evidence, your recommendation first),
     and record my decisions there, in the plan's M7 heading (what M7's session builds first)
     and in the handoff's top status. Edit no notebook, no test and no src file; run no
     notebook on my cache. Never write the repo root's mlflow.db or mlartifacts/, nor
     .mlflow-local/. Stop with a summary and the commit message in a copyable code block. I
     commit myself: never commit, no Co-Authored-By line, never git
     checkout/stash/reset/mv.
     ```
  2. **Session 2, Opus 5.5** (switch the model back to Opus 5.5 after you commit session 1's
     review):
     - It builds the accepted findings of the second review, if any, then M7 (the guide, the
       links, the plan's close).
     - One check run covers both.
     - It drafts the PR text at the stop.

     ```text
     Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions and choices 1-17; §3;
     §4's M7 with its heading, and M1-M6 as built; §5), docs/MLFLOW_RUNS_REVIEW.md (both
     reviews and my decisions), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the
     top and §4 (how to work, git and the editor, the checks, the traps, the iCloud notes, the
     user's style).
     Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the second review,
     `git status` clean; the notebooks' md5 as the handoff's top status; no iCloud-offloaded
     files. If anything differs, stop and show me the diff. Copy the scratchpad the handoff's
     top status names into yours (repoint.py: each script's S= set to yours), compile the
     pycache. If that scratchpad is gone, tell me before rewriting anything.
     Then do, as one change: the second review's accepted findings (if any), then M7 (the guide
     docs/MLFLOW_RUNS.md: how to run the notebook and the MLflow UI on a scratch store, what
     each of the three run kinds holds, the skip rule and the final run's guard, the store's
     refusals, the rebuild recipe, M0's UI notes; the links from docs/README.md,
     MODULE_REFERENCE.md and the root README.md; the dated note in EXPERIMENT_NOTEBOOK_PLAN.md;
     the plan's status "complete"). Plan it first in plan mode (re-verify the facts and line
     numbers read-only, list the exact edits), wait for my go, implement it. Keep it simple,
     informative names, best practices, no private helpers; a notebook function reads no
     notebook global. Run every check once: the cheap static checks and the touched tests
     first, then the runner (checks/run_M6.sh as the model, its Check D extended to the
     accepted findings), the guide's commands as written on a scratch store, and a mutation
     that reruns only what it needs. Every check exports the four MLflow variables to the
     scratchpad. If a step needs a choice the plan and the reviews do not make, stop and ask
     me with the interactive question tool (the options, the evidence, your recommendation
     first).
     Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
     test evaluation or "Log the final run" on my cache (E11). My marimo session may be open:
     tell me before editing the notebook and remind me to reload it after; edit the notebook
     with the Edit tool. Stop with a file-by-file summary, the checks, the notebooks' md5, the
     commit message and the PR description (feat/mlflow-runs into main) in copyable code
     blocks; tick M7 and update the status lines in the plan and at the top of the handoff. I
     commit and open the PR myself: never commit, no Co-Authored-By line, no "Generated with
     Claude Code" in PR text, never git checkout/stash/reset/mv.
     ```

     If session 1 accepts no code change, session 2 is M7 alone, as written.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/ca74efc7-1e4b-4d55-ab40-01c82355adba/scratchpad`.

**Status (2026-11-15, after M5 (`94a47c3`): the MLflow logging reviewed before M6; the user commits it):**
- **The review:** Fable 5.2, read-only, on HEAD `94a47c3` and M5's scratch store. It is
  [MLFLOW_RUNS_REVIEW.md](MLFLOW_RUNS_REVIEW.md): ten findings, every recommendation accepted
  by the user. They are:
  - three bugs: F1 the store guard on an existing experiment, F2 the best runs' stale key, F3
    M6's missing return;
  - one function for the two evaluation runs (F4) and `code_tags` (F6);
  - the rebuild gap (F5: `best_params` per best run, `prediction_floor`, the guide's recipe);
  - minor: F7 (b), F8, F9, F10 (a) and (c).

  They change M6: the plan's M6 heading lists them. Nothing executable changed in this step: no
  check run; the notebooks' md5 unchanged (`03` `8d9713dbcd875948a732cbdf124afc55`, `02`
  `a98d4dc4578cb884ca31b9d4dde3d992`); the repo's store unchanged.
- **Next: M6 with the review, an Opus 5.5 session.** The M5 status's prompt below holds, with
  two changes:
  - HEAD is the user's commit of this review (on `94a47c3`);
  - the prompt also reads `docs/MLFLOW_RUNS_REVIEW.md` and builds its accepted findings first,
    in the same change and the same single check run.

**Status (2026-11-15, end of M5, the count figures and the shares bars as functions; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `fba91f9` (M4). M5 changed
  `notebooks/03_hyperparameter_tuning.py`:
  - a cell before the count figures' cell, with `counts_histogram_figure` and
    `counts_scatter_figure`;
  - a cell before the shares cell, with `selection_shares_bars_figure`;
  - both display cells now call them;
  - the loop names `k, v` → `name, value`, and `part` → `field` / `dataset`.

  It also changed `notebooks/02_objective_eda.py` (the same `name, value` in the shared setup),
  `tests/characterization/test_hyperparameter_tuning_notebook.py` (one test; the setup test's
  `dataset_name`), [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M5 ticked and as built; M6's
  calls with the new signatures; the status) and this handoff.
- **The user's two choices at M5** (the plan's M5; do not re-ask):
  - each figure function gets its own cell;
  - the older names are renamed in the same change, so the checks run once. The user asks for
    efficiency: never run the same checks twice.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `8d9713dbcd875948a732cbdf124afc55`,
  `02_objective_eda.py` `a98d4dc4578cb884ca31b9d4dde3d992` (both new); `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **The checks** (the plan's M5 has the numbers): all passed in one run; the 21 + 27 figures
  identical to M4's; the mutation (the dump only) caught.
- **The next change's scripts and references** (in the scratchpad below):
  - the runner `checks/run_M5.sh`;
  - Check B `checks/check_b_m5_tuning.py`; Check C `checks/check_c_m2_tuning.py`; Check D
    `checks/check_d_mlflow.py` (M6 extends it to the final run: 26 runs, one `final=true`);
  - the mutation `checks/run_mutant_M5.sh`;
  - the references `check_c_m5_tuning.pkl`, `check_c_m5_eda.pkl` (with its two figures' JSON),
    `figures_m5_tuning.json`, `figures_m5_eda.json`.
- **Next: M6, an Opus 5.5 session.** The prompt:

  ```text
  Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions, facts, M0's findings, its
  correction at M3 and choices 11-17; §2; §3 how a sub-task is done; §4's M6, and M1-M5 as
  built), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work,
  git and the editor, the checks, the traps, the iCloud notes, the user's style). Then the cells
  M6 names in notebooks/03_hyperparameter_tuning.py (the test evaluation's cells, the test
  explanation, the test tables, M5's figure functions and the shares cell, M4's best runs'
  logging cell as the model).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of M5 (on fba91f9),
  `git status` clean; 03's md5 8d9713dbcd875948a732cbdf124afc55, 02's
  a98d4dc4578cb884ca31b9d4dde3d992; no iCloud-offloaded files. If anything differs, stop and
  show me the diff. Copy the scratchpad the handoff's top status names into yours (repoint.py:
  each script's S= set to yours), compile the pycache. If that scratchpad is gone, tell me
  before rewriting anything.
  Then do sub-task M6 only: plan it first in plan mode (re-verify its facts and line numbers
  read-only, list the exact edits; the tables as CSV at 6 significant digits, a dict column as
  JSON text, choices 15 and 17; informative names), wait for my go, implement it, run the
  checks of the plan's §3 and M6's validation and mutation (Check D extended to the final
  run). Run every check once: cheap static checks first, then one full run; a mutation reruns
  only what it needs. Every check exports the four MLflow variables to the scratchpad, as
  checks/run_M5.sh does. Do not start M7.
  If a step needs a choice the plan does not make, stop and ask me with the interactive
  question tool (the options, the evidence, your recommendation first).
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
  test evaluation or "Log the final run" on my cache (E11): only on Check C's copy. My marimo
  session may be open: tell me before editing the notebook and remind me to reload it after;
  edit the notebook with the Edit tool. Keep it simple; no private helpers; a notebook function
  reads no notebook global. Stop with a file-by-file summary, the checks, the notebooks' md5
  and the commit message in a copyable code block; tick M6 and update the status lines in the
  plan and at the top of the handoff. I commit myself: never commit, no Co-Authored-By line, no
  "Generated with Claude Code" in PR text, never git checkout/stash/reset/mv.
  ```
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/ca74efc7-1e4b-4d55-ab40-01c82355adba/scratchpad`
  (M4's and M5's scripts, logs and references).

**Status (2026-11-15, end of M4, the best runs' run logged behind a button; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, on `b7e9d62` (the user's commit of the M4 prompt, on
  `7e5bc30`, M3). M4 changed `notebooks/03_hyperparameter_tuning.py` (three cells after
  section 5's beeswarm cell: `build_dataset_figures`, the button "Log the best runs", the logging
  cell; the paired-difference cell returns `best_difference_df, best_difference_replicates`, the
  importance table's cell `(importance_df,)`),
  `tests/characterization/test_hyperparameter_tuning_notebook.py` (one test),
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M4 ticked and as built; M6's tables as CSV; the
  status) and this handoff.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `051cfb32b338c8e94b3bac3581b652ce`
  (new); `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **The run M4 logs** (`stage=best_runs`, run name "best runs", key
  `<studies dir>/best_runs`): the 22 shared parameters; 108 composite metrics
  (`val/<model>/<metric>/<statistic>`, `val/difference/<metric>/<statistic>`); 7 tables
  `tables/<name>.csv` at 6 significant digits, the runs tables' two dict columns JSON text
  (choice 17); 18 figures `figures/val_*.html`; `components/<model>.json` ×2; the two datasets.
  A second click shows "The best runs' run is logged: skipped."; it runs only after "Inspect the
  best runs" (it reads the inspection's results).
- **The checks** (the plan's M4 has the numbers): all passed; Check D extended to the best runs'
  run (each figure's HTML compared to the check's own, the div uuid masked); the mutation caught.
- **The next change's scripts and references** (in the scratchpad below): the runner
  `checks/run_M4.sh` (Check C's click logs 25 runs to `$S/mlflow_M4.db`; Check D after it on the
  same copy and store; the figure dump in its own store); Check B `checks/check_b_m4_tuning.py`;
  Check C `checks/check_c_m2_tuning.py` (unchanged); Check D `checks/check_d_mlflow.py` (M3's
  version kept as `check_d_mlflow_m3.py`); `make_copy_tuning.py` (its best runs' check now
  asserts that cell's return); the mutation `checks/run_mutant_M4.sh`; the references
  `check_c_m4_tuning.pkl`, `check_c_m4_eda.pkl` with `check_c_m4_eda_figures.json` and
  `check_c_m4_eda_metric_figures.json`, `figures_m4_tuning.json`, `figures_m4_eda.json`.
- **Next: M5, an Opus 5.5 session.** The prompt:

  ```text
  Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions, facts, M0's findings, its
  correction at M3 and choices 11-17; §2; §3 how a sub-task is done; §4's M5, and M1-M4 as
  built), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work,
  git and the editor, the checks, the traps, the iCloud notes, the user's style). Then the cells
  M5 names in notebooks/03_hyperparameter_tuning.py (section 6's count figures' cell, the
  histogram and the scatter, and the shares bars' cell, with the menus they read).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of M4 (on b7e9d62),
  `git status` clean; 03's md5 051cfb32b338c8e94b3bac3581b652ce, 02's
  1f9bbe7601794c7d646a67ce2588d536; no iCloud-offloaded files. If anything differs, stop and
  show me the diff. Copy the scratchpad the handoff's top status names into yours (repoint.py:
  each script's S= set to yours), compile the pycache. If that scratchpad is gone, tell me
  before rewriting anything.
  Then do sub-task M5 only: plan it first in plan mode (re-verify its facts and line numbers
  read-only, list the exact edits: each figure's body moved into a function in its cell, taking
  its data, the labels and the palette and reading no global; the exported names unchanged),
  wait for my go, implement it, run the checks of the plan's §3 and M5's validation (Check C
  equal with nothing excepted; 03's 21 figures' JSON identical to M4's run,
  figures_m4_tuning.json; Check D unchanged, 25 runs) and its mutation. Every check exports the
  four MLflow variables to the scratchpad, as checks/run_M4.sh does. Do not start M6.
  If a step needs a choice the plan does not make, stop and ask me with the interactive
  question tool (the options, the evidence, your recommendation first).
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
  test evaluation or "Log the final run" on my cache (E11). My marimo session may be open:
  tell me before editing the notebook and remind me to reload it after; edit the notebook
  with the Edit tool. Keep it simple; no private helpers; a notebook function reads no
  notebook global. Stop with a file-by-file summary, the checks, the notebooks' md5 and the
  commit message in a copyable code block; tick M5 and update the status lines in the plan and
  at the top of the handoff. I commit myself: never commit, no Co-Authored-By line, no
  "Generated with Claude Code" in PR text, never git checkout/stash/reset/mv.
  ```
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/ca74efc7-1e4b-4d55-ab40-01c82355adba/scratchpad`
  (the previous one copied whole, every script's `S=` set to it, plus M4's scripts, logs and
  references).

**Status (2026-11-14, end of M3, the 24 tuning runs logged behind a button; M4 planned):**
- **The state:** branch `feat/mlflow-runs`; M3 committed as `7e5bc30` (on `21960d5`, the M3
  prompt); then the user's commit of this handoff update (choice 17 and the M4 prompt). M3
  changed `notebooks/03_hyperparameter_tuning.py` (four cells after Model 2's tables cell: the
  shared inputs, `log_tuning_run`, the button "Log the tuning runs", the logging cell; the
  imports cell returns `optuna`), `tests/characterization/test_hyperparameter_tuning_notebook.py`
  (one test), [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M3 ticked; §1's correction and the
  user's choices 15, 16; §3; M4's and M6's table notes; §5; the status) and this handoff.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `fa59251c25ea424474111a3f04c7cc3e`
  (new); `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **The user's two choices at M3** (the plan's §1, 15 and 16; do not re-ask): a logged table is
  for reading, its precision chosen: the trials as `trials.csv` at 6 significant digits
  (`log_table` rounds to 10 decimal places and its reader adds 1-ulp noise; M0's "exact"
  read-back was `assert_frame_equal`'s default tolerance); marimo's bare `return` kept (ruff `03`
  16).
- **M4 planned after M3** (in the M3 session, read-only; the plan's M4 holds it): its tables as
  CSV at 6 significant digits (choice 15), the runs tables' dict columns as JSON text (**the
  user's choice 17**: `json.dumps` per cell; checked on M3's pickle, both tables' dicts read
  back equal); the paired-difference cell and the importance table's cell get their returns
  back (`best_difference_df, best_difference_replicates`; `importance_df`), so ruff on `03`
  goes 16 + 1 − 2 = 15; the rest of the plan's M4 matches the code (the figure functions'
  signatures, the inspection's `{model: {cohort: {split: result}}}`, `json` returned by the
  first imports cell). The tests: one more (38 notebook tests, 1418 in the suite).
- **The checks** (the plan's M3 has the numbers): all passed; Check D new; the mutation caught.
- **The next change's scripts and references:** the runner `checks/run_M3.sh` (Check C's click
  logs to `$S/mlflow_M3.db`; Check D after it on the same copy and store; the figure dump in its
  own store); Check B `checks/check_b_m3_tuning.py`; Check C `checks/check_c_m2_tuning.py`
  (unchanged); Check D `checks/check_d_mlflow.py` (M4 extends it to the best runs' run); the
  mutation `checks/run_mutant_M3.sh`; the references `check_c_m3_tuning.pkl`,
  `check_c_m3_eda.pkl` with `check_c_m3_eda_figures.json` and
  `check_c_m3_eda_metric_figures.json`, `figures_m3_tuning.json`, `figures_m3_eda.json`.
- **Next: M4, an Opus 5.5 session.** The prompt:

  ```text
  Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions, facts, M0's findings, its
  correction at M3 and choices 11-17; §2; §3 how a sub-task is done; §4's M4, and M1-M3 as
  built), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work,
  git and the editor, the checks, the traps, the iCloud notes, the user's style). Then the cells
  M4 names in notebooks/03_hyperparameter_tuning.py (M3's four cells after Model 2's tables
  cell, the best runs' cells, the paired-difference cell, the inspection cell, the importance
  table's cell, the beeswarm cell of section 5).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the handoff's M4 prompt
  (on 7e5bc30, M3), `git status` clean; 03's md5 fa59251c25ea424474111a3f04c7cc3e, 02's
  1f9bbe7601794c7d646a67ce2588d536; no iCloud-offloaded files. If anything differs, stop and
  show me the diff. Copy the scratchpad the handoff's top status names into yours (repoint.py:
  each script's S= set to yours), compile the pycache. If that scratchpad is gone, tell me
  before rewriting anything.
  Then do sub-task M4 only: plan it first in plan mode (re-verify its facts and line numbers
  read-only, list the exact edits; the tables as CSV at 6 significant digits with the dict
  columns as JSON text, choices 15 and 17; the two returns to restore; ruff on 03 at 15), wait
  for my go, implement it, run the checks of the plan's §3 and M4's validation and mutation
  (Check D extended to the best runs' run). Every check exports the four MLflow variables to
  the scratchpad, as checks/run_M3.sh does. Do not start M5.
  If a step needs a choice the plan does not make, stop and ask me with the interactive
  question tool (the options, the evidence, your recommendation first).
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
  test evaluation or "Log the final run" on my cache (E11). My marimo session may be open:
  tell me before editing the notebook and remind me to reload it after; edit the notebook
  with the Edit tool. Keep it simple; no private helpers; a notebook function reads no
  notebook global. Stop with a file-by-file summary, the checks, the notebooks' md5 and the
  commit message in a copyable code block; tick M4 and update the status lines in the plan and
  at the top of the handoff. I commit myself: never commit, no Co-Authored-By line, no
  "Generated with Claude Code" in PR text, never git checkout/stash/reset/mv.
  ```
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/777d3f6f-df18-4452-bdca-ff13a1d24d0d/scratchpad`
  (the previous one copied whole, every script's `S=` set to it, plus M3's scripts, logs and
  references).

**Status (2026-11-14, end of M2, a run record keeps its study; the user commits it):**
- **The state:** branch `feat/mlflow-runs`; M2 committed as `dabc406` (on `2451c8a`, M1); then
  the user's commit of this handoff update (the M3 prompt below).
  M2 changed `notebooks/03_hyperparameter_tuning.py` (each tune cell's record gains
  `"study": _study`; its comment), [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M2 ticked, the
  status) and this handoff.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `74b39c08ded5cafbbbb68016d7f87649`
  (new); `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **The checks:** all passed (the plan's M2 has the numbers); the mutation caught.
- **The next change's scripts and references:** the runner `checks/run_M2.sh` (the four MLflow
  variables exported); Check C `checks/check_c_m2_tuning.py` (its `KEYS1`/`KEYS2` hold `study`;
  `record()` drops it); Check B `checks/check_b_m1_tuning.py`; the references
  `check_c_m2_tuning.pkl`, `check_c_m2_eda.pkl` with `check_c_m2_eda_figures.json` and
  `check_c_m2_eda_metric_figures.json`, `figures_m2_tuning.json`, `figures_m2_eda.json`.
- **Next: M3, an Opus 5.5 session:** the first logging; Check D is new there. M2 is committed
  as `dabc406`; this prompt was added after it (the user commits this handoff update). The
  prompt (the plan's §7 second prompt, with what M1 and M2 taught):

  ```text
  Read docs/MLFLOW_RUNS_PLAN.md in full (the status; §1's decisions, facts, M0's findings and
  choices 11-14; §2; §3 how a sub-task is done; §4's M3, and M1 and M2 as built), then
  docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top and §4 (how to work, git and the
  editor, the checks, the traps, the iCloud notes, the user's style). Then the cells M3 names
  in notebooks/03_hyperparameter_tuning.py (the MLflow cell after the data cell, the two tune
  cells and their records with "study", Model 2's tables cell).
  Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the handoff's M3
  prompt (on dabc406, M2), `git status` clean; 03's md5 74b39c08ded5cafbbbb68016d7f87649, 02's
  1f9bbe7601794c7d646a67ce2588d536; no iCloud-offloaded files. If anything differs, stop and
  show me the diff. Copy the scratchpad the handoff's top status names into yours (repoint.py:
  each script's S= set to yours), compile the pycache. If that scratchpad is gone, tell me
  before rewriting anything.
  Then do sub-task M3 only, exactly as the plan describes: plan it first in plan mode
  (re-verify its facts and line numbers read-only, list the exact edits), wait for my go,
  implement it, run the checks of the plan's §3 and M3's validation and mutation. Check D
  (checks/check_d_mlflow.py) is new: model it on probes/probe_m0.py's read-back block. The
  notebook sets no MLflow global (M1's choice), so every check exports the four MLflow
  variables to the scratchpad, as checks/run_M2.sh does. Do not start M4.
  If a step needs a choice the plan does not make, stop and ask me with the interactive
  question tool (the options, the evidence, your recommendation first).
  Never write the repo root's mlflow.db or mlartifacts/, nor .mlflow-local/. Don't run the
  test evaluation or "Log the final run" on my cache (E11). My marimo session may be open:
  tell me before editing the notebook and remind me to reload it after; edit the notebook
  with the Edit tool. Keep it simple; no private helpers; a notebook function reads no
  notebook global. Stop with a file-by-file summary, the checks, the notebooks' md5 and the
  commit message in a copyable code block; tick M3 and update the status lines in the plan and
  at the top of the handoff. I commit myself: never commit, no Co-Authored-By line, no
  "Generated with Claude Code" in PR text, never git checkout/stash/reset/mv.
  ```
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/41d4cdb4-9818-43cb-bab7-d9e33511d815/scratchpad`.

**Status (2026-11-14, end of M1, the MLflow cell; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, HEAD the user's commit of M1, on `8e1ea98` (M0).
  M1 changed `notebooks/03_hyperparameter_tuning.py`, `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `.env.example`, [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (M1 ticked, its text as built, the
  status) and this handoff.
- **The notebooks' md5:** `03_hyperparameter_tuning.py` `659e410dc1b64a68501f4f3e331875a3`
  (new); `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `01_eda.py`
  `4bc1ba3a52dc2ad55d0097a707bd1ccc` (unchanged).
- **What M1 added:** the MLflow cell after the data cell (the six refusals, the two warning
  filters, the experiment created with its artifact location, `git_tags`; it returns
  `git_tags, mlflow`); the data cell returns `config_params`, the settings cell
  `EXPERIMENT_SETTINGS`. **The user's choice at M1: no MLflow global** (no `set_tracking_uri`,
  no `set_experiment`): MLflow reads the two variables at every call. The plan's M1 has the
  reason (the in-process test fixture; the old `tracking/` tests in the same session).
- **Every check now needs the four MLflow variables** (the notebook refuses to run without
  them): `checks/run_M1.sh` exports them to `$S/mlflow_M1.db` and `$S/mlartifacts_M1`;
  `probes/run_dump_m1.sh` is the figure dump without its inline URI; `checks/check_b_m1_tuning.py`
  is Check B with M1's assertions. **The next change's references:** `check_c_m1_tuning.pkl`,
  `check_c_m1_eda.pkl` with `check_c_m1_eda_figures.json` and `check_c_m1_eda_metric_figures.json`;
  `figures_m1_tuning.json`, `figures_m1_eda.json` (all equal to S5.3's).
- **The checks** (the plan's M1 has the numbers): all passed; the mutation caught.
- **Next: M2, an Opus 5.5 session** (the plan's §7, the second prompt with `M2`).
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/41d4cdb4-9818-43cb-bab7-d9e33511d815/scratchpad`
  (as M0's status below describes it, plus M1's scripts, logs and references).

**Status (2026-11-14, end of M0, the probe; the user commits it):**
- **The state:** branch `feat/mlflow-runs`, HEAD the user's commit of M0, on `37c3889` (the
  plan); `git status` clean after it. M0 changed only
  [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) (§1's findings and choices, §3's Check D notes,
  M0 ticked, M1–M6's exact calls, §5, §6) and this handoff (the title, this status); no
  notebook, `src`, test or check. The repo's `mlflow.db` and `mlartifacts/` were listed before
  and after (equal); no `.mlflow-local/` was made.
- **The notebooks' md5 (unchanged):** `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`,
  `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `03_hyperparameter_tuning.py`
  `1117fc7f89b031bb3d11d33c83e700ef`.
- **What M0 found** (the plan's §1, "Confirmed by M0"): pandas 3 makes two MLflow calls warn
  (`log_table` on a `str` column: a `Pandas4Warning` that fails every table under `-W error`;
  `log_input` on an int column: a `UserWarning` MLflow swallows, so the schema is silently
  dropped under `-W error`), and MLflow's own dataset digest warns too; the raw trials frame
  reads back as text; everything else read back equal; 24 runs log in 1 s.
- **The user's four choices** (the plan's §1, 11–14; do not re-ask): the converted trials
  table; two narrow warning filters in the MLflow cell; the datasets' digest the rows'
  SHA-256; the tags `git_commit` and `git_dirty` from `git` in `project_root / "src"`.
- **Next: M1, an Opus 5.5 session** (the plan's §7, the second prompt with `M1`). M1–M6 hold
  the calls as run; an Opus session that meets a choice they do not make stops and asks for
  a Fable session.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/41d4cdb4-9818-43cb-bab7-d9e33511d815/scratchpad`:
  the previous one copied whole, every script's `S=` set to it (`repoint.py`: 95 files),
  `pycache/` compiled. New in it: `probes/probe_m0.py` (the probe; Check D's model: its
  read-back block and `compare_table`), `probes/run_probe_m0.sh` (the runner: the copy, the
  store `m0/store/mlflow_m0.db`, the artifacts `m0/mlartifacts`), `probes/probe_m0_first.py`
  (the version before the choices), `probes/cdp_shot.py` (screenshots of the MLflow UI through
  Chrome's DevTools protocol: headless `--screenshot` captures the UI's figure viewer before
  it renders), `listing_m0.sh` with `listing_before_m0.txt` / `listing_after_m0.txt`,
  `run_probe_m0.log`, and `m0_shots/` (the UI's screenshots and the first run's log). The
  references and the runner for M1 are unchanged: `check_c_s5_3_*`, `run_S5_3.sh`.
- **To look at the UI on M0's store:** from `$S/m0`, `mlflow ui --backend-store-uri
  sqlite:///$S/m0/store/mlflow_m0.db --artifacts-destination $S/m0/ui_artifacts --host
  127.0.0.1 --port 5055` (never from the repo root).

**Status (2026-11-14, end of the planning session: the MLflow plan written and decided; nothing implemented):**
- **The state:** branch `feat/mlflow-runs`, HEAD the user's commit of this update, on `1a7a66a`;
  `git status` clean. This session wrote [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md) and changed
  this handoff (the title, this status, §6's status); no code, notebook, test or check, and no
  probe was run.
- **The notebooks' md5 (unchanged):** `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`,
  `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`, `03_hyperparameter_tuning.py`
  `1117fc7f89b031bb3d11d33c83e700ef`.
- **The plan:** 26 runs in one experiment (24 tuning runs with the trials as a table, one best
  runs' run, one final run), written by three buttons in `03`, from notebook cells only. The
  user's ten decisions are in the plan's §1 (do not re-ask): a run that exists is skipped; the
  model is its declaration as JSON, no pickle; no `src` module; no read-back cell; the EDA logs
  nothing; the final run refused when one exists; the old `tracking/` untouched; a fixed set of
  figures, no waterfalls.
- **Next: M0, the probe, a Fable session** (the plan's §7, the first prompt). Then M1–M7, one
  Opus 5.5 session each (the plan's §7, the second prompt). An Opus session that meets a choice
  the plan does not make stops and asks for a Fable session.
- **Found while planning (the plan's §1 has the list):** MLflow's default tracking URI is
  `sqlite:///mlflow.db`, the canonical store when run from the repo root, so an unset URI is
  refused too; `log_table` appends to an existing file; a dataset's digest holds at most 36
  characters; a run record keeps no study or study name (M2); `pyproject.toml` has no MLflow
  warning filter (§7.6's "6 deselected warnings" is not there); `.env.example` names the
  deleted `notebooks/02_experiments.py` (M1 fixes it).
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/b0674d2b-cc80-4b81-888b-d8d9c03849c5/scratchpad`:
  the previous one copied whole, every script's `S=` set to it (`repoint.py`: 95 files),
  `pycache/` compiled. The references and the runner are as the status below names them
  (`check_c_s5_3_*`, `run_S5_3.sh`).
- **A question during the work** goes through the interactive question tool, with the options
  and the recommendation.

**Status (2026-11-14, end of session: S5.3 committed as `10570a8`; the simplification review is complete; the next session plans the MLflow part):**
- **The state:** branch `feat/mlflow-runs`, HEAD the user's commit of this update, on `10570a8`
  (S5.3); `git status` clean. This update changed only this handoff (the top status, §6's
  status and prompt, the new §7); no code, notebook or check.
- **The notebooks' md5:** `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`, `02_objective_eda.py`
  `1f9bbe7601794c7d646a67ce2588d536`, `03_hyperparameter_tuning.py`
  `1117fc7f89b031bb3d11d33c83e700ef`.
- **Next:** the MLflow plan, by Fable in plan mode: **§7 is its brief, §6 holds the prompt.**
  The plan is a new `docs/MLFLOW_RUNS_PLAN.md`; its sub-tasks are implemented by Opus 5.5
  unless one needs a design choice made from a probe (the user, 2026-11-14).
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/fe433a52-12f5-4642-94a4-b6aa46f6e1ea/scratchpad`:
  `checks/`, `probes/`, `viewer/`, `new_cells_*`, `s5_0/`–`s5_3/`, the logs, every pickle and
  JSON (each script's `S=` set to it; compile `pycache/` first). **The next change's
  references:** `check_c_s5_3_tuning.pkl`, `check_c_s5_3_eda.pkl` with
  `check_c_s5_3_eda_figures.json` and `check_c_s5_3_eda_metric_figures.json`;
  `figures_s5_3_tuning.json` and `figures_s5_3_eda.json` (every figure's JSON). The runner to
  copy is `run_S5_3.sh`, with its EDA figure step set back to the exact `compare_figures.py`;
  the tuning's Check C is `check_c_s5_tuning.py`. The runners already point
  `MLFLOW_TRACKING_URI` at `sqlite:///$S/mlflow.db`.
- **A question during the work** goes through the interactive question tool, with the options
  and the recommendation (the user, 2026-11-14).

**Status (2026-11-14: S5.2 committed as `8c318c7`; S5.3 done and checked, then committed as `10570a8`; the simplification review is complete):**
- **S5.3** (the review plan's S5, ticked, has the details): `02` has its own `PALETTE` and
  `style_figure` cell; its two figure cells use them. **Every check passed** (`run_S5_3.sh`,
  log `run_S5_3.log`): the suite 1412, mypy 28, the notebook tests 32, ruff `03` 15 / `02` 11,
  the format hunks, `marimo check`, Check B on both, Check C on both with every frame equal to
  S5.2's run; `02`'s 27 figures' traces equal and their look as the user approved in S5.0;
  `03`'s 21 figures unchanged; the mutation (`run_mutant_S5_3.sh`) caught.
- **The commit (the user's):**

  ```text
  refactor(notebook): the objective EDA's figures use the palette and the shared style (S5.3)
  ```
  Its files: `notebooks/02_objective_eda.py`, `docs/SIMPLIFICATION_REVIEW_PLAN.md`, this
  handoff.
- **The notebooks' md5:** `02_objective_eda.py` `1f9bbe7601794c7d646a67ce2588d536`,
  `03_hyperparameter_tuning.py` `1117fc7f89b031bb3d11d33c83e700ef` (unchanged).
- **The test part has still not been run on the user's cache** (E11).
- **The figures since S5:** each notebook has one palette cell (`PALETTE`, a dictionary of the
  tokens; `03` also `MODEL_COLORS`) and `style_figure(figure, palette)`; a figure calls it once
  it has its axes, then sets what is its own. A new figure does the same; a notebook function
  takes the palette as an argument.
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/fe433a52-12f5-4642-94a4-b6aa46f6e1ea/scratchpad`:
  `checks/`, `probes/`, `viewer/`, `new_cells_*`, `s5_0/`–`s5_3/` (the pairs pages), the logs,
  every pickle and JSON (each script's `S=` set to it; compile `pycache/` first). **The next
  change's references:** `check_c_s5_3_tuning.pkl`, `check_c_s5_3_eda.pkl` with
  `check_c_s5_3_eda_figures.json` and `check_c_s5_3_eda_metric_figures.json`, and
  `figures_s5_3_tuning.json` / `figures_s5_3_eda.json` (every figure's JSON,
  `probes/run_dump_s5.sh <tag>`, compared with `checks/compare_figures_s5.py` and
  screenshotted with `checks/shots_s5.py`). The runner to copy is `run_S5_3.sh`, with its EDA
  figure step set back to the exact `compare_figures.py` (S5.3 allowed the style's keys once);
  the tuning's Check C is `check_c_s5_tuning.py`.
- **Next:** the MLflow plan (§6, step 2), in plan mode.

**Status (2026-11-14: S5.1 committed as `80f6733`; S5.2 done and checked, then committed as `8c318c7`):**
- **S5.2** (the review plan's S5 has the details): `PALETTE["raises"]`, `PALETTE["lowers"]` and
  `MODEL_COLORS` in the palette cell; the waterfall, the two count figures and the shares bars
  read them and call `style_figure`. **Every check passed** (`run_S5_2.sh`, log
  `run_S5_2.log`): the suite 1412, mypy 28, the notebook tests 32, ruff `03` 15 / `02` 11, the
  format hunks, `marimo check`, Check B on both, Check C on both equal to S5.1's run with
  nothing excepted; the waterfall and the bars pixel-equal to S5.0's approved screenshots, the
  other 18 of `03`'s figures pixel-identical; the mutation (`run_mutant_S5_2.sh`) caught.
- **The commit (the user's):**

  ```text
  refactor(notebook): the waterfall, the count figures and the shares bars use the palette and the shared style (S5.2)
  ```
  Its files: `notebooks/03_hyperparameter_tuning.py`, `docs/SIMPLIFICATION_REVIEW_PLAN.md`,
  this handoff.
- **The notebooks' md5:** `02_objective_eda.py` `ba6656a2e3eb94de8a1a21a712e05095` (unchanged),
  `03_hyperparameter_tuning.py` `1117fc7f89b031bb3d11d33c83e700ef`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad:** the one the status below names, now also holding `run_S5_2.sh`,
  `run_mutant_S5_2.sh`, `new_cells_s5_2/splice_s5_2.py`, `s5_2/` (the pairs page), the logs,
  and **S5.3's references** `check_c_s5_2_tuning.pkl`, `check_c_s5_2_eda.pkl`,
  `figures_s5_2_tuning.json`, `figures_s5_2_eda.json`.
- **Next:** S5.3 (`02`'s two figure cells: its own palette cell and `style_figure`, D41; the box
  figure without x gridlines; the look changes as S5.0's pairs show, and Check C's EDA figure
  references are regenerated), then S5 is ticked and the MLflow plan follows (§6, step 2).

**Status (2026-11-14: S8 committed as `e9ebf4d`; S5.0 done; S5.1 done and checked, then committed as `80f6733`):**
- **S5.0** (the probe; the review plan's S5 has the numbers): the shared style as a
  `style_figure(figure, palette)` function, not a plotly template (the user left the choice to
  best practice); the waterfall, the shares bars and `02`'s figures take the shared style (the
  user's choice).
- **S5.1:** `PALETTE` and `style_figure` in one new cell; `forest_figure`, `ridge_figure`,
  `permutation_figure`, `beeswarm_figure` take `palette`; `style_cohort_rows` is the forest's
  and the ridge's common ending. **Every check passed** (`run_S5_1.sh`, log `run_S5_1.log`):
  the suite 1412, mypy 28, the notebook tests 32, ruff `03` 15 / `02` 11, the format hunks,
  `marimo check`, Check B on both, Check C on both equal to S8's run with nothing excepted;
  every figure's traces equal and all 21 of `03`'s screenshots pixel-identical to HEAD's; the
  mutation (`run_mutant_S5_1.sh`) caught.
- **The commit (the user's):**

  ```text
  refactor(notebook): the figures' palette and shared style defined once; the four figure functions take the palette (S5.1)
  ```
  Its files: `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/SIMPLIFICATION_REVIEW_PLAN.md`, this handoff.
- **The notebooks' md5:** `02_objective_eda.py` `ba6656a2e3eb94de8a1a21a712e05095` (unchanged),
  `03_hyperparameter_tuning.py` `18cd7adbcb2d2055c751624374e07fd4`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/fe433a52-12f5-4642-94a4-b6aa46f6e1ea/scratchpad`:
  everything the status below lists (the four stale probe scripts are updated), plus
  `probes/dump_figures_s5.py`, `run_dump_s5.sh`, `restyle_s5.py`, `pairs_s5.py`,
  `checks/compare_figures_s5.py`, `shots_s5.py`, `check_c_s5_tuning.py`, `run_S5_1.sh`,
  `run_mutant_S5_1.sh`, `new_cells_s5_1/` (the four cells and `splice_s5_1.py`), `s5_0/` and
  `s5_1/` (the pairs pages). **S5.2's references:** `check_c_s5_1_tuning.pkl`,
  `check_c_s5_1_eda.pkl`; the figures' "before" stays S5.0's dump of HEAD `e9ebf4d`
  (`figures_today_tuning.json`, `figures_today_eda.json`). The screenshots need Google Chrome;
  a figure comparison allows only the layout keys the stop names.
- **Next:** S5.2 (the waterfall, the two count figures, the shares bars: `PALETTE`,
  `style_figure`, one definition of the models' colors; the waterfall and the bars change as
  S5.0's pairs show), then S5.3 (`02`), then the MLflow plan (§6, step 2).

**Status (2026-11-13, end of session: S6 committed as `81988ea`; S8 done and checked, uncommitted; S7 dropped; next S5 with Fable):**
- **S8** (`src`, the review plan's S8, ticked with its Done note):
  `Component.select_component_params(best_params, name)`; both `from_params` call it; one unit
  test; the guide names it. **Every check passed** (`run_S8.sh`, log `run_S8.log`): the suite
  1412, mypy 28, the notebook tests 32, ruff, `marimo check`, Check B on both, Check C on both
  equal to S6's run with nothing excepted; the mutation (`run_mutant_S8.sh`, a full copy) fails
  both shared-entry tests.
- **The commit (the user's):**

  ```text
  refactor(tuning): the components' from_params select their params through one method (S8)
  ```
  Its files: `src/age_group_prediction/hyperparameter_tuning/components.py`,
  `tests/unit/test_hyperparameter_tuning_components.py`, `docs/HYPERPARAMETER_TUNING.md`,
  `docs/SIMPLIFICATION_REVIEW_PLAN.md`, this handoff.
- **S7 dropped** (the user, 2026-11-13, option (a)): the objective EDA's purpose is to compare
  Model 2's two variants, coordinate descent and the joint method; both stay.
- **The notebooks' md5 (unchanged by S8):** `02_objective_eda.py`
  `ba6656a2e3eb94de8a1a21a712e05095`, `03_hyperparameter_tuning.py`
  `986a753e9e1da986743cda40450f7f2c`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d561fa55-f8a3-41d2-9ef6-8b9217fb07c1/scratchpad`: `checks/`, `probes/`, `viewer/`, `new_cells_*`, the
  logs, every pickle and JSON, `pycache/` (each script's `S=` set to it). **S5's references:**
  `check_c_s8_tuning.pkl`, `check_c_s8_eda.pkl` (with its two figures' JSON); the runner to copy
  is `run_S8.sh` (the tuning's Check C `check_c_s34_tuning.py`). S5 changes figures' JSON on
  purpose: its Check C keeps the frames equal and compares the figures as the review plan's S5
  says. **Before S5.0's probe:** `probes/make_copy_probe.py`, `probes/look_7_1e.py`,
  `probes/probe_7_1.py`, `viewer/beeswarm_7_1b.py` still read names S2 and S4 removed
  (`best_model1/2`, `model1_shap`, `model1_permutation`, `importance_metric`): update them
  (`best_runs[label]["model"]`, `best_runs_shap[label]`, `best_runs_permutation[label]`,
  `SELECTION_METRIC`).
- **Next:** S5 with Fable (§6's prompt), then the MLflow plan (§6, step 2).

**Status (2026-11-13, S3 + S4 committed as `22edab1`; S6 done and checked, uncommitted; S8 planned):**
- **S6** (the review plan's S6, ticked with its Done note): the EDA's independent cohorts cell
  refits `_components_by_trial[_study.best_trial.number]`; only `notebooks/02_objective_eda.py`
  changed (−11 / +4) and the two docs.
- **Every check passed** (`run_S6.sh`, log `run_S6.log`): the suite 1411, mypy 28, the notebook
  tests 32, ruff `03` 15 / `02` 11, the format hunks, `marimo check`, Check B on both, Check C on
  both equal to S3 + S4's run with nothing excepted; the mutation (`run_mutant_S6.sh`) caught.
- **The commit (the user's):**

  ```text
  refactor(notebook): the EDA's best components read from the trials' list (S6)
  ```
- **The notebooks' md5:** `02_objective_eda.py` `ba6656a2e3eb94de8a1a21a712e05095`,
  `03_hyperparameter_tuning.py` `986a753e9e1da986743cda40450f7f2c` (unchanged).
- **S8 is planned** (in the chat, 2026-11-13): `Component.select_component_params(best_params,
  name)` beside `set_estimator_params`, both `from_params` call it; one unit test of the method;
  the guide's table and §-paragraph on `from_params`; `run_S8.sh` against `check_c_s6_*`; the
  mutation (no `"shared"`) on a full copy must fail the shared-draw test and the new one. It
  depends on neither S7 nor S5; the user decides whether it goes before them.
- **The scratchpad** (named in the status below) also holds `run_S6.sh`, `run_mutant_S6.sh`,
  `new_cells_s6/`, the logs, and **the next references** `check_c_s6_tuning.pkl` and
  `check_c_s6_eda.pkl` (with its two figures' JSON); the tuning's Check C is still
  `check_c_s34_tuning.py`.
- **The test part has still not been run on the user's cache** (E11).

**Status (2026-11-13, S1 and S2 committed; S3 + S4 done together and checked, uncommitted; next S6):**
- **Committed (the user's):** S1 `5bf8e48`, S2 `c01483f` (its message first read S3's, reworded by
  the user and force-pushed).
- **S3 + S4** (the user asked for one stop): `build_importance_table` builds sections 5's and 6's
  importance tables; the permutation importance always scores `SELECTION_METRIC`
  (`importance_metric` gone), the best runs' "Metric" menu offers the six metrics and only draws;
  section 5's sentence is the user's choice. Each sub-task's Done note in the review plan has the
  details.
- **Every check passed** (`run_S34.sh`, log `run_S34.log`): the suite 1411, mypy 28, the
  notebook tests 32, ruff `03` 15 (one more `PLR1711`: the best-runs figure cell's bare `return`)
  / `02` 11, the format hunks, `marimo check`, Check B on both, Check C on both equal to S2's run
  with nothing excepted; S3's mutation (`run_mutant_S34.sh`) caught.
- **Uncommitted:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/SIMPLIFICATION_REVIEW_PLAN.md`, this handoff. The commit:

  ```text
  refactor(notebook): the importance table built by one function; the permutation importance on the selection metric, the best runs' Metric menu only draws (S3, S4)
  ```
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a` (unchanged),
  `03_hyperparameter_tuning.py` `986a753e9e1da986743cda40450f7f2c`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad:** the one named in the status below, now also holding `run_S2.sh`,
  `run_S34.sh`, their mutants, `check_c_s2_tuning.py` / `check_c_s34_tuning.py` (with their
  `make_check_c_*.py`), `new_cells_s2/`, `new_cells_s34/`, their logs, and **the next sub-task's
  references** `check_c_s34_tuning.pkl` and `check_c_s34_eda.pkl` (with its two figures' JSON).
  The next runner is `run_S34.sh` copied, its outputs renamed and its references these.
- **Next:** S6 (Opus 5.5); then S7 and S5 (Fable; their probes must first update the scripts
  that still read `best_model1`, `model1_shap`, `importance_metric`: `probes/make_copy_probe.py`,
  `probes/look_7_1e.py`, `probes/probe_7_1.py`, `viewer/beeswarm_7_1b.py`); then S8.

**Status (2026-11-13, S1 done and checked, uncommitted; next S2):**
- **S1** (the review plan's S1, ticked there with its Done note): `summarize_replicates` and
  `build_paired_difference` in one new cell after the bootstrap evaluator's; the four statistics
  blocks and the two difference blocks are calls. Only `notebooks/03_hyperparameter_tuning.py`
  changed (and the two docs); no `src` or test change.
- **Every check passed** (`run_S1.sh`, log `run_S1.log`): the suite 1411, mypy 28, the notebook
  tests 32, ruff `03` 14 / `02` 11, the format hunks, `marimo check`, Check B on both, Check C on
  both equal to PR 7's close with nothing excepted; the mutation (`run_mutant_S1.sh`) caught.
- **The commit (the user's):**

  ```text
  refactor(notebook): the bootstrap statistics and the paired difference each in one function (S1)
  ```
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a` (unchanged),
  `03_hyperparameter_tuning.py` `89ca8db69185d361b1a8dfef7735ca67`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d561fa55-f8a3-41d2-9ef6-8b9217fb07c1/scratchpad`: the same files as the
  status below lists, each script's `S=` set to it, `pycache/` compiled, plus `run_S1.sh`,
  `run_mutant_S1.sh`, `new_cells_s1/` (the new cell and `splice_s1.py`), the logs `run_S1.log`,
  `run_mutant_S1.log`, and **S2's references** `check_c_s1_tuning.pkl` and `check_c_s1_eda.pkl`
  (with its two figures' JSON). S2's runner is `run_S1.sh` copied, its outputs renamed and its
  references these.
- **Next:** S2 (the review plan's §4), in a new Opus 5.5 session; then S3, S4, S6; S7 and S5 with
  Fable; S8.

**Status (2026-11-12, end of session: the review written, decided and committed as `9b5baf0`; the next session starts at §6 with S1):**
- **The review for overcomplication is written** as
  [SIMPLIFICATION_REVIEW_PLAN.md](SIMPLIFICATION_REVIEW_PLAN.md): 8 sub-tasks recommended to
  accept (S1–S8, each with its steps, its validation, its commit message and the model to
  implement it with: Opus 5.5, or Fable for S5 and S7), 8 findings recommended to leave
  (L1–L8), each with a **Decision** line the
  user marks. Docs only: no notebook, `src` or test change.
- **The verdict:** the package is not overcomplicated (one small merge, S8); the weight is in
  `03` after the runs (repeated blocks, S1–S3 and S5; a menu that sets the permutation
  importance's metric, S4); the EDA's coordinate descent could leave (S7).
- **Three sub-tasks change what is shown:** S4 (the importance's metric), S5 (every figure's
  JSON, the look kept), S7 (the EDA shows two models).
- **S4's side effect is expected from marimo's rule, not yet probed.**
- **The user's decisions (2026-11-12):** S1–S8 all accepted (S7 as (b): coordinate descent
  leaves the EDA notebook, the two `src` methods stay; S4 by best practice, without waiting for
  the manual check); L1–L8 all left as they are.
- **Next:** the accepted sub-tasks, one stop each, in the order S1, S2, S3, S4, S6, S7, S5, S8
  (the review plan's §3 and §4; Opus 5.5 for all but S5 and S7, which are planned and done
  with Fable); then the MLflow plan (§6, step 2).
- **The review's docs are committed** as `9b5baf0` (the user's, on `bd90f66`). **Uncommitted:**
  this handoff's end-of-session update (§6's status and the next session's prompt). The commit:

  ```text
  docs(notebook): the handoff at the session's end: the review decided, S1 next with its prompt
  ```
- **The notebooks' md5 (unchanged):** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `47c8ce343350475eebe8c2007a00397e`.
- **The test part has still not been run on the user's cache** (E11, the user's).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/a655f82e-bc56-46e9-8f40-acd442dc310a/scratchpad`: `checks/`, `probes/`, `viewer/`,
  `new_cells_7_1e/` (each script's `S=` set to it), the logs `run_close_7.log`, `run_7_1e.log`,
  `run_7_1e_rest.log`, `pr_7.md`, the pickles `check_c_close_7_tuning.pkl` and
  `check_c_close_7_eda.pkl` with its two figures' JSON (the references), `check_c_7_1e_*`,
  `check_c_7_1d_*`, `check_c_7_1b2_beeswarm.json`, `check_c_3_1l.pkl`, `probe_7_1.pkl`, and a
  compiled `pycache/`. No check was run in this session.

**Status (2026-11-12, PR 7 merged; the next session starts at §6):**
- **PR 7 is merged** as #26, squashed into `main` as `574287e` (its tree identical to the close
  commit `4b279fb`); `feat/test-evaluation` deleted locally and on GitHub.
- **The branch `feat/mlflow-runs`** is from `main` at `574287e`; its first commit is this update.
- **Next (the user's, 2026-11-12):** before the MLflow plan, a **review for overcomplication**
  of the hyperparameter tuning and the visualization, with the simplifications it proposes
  (§6). The review and the plan are written in the next session.
- **The notebooks' md5 (unchanged):** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `47c8ce343350475eebe8c2007a00397e`.
- **The test part has still not been run on the user's cache** (E11, the user's).
- **The scratchpad to copy first:** the one named in the status below (PR 7's close), with the
  same files.

**Status (2026-11-12, PR 7 closed, before the user's commit, PR and merge; the next session starts at §6):**
- **7.1d and 7.1e are committed** as `aaf7196` (the user's; the md5 as checked, no marimo save).
- **The close** (no notebook or `src` change; `run_close_7.sh`, log `run_close_7.log`): the
  non-slow suite 1411 passed, 1 skipped, 1 xfailed; mypy 28 files clean; the notebook tests 32;
  ruff `03` 14, `02` 11, the two test files clean; the user's two format hunks in each notebook;
  `marimo check` clean; Check B on both; Check C on the EDA (16 s: every frame and the 27
  figures equal to 7.1e's run) and on the tuning (335 s: every assertion from 7.0 to 7.1e, every
  shared frame and record equal to 7.1e's run, nothing skipped).
- **The uncommitted files:** `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff. The commit:

  ```text
  docs(notebook): PR 7 closed: the checks on HEAD, the plan's status; the handoff for after the merge
  ```
- **The PR text** is in the scratchpad below (`pr_7.md`, for `gh pr create --body-file`), title
  `feat(notebook): Model 2 by the joint method, the best runs compared, SHAP per cohort and the test evaluation (PR 7)`.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `47c8ce343350475eebe8c2007a00397e`.
- **The test part has still not been run on the user's cache** (E11).
- **Noticed, left (the user's call):** section 6's text (the paragraph "The same click explains
  …") does not name 7.1d/7.1e's permutation figure and its Cohort menu.
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f701aef6-03a7-4737-9781-4cee1cc6a750/scratchpad`: `checks/` (§4's "Since PR 7's
  close", "Since 7.1e", "Since 7.1d"), `probes/`, `viewer/`, `new_cells_7_1e/`, the logs
  `run_close_7.log`, `run_7_1e.log`, `run_7_1e_rest.log`, `pr_7.md`, and the pickles
  `check_c_close_7_tuning.pkl` (the tuning's reference), `check_c_close_7_eda.pkl` with its two
  figures' JSON (the EDA's), `check_c_7_1e_*`, `check_c_7_1d_*`, `check_c_7_1b2_beeswarm.json`
  (section 5's beeswarm; `check_c_7_1e_tuning.py` reads it beside its out pickle),
  `check_c_3_1l.pkl`, `probe_7_1.pkl`.

**Status (2026-11-12, end of session; 7.1e done and checked; the next session starts at §6):**
- **7.1e (the user's request after checking 7.1d: "Looks good!"):** the permutation importance
  per cohort, a Cohort menu (composite, then each cohort) over section 5's figure (train and
  validation) and over the test's, notebook-only (the user's answers: no `src` change;
  validation too). The cache plan's 7.1e Done note has the design and the checks.
- **7.1d and 7.1e are uncommitted and share one commit** (the user's answer; HEAD `9779eb2`):

  ```text
  feat(notebook): the permutation importance drawn per cohort, a box of the repeats per column under a Cohort menu for validation and test; the test counts colored by the true total; the shares' number of children and the truth's interval (7.1d, 7.1e)
  ```
- **Every check passed** (`run_7_1e.log`: Check A, B, the EDA's Check C; `run_7_1e_rest.log`: the
  tuning's Check C, the mutation, the look, the screenshots, the suite 1411, mypy). **Left: the
  user checks it (`marimo run`, read-only) and commits, or asks for changes.**
- **The uncommitted files:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `47c8ce343350475eebe8c2007a00397e`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/0befa878-cb03-487e-a0b1-7f0b82b7351f/scratchpad`: `checks/` (§4's "Since 7.1e" and "Since 7.1d"),
  `probes/` (`look_7_1e.py`, `run_look_7_1e.sh`, …), `viewer/`, `new_cells_7_1e/`,
  `new_cells_7_1d/`, `nb_7_1d.py`, the logs `run_7_1e.log`, `run_7_1e_rest.log`, and the pickles
  `check_c_7_1e_tuning.pkl` (the tuning's reference), `check_c_7_1e_eda.pkl` with its two
  figures' JSON (the EDA's), `check_c_7_1b2_beeswarm.json` (section 5's beeswarm),
  `check_c_7_1d_*`, `check_c_3_1l.pkl`, `probe_7_1.pkl`.

**Status (2026-11-12, end of session; the user checks 7.1d later; the next session starts at §6):**
- **7.1c is committed** as `9779eb2` (the user's), with marimo's save from the user's session (3
  split signatures, 6 trimmed returns, a reordered return, an empty last cell): undone in 7.1d
  (the user's answer).
- **7.1d is done, uncommitted** (the cache plan's 7.1d Done note; §3's 7.1d answers): the
  user's review of 7.1c. The permutation importance drawn (`permutation_figure`: a box of the
  repeats per column under each importance table, section 5's train and validation, section 6's
  test); the test count scatter colored by the true total of children (not `n_apartments`); the
  shares bars' n children in the title and the true bars' 95% interval.
- **Every check passed** (`run_7_1d.log`, `run_7_1d_title.log`): the notebook tests 32, ruff `03`
  14 and `02` 11, `marimo check` clean, Check B, Check C on both (every frame equal to 7.1c's
  run), the look, the mutation, the screenshots, the suite 1411, mypy. **Left: the user
  checks the implementation in the next session (`marimo run`, read-only) and commits it, or
  asks for changes (a new stop).** The user's marimo session held the old code at the end of
  this one: if it saved over the notebook, the md5 differs (show the diff, as in 7.1c's).
- **The uncommitted files:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff. HEAD `9779eb2`.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `fed0b570d008aea48cf1474838c745a9`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/0befa878-cb03-487e-a0b1-7f0b82b7351f/scratchpad`: `checks/` (§4's "Since 7.1d": `run_7_1d.sh`,
  `run_7_1d_title.sh`, `run_c_tuning_7_1d.sh`, `check_c_7_1d_tuning.py` and
  `make_check_c_7_1d.py`, `run_mutants_7_1d.sh`, and the older scripts), `probes/`
  (`look_7_1d.py`, `run_look_7_1d.sh`, …), `viewer/`, `new_cells_7_1d/`, `nb_revised3.py`, the
  logs `run_7_1d.log`, `run_7_1d_title.log`, and the pickles `check_c_7_1d_tuning.pkl` (the
  tuning's reference), `check_c_7_1d_eda.pkl` with its two figures' JSON (the EDA's),
  `check_c_7_1b2_beeswarm.json` (section 5's beeswarm), `check_c_7_1c_*`, `check_c_7_1b2_*`,
  `check_c_3_1l.pkl`, `probe_7_1.pkl`.

**Status (2026-11-11, end of session; the user had no time to validate; the next session starts at §6):**
- **7.1c is implemented, revised twice at the user's reviews, uncommitted** (the cache plan's 7.1c
  Done note; §3's 7.1c answers). The current design:
  - "Evaluate on the test part" also explains the refit models (exact SHAP and the permutation
    importance on all 306 test buildings); right after the test scores, a feature-importance table
    per model and a test beeswarm (own Cohort menu) through `beeswarm_figure`, which section 5's
    beeswarm also calls (its figures unchanged);
  - under 7.3's best/worst tables, a waterfall per model: one Show switch (best / worst, worst),
    the waterfalls' own Cohort (`n_kindergarten` by default, the composite optional) that ranks
    and is explained, and per model a building dropdown (`rank: id`) of its best or worst k by
    the tables' metric and k; 7.3's tables cell is unchanged.
- **The checks of this last version passed** (`run_7_1c.sh`, log `run_7_1c3.log` in the scratchpad
  below, finished 17:3x): Check A (the notebook tests 31, ruff `03` 14, `02` 11, the two format
  hunks, `marimo check` clean), Check B on both, Check C on the EDA and on the tuning (262 s), both
  mutations caught, the variant look, the screenshots, the non-slow suite 1410 passed, mypy 28
  files clean. The cache plan's 7.1c Done note holds them. **Left: the user validates (with
  `marimo run`) and commits.**
- **The uncommitted files:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff. HEAD `57fd52a` (7.1b).
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `66214dcd3a26a9de3faa8e90a22baffe`.
- **The user's marimo editor session saved over the notebook three times today** (trimmed
  returns, split signatures, an empty last cell; no logic change): each time the edit was rebuilt
  on the version before, the trims undone (the user's answer). Tell the user to look with
  `.venv/bin/marimo run notebooks/03_hyperparameter_tuning.py` (read-only), or to close the
  editor session before an edit; check the md5 before every edit.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d51baf0b-dc98-4c04-b859-52aba2f94828/scratchpad`: `checks/` (`run_7_1c.sh`, `run_c_tuning_7_1c.sh`,
  `check_c_7_1c_tuning.py` with its `.block` and `make_check_c_7_1c.py`, `run_mutants_7_1c.sh`,
  `make_copy_tuning.py`, the older scripts), `probes/` (`look_7_1c.py`, `run_look_7_1c.sh`),
  `viewer/`, `new_cells_7_1c3/` (this version's cells and `revise.py`), the logs `run_7_1c3.log`,
  `run_7_1c2.log`, and the pickles `check_c_7_1c_tuning.pkl`, `check_c_7_1c_eda.pkl` with its two
  figures' JSON, `check_c_7_1b2_tuning.pkl`, `check_c_7_1b2_eda.pkl` with its two figures' JSON,
  `check_c_7_1b2_beeswarm.json` (section 5's beeswarm), `check_c_3_1l.pkl`, `probe_7_1.pkl`.

**Status (2026-11-11, 7.1c done, before the user's commit; the next session starts at §6):**
- **7.1b is committed** as `57fd52a` (the user's), after its last checks on the gray version
  passed (the mutation, the screenshots, the suite 1408, mypy). The commit holds marimo's save
  from the user's session (four trimmed returns, an empty last cell): ruff `03` 18, `marimo
  check` one warning; 7.1c undoes it (the user's answer).
- **7.1c is done, revised at the user's review of its first version** (the cache plan's 7.1c
  Done note): "Evaluate on the test part" also explains the refit models (the permutation
  importance and exact SHAP on all 306 test buildings), shown after the test scores (a table per
  model, a beeswarm per cohort through `beeswarm_figure`, which section 5's beeswarm now calls
  too, its figures unchanged); under the best/worst tables a waterfall per model of a building
  chosen in its dropdown (its best or worst k on the waterfalls' own cohort, by the tables'
  metric and k). **Not run on the user's cache** (E11).
- **The user's marimo editor session saved the notebook three times during 7.1c** (16:31, 17:03
  and in `57fd52a`: trimmed returns, split signatures, an empty cell): each revision was built on
  the version before the save, those trims undone. To look while checks run: `marimo run`
  (read-only).
- **The uncommitted files:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff. HEAD `57fd52a`.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `66214dcd3a26a9de3faa8e90a22baffe`.
- **Next: PR 7's close** (§6).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d51baf0b-dc98-4c04-b859-52aba2f94828/scratchpad`:
  `checks/` (§4's "Since 7.1c": `run_7_1c.sh`, `run_c_tuning_7_1c.sh`, `check_c_7_1c_tuning.py`,
  `run_mutants_7_1c.sh`, and the older scripts), `probes/` (`look_7_1c.py`, `run_look_7_1c.sh`,
  `probe_7_1c.py`, …), `viewer/`, `shots_7_1c/`, and the pickles `check_c_7_1c_tuning.pkl` (the
  tuning's reference), `check_c_7_1c_eda.pkl` with its two figures' JSON (the EDA's),
  `check_c_7_1b2_beeswarm.json` (section 5's beeswarm), `check_c_7_1b2_*`, `check_c_3_1l.pkl`,
  `probe_7_1.pkl`.

**Status (2026-11-11, end of session; implementation paused; the next session starts at §6):**
- **7.1b is amended at the user's review, not committed** (the cache plan's 7.1b amendment):
  - `perm` → `perm_fi` with train's spread: `perm_fi_mean_train`, `perm_fi_std_train`,
    `perm_fi_mean_val`, `perm_fi_std_val`, then the mean |SHAP| columns;
  - the beeswarm's `school_status` a row per level (`school_status = existing / none /
    planned`), in gray (the user, after first seeing a color per level: a row holds one level,
    so its value has no low or high);
  - the user's question on `n_daycares_500m` answered (the simulator's small, saturating
    effect; the cache plan's note).
- **The uncommitted files:** `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py` (7.1b's beeswarm test, unchanged
  by the amendment), `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff. HEAD `a47a748`.
- **The checks of the gray version** (`run_7_1b2.sh`; the session ended during the mutation):
  - **passed:** the notebook tests 29; ruff `03` 14, `02` 11 (as at HEAD); the user's two
    format hunks; `marimo check` clean; Check B on both; Check C on the EDA (every frame and
    figure equal to 7.1b's run); **Check C on the tuning** (187 s: the four `perm_fi` columns
    recomputed; the beeswarm's 11 rows, the three level rows gray; every other frame equal to
    7.1b's run with the columns renamed);
  - **not rerun since the gray change** (they passed on the colored version, md5
    `ee632893763020b7c43bb2d5dbc6abc7`): the mutation (now `run_mutant_7_1b2.sh`: each
    level's row holding the other levels' rows, `==` → `!=`), the screenshots (`shots_7_1b2/`),
    the non-slow suite (1408 passed), mypy (clean). **The next session runs these first**, then
    the user commits 7.1b with the message in §6.
- **7.1c is re-planned and approved** (the cache plan's 7.1c "Re-planned 2026-11-11"; the
  session's plan file `/Users/galkampel/.claude/plans/pasted-content-id-f14f-read-docs-experi-federated-crane.md`,
  its "Stop 2"): the waterfall from the base, its own "Cohort" menu, red raises / blue lowers;
  the probe on Check C's 3-trial copy (35 s for both models' test SHAP and permutation). Its
  test table's columns `perm_fi_mean_test`, `perm_fi_std_test`.
- **Offered, not answered:** a beeswarm of the test buildings in 7.1c (the same test SHAP; not
  planned). Ask the user once.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `7e0885006782467b5e6b99ca80600ff2`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/13f876ba-8c00-49e8-8db8-7048ebb19f94/scratchpad`:
  - `checks/` (§4's "Since 7.1b's amendment": `run_7_1b2.sh`, `run_c_tuning_7_1b2.sh`,
    `check_c_7_1b2_tuning.py`, `run_mutant_7_1b2.sh`, and the older scripts);
  - `probes/` (`probe_7_1c.py`, `run_probe_7_1c.sh`, `draft_school_status.py`,
    `draft_waterfall_b.py`, 7.1's and 7.3's);
  - `viewer/beeswarm_7_1b.py` (the beeswarm on the real 100-trial runs' validation SHAP from
    `probe_7_1.pkl`, the notebook's two cells copied; `.venv/bin/marimo edit <it>`);
  - `shots_7_1c/` (the waterfall and `school_status` drafts), `shots_7_1b2/`;
  - the pickles `check_c_7_1b2_tuning.pkl` (the gray version's run: 7.1c's reference),
    `check_c_7_1b2_eda.pkl` with its two figures' JSON, `check_c_7_1b_*`,
    `check_c_3_1l.pkl`, `probe_7_1.pkl`.

**Status (2026-11-10, end of session; implementation paused; the next session starts at §6):**
- **7.1a is committed** as `a47a748` (the user's). **7.1b is done but not committed:** the user
  validates it first (in their marimo session: "Inspect the best runs" on the real cache loads
  the studies and runs SHAP, about two minutes; it does not touch the test part), then commits
  it with the message in §6. The uncommitted files: `notebooks/03_hyperparameter_tuning.py`,
  `tests/characterization/test_hyperparameter_tuning_notebook.py`,
  `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`, this handoff.
- **Next: 7.1c** (the cache plan's 7.1c), then PR 7's close.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `5cf1856ec35237dc2f5891c7974101b2`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/99bdc359-a398-40b1-92af-4986d8d47896/scratchpad`. It holds `checks/` (§4's "Since 7.1"),
  `probes/` (`probe_7_1.py`, `run_probe_7_1.sh`, `draft_beeswarm_7_1.py`, 7.3's looks),
  `probe_7_1.pkl` (the real 100-trial best runs' SHAP), `shots_7_1/`, `shots_7_1b/`, and the
  pickles `check_c_7_1b_tuning.pkl` (the tuning's reference for 7.1c), `check_c_7_1b_eda.pkl`
  with its two figures' JSON (the EDA's), `check_c_7_1a_*`, `check_c_7_3_*`,
  `check_c_3_1l.pkl`.

**Status (2026-11-10, 7.1a committed as `a47a748`; 7.1b done, before the user's commit; 7.1c next):**
- **7.1b is done** (the cache plan's 7.1b Done note): the importance tables per model with the
  mean |SHAP| per cohort (no ranks), the beeswarm with its own cohort menu.
- **7.1c gained the permutation importance on the test part** (the user's request after first
  keeping train and validation): the refit models, `importance_metric`, a test table per model
  mirroring 7.1b's.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `5cf1856ec35237dc2f5891c7974101b2`.
- **Check C's tuning reference** is now `check_c_7_1b_tuning.pkl` (`run_7_1b.sh`,
  `run_7_1b_rest.sh`, `check_c_7_1b_tuning.py`, `run_mutant_7_1b.sh`), in the scratchpad named
  below.

**Status (2026-11-10, 7.1 planned and split; 7.1a done, before the user's commit; 7.1b next):**
- **7.1 is planned** (the cache plan's 7.1, with the probe on the real best runs) as three
  sub-tasks after the user's two notes: 7.1a `PermutationImportance` returns scikit-learn's
  result; 7.1b SHAP per cohort (the tables without ranks, a beeswarm with its own cohort menu);
  7.1c the test buildings' SHAP waterfalls behind their own button.
- **7.1a is done** (the cache plan's 7.1a Done note): `src`, its tests, MODEL_INSPECTION.md and
  `03`'s three inspection cells; `importance_df` and every Check C frame equal to 7.3's run.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `858cbfe2f3524ccf2c9b628082491740`.
- **The test part has still not been run on the user's cache** (E11).
- **The scratchpad:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/99bdc359-a398-40b1-92af-4986d8d47896/scratchpad`.
  It holds `checks/` (7.3's, plus `run_7_1a.sh`, `run_c_tuning_7_1a.sh`,
  `check_c_7_1a_tuning.py`, `run_mutant_7_1a.sh`), `probes/` (with `probe_7_1.py`,
  `run_probe_7_1.sh`, `draft_beeswarm_7_1.py`), `probe_7_1.pkl` (the real runs' SHAP),
  `shots_7_1/`, and the pickles `check_c_7_1a_tuning.pkl` (the tuning's reference),
  `check_c_7_1a_eda.pkl` with its two figures' JSON, `check_c_7_3_*`, `check_c_3_1l.pkl`.

**Status (2026-11-09, 7.3 committed and pushed; implementation paused; the next session starts at
§6):**
- **7.3 is committed** as `19e69ec` (the user's); `feat/test-evaluation` is level with `origin`.
  The next sub-task is **7.1, SHAP per cohort** (the cache plan's 7.1), then PR 7's close.
- **The notebooks' md5:** `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`,
  `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`, `03_hyperparameter_tuning.py`
  `f44128a70f625c23419f873d5413c368`.
- **The test part has still not been run on the user's cache** (E11): the user reads it first;
  Check C runs it on the 3-trial copy only.
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f37dc199-6bcb-4a3d-b0f1-d248c4ea76f3/scratchpad`. It holds `checks/` (§4's "Since 7.3": `run_7_3.sh`,
  `run_c_tuning_7_3.sh`, `check_c_7_3_tuning.py`, `run_mutant_7_3.sh`, `check_b_tuning.py`,
  `make_copy_tuning.py`, `compare_shared.py`, the EDA's `make_copy_eda.py`, `check_c_eda.py`,
  `compare.py`, `compare_figures.py`, …), `probes/` (`look_7_3.py`, `run_look_7_3.sh`) and the
  pickles `check_c_7_3_tuning.pkl` (the tuning's reference), `check_c_7_3_eda.pkl` with its two
  figures' JSON (the EDA's), `check_c_3_1l.pkl`.
- **What the user asked for in 7.3's two reviews** (apply to 7.1's tables and figures):
  - a table in a residual table's order: the identifiers, the observed, the predicted, then
    the error derived from them;
  - raw values, not derived columns (no percentiles, anomaly flags, `predicted_minus_true`,
    `test_minus_val` or totals beside their cohorts);
  - one table per model (Model 1 first) rather than a model menu over one table;
  - "per neighborhood" means a **filter** (one neighborhood's statistics), not an
    aggregation level;
  - grouped bars over stacked bars; each figure its own menus;
  - a figure the user cannot read (the count heatmap) is replaced, not explained.

**Status (2026-11-09, 7.3 done, before the user's commit; committed as `19e69ec`):**
- **7.3 is done, revised twice at the user's reviews** (the cache plan's 7.3 Done note): a
  Best / Worst switch with one table per model (ids, each cohort's true and predicted, the
  score, the features with `3_rooms_share`) and each model's every building; the count figures
  (a histogram, a scatter; the user dropped the count heatmap) under their own model and cohort
  menus; a neighborhood filter (`all` or one of 129) with the selection's buildings, counts,
  pooled shares (table, grouped bars) and both models' scores. 7.2's `test_minus_val` removed.
  28 notebook tests; the suite 1407 passed; mypy clean. **Not run on the user's cache** (E11).
  The empty cell the user's save added at the end is removed (the user's answer).
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `f44128a70f625c23419f873d5413c368`.
- **Check C's tuning reference** is now `check_c_7_3_tuning.pkl` (`run_7_3.sh`,
  `run_c_tuning_7_3.sh`, `check_c_7_3_tuning.py`, `run_mutant_7_3.sh`; the look
  `probes/run_look_7_3.sh`), in this session's scratchpad:
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f37dc199-6bcb-4a3d-b0f1-d248c4ea76f3/scratchpad`
  (with the EDA's `check_c_7_3_eda.pkl` and its two figures' JSON, `check_c_3_1l.pkl`).

**Status (2026-11-09, 7.2 committed and pushed; implementation paused; the next session starts at
§6):**
- **The session's commits** (on `b790457`, the handoff after 7.0b): `f0d240c` 5.4a (with the
  user's `metric_name` edit), `96030f1` 5.4b, `0316c06` 7.2; `feat/test-evaluation` is level
  with `origin`. **PR 7's order changed (the user):** 7.2, 7.3, then 7.1.
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `376052b50cc90504d95ec2ac4dff26e0`.
- **`0316c06` holds marimo's trims from the user's save** (verified: the code otherwise the
  stop's; the notebook tests 27 passed, `marimo check` clean, the two format hunks): the test
  evaluation cell no longer returns `test_predictions` and `train_val_age_group`, the test
  display cell's return is bare (ruff 14 on `03`, the extra a PLR1711). Check C's
  `make_copy_tuning.py` restores them (and the earlier trims); 7.3 reads `test_predictions`,
  so marimo keeps it.
- **The test part has not been run on the user's cache** (E11): the user reads it first; Check C
  runs it on the 3-trial copy only.
- **The user's open marimo session saved over an edit once** (5.4b): tell the user before
  editing the notebook, ask them to reload it after, and check the md5 before each edit.
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/7b0b2d5d-c3e3-4184-94e5-b652c6e86fb1/scratchpad`. It holds `checks/` (§4's "Since 5.4":
  `run_7_2.sh`, `check_c_5_4_tuning.py`, `make_copy_tuning.py`, `compare_shared.py`,
  `run_mutant_7_2.sh`, …), `probes/` (the ridge-against-forest probe, the real-cache looks:
  `make_copy_probe.py`, `look_*.py`), `viewer/ridge_vs_forest.py` and the pickles
  `check_c_7_2_tuning.pkl` (the tuning's reference), `check_c_7_2_eda.pkl` with its two
  figures' JSON (the EDA's), `check_c_3_1l.pkl`, `click_7_0.pkl`.

**Status (2026-11-09, 7.2 done, before the user's commit; 7.3 next):**
- **5.4b is committed** as `96030f1`. **PR 7's order changed (the user):** the test evaluation
  (7.2, 7.3) before SHAP per cohort (7.1, last).
- **7.2 is done** (the cache plan's 7.2 Done note): both split cells return `test_age_group`;
  `best_runs` exported; section 6 "The test evaluation" behind "Evaluate on the test part":
  each best run refit on train + validation (1223 rows), the test part (306) scored once with
  the bootstrap, the two runs' figure and their difference under the section's own switch and
  menu, the validation-against-test table, the tables. 27 notebook tests; the suite 1406
  passed; mypy clean. **Not run on the user's cache** (E11: the user reads the test part first).
- **The notebooks' md5:** `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`,
  `03_hyperparameter_tuning.py` `5ef93a47e800c442302b537c57730a01`.
- **Check C's references:** the tuning `check_c_7_2_tuning.pkl`, the EDA `check_c_7_2_eda.pkl`
  with its two figures' JSON (`run_7_2.sh`, `run_c_tuning_7_2.sh`, `run_mutant_7_2.sh`), in
  this session's scratchpad (named below).
- **7.3 (the user's note):** the best and worst test buildings are `k`, 5 by default.

**Status (2026-11-09, 5.4b done, before the user's commit; 7.1 next):**
- **5.4a is committed** as `f0d240c`, with the user's `metric_name` edit (the cache plan's 5.4).
- **5.4b is done** (the cache plan's 5.4b Done note, with its amendment): a "Metric" menu
  (`best_runs_metric`: rmse, poisson_deviance or bias, the selection metric by default) beside
  the runs' "Plot" switch; the permutation importance on `importance_metric` (the chosen loss;
  the selection metric for bias); the two best runs' paired bootstrap difference
  (`best_difference_replicates`, `best_difference_df`, its table) with its own switch (the
  ridge first) and metric menu (all six). 26 notebook tests; the
  non-slow suite 1405 passed; mypy 28 files.
- **The notebooks' md5:** `02_objective_eda.py` `d74bf1357926732ee31c7e1a98e7bd67` (unchanged),
  `03_hyperparameter_tuning.py` `2a2eb2576071e02f91eef47c7677344a`.
- **The user's open marimo session saved over an edit once (10:44:29):** reload the notebook
  in it after each edit, and check the md5 before each one.
- **Check C's tuning reference** is now `check_c_5_4b2_tuning.pkl` (`check_c_5_4_tuning.py`,
  `run_5_4b2.sh`, `run_c_tuning_5_4b2.sh`, `run_mutant_5_4b.sh`, `compare_shared.py`), in this
  session's scratchpad (named in the status below).

**Status (2026-11-09, 5.4a done, before the user's commit; committed as `f0d240c`):**
- **The probe** (§5): the ridge plot against the forest plot on the real 100-trial best runs;
  the user chose the **redesigned forest** for both figures. 5.4 is split into 5.4a and 5.4b
  (the cache plan's 5.4).
- **5.4a is done** (the cache plan's 5.4a Done note): `forest_figure` redesigned (a row per
  cohort, the composite first, the two models in the palette's two colors, one legend,
  `share_x_axis`) and, at the user's requests, `ridge_figure` (each model's replicates as a
  density per cohort row, no dots or bars) behind a "Plot" switch (forest by default); two
  characterization tests (25 notebook tests). HEAD was `b790457` (this
  handoff after 7.0b, on `8ef9b3f`).
- **The notebooks' md5:** `02_objective_eda.py` `d74bf1357926732ee31c7e1a98e7bd67` (unchanged),
  `03_hyperparameter_tuning.py` `81e1d02096981ca8c43e9734e45fa96d`.
- **Check C's tuning reference** is now `check_c_5_4a_tuning.pkl` (`check_c_5_4_tuning.py`,
  `run_c_tuning_5_4a.sh`; every frame and record equal to 7.0b's run), in this session's
  scratchpad, `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/7b0b2d5d-c3e3-4184-94e5-b652c6e86fb1/scratchpad`.
  It holds `checks/` (with `run_5_4a.sh`, `run_c_tuning_5_4a.sh`, `run_mutant_5_4a.sh`),
  the pickles copied from the scratchpad below (`check_c_7_0_eda.pkl` with its two figures'
  JSON, `check_c_7_0b_tuning.pkl`, `check_c_6_2.pkl` with its two figures' JSON,
  `check_c_3_1l.pkl`, `click_7_0.pkl`), `probes/` and `viewer/ridge_vs_forest.py` (the probe).

**Status (2026-11-08, 7.0 and 7.0b committed and pushed; implementation paused; the next session
starts at §6):**
- **The commits:**
  - `a74b2ff` holds 7.0's work under 7.0b's message, kept as is (PR 7 is squash-merged, so the
    merge's message names both);
  - `8ef9b3f` is 7.0b.

  Both are pushed to `origin/feat/test-evaluation`.
- **The notebooks' md5:** `02_objective_eda.py` `d74bf1357926732ee31c7e1a98e7bd67`,
  `03_hyperparameter_tuning.py` `6ffa4a82c6c6c80069ef7a0da0b443c8`.
- **The cache:** the user's `studies/` holds 50 studies, so a click of either notebook only loads.
- **Next (the user, 2026-11-08):** before 5.4, compare a **ridge plot** with today's **forest
  plot** for the two best models (§5, §6). It is a read-only probe with a viewer app; the user
  chooses the form, and 5.4 uses it.
- **The scratchpad to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/beacb9e0-ac25-4bc6-87ca-2917e0d810a3/scratchpad`. It holds `checks/` and the pickles
  `check_c_7_0_eda.pkl` with its two figures' JSON, `check_c_7_0b_tuning.pkl`,
  `check_c_7_0_tuning.pkl`, `check_c_6_2.pkl` with its two figures' JSON, `check_c_3_1l.pkl`,
  `check_c_3_4_first.pkl` and `check_c_5_2b.pkl`.

**Status (2026-11-08, 7.0b done, before the user's commit; the next session starts at §6):**
- **7.0 is committed** as `a74b2ff`, under 7.0b's message (the user may reword it). **7.0b is
  done** (the cache plan's 7.0b Done note): below the best-runs sentence, a "Cohort" dropdown
  (default composite) and a "Metrics" multiselect (default all six) filter two tables, one per
  model, with today's columns. The EDA's trailing empty cell is removed.
- The notebooks' md5: `02_objective_eda.py` `d74bf1357926732ee31c7e1a98e7bd67`,
  `03_hyperparameter_tuning.py` `6ffa4a82c6c6c80069ef7a0da0b443c8`. Check C's tuning reference
  is now `check_c_7_0b_tuning.pkl` (`run_c_tuning_7_0b.sh`; equal to 7.0's run).

**Status (2026-11-08, 7.0 done, before the user's commit; the next session starts at §6):**
- **7.0 is done as planned** (the cache plan's 7.0 Done note; §1's "Since 7.0"):
  - Model 2 by the joint method in the tuning notebook (`MODEL2_RUN_SETTINGS`, 16);
  - `objective_metric = "rmse"` in both notebooks;
  - F4's `find_feature_transformer_name` and `read_hyperparameters`;
  - the model labels `independent_cohorts`, `total_times_probability` (the joint method) and
    `total_times_probability_coordinate_descent`, the same in both notebooks.
- **The first 100-trial click** has run on the user's cache: 22 studies tuned, the 28 original
  files unchanged, 50 files now. The best on validation RMSE:

  | Model | Best run | val RMSE |
  |---|---|---|
  | Model 1 | `lgbm_gaussian`, exposure on | 4.5316 |
  | Model 2 | `lgbm_poisson+logistic`, exposure on | 4.5132 |

- **Check C's references** are now `check_c_7_0_eda.pkl` (with its two figures' JSON) and
  `check_c_7_0_tuning.pkl` (the final run of `run_7_0.sh`), in this session's scratchpad:
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/beacb9e0-ac25-4bc6-87ca-2917e0d810a3/scratchpad`.
  It holds `checks/` (§4's "Since 7.0": `run_7_0.sh`, `check_c_7_0_tuning.py`,
  `run_mutants_7_0.sh`, `run_click_7_0.sh` and `run_click_7_0.py`, `compare_studies_7_0.py`,
  `compare_figures_7_0.py`) and the older pickles, copied from the scratchpad named below.

**Status (2026-11-08, PR 6 merged; PR 7 not started; the next session starts at §6):**
- **PR 6 is merged** as #25, squashed into `main` as `f9c92a5` (identical to `e2cab60`, the
  close's docs commit); `refactor/two-notebooks` deleted locally and on GitHub.
- **PR 7 is on `feat/test-evaluation`** (from `main` at `f9c92a5`); its first commit is this
  update. Its plan is the cache plan's §6, from 7.0 (D40, D42, F4).
- The notebooks' md5 are unchanged since the close: `02_objective_eda.py`
  `3db331d12e6c994d5df0cf3ef34dc6b8`, `03_hyperparameter_tuning.py`
  `1f86f7da2c906cb83e807ad42a051303`. The user's cache `studies/` holds 28 studies.
- Check C's references are `check_c_6_2.pkl` (the EDA, with its two figures' JSON) and
  `check_c_6_3.pkl` (the tuning), in the scratchpad named in the status below (copy from it
  first; §4's "Since PR 6").

**Status (2026-11-08, PR 6 closed, before the user's commit; the next session starts at §6):**
- **6.3 is committed** (`abd8960`, with the user's edits: §2's "PR 6"). **The close:**
  - one paragraph under the tuning's header in `03_hyperparameter_tuning.py` (md5
    `1f86f7da2c906cb83e807ad42a051303`);
  - Check C's tuning copy restores the two trimmed returns;
  - this handoff rewritten for PR 7.
- **The closing checks:**
  - the non-slow suite 1401 passed, 1 skipped, 1 xfailed, 19 deselected; mypy 28 files, no
    issue;
  - Check A: the notebook tests (7 + 15); ruff `03` 12, the EDA 12, `01_eda.py` 32, none new;
    the user's two format hunks; `marimo check` clean but `01_eda.py`'s old empty cell;
  - Check B on both notebooks;
  - Check C on both, every frame, record and figure equal to `check_c_6_2.pkl` and
    `check_c_6_3.pkl` (20 s and 87 s).
- **The scripts and pickles to copy first:**
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6c6919cb-4d41-4a79-be82-0aa948ff29be/scratchpad`.
  It holds `checks/` (§4's "Since PR 6", `run_close_6.sh`) and the pickles `check_c_6_2.pkl`
  with its two figures' JSON, `check_c_6_3.pkl`, `check_c_5_2b.pkl`, `check_c_3_1l.pkl`,
  `check_c_3_4_first.pkl`.

**Status (2026-11-08, 6.3 done, before the user's commit; next PR 6's close):**
- **D42's docs are committed** (`4344071`). **6.3 is done as planned** (the cache plan's 6.3
  Done note):
  - `notebooks/03_hyperparameter_tuning.py` (md5 `2dbb80a38b13321bdc6c78bd5537d01f`; §1);
  - `tests/characterization/test_hyperparameter_tuning_notebook.py` (15, the equality test
    among them);
  - `02_experiments.py` and its test removed;
  - the guides name the two notebooks.

  The EDA keeps the user's sorted `eda_best_df` cell (md5 `3db331d12e6c994d5df0cf3ef34dc6b8`);
  `01_eda.py`'s md5 is `4bc1ba3a52dc2ad55d0097a707bd1ccc`.
- **Check C's references:** `check_c_6_3.pkl` for the tuning notebook (`check_c_tuning.py`, its
  fourth and fifth arguments `check_c_3_4_first.pkl` and `check_c_5_2b.pkl`), and
  `check_c_6_2.pkl` for the EDA (`check_c_eda.py`).
- **The scripts** (this session's scratchpad): `checks/run_6_3.sh` (Check A on the three
  notebooks; the tuning package's tests and mypy; Check B and C on `03`; the mutation; the
  100-trial click on the real cache, the files compared before and after), `run_mutant_6_3.sh`,
  `make_copy_tuning.py`, `check_b_tuning.py`, `check_c_tuning.py`, `run_click_tuning.py`.
- **Next: close PR 6** (the non-slow suite, mypy, the handoff for PR 7), then PR 7 from 7.0
  (D40, D42 and F4).

**Status (2026-11-08, 6.2 committed; D42 recorded, before the user's commit; next 6.3):**
- **6.2 is committed** (`20557f8`).
- **D42 (the user's):** RMSE tunes and selects, through a setting `objective_metric` (`"rmse"`,
  or `"poisson_deviance"`). It lands with 7.0 in PR 7 (the cache plan's §0 and 7.0); no code
  change now.
- Both notebooks' md5 are unchanged: `02_objective_eda.py` `b40ff544e17101aeee27f7fec1215010`,
  `02_experiments.py` `6731d509d2b5298e4d38a99480f700dc`.

**Status (2026-11-08, 6.2 done, before the user's commit; next 6.3):**
- **6.1 is committed** (`4568a5d`). **6.2 is done as planned** (the cache plan's 6.2 Done note):
  `notebooks/02_objective_eda.py` (md5 `b40ff544e17101aeee27f7fec1215010`; §1) and
  `tests/characterization/test_objective_eda_notebook.py` (7 tests, F3 among them).
  `02_experiments.py` is unchanged (`6731d509d2b5298e4d38a99480f700dc`).
- **Check C's EDA reference** is now `check_c_6_2.pkl` with its two figures' JSON. Its EDA frames
  and figures equal `check_c_5b_2.pkl`'s. `check_c_5b_2.pkl` stays section 6's reference.
- **The scripts** (this session's scratchpad, below): `checks/run_6_2.sh` runs Check A on both
  notebooks and Check B (`check_b_eda.py`) and Check C (`make_copy_eda.py`, `check_c_eda.py`:
  `check_c.py`'s EDA blocks) on the EDA notebook, then the comparisons;
  `checks/run_mutants_6_2.sh` runs F3's two mutations.

**Status (2026-11-08, 6.1 done, before the user's commit; next 6.2):**
- **6.1 is done as planned** (the cache plan's 6.1 Done note), docs only. The three ways of sharing
  sections 1–4 were probed; **D41 (the user's):** both notebooks duplicate the setup (sections 1–4
  and the five section-5 cells section 6 also reads). The EDA notebook keeps the descriptions;
  the tuning notebook has the same code under short text pointing to the EDA, and focuses on the
  results. A test will pin the two copies equal (6.3). The notebook's md5 is unchanged,
  `6731d509d2b5298e4d38a99480f700dc`.
- **This session's scratchpad** (copy from it first):
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6c6919cb-4d41-4a79-be82-0aa948ff29be/scratchpad`.
  It holds:
  - `checks/` and the pickles (`check_c_5b_2.pkl` with its two figures' JSON, `check_c_5_2b.pkl`,
    `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`), copied unchanged from the scratchpad named
    below; each `run_*.sh` still names an older scratchpad in `S=`;
  - `probes/`: `probe_names.py`, `probe_sections.py`, `build_options.py`, `run_options.sh`,
    `dump_reference.py`.

**Status (2026-11-07, PR 5b merged; PR 6 not started; the next session starts at §6):**
- **PR 5b is merged** as #24, squashed into `main` as `39dd1aa` (identical to `58ed000`, the
  close's docs commit); `feat/model2-tuning-methods` deleted locally and on GitHub.
- **PR 6 is on `refactor/two-notebooks`** (from `main` at `39dd1aa`); its first commit is this
  update. Its plan is the cache plan's §5 (6.1 the shared setup's design, 6.2
  `02_objective_eda.py`, 6.3 `03_hyperparameter_tuning.py`); PR 7 then starts at 7.0 (D40).
- The notebook's md5 is `6731d509d2b5298e4d38a99480f700dc`; the user's cache `studies/` holds
  28 studies (100 trials each). Check C's reference is `check_c_5b_2.pkl`, in the scratchpad
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f38b920e-c1b1-4cff-a21c-fa1038947061/scratchpad` (copy from it first; the list is in the status below).

**Status (2026-11-07, PR 5b closed before its merge; the next session starts at §6):**
- **PR 5b is complete** on `feat/model2-tuning-methods` (from `main` at `c3bdee8`): `fef07bc`
  the plan, `82ccac2` 5b.1, `0b25ede` 5b.2, `537ff7c` 5b.3, then this handoff (§2's "PR 5b").
  The user opens and merges it; the next branch's first commit records the merge hash.
- **D40 (§3):** section 6 tunes Model 2 by the joint method from PR 7 on (the cache plan's 7.0).
- **The closing checks on `537ff7c`:** the non-slow suite 1393 passed, 1 skipped, 1 xfailed, 19
  deselected; mypy 28 files, no issue; Check A (the notebook test 14, ruff 15, the user's two
  format hunks, `marimo check` no issue); Check B. The notebook's md5 is
  `6731d509d2b5298e4d38a99480f700dc` (unchanged since 5b.2).
- **The scripts and pickles to copy first:** `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f38b920e-c1b1-4cff-a21c-fa1038947061/scratchpad`:
  `checks/` (`run_5b_2.sh`: Check A, B, C and the comparisons; `run_close_5b.sh`: the suite,
  mypy, Check A, B; `run_5b_3.sh` and `click_eda_5b_3.py`: the EDA's click on the real cache),
  `check_c_5b_2.pkl` (Check C's reference) with its two figures' JSON, `check_c_5_2b.pkl`,
  `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`; `eda_5b_3.pkl` and the viewer
  `viewer/eda_5b_3.py` (the 100-trial EDA's figures). A new session compiles its
  `PYTHONPYCACHEPREFIX` once without `-W error` (§4's iCloud notes).

**Status (2026-11-07, 5b.3 done, before the user's commit):**
- **5b.2 is committed** (`0b25ede`). **5b.3 is done** (the cache plan's 5b.3 Done note): the EDA
  clicked at 100 trials on the user's cache (the 3 joint studies tuned and stored in `studies/`,
  now 28 files; the other 25 byte-identical), read with a paired bootstrap on validation.
  **D40 (the user's): section 6 switches Model 2 to the joint method in PR 7 (the cache plan's
  7.0)**, the two methods being the same within the noise on the deviance and on RMSE. No code
  change; the notebook's md5 is `6731d509d2b5298e4d38a99480f700dc`.
- **The scripts** (this session's scratchpad, `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f38b920e-c1b1-4cff-a21c-fa1038947061/scratchpad`):
  `checks/run_5b_3.sh` (the click on a copy with `studies` symlinked, only the EDA's button
  clicked; the cache listed before and after) and `checks/click_eda_5b_3.py` (the click, then the
  reading and the paired bootstrap); `eda_5b_3.pkl` (the EDA's frames and the paired
  differences), `eda_5b_3_eda_figures.json`, `eda_5b_3_eda_metric_figures.json` and the viewer
  `viewer/eda_5b_3.py` (`.venv/bin/marimo edit <it>`).
- **Next:** close PR 5b (the user's PR and merge), then PR 6 (the split), then PR 7 starting at
  7.0.

**Status (2026-11-07, 5b.2 done, before the user's commit):**
- **5b.1 is committed** (`82ccac2`). **5b.2 is implemented as planned** (the cache plan's 5b.2
  Done note): the joint Model 2 method in the objective EDA (`eda_model2_joint_df`,
  `eda_model2_joint_trials_df`, `model2_joint` in the summary, the figures and the tables);
  section 5's text. The notebook's md5 is `6731d509d2b5298e4d38a99480f700dc`. Next: 5b.3, the
  reading at 100 trials (the EDA click on the real cache: 3 joint studies tuned, the rest
  loaded).
- **Check C's reference** is `check_c_5b_2.pkl` with its two figures' JSON (`run_5b_2.sh`), in
  the scratchpad named below.

**Status (2026-11-07, 5b.1 done, before the user's commit):**
- **5b.1 is implemented as planned** (the cache plan's 5b.1 Done note): `trials_table` renamed
  `build_trials_table` (7 notebook lines; §1 and §5 here). The notebook's md5 is
  `e0f2ba6c32ead22ebee081a4f0a27e3f`. Next: 5b.2 (the cache plan's §4b).
- **This session's scratchpad** (copy from it first): `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f38b920e-c1b1-4cff-a21c-fa1038947061/scratchpad`:
  `checks/` (`run_5b_1.sh`: Check A, B, C and the comparison; `check_b.py` with 5b.1's names),
  `check_c_5b_1.pkl` (5b.2's reference) with its two figures' JSON, `check_c_5_3.pkl`,
  `check_c_5_2b.pkl`, `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`. A new session's
  `PYTHONPYCACHEPREFIX` is compiled once without `-W error` first (§4's iCloud notes).

**Status (2026-11-07, PR 5 merged; PR 5b planned; the next session starts at §6):**
- **PR 5 is merged** as #23, squashed into `main` as `c3bdee8` (identical to `8a90bf9`, 5.3);
  `feat/bootstrap-replicates` deleted locally and on GitHub. At the close: the non-slow suite
  1393 passed, 1 skipped, 1 xfailed, 19 deselected; mypy 28 files, no issue.
- **PR 5b is on `feat/model2-tuning-methods`** (from `main` at `c3bdee8`): its plan is the cache
  plan's §4b (5b.1 the rename, 5b.2 the joint method in the EDA, 5b.3 the reading); the order
  after it is §6's.
- **The scripts and pickles to copy first** (it may vanish on a restart; then rewrite them from
  §4): `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/095bc943-e3e7-4192-9f55-ee2e42ef19ba/scratchpad`:
  `checks/` (`run_5_3.sh`: Check A, B, C and the comparison; `check_c.py` takes `<copy>
  <out.pkl> check_c_3_1l.pkl check_c_3_4_first.pkl check_c_5_2b.pkl`), `check_c_5_3.pkl` (the
  reference) with its two figures' JSON, `check_c_5_2b.pkl`, `check_c_3_1l.pkl`,
  `check_c_3_4_first.pkl`; `probes/view_5_3.py` and `viewer/forest_5_3.py` (5.3's forest plot on
  the real cache).

**Status (2026-11-07, 5.3 done, before the user's commit):**
- **5.3 is implemented as planned** (the cache plan's 5.3 Done note): `selection_metric = "rmse"`
  (section 2, pinned) → `SELECTION_METRIC`; the runs keep point scores; a cell picks each
  model's best run by the validation composite and bootstraps the two (`best_runs_val_scores_df`,
  `best_replicate_scores`, `best_model1`, `best_model2`); `forest_figure` and the forest plot.
  The notebook's md5 is `9a66a347ed3fc928f14a43bde04da1b9`.
- **This session's scratchpad** (copy from it first):
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/095bc943-e3e7-4192-9f55-ee2e42ef19ba/scratchpad`:
  `checks/` (5.3's: `check_b.py`, `check_c.py` with argv[5] the 5.2b pickle, `compare.py` on the
  shared columns, `run_5_3.sh`, `mutate_5_3.py`, `run_mutants_5_3.sh`), `new_cells/`, the
  pickles `check_c_5_3.pkl` (5.4's reference) with its figures' JSON, `check_c_5_2b.pkl`,
  `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`, `probe_5_2.pkl`.

**Status (2026-11-07, 5.3 planned, not implemented):**
- **5.3 is planned** in the cache plan's §4 (its 5.3 block, "Planned 2026-11-07"):
  - the `n_resamples` measurement is done, and 1000 is kept;
  - the user changed the plan: each model's best run is chosen by one configurable selection
    metric (RMSE by default) on its validation point score; only the two best are bootstrapped;
    one `forest_figure` function draws them;
  - the plan awaits approval in the next session; nothing in the repo changed but the two
    docs; 5.4 is re-scoped.
- **The 2026-11-07 session's scratchpad** (copy from it first):
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6c4b7827-eaf3-4b57-8720-9133a2e32b80/scratchpad`:
  `checks/`, `probes/` (with `probe_5_3.py`), the pickles `check_c_5_2b.pkl` (5.3's Check C
  reference), `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`, `probe_5_2.pkl`, and
  `probe_5_3.log`, `probe_5_3_bounds.csv`.

**Status (2026-11-06, 5.1 and 5.2 committed):**
- **PR 5 is on `feat/bootstrap-replicates`** (from `main` at `30bd4f7`, PR 4's merge #22):
  `466534e` this handoff after the merge, `571f721` 5.1 (`scoring.evaluate` →
  `compute_metrics`), `4cfe502` 5.2 (the bootstrap evaluator returns its replicates; each
  score's `mean`, `median`, `sd` and interval computed in the notebook). §2's "PR 5" block has
  the details; the cache plan's 5.1 and 5.2 Done notes the full record.
- **Next: 5.3** (the forest plots and the `n_resamples` measurement), then 5.4 (RMSE compares;
  the paired difference), then closing PR 5.
- The notebook's md5 is `d4a361a5535aaefd89b9dccd4f99e282`. The user's real study cache is
  `studies/` in the repo (git-ignored; 25 studies at 100 trials): a click loads it in about 7 min.
- **This session's scratchpad** (copy from it first; it may vanish on a restart):
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6399f8d3-96a2-49b3-a707-91be30c7b8b4/scratchpad`: `checks/` (the scripts, §4), `check_c_5_2b.pkl` (5.3's Check C reference) and
  `probe_5_2.pkl` (the 100-trial runs' fitted models, for 5.3's `n_resamples` probe).


**For:** the session that continues PR 5 of
[NOTEBOOK_CACHE_EVALUATION_PLAN.md](NOTEBOOK_CACHE_EVALUATION_PLAN.md), the bootstrap
replicates and the comparison metric (5.1–5.4), at 5.3. That plan holds the user's additional
changes, planned 2026-11-04 as PRs 4–7: the tuning budget and the study cache, the bootstrap
replicates and RMSE as the comparison metric, the notebook split, SHAP per cohort and the test
evaluation; decisions D31–D39.

PR 3 of [NOTEBOOK_METRICS_LOOP_EDA_PLAN.md](NOTEBOOK_METRICS_LOOP_EDA_PLAN.md) is closed (3.3,
2026-11-05):
- its EDA is built and read (3.1a–3.1l, 3.2, 3.2b);
- section 6 keeps each run's best model and its bootstrap intervals (3.4);
- the review's F2 is fixed; F1 and F5 are fixed in the docs.

The metrics plan's three PRs:
- PR 1, the metrics in `scoring`: merged as #18 into `feat/experiment-notebook`, which #19
  merged into `main`;
- PR 2, the runs in loops scored on every metric: merged as #20, squashed into `main` as
  `16773a5`;
- PR 3, the objective EDA: merged as #21, squashed into `main` as `0c94f16`.

The cache plan's PR 4, the study cache: merged as #22, squashed into `main` as `30bd4f7`.
PR 5 is on **`feat/bootstrap-replicates`**, created from `main` at `30bd4f7`.

MLflow stays deferred; E11's final evaluation is the cache plan's PR 7.

The next session starts at §6.

**Written:** 2026-10-29 after the tuning plan's T5; **rewritten** 2026-10-31 at the end of PR 2
(2.1–2.5); **updated** 2026-10-31 after PR 2's merge (#20), for a new session; **updated**
2026-11-01 in PR 3 (§2b, §6), for a new session; **updated** 2026-11-01 after 3.1h–3.1j (§1, §2b,
§3, §4, §6), for a new session; **updated** 2026-11-02 after 3.1k, 3.1l and 3.2b (§1, §2b, §4,
§5, §6), for a new session on section 6; **updated** 2026-11-04 after 3.4 (§2b, §4, §5, §6), for
a new session on the user's additional changes; **updated** 2026-11-04 again after those changes
were planned (§1's "For", §2b, §4, §6; the plan is NOTEBOOK_CACHE_EVALUATION_PLAN.md), for the
session that does 3.3 and starts PR 4; **updated** 2026-11-05 at PR 3's close (3.3: the header,
§2, §2b, §4, §5, §6), for the session that starts PR 4; **updated** 2026-11-05 after PR 3's
merge (#21, `0c94f16`: the header, §2, §2b, §6), as `feat/study-cache`'s first commit; **updated** 2026-11-06 after 5.2 (`4cfe502`: the header, §2's
"PR 5", §3, §4, §6), for the session that continues PR 5 at 5.3; **updated** 2026-11-07 after
5.3's planning (the header, §2's "PR 5", §3, §4, §6), for the session that implements it;
**updated** 2026-11-07 after 5.3 (the header, §1, §2's "PR 5", §4, §5, §6), for PR 5's close and PR 5b; **updated**
2026-11-07 after PR 5's merge (#23), as `feat/model2-tuning-methods`' first commit; **updated** 2026-11-07 at PR 5b's close (the header, §2's "PR 5b", §6 and its prompt), for the session that starts PR 6; **updated** 2026-11-07 after PR 5b's merge (#24), as `refactor/two-notebooks`' first commit. The detailed history is in the metrics
plan (§2 M1–M14, §4 2.1–2.5, §5 3.1–3.4 and 3.3 with each
sub-task's "Done" note), in [NOTEBOOK_TUNING_PLAN.md](NOTEBOOK_TUNING_PLAN.md) (§0 D1–D30) and in
git. Re-verify every fact here against the code of the day.

## 1. What exists

**The objective EDA notebook** (`notebooks/02_objective_eda.py`, since 6.2; D41): sections 1–5
below, copied, with the settings it reads (the 7 of the study directory's name; not
`selection_metric`, `n_resamples`, `alpha`, `n_repeats`, `n_shap_*`), its imports without the
inspection's, the metrics cell without `SELECTION_METRIC`; its text the setup's description (section
4's stale check text removed; "section 6" the tuning notebook; D40 in section 5). Its test is
`tests/characterization/test_objective_eda_notebook.py` (7: the printed lines, the seed override,
the tuning-cell guard, the study's name, `build_trials_table` on an in-memory study: F3).

**The tuning notebook** (`notebooks/03_hyperparameter_tuning.py`, since 6.3; D41). It holds:
- sections 1–4 below with the same code, each header with one sentence pointing to the EDA;
- the five section-5 cells section 6 reads (the imports, the metrics without
  `EDA_OBJECTIVES`, `COHORTS`, the `tuner` with `build_study_name`, the fixed classifier),
  placed after the tuning's markdown;
- section 6 below, numbered **5** ("section 5" in its comments now the objective EDA). Its
  markdown is one paragraph since PR 6's close (the user removed the long description in
  `abd8960`): the studies, the best-run rule, the bootstrap, the inspection. marimo's trim left
  `best_replicate_scores` and `best_forest_figure` unexported (5.4's reader will export the
  first again).
- **Since 7.0 (D40, D42, F4)**, which supersedes the coordinate-descent items of the list below:
  - the setting `objective_metric = "rmse"` (section 2, in both notebooks) becomes
    `OBJECTIVE_METRIC` (the metrics cell, if/elif/raise), which the tuner takes;
  - Model 2 is `MODEL2_RUN_SETTINGS` (16: total family → classifier → exposure on/off), a
    button, and one loop cell (`tuner.tune_total_times_probability_model`, seeded `seed + i`,
    stored as `total_times_probability_joint__…`), which builds `MODEL2_RUNS`. The records keep
    Model 1's fields with the pair's three settings; `n_complete`, `n_failed` and `seconds` are
    the one study's;
  - the coordinate-descent cells, `MODEL2_TOTAL_RUNS`, `MODEL2_PROBABILITY_RUNS`, the fixed
    classifier and `LogisticParams` are gone from the tuning notebook; the EDA keeps coordinate
    descent and the fixed classifier;
  - F4: a cell in both notebooks defines `find_feature_transformer_name(component, candidates)`
    and `read_hyperparameters(component)`. They are read by `build_trials_table` (the EDA), the
    two run loops and the two runs tables (the tuning);
  - the EDA's two dropdowns default to `tuner.objective_metric.name`;
  - the permutation importance still scores the deviance (5.4 changes it);
  - since 7.0b, the best runs are shown as two tables, one per model, filtered by
    `best_runs_cohort` (a dropdown, default composite) and `best_runs_metrics` (a multiselect,
    default all six);
  - **the model labels, the same in both notebooks** (the user's), replace `model1`, `model2`
    and `model2_joint`:
    - `independent_cohorts`;
    - `total_times_probability` for the joint method;
    - `total_times_probability_coordinate_descent` for the EDA's coordinate descent.

    They label `eda_best_df`'s `model` column, the EDA figure dictionaries' keys,
    `importance_df`, and the best runs (`best_replicate_scores`, `best_runs_val_scores_df`).
    The frames' variable names (`eda_model1_df`, `MODEL2_RUNS`, …) are unchanged.
  - **since 7.1–7.3:** section 5's importance tables per model (`perm_fi_*` on train and
    validation, the mean |SHAP| per cohort) and beeswarm (`beeswarm_figure`, a function since
    7.1c); section 6 the test evaluation (7.2), the reading of the test predictions (7.3) and,
    on the test evaluation's click, the test part explained (7.1c: `test_shap`,
    `test_permutation`, `test_importance_df` and `test_beeswarm_figures` after the test scores;
    `test_waterfall_figures` under the best/worst tables, `test_waterfall_end`,
    `test_waterfall_cohort` and a building dropdown per model, `test_waterfall_buildings`, its
    menus).

Its test is `tests/characterization/test_hyperparameter_tuning_notebook.py` (the old test's 14
and `test_the_two_notebooks_share_one_setup`: the data, the settings, the parts, the folds, the
candidates, the metrics, the tuner, the study names and the fixed classifier equal in both
notebooks). `02_experiments.py` was removed in 6.3. The list below describes its sections,
which the two notebooks now hold: 1–5 in the EDA, 1–4 and 6 (as 5) in the tuning.

**The notebook** (`notebooks/02_experiments.py` until 6.3, marimo; a script run fits nothing):
1. **Data:** the simulator at 150 neighborhoods × 9 buildings (`configs/simulation.yml`, its
   seed 42 unless `simulation_seed` overrides it), the room shares, `X`, `Y` (three cohorts),
   the exposure (`n_apartments`), the groups (neighborhoods); the settings printed and hashed.
2. **Settings:** `seed = 42`, `split_method = "random"`, `test_size = val_size = 0.2`,
   `n_splits = 5`, `n_trials = 100`, `n_startup_trials = 10` (D31, PR 4),
   `selection_metric = "rmse"` (5.3; or `"poisson_deviance"`), `n_resamples = 1000`,
   `n_repeats = 10`, `n_shap_rows = 100`, `n_shap_background = 50`. The sharing flags are run
   settings now (below), not experiment settings.
3. **Split:** train 917 / validation 306 / test 306 rows (`AgeGroupDataset` per part), and
   `cv` / `cv_groups` from the same `Splitter`.
4. **Feature variants:** the declarations of FEATURE_TRANSFORMATIONS.md §8, and each family's
   candidates as data: `COUNT_FEATURE_TRANSFORMERS` and `PROBABILITY_FEATURE_TRANSFORMERS`
   (family → `{name: FeatureTransformer}`).
5. **Section 5, the objective EDA** (PR 3; the metrics plan's 3.1, M10–M13): its text; the
   tuning imports, the metrics cell (also `RMSE` and `EDA_OBJECTIVES = (LOG_LOSS,
   POISSON_DEVIANCE, RMSE)`), `COHORTS` / `PREDICTION_FLOOR`, the `tuner` and
   `MODEL2_FIXED_PROBABILITY_COMPONENT` (moved up from section 6, so every name is defined above
   where it is read); `build_trials_table(study, objective, metric_names, components_by_trial,
   feature_transformer_dict)` (`trials_table` until 5b.1); the button "Run the objective EDA"; Model 1's EDA run
   (`lgbm_poisson`, exposure on, the notebook's flags) and Model 2's (`lgbm_poisson+logistic`,
   exposure on, by coordinate descent), each one study (Model 2: two) per objective through
   `dataclasses.replace(tuner, objective_metric=objective)`, every study seeded `seed`; each best
   refit and scored on validation (`eda_model1_df`, `eda_model2_df`, 12 rows each; 5b.2: Model 2's joint method too,
   `eda_model2_joint_df`, one `tune_total_times_probability_model` study per objective stored as
   `total_times_probability_joint__…`); every trial
   kept as a row of the whole model it scored (`eda_model1_trials_df` 3 × `n_trials` rows,
   `eda_model2_trials_df` 6 × `n_trials`: `id, objective, seconds, state`, the six metrics,
   `feature_transformers` and `hyperparameters` per component; Model 2's with `step`, `total` rows
   holding the fixed classifier, `probability` rows step 1's best total, `id` each study's own
   number; `eda_model2_joint_trials_df` 3 × `n_trials`, no `step`); `eda_best_df` (9 rows: model
   (`model1`, `model2`, `model2_joint`) × objective, `best_id`, `cv_<metric>`, `val_<metric>`);
   `eda_figures` (a plotly figure per model and objective, six stacked panels each; the joint's
   like Model 1's, no step rule); `eda_objective`, an "Objective" dropdown (the tuner's objective
   by default) choosing which objective's three figures are shown, one per model, full width, stacked (3.1k);
   `eda_recorded_metric`, a "Recorded metric" dropdown, and `eda_metric_figures[model, metric]`
   (a box per objective's study with every trial and its best as a star, Model 2's steps grouped,
   the y-axis over the bulk; 3.1l; three per metric since 5b.2); a table cell with the three
   summaries and the three trials tables.
6. **Section 6, tuning and inspection:**
   - **the metrics cell:** `POISSON_DEVIANCE = Metric("poisson_deviance",
     mean_poisson_deviance_loss)` (the tuner's objective, the best-run rule, the permutation
     importance's score), `LOG_LOSS`, and `METRICS`, the six (`poisson_deviance`, `log_loss`,
     `mae`, `rmse`, `wmape`, `bias`; the primary first) for the score tables and the bootstrap;
     `COHORTS`, `PREDICTION_FLOOR`;
   - **the `tuner` cell** (in section 5): `CrossValidationTuner(cv=cv,
     objective_metric=POISSON_DEVIANCE, n_trials=n_trials, n_startup_trials=n_startup_trials,
     n_jobs=n_splits, recorded_metrics=METRICS, storage_dir=studies_dir)`: every trial also
     records its cross-validated score on the six metrics (M12); every study is stored in
     `studies/<data, split, folds, seed, budget>/<step>__<run settings>__objective=…__seed=….log`
     and loaded by a later click (D33, PR 4: `build_study_name` in the same cell; a study run in
     sections 5 and 6 is stored once; delete a file to tune its study again);
   - **Model 1:** `MODEL1_RUN_SETTINGS` (8 entries: 4 count families × exposure on / off, each
     with `share_hyperparams=True`, `share_feature_transformer=False`), a button (marimo's
     clickable control; the cells behind it run only when it is clicked), one loop cell
     (`tuner.tune_independent_cohorts_model`, seeded `seed + i` in the list's order) building
     `MODEL1_RUNS`;
   - **Model 2, by coordinate descent** (D29): a settings cell (`MODEL2_TOTAL_RUN_SETTINGS`, 8
     entries in Model 1's order; `MODEL2_PROBABILITY_RUN_SETTINGS`, logistic then lgbm;
     `MODEL2_FIXED_PROBABILITY_COMPONENT`, logistic `C = 1.0`, no calibration, `glm_base`), a
     button, and three cells:
     - step 1 (`tuner.tune_total_component`, the fixed classifier, `seed + 0 … 7`) →
       `MODEL2_TOTAL_RUNS`;
     - step 2 (step 1's best total by cv read back and fixed; `tuner.tune_probability_component`,
       `seed + 8`, `seed + 9`) → `MODEL2_PROBABILITY_RUNS`;
     - the 16 pairs (each total run × each probability run, read back from their
       `best_params`; `tuner.cross_validate(...)[tuner.objective_metric.name]` as `cv_best`;
       refit and scored; no search) → `MODEL2_RUNS`;
   - **the bootstrap evaluator cell** (3.4, M14): `bootstrap_evaluator =
     BootstrapEvaluator(n_resamples, random_state=seed)` (5.2: no `alpha`; `alpha = 0.05` in
     section 2) and `CI_BOUND_NAMES` (`lower` → `ci95_lower`, `upper` → `ci95_upper`); since
     5.3 only the best-runs cell reads them;
   - **the refit and the scores** (Model 1's loop and Model 2's pairs): the best model fitted
     on the training part; per dataset (train, val) predicted once, `_dataset_scores =
     compute_metrics(...).stack()`, `scores` per dataset, cohort and metric with the one column
     `score` (5.3: no bootstrap in the loops);
   - **the tables**, two per model, shown with `mo.ui.table` (marimo's interactive table: sort,
     filter, pages): the runs (`model1_runs_df` 8 rows, `model2_runs_df` 16: the settings,
     `feature_transformers`, `hyperparameters` per component, `cv_poisson_deviance`,
     `n_complete`, `n_failed`, `seconds`; a pair's counts and seconds its two studies' summed)
     and their scores (`model1_scores_df` 384 × 8, `model2_scores_df` 768 × 6: a row per run ×
     dataset × cohort × metric, `score`);
   - **the best runs** (5.3; no button: it runs once both models' runs exist): each model's
     best run by the validation composite on `SELECTION_METRIC` (`selection_metric`, RMSE by
     default) → `best_model1`, `best_model2`; the two bootstrapped on validation (2 calls, one
     evaluator: the same replicate rows) → `best_replicate_scores` (`{"independent_cohorts":
     …, "total_times_probability": …}`, 1000 rows × (cohort, metric)) and
     `best_runs_val_scores_df` (48 rows: `model` (`independent_cohorts` /
     `total_times_probability`), `family`, `use_exposure` (bool), `cohort, metric, score, mean,
     median, sd, ci95_lower, ci95_upper`; the user's names at the 5.3 review); a sentence naming
     the two and the table;
   - **`forest_figure(scores, metric_name, lower_column, upper_column, rule_at=None)`** (5.3):
     a panel per cohort, a row per model, the dot `score` and the bar its interval
     (`error_x` `array` / `arrayminus`), `rule_at` a vertical line per panel; the forest plot of
     the two best on `SELECTION_METRIC` (`best_forest_figure`);
   - **behind "Inspect the best runs":** the permutation importance (still the deviance until
     5.4) and exact SHAP of `best_model1`, `best_model2` (`importance_df`).

**The run records** (the input of the MLflow runs; the best model only since 3.4, M14):
- **Model 1** (`MODEL1_RUNS`): the run settings (`family`, `use_exposure`, the two sharing
  flags), `feature_transformers` ({cohort: candidate name}), `model` (fitted on training),
  `components` (the objects; `to_dict()` writes each transformer's declaration), `cv_best`,
  `n_complete`, `n_failed`, `seconds` (the study's), `scores` (dataset × cohort × metric:
  `score` only since 5.3; the two best runs' statistics are `best_runs_val_scores_df`'s).
- **Model 2's step runs** (`MODEL2_TOTAL_RUNS`, `MODEL2_PROBABILITY_RUNS`): their settings,
  `feature_transformers`, `component` (the best, the object step 2 and the pairs take),
  `cv_best`, `n_complete`, `n_failed`, `seconds`.
- **Model 2's pairs** (`MODEL2_RUNS`): `total_family`, `probability_family`, `use_exposure`,
  `feature_transformers` (the two steps'), `model`, `components`, `cv_best` (the pair's
  cross-validated objective), `n_complete`, `n_failed`, `seconds` (its two studies' summed),
  `scores`.
- No `trials`, `best_params`, `seed` or `y_min`: section 5 studies the trials; the model holds
  the rest.

**The packages it uses**, each with its guide:
- [`hyperparameter_tuning`](HYPERPARAMETER_TUNING.md): records, search spaces, builders (the
  joint suggest functions and `suggest_count_component` / `suggest_probability_component`), the
  tuner (a tune method per model, and `tune_total_component` / `tune_probability_component`;
  `storage_dir` and each call's `study_name` store a study in Optuna's journal file and load it
  when complete, PR 4), aggregation. No `fit_and_score` (D30).
- `scoring`: the six metric functions, `Metric`, and `compute_metrics(y_true, y_pred,
  metrics, cohorts="composite")` (D35, 5.1; `evaluate` until then).
- [`inspection`](MODEL_INSPECTION.md): `BootstrapEvaluator.evaluate(y_true, y_pred, groups=None,
  *, metrics, cohorts="composite")` (the caller predicts; since 5.2 the replicates, one row
  each, the caller computing the statistics),
  `PermutationImportance`, `ShapExplainer`.
- `modeling` ([Model 1](INDEPENDENT_COHORT_MODELS.md), [Model 2](TOTAL_TIMES_PROBABILITY_MODEL.md)):
  fit and predict; no `evaluate` (D30).
- [`splitting`](SPLITTING.md), `feature_engineering` ([FEATURE_TRANSFORMATIONS.md](FEATURE_TRANSFORMATIONS.md)).
  MLflow is not used yet; the old `tracking/` package belongs to the old stack.

## 2. State

### PR 7 (2026-11-12, closed: merged as #26, `574287e`; `feat/test-evaluation`)

- **Commits** (from `main` at `f9c92a5`):

  | commit | sub-task |
  |---|---|
  | `7e148d1` | the handoff after PR #25's merge (the branch's first commit) |
  | `a74b2ff` | 7.0: Model 2 by the joint method, RMSE as the objective, F4, the labels (committed under 7.0b's message) |
  | `8ef9b3f` | 7.0b: the best runs' two tables and their filter, the index fix; the EDA's empty cell removed |
  | `b790457` | the handoff after 7.0b |
  | `f0d240c` | 5.4a: `forest_figure` redesigned, `ridge_figure` behind a "Plot" switch (with the user's `metric_name` edit) |
  | `96030f1` | 5.4b: the paired difference (its own switch and menu), the runs' "Metric" menu, the importance on `importance_metric` |
  | `0316c06` | 7.2: the best runs refit on train + validation, scored once on the test part (with marimo's trims) |
  | `19e69ec` | 7.3: the test predictions read: each model's best and worst buildings, true against predicted counts, a neighborhood's counts, shares and scores |
  | `834e754` | the handoff after 7.3 |
  | `a47a748` | 7.1a: `PermutationImportance` returns scikit-learn's result; the callers build the frame |
  | `57fd52a` | 7.1b: SHAP per cohort, the tables and the beeswarm (with marimo's save from the user's session) |
  | `9779eb2` | 7.1c: the test part explained; 7.1b's save undone (with marimo's save from the user's session) |
  | `aaf7196` | 7.1d and 7.1e (one commit): the permutation importance drawn, per cohort under a Cohort menu; the scatter by the true total, the shares' n; 7.1c's save undone |
  | `4b279fb` | PR 7 closed: the checks on HEAD, the cache plan's status, this handoff for after the merge |

  The merge: #26, squashed into `main` as `574287e`, identical to `4b279fb`; the branch
  deleted locally and on GitHub. `feat/mlflow-runs` starts from it.
- **7.0's Check C baselines** (superseded on 2026-11-20 for the 16 with a LightGBM component,
  and the LightGBM deviance baselines, Model 1's 4 and run 0's: the status of that date at the
  top) (3 trials, both sharing flags off; the cv RMSE) are in the cache
  plan's 7.0 Done note:
  - Model 1, exposure on / off: `lgbm_poisson` 4.4495 / 4.5284, `lgbm_gaussian` 4.4543 /
    4.5563, `poisson_glm` 4.7888 / 5.0400, `nb2` 4.5570 / 5.0545;
  - Model 2: the 16 joint runs, run 0 4.4258 (the EDA's joint value).

  At 3 trials the RMSE studies draw the deviance studies' params, so §2's old deviance baselines
  still hold for those draws (since 2026-11-20 only for the GLM and NB2 ones).
- **The 100-trial click** is in the cache plan's 7.0 Done note: 898 s resumed, the studies' own
  seconds summed to 271 for Model 1 and 880 for Model 2. The best runs are in the status at the
  top.

### PR 6 (2026-11-08, closed: merged as #25, `f9c92a5`; `refactor/two-notebooks`)

- **Commits** (from `main` at `39dd1aa`):

  | commit | sub-task |
  |---|---|
  | `67a12f4` | the handoff after PR #24's merge (the branch's first commit) |
  | `4568a5d` | 6.1 the shared setup's design: duplicated (D41) |
  | `20557f8` | 6.2 `02_objective_eda.py` and its test (F3) |
  | `4344071` | D42 recorded: RMSE to tune and select, with 7.0 |
  | `abd8960` | 6.3 `03_hyperparameter_tuning.py`, the equality test; `02_experiments.py` removed |
  | `e2cab60` | PR 6 closed: the tuning section's summary; this handoff for PR 7 |

  The merge: #25, squashed into `main` as `f9c92a5`, identical to `e2cab60`; the branch
  deleted locally and on GitHub (`git branch -D`: `-d` refuses a squash-merged branch).

- **The notebooks:** `notebooks/02_objective_eda.py` (sections 1–5) and
  `notebooks/03_hyperparameter_tuning.py` (sections 1–4 and the tuning as 5). The user's edits:
  - in 6.2, `rows` renamed `trial_records` and a cell showing `eda_best_df` sorted by objective;
  - in `abd8960`, the tuning section's long description removed (the close adds one paragraph)
    and marimo's trim of two returns (`best_replicate_scores`, `best_forest_figure`; Check C's
    copy restores them).
- **The decisions:** D41 (the setup duplicated; the EDA its described copy; a test pins the two
  equal) and D42 (RMSE tunes and selects through `objective_metric`, with 7.0). F3 is done (a
  test of `build_trials_table`); F4 moved to 7.0.
- **The checks of each sub-task** are in the cache plan's 6.1–6.3 Done notes; the close's in the
  status at the top.

### PR 5b (2026-11-07, closed: merged as #24, `39dd1aa`; `feat/model2-tuning-methods`)

- **Commits** (from `main` at `c3bdee8`):

  | commit | sub-task |
  |---|---|
  | `fef07bc` | the plan (the cache plan's §4b) and this handoff (the branch's first commit) |
  | `82ccac2` | 5b.1 `trials_table` renamed `build_trials_table` |
  | `0b25ede` | 5b.2 the joint Model 2 method in the objective EDA; section 5's text |
  | `537ff7c` | 5b.3 the reading at 100 trials; D40 |
  | `58ed000` | PR 5b closed; this handoff for PR 6 |

- **The notebook's EDA since 5b.2:** `eda_model2_joint_df`, `eda_model2_joint_trials_df`,
  `model2_joint` in `eda_best_df` (9 rows), the figures (a third per display) and the tables;
  the joint studies stored as `total_times_probability_joint__…` (3 in the user's cache since
  5b.3, which now holds 28 files).
- **The joint EDA's Check C values** (3 trials, log loss / deviance / RMSE): 1.0833 / 2.1543 /
  4.4258.
- **5b.3's reading** (100 trials) is the cache plan's 5b.3 Done note; the decision is D40.
- **The checks** of each sub-task are in its Done note; the closing checks in the status at the
  top.

### PR 5 (closed: merged as #23, `c3bdee8`; `feat/bootstrap-replicates`)

- **Commits** (from `main` at `30bd4f7`):

  | commit | sub-task |
  |---|---|
  | `466534e` | the handoff after PR #22's merge (the branch's first commit) |
  | `571f721` | 5.1 `scoring.evaluate` renamed `compute_metrics` (D35) |
  | `4cfe502` | 5.2 the bootstrap evaluator returns its replicates (D36); `mean`, `median`, `sd`, interval in the notebook |

- **5.1 (a rename only):** `scoring.py`, `bootstrap.py`'s call and docstrings, `test_scoring.py`
  (its import, calls and two test names), the notebook's import cell, four cells' inputs and
  four calls, the current guides; D30 got a note. Checks: the suite 1392 passed; Check C equal
  to 4.3's run exactly.
- **5.2:** `BootstrapEvaluator(n_resamples, random_state=None)` without `alpha`; `evaluate`
  returns one row per replicate, a `(cohort, metric)` column MultiIndex; the draws unchanged
  (a test pins the old implementation's mean and bounds). The notebook's two loops (Model 1's
  runs, Model 2's pairs): `_replicate_scores = bootstrap_evaluator.evaluate(...)`, then one
  frame per dataset, `score, mean, median, sd, ci95_lower, ci95_upper` (`sd` pandas' `std()`,
  `ddof=1`; the bounds `quantile(alpha / 2)`, `quantile(1 - alpha / 2)`); the records' `scores`
  keep those statistics, not the replicates (the tables and the best-run rule read them).
  The scores tables: 384 × 13, 768 × 11.
- **5.2's resampling-unit probe** (the 100-trial best models, validation, 1000 replicates,
  seed 42; 306 rows in 129 neighborhoods, median 2 rows, 37 with one row): the composite's 95%
  width, rows / whole neighborhoods / rows within neighborhoods: Model 1 deviance 0.507 / 0.542
  / 0.380, RMSE 1.006 / 1.095 / 0.582; Model 2 deviance 0.488 / 0.493 / 0.360, RMSE 0.885 /
  1.024 / 0.582. The user kept the two designs (rows, whole groups). One bootstrap call (6
  metrics × 4 cohorts, 1000 replicates) takes 6.2 s.
- **5.2's checks:** `test_inspection_bootstrap.py` 24 under `-W error`; the non-slow suite 1393
  passed, 1 skipped, 1 xfailed, 19 deselected; mypy 28 files; two mutations caught;
  MODEL_INSPECTION.md's blocks rerun, output unchanged; Check A (the notebook test 14, ruff 15,
  the two hunks, `marimo check`), B; Check C (414 s) equal to 5.1's run, `mean` at rtol 1e-12
  (pandas sums in another order: at most 1.4e-14 relative), `median` and `sd` checked against
  the replicates.
- **5.3's planning (2026-11-07; HEAD `6013339`, the notebook's md5 unchanged):**
  - **The `n_resamples` probe** (`probes/probe_5_3.py` on `probe_5_2.pkl`, read-only):
    validation, whole neighborhoods, seeds 42–46. The bounds' SD over seeds as % of the
    interval's width: at most 4.6% at 1000, 1.5% at 10,000 (the best models and their paired
    difference, the deviance and RMSE, per cohort and the composite). One call takes 6.9 s at
    1000 and 69.1 s at 10,000. **The user kept 1000.**
  - **The best runs:** Model 1's is the same by either metric (`lgbm_poisson`, exposure on).
    Model 2's is `lgbm_gaussian+logistic`, exposure on, by deviance and `lgbm_poisson+logistic`,
    exposure off, by RMSE (RMSE 4.5393 against 4.5388, within noise). `score` lies inside its
    interval in all 1152 rows. The composite paired difference contains 0 under both rules.
  - **The user's answers:**
    - one selection metric, a notebook setting (RMSE by default, the deviance the
      alternative), on the validation point score;
    - only the two best models bootstrapped, on every metric; the other runs keep point scores;
    - one `forest_figure` function, its metric a parameter (Model 1's and Model 2's tables
      share a shape: a second function only if they differed);
    - n_resamples 1000.
  - **The user's question, answered in the chat and recorded in the cache plan's 5.3:**
    bootstrap or point estimate to choose? The point estimate: the bootstrap's mean ranks the
    same; the bootstrap measures uncertainty; cv is no fairer, since each run was tuned on it;
    the chosen score is optimistic, and the test part gives the fair one.
  - **The plan** is the cache plan's 5.3 block; the user stopped before approving it, to
    implement in a new session.
- **5.3, done (2026-11-07; uncommitted at the stop, HEAD `1af184a`):** as planned (the cache
  plan's 5.3 Done note). Files: `notebooks/02_experiments.py` (the settings, the metrics cell,
  the evaluator's comment, the two loops, the two captions, three new cells, the inspection's
  selection cell removed, section 6's text); `tests/characterization/test_experiments_notebook.py`
  (the pin); the cache plan; this handoff. The checks are in the Done note.

### PR 4 (2026-11-06, closed: merged as #22, `30bd4f7`)

- **Commits on `feat/study-cache`** (from `main` at `0c94f16`; after the squash-merge GitHub
  keeps them under #22, and the docs cite them by hash):

  | commit | sub-task |
  |---|---|
  | `9662010` | the handoff after PR #21's merge (the branch's first commit) |
  | `a16c218` | 4.1 the budget: `n_trials = 100`, `n_startup_trials = 10` (D31, D32) |
  | `3806c70` | 4.2 `CrossValidationTuner.storage_dir` and each tune method's `study_name` |
  | `6e5aa3a` | the fix: a stored study is loaded without writing to its file (`load_study`) |
  | `383ee53` | 4.3 every study cached in a journal file named by its run settings |

- **The merge:** #22, squashed into `main` as `30bd4f7`, identical to `383ee53`;
  `feat/study-cache` deleted locally and on GitHub. A squash-merged branch is deleted with
  `git branch -D` (`-d` refuses).

- **4.1's checks:** Check A, B; Check C (410 s) equal to `check_c_3_3_fix.pkl` (`check_c_4_1.pkl`).
- **4.2** (the user's answers, the cache plan's 4.2):
  - a partial study file is deleted and rerun from its seed (a resumed study is not the seeded
    run);
  - `seconds` is the study's run, stored in the study and returned on load;
  - a loaded study skips `optimize` by an explicit branch;
  - no save switch: the cache is always used.

  Its checks: the module 21 passed under `-W error`; the non-slow suite 1391 passed, 1 skipped,
  1 xfailed, 19 deselected; mypy 28 files; three mutations caught; two 100-trial studies load
  in 0.02–0.03 s; Check C (460 s) equal to 4.1's (`check_c_4_2b.pkl`).
- **4.3, done** (the cache plan's 4.3 has the design, the user's answers and the Done note),
  committed as `6e5aa3a` and `383ee53`. The changes:
  - `notebooks/02_experiments.py`:
    - section 1's two cells export `project_root` and `config_hash`;
    - the tuner cell builds `studies_dir` (`studies/data=<hash8>__split_method=…__test_size=…__val_size=…__n_splits=…__seed=…__n_trials=…__n_startup_trials=…`),
      passes `storage_dir=studies_dir`, defines `build_study_name(step, run_settings,
      objective_name, study_seed)` and shows the directory;
    - every tune call passes `study_name`: steps `independent_cohorts`,
      `total_times_probability_coordinate_descent_total`,
      `total_times_probability_coordinate_descent_probability` (the user's renames of
      `name_study`, `model1`, `model2_coordinate_descent_*`). The EDA's Model 1 run settings are a
      dict in section 6's key order, so the two studies both sections run are stored once;
    - section 5's text (a storage paragraph) and section 6's (one sentence);
    - the EDA's two figure cells end in a bare `return` (marimo's trim, kept by the user);
  - `.gitignore`: `studies/`;
  - `src/.../hyperparameter_tuning/cross_validation.py`: a complete stored study is opened with
    `load_study` (read only) and returned; `create_study` only creates (the first Check C found
    `create_study(load_if_exists=True)` appending a line to every loaded file);
  - `tests/unit/test_hyperparameter_tuning_cross_validation.py`: the load test checks the file's
    bytes;
  - `tests/characterization/test_experiments_notebook.py`:
    `test_a_study_is_named_by_the_settings_that_shape_it`;
  - `docs/HYPERPARAMETER_TUNING.md` §6: the notebook's names, the read-only load;
  - `docs/NOTEBOOK_CACHE_EVALUATION_PLAN.md`: 4.3 ticked with its Done note;
  - this handoff.
- **4.3's checks:** the tuning module 21 passed under `-W error`, two mutations caught; the
  non-slow suite 1392 passed, 1 skipped, 1 xfailed, 19 deselected; mypy 28 files; Check A (the
  notebook test 14, ruff 15, the two hunks, `marimo check`); Check B; Check C twice on one copy
  (435 s, then 398 s loading: every frame equal to 4.2's run, then to the first with `seconds`;
  26 files, unchanged by the load).
- **The 100-trial clicks** (the real notebook, `PYTHONWARNINGS=error`): the first tuned and
  stored 25 studies (8.5 MiB; 27 tune calls, two shared by the EDA and section 6) in 1237 s, no
  failed trial; the second loaded them in 409 s (refits, bootstraps, inspection), every frame
  equal with `seconds`, the files unchanged. Best on validation: Model 1 `lgbm_poisson`, exposure
  on, val 2.1296 (cv 2.1402); Model 2 `lgbm_gaussian+logistic`, exposure on, val 2.1031 (cv
  2.0776). The user's real cache is `studies/` in the repo (git-ignored).
- **The scripts of this session** (if the scratchpad survived, copy from here first):
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6f1d463f-a666-4a6a-be29-7ef29b80079c/scratchpad`:
  `checks/` (`make_copy.py` restores the two figure returns in the copy; `check_cache.py` with
  the new names; `run_all_4_3.sh`, `run_4_3.sh`, `run_clicks.sh`, `run_click.py`,
  `list_studies.py`, `compare_clicks.py`), the pickles `check_c_4_3.pkl` (4.3's run: the
  reference for 5.1), `check_c_4_3_loaded.pkl`, `click_first.pkl`, `click_second.pkl`.

### PR 3 (2026-11-05, closed)


- **Branches (2026-11-05):**
  - PR 3 is merged as **#21**, squashed into `main` as **`0c94f16`** (`feat(notebook): the
    objective EDA; each tuned run keeps its best model and its bootstrap intervals (#21)`). Its
    content is identical to the branch's last commit `92dd12c`, 3.3b's docs commit (`git diff`
    empty).
  - `feat/objective-eda` is deleted, locally and on GitHub.
  - **`feat/study-cache`** (PR 4) was created from `main` at `0c94f16`; its first commit is this
    handoff's update.
  - The user commits, pushes and merges. A squash-merged branch is deleted with
    `git branch -D` (`-d` refuses: git does not see it as merged).
- **The notebook's md5 at PR 3's close:** `95261326e5368bd451607d083a5ab366`.
- **Checks at the end of PR 3** (2.x's numbers below are PR 2's):
  - the non-slow suite 1387 passed, 1 skipped, 1 xfailed, 19 deselected (7 warnings, the old
    stack's);
  - mypy 28 files, no issue;
  - Check A: the notebook test 13 passed, ruff 14 (12 PLR1711, a B018, a RUF059), the user's two
    format hunks (`@@ -158`, `@@ -208`), `marimo check` no issue;
  - Check B;
  - Check C: the 24 baselines below and every assertion of §4, equal to 3.4's run.
- **PR 2 (history):** `main` was at `16773a5` (`refactor(notebook): the runs in loops scored on
  every metric; Model 2 by coordinate descent (#20)`), PR 2 squashed; its content was identical
  to the branch's last commit `eb0da75`. `feat/objective-eda` (PR 3) was created from it.
- **PR 2's commits** (each sub-task's "Done" note is in the metrics plan §4). They live inside
  the squash commit `16773a5`; GitHub keeps them under #20, and the docs cite them by hash:

  | commit | sub-task |
  |---|---|
  | `356246b` | the handoff after PR #18 and #19 (the branch's first commit) |
  | `9463651` | 2.1 a test: a shared choice reaches every fitted cohort model |
  | `b87e68b` | 2.2 Model 1's runs in one loop; the sharing flags as run settings (D27, D28) |
  | `5569d4d` | the handoff after 2.2 and the coordinate-descent measurement |
  | `4c75172` | 2.3a.1 the measurement recorded |
  | `a5a4234` | 2.3a.2 the component suggest functions and tune methods (D29) |
  | `9aed504` | 2.3 Model 2 by coordinate descent in three cells (D29) |
  | `04caa68` | 2.3's record and Model 2's new Check C baselines |
  | `c2843e3` | 2.4 `scoring.evaluate`; the notebook fits, predicts and evaluates; `fit_and_score` gone (D30) |
  | `8195afc` | 2.4b `model.evaluate` gone; the bootstrap takes the predictions and the cohorts (D30) |
  | `0a983cc` | 2.5a the guides, every changed block rerun |
  | `9862669` | the PR review's fixes |
  | `eb0da75` | 2.5b D27–D30, the metrics plan's status, this handoff |

- **The PR's review** (2.5, an independent subagent): no correctness bug; six findings, each
  reproduced; #1, #4–#6 fixed in `9862669`, #2 (the bootstrap does not check `cohorts` for
  duplicates or emptiness) left as is by the user, #3 (this handoff) rewritten here.
- **Checks at the end of PR 2:** the non-slow suite 1385 passed, 1 skipped, 1 xfailed, 19
  deselected (the 6 MLflow warnings of the old stack); mypy (28 files) no issues; Check A: the
  notebook test 13 passed, ruff the same 14 findings, `ruff format --diff` only the user's two
  hunks (`@@ -158`, `@@ -208`), `marimo check` the one empty cell. **The notebook's md5:**
  `b93448f43085733915262656f6ad1387` (read it via `cat notebooks/02_experiments.py | md5`, §4).
- **Check C baselines** (3 trials, both sharing flags off; `cv_best`). Model 1's are those
  recorded since T1.6; Model 2's are its pairs since 2.3 (coordinate descent).

  | Model 1 | exposure on | exposure off |
  |---|---|---|
  | `lgbm_poisson` | 2.1902 | 2.2814 |
  | `lgbm_gaussian` | 2.1906 | 2.3151 |
  | `poisson_glm` | 2.5703 | 2.8776 |
  | `nb2` | 2.2826 | 2.8904 |

  | Model 2 (pairs) | exposure on | exposure off |
  |---|---|---|
  | `lgbm_poisson+logistic` | 2.1306 | 2.1797 |
  | `lgbm_poisson+lgbm` | 2.1502 | 2.1993 |
  | `lgbm_gaussian+logistic` | 2.1777 | 2.2232 |
  | `lgbm_gaussian+lgbm` | 2.1973 | 2.2429 |
  | `poisson_glm+logistic` | 2.2540 | 2.8648 |
  | `poisson_glm+lgbm` | 2.2737 | 2.8845 |
  | `nb2+logistic` | 2.2381 | 2.8615 |
  | `nb2+lgbm` | 2.2577 | 2.8811 |

  Model 2's step runs at 3 trials: totals (on / off) `lgbm_poisson` 2.1361 / 2.1852,
  `lgbm_gaussian` 2.1832 / 2.2287, `poisson_glm` 2.2595 / 2.8703, `nb2` 2.2436 / 2.8670; the
  classifiers, with the best total (`lgbm_poisson`, on), logistic 2.1306, lgbm 2.1502 (each
  equal to its pair with that total). Model 1 with the notebook's flags (`share_hyperparams =
  True`): `lgbm_poisson` 2.1812 / 2.2193, `lgbm_gaussian` 2.2177 / 2.2805, `poisson_glm`
  2.4158 / 2.8685, `nb2` 2.2762 / 2.8707.
- **The 400-trial click:** Model 1 821 s (D20, 2026-10-22: best on validation `lgbm_poisson`,
  exposure on, cv 2.1280, val 2.1254); Model 2 by coordinate descent 752 s (2.3, 2026-10-31: the
  totals 26–70 s each, logistic 61 s, lgbm 309 s; no failed trial; the 16 pairs equal 2.3a.1's
  measurement; best on validation `lgbm_gaussian+logistic`, exposure on, val 2.0759). A full
  click is about 26 min, from 62.

## 2a. Model 2 by coordinate descent (decided and measured 2026-10-31)

The decision is D29; the measurement is the metrics plan's 2.3a.1, kept here as the record.

**Why one round is exact** (probed on the notebook's 5 folds, ≤ 3e-15 on each):
- Model 2's composite Poisson deviance is `D_total / K + 2 (C + N · log_loss) / (n K)`, where
  `D_total` is the total's deviance, `log_loss` the probabilities' per-child multinomial log
  loss, and `C` depends on `Y` alone;
- the prediction is `probabilities × total`, and `y_min` floors the total only; no
  hyperparameter reaches both parts;
- so the joint optimum is the pair of the two separate optima. Within a step the fixed part adds
  the same constant to every trial's value **under a mean aggregator** (`Mean`, the notebook's,
  or `WeightedMean`; not `UpperBound`, whose standard error the fixed part changes: the PR's
  review, reproduced). Step 1 may therefore fix the cheapest classifier;
- the argument is the Poisson deviance's: under another objective (RMSE, the log loss) the
  composite does not split this way, and a step is the best part given the other (§6, PR 3).

**Measured (400 trials, `PYTHONWARNINGS=error`; a scratchpad probe built from the package's
public pieces, then reproduced by the notebook's cells in 2.3).** The comparison with D20's joint
results:

| Pair | Exposure | cv joint | cv coordinate | val joint | val coordinate |
|---|---|---|---|---|---|
| lgbm_poisson+logistic | on / off | 2.0489 / 2.0878 | 2.0622 / 2.0813 | 2.1285 / 2.1777 | 2.0965 / 2.1963 |
| lgbm_poisson+lgbm | on / off | 2.0809 / 2.0976 | 2.0769 / 2.0960 | 2.1775 / 2.1679 | 2.1256 / 2.2254 |
| lgbm_gaussian+logistic | on / off | 2.0715 / 2.1336 | 2.0706 / 2.1094 | 2.1256 / 2.2040 | 2.0759 / 2.1721 |
| lgbm_gaussian+lgbm | on / off | 2.0962 / 2.1483 | 2.0853 / 2.1241 | 2.1202 / 2.2304 | 2.1050 / 2.2012 |
| poisson_glm+logistic | on / off | 2.2418 / 2.8511 | 2.2418 / 2.8511 | 2.1749 / 3.0380 | 2.1749 / 3.0378 |
| poisson_glm+lgbm | on / off | 2.2562 / 2.8656 | 2.2565 / 2.8658 | 2.2019 / 3.0672 | 2.2039 / 3.0669 |
| nb2+logistic | on / off | 2.2289 / 2.8457 | 2.2290 / 2.8457 | 2.1848 / 3.0489 | 2.1838 / 3.0489 |
| nb2+lgbm | on / off | 2.2479 / 2.8633 | 2.2437 / 2.8604 | 2.2132 / 3.0780 | 2.2128 / 3.0779 |

- **cv** (the objective): better in 9, the same in 6 (≤ 0.0005), worse in 1 (within the 0.02
  noise); the mean −0.004. **val:** better in 7, the same in 6, worse in 3 (one beyond the noise,
  holdout noise by its cv).
- **Why it is faster:** the classifier does not depend on the total, yet the joint design
  searched it in each of its 8 studies per classifier family: 3200 LightGBM-classifier trials,
  against 400 now; step 1's classifier is the cheapest fit. 6400 trials became 4000.
- **Step 2 does not depend on which total is fixed** (probed): with a cheap `poisson_glm` total
  fixed, step 2's logistic study picked the same `best_params` to the last digit, its values
  shifted by a constant. The user kept step 2 on the best total (its values are real pairs' cv).
- Optuna's `PartialFixedSampler` raises `ExperimentalWarning` under `-W error`, so the fixing is
  done in the package's code.

## 2b. PR 3 (closed 2026-11-05)

- **Commits on `feat/objective-eda`** (each sub-task's Done note is in the metrics plan §5; after
  the squash-merge GitHub keeps them under the PR, and the docs cite them by hash):

  | commit | sub-task |
  |---|---|
  | `55a9196` | the handoff after PR #20's merge |
  | `55dbb88` | 3.1a `RMSE` named; `EDA_OBJECTIVES` |
  | `17680ac` | 3.1b the EDA as section 5; Model 1's EDA run |
  | `1eab956` | 3.1c Model 2's EDA run, by coordinate descent |
  | `fecac25` | 3.1d the EDA's design and evidence (M10, M11) |
  | `c1cad4a` | 3.2 the 400-trial click and its reading; the deviance stays the objective |
  | `40ea139` | the log loss checked; the objectives cross-validated on every metric |
  | `ed9b5d5` | 3.1e every trial records every metric (`src`; M12) |
  | `4afb834` | 3.1f the trials tables |
  | `5c52a8a` | the handoff for 3.1h–3.1j |
  | `b3b2b4b` | 3.1h plotly 7.1.0 in the `notebook` group |
  | `b3b1c49` | 3.1i every trial as a row of the whole model; 3.1g removed |
  | `b4a0b77` | 3.1j the summary of the best models and the plotly figures; the handoff |
  | `52fa06d` | 3.1k the figures one column per model, the objective in a dropdown; 3.1l the objectives compared on a recorded metric |
  | `2d159c4` | 3.2b the trials read (docs) |
  | `36c6bbc` | the handoff for the section-6 session |
  | `afcd6f9` | 3.4 each run's best model, its transformers' names and its bootstrap intervals; a runs table and a scores table per model (M14) |
  | `b7da88d` | the handoff for the session on the user's additional changes |
  | `a006995` | the plan for PRs 4–7, the docs index, this handoff: for the session that does 3.3 |
  | `aa1e267` | 3.3a the review's F2: the "probability step" label once (subject typed `ix(notebook): …`) |
  | `92dd12c` | 3.3b PR 3 closed: the deviance kept; F1, F5; the stale sections; this handoff for PR 4 |

- **3.3 (2026-11-05):** no code change (D34). The review (3.3a), an independent subagent over
  `main..HEAD` at `a006995`, found no correctness bug and five findings, each reproduced twice:
  - F1: HYPERPARAMETER_TUNING.md named the removed `best_df` and said a run keeps every trial;
    fixed in 3.3b;
  - F2: Model 2's EDA figures printed the "probability step" label in all six panels; fixed in
    `aa1e267`, one `add_annotation` in the top panel;
  - F3, F4: left for PR 6 (§5);
  - F5: 3.1k's and 3.1l's commit lines named commits that do not exist; fixed in 3.3b.

  3.3b also replaced the stale "section 5" for the tuning: sections 5 and 6 run the tuner; the
  package was rebuilt from "the tuning section (then 5, now 6)", in README.md, docs/README.md,
  SPLITTING.md, HYPERPARAMETER_TUNING.md, MODULE_REFERENCE.md and the package's docstring.
  Checks on `a006995`: Check A, B, and Check C (396 s) equal to `check_c_3_4b.pkl` exactly. On
  `aa1e267`:
  - Check A, B;
  - Check C (400 s) every frame and record equal, Model 2's figures' labels 6 → 1;
  - both mutations caught by the new assertion.

  The notebook's md5 is `95261326e5368bd451607d083a5ab366`.

- **The planning session (2026-11-04, after `b7da88d`):** the user's seven changes were planned
  as PRs 4–7 in NOTEBOOK_CACHE_EVALUATION_PLAN.md with the decisions D31–D39 (its §0: the budget
  100 / 10, Model 2 by coordinate descent, the study cache by Optuna's journal files, the
  deviance kept as the objective with RMSE the comparison metric, `compute_metrics`, the bootstrap
  returning its replicates, two notebooks, SHAP per cohort, the test evaluation per E11). 3.3's
  checks ran on `b7da88d`: the non-slow suite 1387 passed, 1 skipped, 1 xfailed, 19 deselected
  (7 warnings, the old stack's); mypy 28 files, no issue; notebook md5
  `676212a808f6c1f87f7926a58b3bffe6`. Nothing was implemented then; 3.3 followed on 2026-11-05
  (above). The objective's evidence is D34; the user leaned to RMSE for both and chose the deviance
  on the EDA's numbers.

- **3.4 (2026-11-02–04, `afcd6f9`):** notebook md5 `676212a808f6c1f87f7926a58b3bffe6`. Its
  checks: the notebook test 13 passed; ruff 14 (none new); the two format hunks; `marimo check`
  no issue; Check B; Check C (3 trials, 405–500 s) with 3.4's assertions (§4); four mutations
  caught (the pairs' seed + 1, the transformer-name lookup inverted, the bounds swapped, a
  pair's seconds from one study). The user ran section 6 in marimo and approved it ("looks
  good"); a `KeyError: 'n_complete'` they saw first was stale kernel state (a `MODEL2_RUNS` built
  by the cell's older version), gone after a rerun. A 400-trial click is about 5.5 min longer
  than before 3.4 (the bootstrap about 7 s per call: train and val for each of the 24 kept models).

- **3.1i took four versions at the user's notes** (the metrics plan's 3.1i Done note): a
  `components_of` callable with `first_id`; the components set explicitly with one id sequence; a
  merged Optuna study of Model 2's two steps; finally each original trial kept, in the table rows,
  with the component its step held fixed, identified by `step` and its own study's number (§3).
  The user removed the two cells that displayed the trials tables before committing 3.1i.
- **The notebook at 3.1l:** md5 `affd69836a6d72cd453d862c2a2bb527` (3.1k's `8f14ab06395954d3fa6c7772e9de1f18`, 3.1j's `e14384d3ae57cb8b9d44eeffad1e811a`; `cat
  notebooks/02_experiments.py | md5`); `src` unchanged since 3.1e (`ed9b5d5`).
- **Checks at 3.1j:** the non-slow suite 1387 passed, 1 skipped, 1 xfailed, 19 deselected (at
  3.1h; `src` unchanged since); Check A: the notebook test 13 passed, **ruff 16** (14 PLR1711, a
  B018, a RUF059), the two format hunks, `marimo check` no issue; Check B; Check C (78 s) with
  3.1i's and 3.1j's assertions (§4); every frame and record equal to a reference run made before
  3.1i; the six figures render in a marimo kernel. The user looked at them (2026-11-02) and asked
  for 3.1k: its checks (the metrics plan's 3.1k) rerun everything above against 3.1j's run.
- **Checks at 3.1l (2026-11-02, the last notebook change):** the notebook test 13 passed; ruff 16
  (none new); the two format hunks; `marimo check` no issue; Check B; Check C (99 s) with every
  assertion of 3.1i–3.1l (§4); every frame and record equal to 3.1j's run exactly; the two
  dropdowns and four figures render; two mutations per sub-task caught. The non-slow suite was
  last run at 3.1h (`src` unchanged since 3.1e): 3.3 reruns it.
- **The 400-trial EDA of 3.2b:** rerun on `52fa06d` (709 s, no warning; 1200 + 2400 trials);
  its reading is the metrics plan's 3.2b. The user saw its figures through a small viewer app
  that loads the figures' JSON (`marimo edit <app>`, no tuning; §4).
- **The EDA's Check C values** (3 trials, `cv_best` by objective log loss / deviance / RMSE):
  Model 1 1.0855 / 2.1812 / 4.4406; Model 2 1.0833 / 2.1340 / 4.3941 (its deviance step 1
  2.1361; under the log loss its total step's trials all tie). Model 2's EDA equals an
  independent recomputation from the two tune methods exactly.
- **The 400-trial EDA (3.2)** and the cross-validated comparison are in the metrics plan's 3.2:
  the deviance-tuned models win every count metric on cv; the Poisson deviance stays the
  objective.

## 3. Decisions (do not re-ask)

The decisions and their evidence are in [NOTEBOOK_TUNING_PLAN.md](NOTEBOOK_TUNING_PLAN.md) §0 (D1–D30)
and the metrics plan §2 (M1–M9); a later one supersedes an earlier one where it says so.

- D1: plain Optuna and a hand-written CV loop. D2–D3, D8, D10–D11, D23, D25: frozen,
  keyword-only records for the params and the components; search spaces hold every Optuna call;
  components hold the transformer object and are read back with `from_params`.
- D6, D12: one study per family combination and exposure, on the composite; LightGBM's two losses
  are families; the exposure a run setting, both arms. D7, D19: the plain mean of the folds, a
  univariate `TPESampler(seed)`, `catch=(RuntimeError,)`; no pruning, no other parallel place.
- D9: an aggregator combines the fold scores, `Mean` by default. D20: `n_trials = 400`,
  `n_startup_trials = 20`; all runs kept (the budget superseded by D31: 100 / 10).
- D21–D22: the package holds the mechanism, the notebook the experiment; `BootstrapEvaluator`
  holds the resampling design and takes the metrics per call. D24: `replication_method` fixed at
  `"weighted"`. D26: `CrossValidationTuner` with a named tune method per model.
- **PR 2 (2026-10-31): D27** the sharing flags are run settings; **D28** the runs in loops over
  run settings (supersedes one cell per run); **D29** Model 2 by coordinate descent, the joint
  method kept; **D30** fitting and evaluating apart (`scoring.evaluate`, no `fit_and_score`, no
  `model.evaluate`; the bootstrap on the predictions, per cohort, the interval alone).
- **PR 3 (2026-11-01), the metrics plan's M10–M13:** M10 the EDA tunes one setting per model
  (`lgbm_poisson`, exposure on), Model 2 by coordinate descent as the full tuning, logistic in its
  step 2, every study seeded `seed`; M11 the EDA is section 5, before the tuning; M12 every trial
  records every metric (`objective_metric`, `recorded_metrics`, `score_fold`, `cross_validate`,
  `score_trial`; `cv_score` removed); M13 the EDA's outputs (a row per trial of the whole model,
  a summary, plotly figures with stacked panels; no slices, no rank table). The Poisson
  deviance stays the tuner's objective (3.2). The button stays.
- **PR 3's 3.1h–3.1j (2026-11-01), the user's choices:** plotly 7.1.0 in the `notebook` group
  (marimo 0.24's frontend bundles plotly.js 3.8.2, plotly 7 targets 4.1.1; the same figure's JSON
  differs only in the default template's mapbox entries); `trials_table` takes the study and one
  tuple of components per trial, set explicitly in the objective loop with `from_params` (no
  callable, no helpers, no lambda); Model 2's rows keep each original trial with the fixed
  component in the row (no `src` change, no merged study), a `step` column and each study's own
  number; the summary's models `model1` / `model2` as section 6's `best_df`, Model 2's best in its
  `probability` step (the pair the refit holds); the figures' colors from the dataviz skill's
  reference palette (validated), dark mode not selected.
- **The user's choices in PR 2:** step 2 fixes step 1's best total (two loops in sequence), in
  three cells (step 1, step 2, the pairs); the pairs are not timed (`seconds` is a study's
  time); the score tables long, in `mo.ui.table`; the list named `METRICS`; `scoring.evaluate`
  returns a DataFrame and lives in `scoring`; the bootstrap's result always indexed (cohort,
  metric), no `score` column, every cohort bootstrapped in the notebook; the bootstrap's
  `cohorts` not checked (the review's #2); the run settings pinned by a notebook test.
- **Earlier choices** (2026-10-21 onward): `y_min` stays a build argument, recorded once per run
  with the seed; `Aggregator.aggregate_scores` is a named method; `num_leaves` above
  `2**max_depth` stays a known inefficiency (resolved 2026-11-20 by Task B of
  TUNING_NOTEBOOK_REVISION_PLAN.md: `max_depth` is no longer searched); `scoring.Metric` keeps `direction` and `__call__`;
  `Metric.__call__` keeps its `cohort is None` branch; no private helpers, shared ones public in
  `utils.py`; `cohort` is a `str`, not a `Literal`.
- **PR 5 (2026-11-06):** D35 `compute_metrics` (done in 5.1); D36 the evaluator returns its
  replicates, `alpha` the notebook's (done in 5.2); **the two resampling designs stay** (rows,
  whole groups; no `unit` setting: rows within neighborhoods measured 0.36–0.82× as wide, an
  artefact of 1–2-row neighborhoods); the loops' result named `_replicate_scores`; the scores'
  columns `score, mean, median, sd, ci95_lower, ci95_upper` (the user's order); Check C compares
  `mean` at rtol 1e-12, the rest exactly. Commit messages are given in a copyable code block.
- **5.3's planning (2026-11-07):** `n_resamples = 1000` kept (measured); each model's best run
  by one selection metric (a setting, RMSE by default) on the validation point score; only the
  two best bootstrapped; one `forest_figure` function, its metric a parameter; 5.4 re-scoped to
  the paired difference and the importance on the selection metric.
- **PR 5b (2026-11-07):** `trials_table` renamed `build_trials_table` (kept: it rebuilds each
  trial's whole model); the joint Model 2 method compared in the EDA; **D40** section 6 tunes
  Model 2 by the joint method from PR 7 on (supersedes D32: the user's rule, the same results on
  the deviance and on RMSE, so joint; the cost, 16 studies instead of 10, accepted).
- **PR 6 (2026-11-08): D41** the two notebooks duplicate their setup (sections 1–4 and the five
  section-5 cells section 6 also reads); the EDA notebook is the described copy, the tuning
  notebook the same code under short text, its focus the results; a test pins the two copies
  equal (6.3). Not a module, not marimo's `@app.function` (6.1's probes). **D42** RMSE tunes and
  selects (supersedes D34's objective half; the EDA cannot tell the two apart), through a setting
  `objective_metric` (the deviance the alternative), with 7.0 in PR 7.
- **7.0 (2026-11-08), the user's answers:**
  - `MODEL2_RUN_SETTINGS` lists 16 explicit dicts (`total_family`, `probability_family`,
    `use_exposure`), in the order total family → classifier → exposure on/off, the i-th seeded
    `seed + i`. Run 0 is the EDA's joint setting, so its RMSE study is shared.
  - F4: two per-component functions, `find_feature_transformer_name(component, candidates)`
    and `read_hyperparameters(component)`, in one cell copied into both notebooks; the
    equality test pins the copies by behaviour.
  - Both EDA dropdowns default to the tuner's objective; `METRICS` keeps its order (the
    deviance first).
  - The first 100-trial click runs as part of 7.0's checks, on the real cache.
  - Without asking (nothing reads them there): `MODEL2_FIXED_PROBABILITY_COMPONENT` and
    `LogisticParams` left the tuning notebook; the EDA keeps both.
- **7.1 (2026-11-10), the user's answers (all the recommended options) and notes:**
  - `PermutationImportance.compute_importances` returns scikit-learn's result (a `Bunch`); a
    caller that needs a frame builds it (the user's note; 7.1a).
  - The importance table: values only (no ranks), one `mo.ui.table` per model, rows in `X`'s
    order; mean |SHAP| per cohort, and the composite kept as today's computation.
  - The beeswarm: its own "Cohort" menu over two figures (Model 1 first); the three cohorts
    only, no total; a non-numeric column (`school_status`) gray, its level on hover.
  - The waterfalls (7.1c): 7.3's best/worst k test buildings, a building menu per model; every
    test building's SHAP computed once behind its own button.
  - Permutation importance: train and validation in section 5 (the decision and the overfit
    check), **and the test part too** (the user, after first keeping train and validation): in
    7.1c, the refit models, `importance_metric`, reported and never used to choose.
  - Three sub-tasks, `src` first.
- **7.1b's review (2026-11-11), the user's notes and answers:** `perm` → `perm_fi` (the
  permutation feature importance), each split's mean and spread, train first; a category's
  levels a row each in the beeswarm (over one row with a color per level), in gray (the user,
  after first seeing a color per level: a row holds one level, so no low or high); folded into
  7.1b before its commit.
- **7.1c (2026-11-11), the user's answers (all the recommended options):** the waterfall from
  the building's base (shap's form, x zoomed to the steps, the truth in the title, not a rule);
  its own "Cohort" menu (composite = the total, by default); red raises, blue lowers (the
  palette's diverging pair).
- **7.1c's start (2026-11-11), the user's answers:** a beeswarm of the test buildings too,
  through a function (`beeswarm_figure`) that section 5's beeswarm calls as well (over a copied
  cell, or none); marimo's save in `57fd52a` undone (the four returns restored; the empty last
  cell removed, as in 7.3).
- **7.1c's review (2026-11-11), the user's notes and answers:** SHAP stays exact (9 columns: 512
  evaluations per row, about the permutation method's default 500, without its noise); the results
  are not cached (seeded, a minute or two; they belong to the deferred MLflow runs as artifacts;
  `mo.persistent_cache` exists in marimo 0.24, unprobed); the explanation integrated where it
  explains, not a separate block: no second button (the test evaluation's click), the tables and
  beeswarm after the test scores, the waterfalls under the best/worst tables. Then, at the review
  of the waterfalls: a building dropdown per model (the same kind for each) of its best or worst
  k, one Best/Worst switch, and the waterfalls' own Cohort (a cohort by default, the composite
  optional) that ranks the k and is explained; the tables' metric and k.
- **7.1d (2026-11-12), the user's review of 7.1c, notes and answers:** the permutation
  importance had no plot (7.1's answer was tables only): a box of the `n_repeats` drops per
  column (over the mean ± std), under each table, section 5's train and validation and the
  test's, through one function; the count scatter colored by the building's true total, not
  `n_apartments` (the user: the point is whether the models struggle as n grows; the x axis is
  the cohort's count, so the total adds the building's size, and repeats x on the composite);
  the shares bars with their n children and a 95% interval on the true bars (a small n, a noisy
  share); marimo's save in `9779eb2` undone.
- **7.1e (2026-11-12), the user's request after checking 7.1d ("Looks good!"):** a figure of
  the test permutation importance with a choice of the composite or a cohort; the answers: in
  the notebook only (a cohort `Metric` through `functools.partial`, no `src` change), validation
  too, and 7.1d and 7.1e in one commit (7.1d was still uncommitted).
- **The user's wish for this work:** do not overcomplicate; the smallest change that works.
  Keep a valid path working and available; reuse inside it is welcome (D29: the joint draw calls
  the component suggest functions).

## 4. How to work

The standing rules: [NOTEBOOK_TUNING_PLAN.md](NOTEBOOK_TUNING_PLAN.md) §1 and
[EXPERIMENT_NOTEBOOK_PLAN.md](EXPERIMENT_NOTEBOOK_PLAN.md) §3.

**Each sub-task:** plan mode first; re-verify the facts with read-only probes; a design question
gets a recommendation, the measured evidence and the trade-off (AskUserQuestion with code
previews works well; the user wants the question and the recommendation written so they can
select), and waits for the answer; write the steps and the commit message in the chat; one
sub-task per approval. At each stop: a file-by-file summary, the checks, the notebook's new
md5, the commit message. Tick the sub-task and update the status lines.

**Git and the editor:**
- The user commits, pushes and merges. No `Co-Authored-By` line, no "Generated with Claude
  Code" in PR text. Never `git checkout`, `stash`, `reset` or `mv`; delete with `rm`; restore a
  file with `git show HEAD:<path> > <path>` and `cmp`.
- **The user edits between turns** and sometimes commits before the stop: check `git log`,
  `git status` and the notebook's md5 before each sub-task and each edit; show any diff the plan
  does not name, and ask.
- **marimo's editor trims each cell's `return`** to the names other cells read when the user
  saves: ruff jumps to about 31 findings. The user has chosen to have HEAD's returns restored,
  after seeing the diff; in 4.3 the user kept two such bare `return`s (the EDA's two figure
  cells: `eda_figures`, `eda_metric_figures` are no longer exported), and Check C's copy
  restores them (`make_copy.py`) so it still reads the figures.
- **Format new cells and lines to `ruff format`'s output; never format the whole file** (the
  user's two hunks). Write new cells in the scratchpad, format each on its own, splice them in;
  for an edited line, apply exactly the hunk `ruff format --diff` prints.
- No new ruff finding. A cell lists every notebook name it uses as a parameter, sorted.

**The checks:**
- **Check A:** the notebook test, ruff (15 since 4.3: 13 PLR1711, a B018, a RUF059; none new), the
  format diff (the two hunks), `marimo check` (no issue since the user removed the empty cell).
- **Check B:** the names a script run defines (`app.run()`'s defs); nothing fitted.
- **Check C:** the clicked run on a copy. Build `<scratch>/project/notebooks/02_experiments.py`
  from the notebook with the line `    n_trials = 100` replaced by `    n_trials = 3` (by line),
  and each of the 8 lines `            "share_hyperparams": True,` (in `MODEL1_RUN_SETTINGS`)
  replaced by `False` (assert both counts); make `<scratch>/project/configs` a symlink to the
  repo's `configs`; run it with `marimo.ui.run_button` patched to a clicked value,
  `PYTHONWARNINGS=error`, `PYTHONPATH=<repo>/src`, in the background. About 75–180 s with the
  inspection and the EDA; the 24 `cv_best` must equal §2's. Since 3.1c it also asserts the EDA:
  the summaries' 12 rows and §2b's `cv_best`, and Model 2's EDA recomputed from the two tune
  methods (`dataclasses.replace(tuner, objective_metric=...)`) must equal its table exactly;
  since 3.1f the trials tables (rows, columns, each study's objective column's minimum its
  `cv_best`). Since 3.1i: 9 and 18 rows with the columns `id, objective, seconds, state`, the
  six metrics, `feature_transformers`, `hyperparameters` (Model 2's then `step`); Model 2's `step`
  `total` × 3 then `probability` × 3 per objective, ids 0–2 in each; `total` rows the fixed
  classifier (`glm_base`, `{"C": 1.0, "calibration_method": None}`), `probability` rows step 1's
  best total; the drawn hyperparameters equal the recomputed studies' params; each step's
  minimum its study's `cv_best`. Since 3.1j: `eda_best_df` 6 rows (`model1` × 3, `model2` × 3, the
  objectives in order), each `best_id` its study's `idxmin` (Model 2's in `probability`, equal to
  the recomputed study's `best_trial.number`), `cv_<objective>` its `cv_best`, `val_*` the
  composite rows; `eda_figures` 6 figures, each 6 y-axes titled in `METRICS`' order, each panel's
  `trials` trace its column, the `best: …` star at the best's position, Model 2's rule at 2.5 in
  6 shapes, none in Model 1's. Since 3.1k: no `best so far` trace; the trials' markers 5 px at
  opacity 0.6 without a ring, the stars 12 px; `eda_objective` a dropdown of the three objectives,
  `poisson_deviance` by default; the figures cell's output (from `app.run()`'s outputs) holds the
  two `tuned on poisson_deviance` figures and no other objective's. Since 3.1l:
  `eda_metric_figures` 12 keys (model × `METRICS`), each 3 boxes named the objectives in order with
  the palette's colors and symbols, each box's y its study's column (Model 2's x the `step`), 3
  stars at each best trial (Model 2's in `probability`), the y-range holding the 2nd–98th
  percentile and every star; `eda_recorded_metric` `poisson_deviance` by default; the display the
  two `poisson_deviance by objective` figures only. Since 3.4 (M14), against 3.1l's reference
  pickle (`check_c_3_1l.pkl`, the run before 3.4): the EDA's frames exactly; each record's keys;
  the components equal those `from_params` reads from 3.1l's `best_params`, the names its
  transformer entries; each `scores` 48 rows (2 datasets × 4 cohorts × 6 metrics), `score`
  equal 3.1l's `train_scores` / `val_scores` and the stored model's predictions, `ci95_lower ≤
  mean ≤ ci95_upper`; a pair's counts and seconds its two studies' sums; the runs tables 8 and
  16 rows (the hyperparameters the components' `estimator_params`), the scores tables 384 and
  768 rows equal to the records' `scores`; the two best runs' intervals and `importance_df`
  equal 3.1l's `intervals_df` and `importance_df` exactly; each model's last run's intervals
  recomputed with `random_state=seed`; every record's `scores` equal 3.4's first version's
  run (`check_c_3_4_first.pkl`) with the renames. The script lives in the scratchpad and must be rewritten in a new session
  (below). Since 3.3 (`aa1e267`) it also asserts the F2 fix: Model 2's EDA figures hold one
  "probability step" annotation (`x` the rule's, `yref` `"y domain"`, the top panel), Model 1's
  none. **For PR 4's first change,** the reference is 3.3's run of `aa1e267`,
  `check_c_3_3_fix.pkl` (every frame and record equal to 3.4's `check_c_3_4b.pkl`); if it is
  gone, run Check C on HEAD before the first edit and keep that pickle.
- **Since 5.2:** a scores frame has `score, mean, median, sd, ci95_lower, ci95_upper`;
  `compare.py` compares `mean` at rtol 1e-12 (pandas sums the replicates in another order than
  the old `np.mean`), the rest exactly, and drops the columns its reference lacks; `check_c.py`
  checks `ci95_lower ≤ median ≤ ci95_upper`, `sd > 0` and recomputes the last runs'
  statistics from `evaluate`'s replicates.
- **Since 5.3:** the records' `scores` and the scores tables hold `score` only
  (`SCORE_COLUMNS = ["score"]`); `compare.py` compares the shared columns; `check_c.py` takes a
  fifth argument, the 5.2b pickle, and checks the best runs: each the `min` of the validation
  composite `rmse` and `best_model*`; `best_runs_val_scores_df` (48 × 11) `score` the records', its
  statistics recomputed exactly from a fresh evaluator, equal to 5.2b's record of the run (`mean`
  at 1e-12) and to 3.1l's bounds; `best_replicate_scores` equal to the fresh replicates; the
  sentence once; `importance_df` equal to 3.1l's; the forest figure (4 traces on `x`…`x4`, the
  titles the cohorts, y the two labels, x the scores, `error_x` exactly, `customdata` the
  bounds, the y axis reversed; `rule_at=0` adds 4 lines at 0). `run_5_3.sh`:
  `check_c.py <copy> check_c_5_3.pkl check_c_3_1l.pkl check_c_3_4_first.pkl check_c_5_2b.pkl`.
- **Since 5b.2:** the 3.1j–3.1l assertions cover `model2_joint` like Model 1 (one study, no
  step; the displays three figures each); a 5b.2 block recomputes the three joint studies in
  memory (`storage_dir=None`): `eda_model2_joint_df` equal to their refit's scores, `cv_best`
  their `best_value` (the baselines below), the trials table's transformer names,
  hyperparameters and metrics equal to each trial's params and user attributes, `eda_best_df`'s
  joint rows (`best_id` the `best_trial.number`), and the copy's `studies/` holding the three
  `total_times_probability_joint__…` files. `compare.py` on the reference's frames;
  `compare_figures.py` the reference's figures' JSON key by key (the joint's are new).
  `run_5b_2.sh`: `check_c.py <copy> check_c_5b_2.pkl check_c_3_1l.pkl check_c_3_4_first.pkl
  check_c_5_2b.pkl`. **The joint EDA's Check C values** (3 trials, log loss / deviance / RMSE):
  1.0833 / 2.1543 / 4.4258 (the log loss equals coordinate descent's: only the probabilities
  count).
- **Since PR 6 (two notebooks), the checks run per notebook** (the scripts in the 2026-11-08
  scratchpad named in the status at the top; copy from there first):
  - **the objective EDA:**
    - `make_copy_eda.py <notebook> <project>`: `n_trials = 3`, the two figure returns restored;
    - `check_b_eda.py`;
    - `check_c_eda.py <copy> <out.pkl> check_c_3_1l.pkl`: `check_c.py`'s EDA blocks; its pickle
      holds the three EDA frames; the reference is `check_c_6_2.pkl` and its two figures' JSON
      (`compare.py <new> <reference>`, `compare_figures.py <reference json> <new json>`);
  - **the tuning:**
    - `make_copy_tuning.py`: `n_trials = 3`, the 8 flags `False`, the two trimmed returns
      restored;
    - `check_b_tuning.py`;
    - `check_c_tuning.py <copy> <out.pkl> check_c_3_1l.pkl check_c_3_4_first.pkl
      check_c_5_2b.pkl`: the 24 baselines and the section-6 blocks; the reference is
      `check_c_6_3.pkl` (`compare.py <new> <reference>`).
  - **The scripts that run them:** `run_close_6.sh` (the suite, mypy, Check A–C on both),
    `run_6_3.sh` (with the 100-trial click on the real cache, `run_click_tuning.py`, and the
    cache's files compared before and after), `run_mutant_6_3.sh` (the equality test's mutation).
  - Each copy is named after its notebook, with `configs` and `src` symlinked.
- **Since 7.0** (the scripts in this session's scratchpad, named in the status at the top):
  - **the EDA:** `make_copy_eda.py` (it finds the figure cells by the
    `["total_times_probability", …]` display line) and `check_c_eda.py` (the new labels; both
    dropdowns' defaults and displays on `rmse`). The comparison is `compare.py` on the frames and
    `compare_figures_7_0.py`, which renames 6.2's keys to the new labels, against 6.2's run.
  - **the tuning:** `check_c_7_0_tuning.py <copy> <out.pkl>` replaces `check_c_tuning.py`; the
    old references tuned on the deviance. It checks:
    - the 24 RMSE baselines;
    - every study recomputed in memory (`storage_dir=None`). Model 1's are also recomputed
      under the deviance, reproducing §2's old baselines (the same draws);
    - every record, both tables, and the 24 stored file names;
    - the best runs and their fresh bootstrap;
    - `importance_df` (its labels, ranks, and the permutation part recomputed) and the forest
      plot.
  - **the runners:** `run_7_0.sh` (Check A–C on both, the suite, mypy), `run_mutants_7_0.sh`,
    and `run_click_7_0.sh`. The click runner keeps the original cache listing
    (`studies_before_7_0.json`), and `compare_studies_7_0.py` checks the old files unchanged and
    the 22 new names.
- **Since 5.4 (2026-11-09; the scripts in the scratchpad named in the status at the top):**
  - `run_7_2.sh`: Check A on both notebooks (the notebook tests, ruff, the format hunks,
    `marimo check`), Check B on both, Check C on the EDA (`make_copy_eda.py`,
    `check_c_eda.py`, against `check_c_7_0_eda.pkl` and its figures) and on the tuning
    (`run_c_tuning_7_2.sh`: `make_copy_tuning.py`, `check_c_5_4_tuning.py`, `compare_shared.py`
    against the previous run's pickle, then `run_mutant_7_2.sh`), the non-slow suite, mypy;
  - `check_c_5_4_tuning.py` (from `check_c_7_0_tuning.py`) adds the forest and ridge
    figures, the paired difference, the menus and `importance_metric`, and 7.2's test
    evaluation (an independent refit on train + validation, its predictions, a fresh
    bootstrap, the statistics, the figures, the validation-against-test table);
  - `compare_shared.py <new> <reference> [skipped frames]`: `compare.py` on the shared frames;
  - **a look on the real runs** (`probes/run_look_5_4b2.sh` as the model): a copy of the
    notebook (`make_copy_probe.py`, unchanged but for the trimmed returns) on a copy of
    `studies/`, every button clicked but the inspection, the figures written as HTML and
    screenshotted with headless Chrome; the real cache compared before and after.
- **Since 7.3 (2026-11-09; the scripts in the scratchpad named in the status at the top):**
  - `run_7_3.sh`: Check A on both notebooks, Check B on both, Check C on the EDA (against
    7.2's run) and on the tuning (`run_c_tuning_7_3.sh`), the non-slow suite, mypy;
  - `check_c_7_3_tuning.py` (from `check_c_5_4_tuning.py`): `val_against_test_df` without
    `test_minus_val`; the reading's frames (`test_buildings_df` 612, `test_building_scores_df`
    2448, every score recomputed with NumPy); each model's worst 5 at the defaults with every
    column (`3_rooms_share` = `1 − Σ`); each model's every-building table; the two count
    figures; the selection `all` (its buildings, counts, pooled shares, bars; the scores equal
    `test_scores_df`'s);
  - `run_c_tuning_7_3.sh` compares against 7.2's pickle with `test_minus_val` dropped
    (`check_c_7_2_tuning_without_test_minus_val.pkl`), then `run_mutant_7_3.sh` (the worst k by
    `nsmallest`);
  - `probes/run_look_7_3.sh`: Check C's copy run twice (the defaults; a variant: best,
    `n_highschool`, Model 2, neighborhood `N_144`, its statistics asserted against masked sums
    and a fresh `compute_metrics`), the figures as HTML screenshotted with headless Chrome
    (`shots_7_3/`);
  - **`mo.ui.table` inlines only its first page** (10 rows) in the output, with
    `data-total-rows`: Check C compares that page and the count;
  - zsh's `echo =====` (the `=` expansion) stopped a runner again: use `echo ----`.
- **Since 7.1 (2026-11-10; the scripts in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/99bdc359-a398-40b1-92af-4986d8d47896/scratchpad/checks`):**
  - `run_7_1b.sh`: Check A on both notebooks, Check B on both, Check C on the EDA (against
    7.1a's run) and on the tuning (`run_c_tuning_7_1b.sh`), the mutation, the screenshots, the
    non-slow suite, mypy. `run_7_1b_rest.sh` reruns everything after the EDA's Check C.
  - `check_c_7_1b_tuning.py` (from `check_c_7_3_tuning.py` through 7.1a's):
    - the permutation results recomputed (`importances` exactly);
    - the mean |SHAP| per cohort exactly, the composite exactly and the per-cohort mean at
      1e-12;
    - both importance tables from marimo's inline data;
    - the beeswarm's traces, order, jitter, colors and colorbar;
    - the figures written as HTML to `pages_7_1b/` for the screenshots.

    The 7.0b display check excludes the importance output, which carries the same model
    headings.
  - `run_c_tuning_7_1b.sh` compares against 7.1a's pickle with `mean_abs_shap` renamed
    `mean_abs_shap_composite` and the ranks dropped (`compare.py` ignores the new columns).
  - The mutations:
    - `run_mutant_7_1a.sh`: a `src` mutation on a full copy (`src`, `tests`, `configs`,
      `pyproject.toml`), the sentinel first, pytest with `--rootdir` / `-c` on the copy;
    - `run_mutant_7_1b.sh`: the beeswarm's order ascending.
  - `run_guide_blocks.py docs/MODEL_INSPECTION.md`: the guide's 5 output blocks.
  - **`app.run()`'s defs hold every cell's names,** returned or not: Check C reads
    `importance_df` although marimo trimmed the cell's return.
  - **The probe on the real runs** (`probes/run_probe_7_1.sh`): a copy of the notebook on a copy
    of `studies/`, every button clicked but "Evaluate on the test part" (asserted: no
    `test_predictions`), the real cache listed before and after; 81 s.
- **Since 7.1b's amendment (2026-11-11; the scripts in the scratchpad named in the status at
  the top):**
  - `run_7_1b2.sh`: Check A on both notebooks, Check B on both, Check C on the EDA (against
    7.1b's run) and on the tuning (`run_c_tuning_7_1b2.sh`), the mutation, the screenshots, the
    non-slow suite, mypy (about 10 min);
  - `check_c_7_1b2_tuning.py` (from `check_c_7_1b_tuning.py`): the four `perm_fi` columns
    recomputed from both results; each beeswarm's rows (a numeric column one row, a category a
    row per sorted level at its place, gray `#898781`; every explained row in one level row;
    the height `60 + 45 × rows`);
  - `run_c_tuning_7_1b2.sh` compares against 7.1b's pickle with `perm_*` renamed `perm_fi_*`
    (`check_c_7_1b_tuning_for_7_1b2.pkl`; `perm_fi_std_train` is new);
  - `run_mutant_7_1b2.sh`: each level's row holding the other levels' rows (`==` → `!=`);
  - **7.1c's probe** (`probes/run_probe_7_1c.sh`): Check C's 3-trial copy, every button
    clicked; the refit, the test SHAP and permutation computed outside the notebook, timed,
    additivity, a draft waterfall per model written as HTML and screenshotted;
  - **the dataviz validator:** `node <skill>/scripts/validate_palette.js "<hex,…>" --mode light
    --pairs all` (load the dataviz skill for its path).
- **Since 7.1c (2026-11-11; the scripts in the scratchpad named in the status at the top):**
  - `run_7_1c.sh`: Check A on both notebooks, Check B on both, Check C on the EDA (against
    7.1b2's run) and on the tuning (`run_c_tuning_7_1c.sh`, against `check_c_7_1b2_tuning.pkl`),
    the mutations, the variant look, the screenshots, the non-slow suite, mypy (about 20 min);
  - `check_c_7_1c_tuning.py` (from `check_c_7_1b2_tuning.py`, made by `make_check_c_7_1c.py`
    with its block `check_c_7_1c_tuning.py.block`): 7.2's independent refits kept; section 5's
    beeswarm JSON equal to `check_c_7_1b2_beeswarm.json` (read beside the out pickle);
    `test_models`, `test_shap`, `test_permutation` (recomputed exactly), additivity, the test
    tables, the menus and each model's dropdown ids (`building_ids`, recomputed from
    `test_building_scores_df`), the waterfalls
    (`check_waterfall`), the test beeswarms (`check_beeswarm`); its pages in `pages_7_1c/`;
  - `run_mutants_7_1c.sh` (`KINDS=position` or `level` for one): the waterfall's row by the
    building's position in its dropdown instead of by id; the level mask flipped in
    `beeswarm_figure`; each mutant's folder gets a copy of the beeswarm JSON;
  - `probes/run_look_7_1c.sh`: the copy with the tables by `mae`, the waterfalls' best on the
    composite, each dropdown's second building, the test beeswarm on `n_highschool`, recomputed
    (`look_7_1c.py`), pages in `pages_7_1c_look/`;
  - `make_copy_tuning.py` lists `test_models` in 7.2's restored return.
- **Since 7.1d (2026-11-12; the scripts in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/0befa878-cb03-487e-a0b1-7f0b82b7351f/scratchpad/checks`):**
  - `run_7_1d.sh`: Check A on both notebooks, Check B on both, Check C on the EDA (against
    7.1c's run) and on the tuning (`run_c_tuning_7_1d.sh`, against `check_c_7_1c_tuning.pkl`),
    the mutation, the look, the screenshots, the suite, mypy (about 15 min);
    `run_7_1d_title.sh` reruns Check A, B, the tuning's Check C and the look;
  - `check_c_7_1d_tuning.py` (from 7.1c's, made by `make_check_c_7_1d.py`):
    `check_permutation_figure` (the boxes against the results' `importances`, the order by the
    last split's mean, the colors, the rule, the height) on section 5's and the test's figures;
    the scatter's colors `total_true`; the bars' counts, interval and title; its pages in
    `pages_7_1d/`;
  - `run_mutants_7_1d.sh`: the columns ordered descending, run through Check C and through the
    test on a full copy;
  - `probes/run_look_7_1d.sh`: 7.1c's variant and the neighborhood `N_144` (its bars' n and
    interval recomputed); pages in `pages_7_1d_look/`;
  - the screenshots need `--window-size=1000,680` (the permutation figure is 584 px tall);
  - a new scratchpad's pycache needs `compileall` first (pyro's `SyntaxWarning` under `-W
    error`), as in the iCloud notes.
- **Since 7.1e (2026-11-12; the scripts in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/0befa878-cb03-487e-a0b1-7f0b82b7351f/scratchpad/checks`):**
  - `run_7_1e.sh` (as `run_7_1d.sh`, against 7.1d's runs; about 20 min); `run_7_1e_rest.sh`
    reruns from the tuning's Check C on;
  - `check_c_7_1e_tuning.py` (from 7.1d's, made by `make_check_c_7_1e.py`): `importance_metrics`;
    each cohort's train, validation and test results recomputed against an independent cohort
    metric (`fresh_cohort_importance`); the menus and the two figure captions; the reference
    `check_c_7_1d_tuning.pkl`;
  - `run_mutants_7_1e.sh`: the cohort metrics' partial without `cohort=` (Check C only: no test
    reaches the clicked metrics);
  - `probes/run_look_7_1e.sh`: 7.1d's variant and both permutation menus on `n_highschool`;
  - **a module-level name in Check C is shared by every block:** 7.1e's first version reused
    `again` (the 7.1c block's SHAP explanation) and failed later; name new variables uniquely.
- **Since PR 7's close (2026-11-12; the scripts in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/f701aef6-03a7-4737-9781-4cee1cc6a750/scratchpad/checks`):**
  - `run_close_7.sh`: the non-slow suite, mypy, Check A on both notebooks, Check B on both,
    Check C on the EDA (`check_c_eda.py`, against 7.1e's run) and on the tuning
    (`check_c_7_1e_tuning.py`, `compare_shared.py` against `check_c_7_1e_tuning.pkl`); no
    mutation, look or screenshot (no code changed since 7.1e's run); about 15 min;
  - its pickles `check_c_close_7_tuning.pkl` and `check_c_close_7_eda.pkl` (with its two
    figures' JSON) are the references for the next change; `check_c_7_1e_tuning.py` reads
    `check_c_7_1b2_beeswarm.json` beside its out pickle.
- **The scripts of 5.3's session (2026-11-07, the latest copy;** copy from here first): the
  scratchpad named in the status at the top (`checks/` adapted to 5.3; `check_c_5_3.pkl` is
  5.4's reference).
- **The scripts of 5.3's planning session (2026-11-07;** if it survived), in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6c4b7827-eaf3-4b57-8720-9133a2e32b80/scratchpad`:
  - `checks/`: the 2026-11-06 session's scripts, copied unchanged (`run_5_2b.sh` still names
    that session's scratchpad in `S=`; 5.3 writes `run_5_3.sh`), not yet adapted to 5.3;
  - `probes/probe_5_3.py`: the `n_resamples` measurement, the best runs by either metric, and
    the replicates' memory, on `probe_5_2.pkl` (about 10 min); its output `probe_5_3.log`, the
    per-seed bounds `probe_5_3_bounds.csv`;
  - the pickles `check_c_5_2b.pkl` (5.3's reference) with its figures' JSON,
    `check_c_3_1l.pkl`, `check_c_3_4_first.pkl` and `probe_5_2.pkl`.
- **The scripts of PR 5's session (2026-11-06;** if it survived, copy from here), in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/6399f8d3-96a2-49b3-a707-91be30c7b8b4/scratchpad`:
  - `checks/`: `make_copy.py`, `check_b.py` (5.1's and 5.2's assertions), `check_c.py`,
    `compare.py`, `run_5_1.sh` / `run_5_2.sh` (the suite, mypy, a guide's blocks, Check A, B, C
    and the comparison), `run_5_2b.sh` (Check A, B, C only), `run_guide_blocks.py` (a guide's
    ```python blocks against its ```text blocks), the older `run_4_*.sh`; each `run_*.sh` names
    this scratchpad in `S=`: change it to the new session's;
  - the pickles `check_c_3_1l.pkl`, `check_c_3_4_first.pkl` (`check_c.py`'s references),
    `check_c_4_3.pkl`, `check_c_5_1.pkl`, `check_c_5_2.pkl`, `check_c_5_2b.pkl` (5.2's final
    run: 5.3's reference), with their figures' JSON;
  - `probes/probe_5_2.py` and `run_probe_5_2.sh` (the real notebook on a copy with a copy of
    `studies/`, every button clicked: about 7 min, nothing tuned), `probe_5_2.pkl`
    (`MODEL1_RUNS`, `MODEL2_RUNS` with their fitted models, `best_model1`, `best_model2`,
    `train_age_group`, `val_age_group`, `seed`, `METRICS`, `COHORTS`; load with
    `joblib.externals.cloudpickle`), `probe_5_2_widths.csv`.
- **The scripts of PR 4's session (2026-11-06;** if it survived, copy from
  here first), in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/26bc3522-aa12-45fe-b71e-3e2c785cc628/scratchpad`:
  - `checks/`: 3.3's scripts with `make_copy.py` matching `    n_trials = 100`; `run_check_c.sh`
    with `S=` this scratchpad; `run_4_1.sh` / `run_4_2.sh` (Check A, B, C and the comparison);
    `run_4_3.sh` (Check A, B, then Check C twice on one copy); `check_cache.py` (the stored
    studies' names, computed independently); `compare_with_seconds.py`; `run_click.py` (the
    real notebook's click); `mutate.py` (4.2's mutations on `mut/`);
  - the pickles `check_c_3_1l.pkl`, `check_c_3_4_first.pkl` (`check_c.py`'s references),
    `check_c_3_3_fix.pkl`, `check_c_4_1.pkl`, `check_c_4_2.pkl`, `check_c_4_2b.pkl` (4.2's
    final run: the reference for 4.3), each with its figures' JSON;
  - `probe_load_4_2.py` (the load-time probe).
- **The scripts of the 3.3 session (2026-11-05, the latest copy;** if it survived, copy from
  here first), in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/99f2beed-010f-4e31-a210-84ca1344c999/scratchpad`:
  - `checks/`: the planning session's scripts, with F2's assertion in `check_c.py`;
    `run_check_c.sh` with `S=` this scratchpad; `run_3_3a.sh` (Check A, B, C and the
    comparison on HEAD) and `run_fix.sh` (the same, then the mutants); its figures-JSON step
    has a quoting bug, so the comparison was run on its own;
  - the pickles `check_c_3_1l.pkl`, `check_c_3_4_first.pkl` (`check_c.py`'s two references),
    `check_c_3_4b.pkl`, `check_c_3_3a.pkl` (`a006995`'s run) and `check_c_3_3_fix.pkl`
    (`aa1e267`'s run: the reference for 4.1), each with its figures' JSON;
  - the review's probes in `review/`.

  `run_check_c.sh`'s `S=` must name the new session's scratchpad.
- **The scripts of the planning session (2026-11-04;** if it survived, copy from here first),
  in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/65d10f12-872b-4ac3-a313-b2749802a1a3/scratchpad`:
  `checks/` (3.4's scripts, unchanged: `make_copy.py`, `check_b.py`, `check_c.py`, `compare.py`,
  `run_check_c.sh`, `run_all.sh`), the pickles `check_c_3_1l.pkl`, `check_c_3_4_first.pkl`,
  `check_c_3_4b.pkl` (3.4's final run: the reference for the first change after 3.4), and
  `suite_3_3.log` / `mypy_3_3.log` (3.3's checks). `run_check_c.sh` still names the 3.4 session's
  scratchpad in `S=`: change it to the new session's.
- **The scripts of 2026-11-04** (3.4's; if the scratchpad survived, copy them, check before
  rewriting), in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/d5d309c8-a5ca-4f61-9fb4-e32eeb7a25f3/scratchpad`:
  `checks/` as below, with 3.4's assertions in `check_c.py`; `run_check_c.sh` passes the two
  references; the pickles `check_c_3_1l.pkl`, `check_c_3_4_first.pkl` and `check_c_3_4b.pkl`
  (3.4's final run); the mutants `mutant_*.py`.
- **The scripts of 2026-11-02** (if the scratchpad survived; check before rewriting), in
  `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/b6fef19f-9c0f-4e5f-b31f-4d53156a429c/scratchpad`:
  `checks/make_copy.py` (the 3-trial copy, both counts asserted), `checks/check_c.py` (every
  assertion above; `outputs, defs = app.run()`; pickles the frames and writes the figures' JSON),
  `checks/check_b.py`, `checks/compare.py` (two pickles, exact, `seconds` dropped),
  `checks/run_check_c.sh` and `checks/run_all.sh`; `run_eda400.py` (the 400-trial EDA on a copy
  with the EDA's stops opened); `read_trials_3_2b.py` and its log; `viewer/eda_figures_400.py`
  (the viewer app). The reference pickle of 3.1l's Check C is `check_c_3_1l.pkl` there.
- **A display's content:** `app.run()` returns `(outputs, defs)`; a cell's output is in
  `outputs` (its `.text`), so Check C can assert what a cell shows (3.1k, 3.1l). Match whole
  titles: "tuned **on**ce on" in the EDA button's label contains "tuned on".
- **A figure's rendering:** marimo registers its plotly formatter only inside a kernel
  (`running_in_notebook()`), so a script shows plotly's own iframe; run a small app through
  `marimo export html` and count `marimo-plotly data-figure=` (3.1j: Check C wrote the figures
  with `to_json()`, the app read them back with `plotly.io.from_json`). Count it without the
  `<`: inside an `mo.vstack` the export escapes it as `<`.
- **For the user to look at figures without a click:** run the cells on a copy (3 trials for the
  layout, or the 400-trial EDA), save the figures' JSON, and give the user a small marimo app that
  loads them (`.venv/bin/marimo edit <app>`): it opens in seconds and tunes nothing. marimo does
  not store outputs in the `.py`.
- **A reference-run comparison** (used since 2.4): before a change, run Check C on HEAD and
  pickle `eda_model1_df`, `eda_model2_df`, `model1_df`, `model2_df`, `model2_steps_df`, the two
  `*_arms_df`, `best_df`, `intervals_df`, `importance_df` and the records without `trials`,
  components or `seconds`; after it, compare frame by frame (`assert_frame_equal`, exact). Only Model 1's `seconds` (a study's wall
  time) may differ.
- **A guide's code blocks:** run each ```python block in order in one namespace, compare its
  output with the ```text block after it (the model guides need a prelude: the seed-0
  population and FEATURE_TRANSFORMATIONS §8's declarations).
- **Mutations** on a full copy (`src`, `tests`, `pyproject.toml` in the scratchpad; pytest with
  `--rootdir <copy> -c <copy>/pyproject.toml`), a sentinel mutation first to show the copy is
  the one imported.
- The machine can be heavily loaded: run the suite and notebook checks in the background with
  stdin closed, unbuffered, logged to the scratchpad; `timeout` does not exist on macOS.

**iCloud (found 2026-10-31):** the repo is in `~/Desktop`, which iCloud Drive syncs with storage
optimization; macOS offloads files ("dataless": the name stays, the content is downloaded on
read, seconds to 30+ s each).
- **Before a long run or a git command,** check `find .git src notebooks tests docs configs
  -flags +dataless -type f | grep -vc __pycache__` (the offloaded files in `mlartifacts`,
  `artifacts`, `dist` and the caches do not matter). A stalled process shows 0% CPU and its
  main thread in `read()` (`sample <pid>`; `lsof -p <pid>` names the file).
- **To bring a file back,** read it (`cat file > /dev/null`).
- **Long runs use `~/.venvs/age-group-prediction/bin/python`,** an identical environment outside
  iCloud, with `PYTHONPYCACHEPREFIX=<scratch>/pycache`. Compile that cache once without strict
  warnings (`python -m compileall -q <site-packages> src`): under `-W error` a fresh compile of
  `pyro` raises a `SyntaxError`.
- **mypy:** `~/.venvs/age-group-prediction/bin/mypy --cache-dir <scratch>/mypy_cache` (the 28
  configured files): the repo's `.mypy_cache` holds offloaded files and mypy crashes on them
  with an INTERNAL ERROR.
- **`grep -r`** must exclude `__pycache__` (and `.mypy_cache`, `.venv`): their offloaded files
  block it.
- **`uv sync` needs `--all-groups`.** The lasting fix is the user's: Finder's "Keep Downloaded"
  on the folder, turning off Optimize Mac Storage, or moving the repo out of `~/Desktop`.

**Traps:**
- **The fitted models need cloudpickle:** `pickle` fails on a feature transformer's lambda
  (`CenterByReferencePoint.build.<locals>.<lambda>`); `joblib.externals.cloudpickle.dump`
  works (5.2's probe).
- **A shell heredoc with an unquoted delimiter runs the backticks inside it:** write
  scripts with `<<'EOF'`, or from Python.
- **An indentation regex also matches a deeper indent** (12 spaces inside 16): anchor it to
  the line start, or replace the deeper block first.
- **The user's VS Code marimo kernel** (the marimo extension) may hold the notebook: tell the
  user before editing; the user edits between turns (5.2: a rename), so re-read the md5 first.
- **The scratchpad can vanish:** `/private/tmp` was emptied when the machine restarted
  (2026-11-01), taking the check scripts. Keep every number in the docs; rewrite the scripts.
  Another session's scratchpad may survive (2026-11-02: the previous one did); read its scripts,
  and copy them into the new session's scratchpad rather than writing there.
- **The user's open marimo session** holds the code it loaded: if it was not started with
  `--watch`, saving from it overwrites the edits on disk. Tell the user before editing the
  notebook while they have it open; a cell rerun in it keeps the EDA's results, a reopened
  notebook needs the click again.
- **A copy of the notebook run in the project's `.venv`** (the marimo kernel's environment)
  needs `src` beside it: its first cell adds `<notebook dir>/../src` to `sys.path`, and that
  environment does not import the package otherwise. Symlink `<scratch>/project/src` too.
- **A run button is "on" only for the run its click triggers:** a click runs every cell that
  reads it, one after another (the EDA's Model 2 cell starts after Model 1's), then resets; a
  cell run by hand sees it unclicked and stops at `mo.stop`. Cells added in between change
  nothing unless they read the button, define a name already defined, or close a cycle.
- In zsh, `echo ====` fails (`=` expansion): use `echo ----` in check scripts.
- Never run two tuner calls at once from threads in one process: joblib mixes their inputs (D19).
  Never edit `src` while a run that imports it is going: its fold processes re-import modules.
- Fold processes do not inherit `-W`; a warning there raises only under `PYTHONWARNINGS`.
- The characterization test requires every cell holding `tuner.tune_` to hold `mo.stop(not `;
  that string must not appear in a markdown cell or a comment outside the run cells.
- A function sent to joblib must not capture the notebook's defs (`_thread.lock`).
- pandas 3.0.5 turns a `None` calibration into NaN and `value_counts()` drops it: count by label
  after `fillna("None")` (D16). `json.dumps(record, default=str)` writes a bare `NaN`; use
  `trials.to_json(orient="records")`.
- NumPy sums one column pairwise and several row by row: a bootstrap mean over a different
  number of (cohort, metric) columns can differ in its last bit (the bootstrap test compares at
  1e-12).
- The user is not familiar with marimo's UI terms ("button"): explain them.
- **ruff's B023** (function-uses-loop-variable) is active: a lambda in a loop that reads a loop
  variable is flagged; a comprehension is not.
- `study.trials` returns deep copies (setting a copy's `params` leaves the study unchanged).

**The user's style:** loops over run settings, not one cell per run (D28); no function unless
it is reused; names that say what a thing holds (the composite is "the composite", a cohort a
cohort); a record holds the object and writes its declaration; one source of truth for a list of
candidates; no field or check that nothing reads; scikit-learn's terms; `if`/`elif` with a
raising `else`; code that may move to a package reads no notebook global; settings in the
constructor, data in the call; fitting and evaluating as separate steps; no private helpers.

## 5. Open items

- **The review's #2:** `BootstrapEvaluator.evaluate` does not check `cohorts` (duplicates give
  identical rows, `[]` a confusing `TypeError`); left as is by the user.
- **PR 3's review, F3 (for PR 6):** no repo test covers `build_trials_table`, `eda_best_df`, the EDA
  figures or section 6's records and tables; only Check C (a scratchpad script) does. A
  characterization test of `notebook_defs["build_trials_table"]` on a 3-trial study fits PR 6's test
  split (6.2: `test_objective_eda_notebook.py`). **Done in 6.2** for `build_trials_table` (an
  in-memory study, two mutations caught); the rest stays Check C's.
- **PR 3's review, F4 (for PR 6):**
  - the lookup of a transformer's name by identity is written four times (`build_trials_table`,
    Model 1's run cell, Model 2's step 1 and step 2);
  - the hyperparameters are read two ways: `to_dict()["estimator_params"]` in `build_trials_table`,
    `dataclasses.asdict(component.estimator_params)` in section 6; the output is the same;
  - one shared function belongs with 6.1's shared setup, once the two notebooks exist.
  - **Moved to 7.0** (the user's answer in 6.3): the joint loop replaces two of the lookups.
- **T2.3's F5:** gone with 3.4 (the two arms tables were removed).
- **T1's F7 (resolved 2026-11-20):** `num_leaves` above `2**max_depth` changes nothing in
  LightGBM; the search-space pass (TUNING_NOTEBOOK_REVISION_PLAN.md Task B) fixed `max_depth`
  at `-1` and searches `num_leaves` 4–32.
- **The user's:** two empty cells and the bare `return`s marimo writes; ask before changing.
- **Stale text in section 4:** its header says "the check below prints it" and "fitted once …
  as a check", but the check cell is gone. The user's text; ask.
- **SPLITTING.md §3** and the simulator plan's Stop 4 doc examples (`.run()` → `simulate()`), and
  the simulator plan's cleanup stop (dead code) and format-only commit.
- **Univariate TPE can lock onto one region** (3.2b): under the deviance Model 2's step-1 total
  study spent 280 of 400 trials at `max_depth` 4 and 8 at depth 8, where the RMSE study found 15
  totals with a lower deviance (best 2.0601 against 2.0718). Candidates for a search-space pass,
  with T1's F7 below: Optuna's `multivariate=True`, more startup trials, a narrower space; not
  asked for. (2026-11-20: the search-space pass narrowed the LightGBM space and dropped
  `max_depth`; `multivariate=True` and the startup trials were not changed.)
- **The forest plots (5.3) look bad (the user, 2026-11-07, on the 100-trial runs through the
  viewer app):** to be fixed later (with 5.4's difference plot in PR 7); `forest_figure`'s
  layout is unchanged since 5.3.
  - **The user's question (2026-11-08): is a ridge plot better?**
    - The forest plot shows each model's point score and 95% bootstrap interval per cohort.
    - A ridge plot shows the whole distribution of each model's 1000 bootstrap replicates
      (`best_replicate_scores`; one evaluator, so the rows pair), stacked per cohort: the
      overlap and the shape, not only the interval. The same form fits 5.4's paired
      difference, one density per cohort with a rule at 0.
  - **The comparison is a read-only design probe:**
    - both figures built from the real 100-trial best runs' replicates, on a copy of the tuning
      notebook on the user's cache (the click only loads);
    - per cohort (the composite first) and per metric (`SELECTION_METRIC` by default);
    - a ridge per model (a KDE or a histogram of the replicates, the point score marked, the
      95% interval shaded) against today's forest plot;
    - the same for 5.4's difference (`total_times_probability − independent_cohorts`), with a
      rule at 0;
    - shown in a small viewer app (§4's "For the user to look at figures without a click").

    The user chooses, and 5.4 uses the chosen form.
  - **Notes:**
    - `best_replicate_scores` is not exported today (marimo's trim); `make_copy_tuning.py`
      restores the return in the copy.
    - Load the dataviz skill before designing the figures (the EDA's figures use its reference
      palette).
  - **Done (2026-11-09): the probe, and the user's choice, the redesigned forest for both
    figures** (the two best runs and their paired difference; 5.4a and 5.4b in the cache
    plan). The probe (scratchpad `…/7b0b2d5d-c3e3-4184-94e5-b652c6e86fb1/scratchpad`:
    `probes/`, `viewer/ridge_vs_forest.py`, `shots/`):
    - a copy of the tuning notebook on a copy of `studies/` (the inspection unclicked) loaded
      in 31 s, nothing tuned; the copy's and the real cache's 50 files unchanged; the best runs
      equal to 7.0's click record;
    - three forms per metric, for the two runs and for the difference: today's forest, a
      redesigned forest (a row per cohort, the composite first, the two models in the
      palette's two colors, one legend), and a half-eye ridge (a KDE of the 1000 replicates,
      the dot and 95% bar under it); each cohort row its own x for the runs, one shared x for
      the difference (log loss's composite, 1.08, sits far from its cohorts, 0.58–0.67);
    - **the evidence:** the two marginals nearly coincide (composite RMSE 4.5316 [4.01, 5.08]
      against 4.5132 [4.00, 5.04]); the replicates are near-normal (half-widths 0.87–1.18 of
      each other), so a density adds little; they pair strongly (ρ 0.81–0.985), so the
      difference's interval is 1.7–5.6× narrower (composite RMSE −0.019 [−0.107, 0.083], 0.19
      wide against 1.05). Every RMSE difference contains 0 (the high school's just:
      −0.177 [−0.355, 0.007]); log loss's composite difference excludes it
      (−0.0043 [−0.0076, −0.0011]) though the two marginals overlap; bias's composite
      difference −0.080 [−0.149, −0.007] means Model 2 is further from 0 (−0.497 against
      −0.416), not better;
    - **the user's answers for 5.4:** two sub-tasks (5.4a the redesign, 5.4b the difference
      and the importance); bias kept in the difference's table with a caption note; the legend
      names the model only; one characterization test of `forest_figure`.
- **The EDA figures:** dark mode not selected (the dataviz skill asks for it; marimo's dark theme
  shows them on the light surface); not looked at by the assistant (no browser). The user looked
  at 3.1j's, asked for 3.1k and 3.1l, and approved 3.1k's at 400 trials ("Looks good!").
- **A `log(n_apartments)` plan for the GLMs** (FEATURE_TRANSFORMATIONS.md §4.4); not asked for.
- **The package imports the old stack eagerly:** `age_group_prediction/__init__.py` imports the
  old modeling stack, which imports pyro; pyro's `SyntaxWarning` (an invalid escape sequence in
  its own source) shows at the notebook's first import, and each import costs about 3 s. The
  fix belongs to the roadmap's "delete the old stack" (a later PR); the user was told and left it.
- **What would shorten a click further** (about 31 min since 3.4), not asked for: dropping the GLM
  exposure-off arms (structurally worse by about 0.6); narrowing LightGBM's search after its
  fANOVA importances; fewer trials once the space is narrower.

## 6. Next, and the prompt

**Status (2026-11-14, M0 done):** M0 (the probe) is ticked in
[MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md), its findings and the user's four choices in its §1,
M1–M6 hold the calls as run. **Next: M1 with Opus 5.5** (the plan's §7, the second prompt).

**Status (2026-11-14, the MLflow plan written and decided):**
- Step 2 below is **planned**: [MLFLOW_RUNS_PLAN.md](MLFLOW_RUNS_PLAN.md), sub-tasks M0–M7,
  none implemented. **Next: M0 (the probe) with Fable,** then M1–M7 with Opus 5.5; both prompts
  are in the plan's §7. The planning prompt below is spent.

**Status (2026-11-14, the simplification review complete; the MLflow plan next):**
- Step 1 below is **done**: [SIMPLIFICATION_REVIEW_PLAN.md](SIMPLIFICATION_REVIEW_PLAN.md), S1–S6
  and S8 implemented (S5 as `80f6733`, `8c318c7`, `10570a8`), S7 dropped.
- **Step 2 is next: the MLflow plan.** [§7](#7-the-mlflow-part-the-brief-for-the-plan) is its
  brief. Fable writes the plan in plan mode, as `docs/MLFLOW_RUNS_PLAN.md`; Opus 5.5 implements
  its sub-tasks, one stop each, unless a sub-task needs a design choice made from a probe.
- Step 3 (E11's run on the user's cache) is still the user's, at any time.

**The prompt for the MLflow planning session** (a Fable session; plan only):

```text
Read docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at the top, §4 (how to work, git and the
editor, the checks, the traps, the iCloud notes, the user's style), §6 and §7 (the MLflow
part's brief) in full. Then docs/EXPERIMENT_NOTEBOOK_PLAN.md's E9, E10, E11 and D1e-D5 with
their dated notes (earlier decisions, several to be revisited), docs/SIMPLIFICATION_REVIEW_PLAN.md
§2-§3 as the form a plan takes here, and the cells §7's "The flow today" names in
notebooks/03_hyperparameter_tuning.py and notebooks/02_objective_eda.py.
Verify the state first: the branch feat/mlflow-runs, HEAD my commit of the handoff's
end-of-session update (on 10570a8), `git status` clean; the notebooks' md5 as the handoff's top
status; no iCloud-offloaded files. If anything differs, stop and show me the diff. Copy the
scratchpad the top status names into yours, set each script's S= to it, compile the pycache. If
that scratchpad is gone, tell me before rewriting anything.
Then plan the MLflow part in plan mode. Do not implement anything in this session.
1. Re-verify §7's facts read-only (the names, the stores, what each button computes), and check
   every MLflow call you intend to plan against the MLflow 3.16 docs (the searching-mlflow-docs
   skill): log_table, log_figure with plotly, log_dict, log_input and mlflow.data, the logged
   models of MLflow 3, search_runs, nested runs. Say what you could not confirm.
2. Ask me §7's open questions with the interactive question tool, one topic per question, each
   with its options, the evidence and your recommendation first. Explain the context in the chat
   before asking. Wait for my answers.
3. Write docs/MLFLOW_RUNS_PLAN.md in the review plan's form: the question and the verdict, the
   sub-tasks at a glance (a table with what I see change, the size and the model to implement
   with), how a sub-task is done, then each sub-task with its evidence, exact steps, validation,
   mutation and commit message. Mark each sub-task for Opus 5.5 unless it needs a design choice
   made from a probe; say why for each one you keep for Fable. Write it so an Opus session can
   implement a sub-task from that file and the handoff's §4 alone. End it with the prompt for
   the first implementing session.
4. The plan must place every item of §7's inventory in a run, or say why it is left out: the
   best parameters, the metrics, the tables (the trials dataframe of each study among them), the
   figures, the artifacts, the tags and the dataset.
Then stop: a summary of the plan, the questions still open, the notebooks' md5 (unchanged) and
the commit message in a copyable code block; update the status lines at the top of the handoff.
Don't run the test evaluation on my cache (E11). Never write the repo root's mlflow.db or
mlartifacts/: a probe uses a store in your scratchpad. My marimo session may be open: this
session edits no notebook. Keep it simple; no private helpers; a notebook function reads no
notebook global; src returns the library's object. I commit myself: never commit, no
Co-Authored-By line, no "Generated with Claude Code" in PR text, never git
checkout/stash/reset/mv.
```

**Status (2026-11-12, PR 7 merged as #26, `574287e`):**
- `main` holds PRs 3–7. The branch `feat/mlflow-runs` is from `main` at `574287e`; its first
  commit is this handoff with the merge recorded (the user's):

  ```text
  docs(notebook): the handoff after PR #26's merge; a simplification review of the tuning and the figures next, then the MLflow plan
  ```
- The notebooks' md5:
  - `01_eda.py` `4bc1ba3a52dc2ad55d0097a707bd1ccc`;
  - `02_objective_eda.py` `373c1c39f717935cb08ce14ff6e05a3a`;
  - `03_hyperparameter_tuning.py` `47c8ce343350475eebe8c2007a00397e`.
- Check C's references (§4, "Since PR 7's close"): `check_c_close_7_eda.pkl` (the EDA, with its
  two figures' JSON) and `check_c_close_7_tuning.pkl` (the tuning; `check_c_7_1e_tuning.py`), in
  the scratchpad named in the status at the top. If they are gone, rewrite the scripts from §4
  and run Check C on HEAD before the first edit, keeping those pickles.
- The user's cache `studies/` holds 50 studies; a click loads them. **The test part has still not
  been run on it** (E11: the user's run, at any time).

**Status (2026-11-12, end of session; the review decided; the next session starts at S1):**
- Step 1 below is **done as a review and decided**:
  [SIMPLIFICATION_REVIEW_PLAN.md](SIMPLIFICATION_REVIEW_PLAN.md) holds the findings, the
  user's decisions (S1–S8 accepted, S7 as (b); L1–L8 left) and, per accepted sub-task, the
  steps, the validation, the mutation and the commit message.
- **What remains of step 1:** implementing S1, S2, S3, S4, S6, S7, S5, S8 in that order, one
  stop each. **Opus 5.5** for S1–S4, S6 and S8; **Fable** for S7 and S5 (planned in plan mode
  first; S5 in four stops, S7 in three).
- **No check was run in this session** (docs only). The check scripts and the references are
  in `/private/tmp/claude-501/-Users-galkampel-Desktop-Projects-age-group-prediction/a655f82e-bc56-46e9-8f40-acd442dc310a/scratchpad`, each script's `S=` already set to it and its `pycache/` compiled; a new session
  copies them to its own scratchpad and sets `S=` again.
- **Open, the user's (one minute, any time):** S4's manual check (the review plan's S4), to
  record whether changing the best-runs "Metric" menu discards the inspection results. S4 is
  accepted either way.
- The step-2 MLflow plan starts only after the accepted sub-tasks are done or dropped.

Next (the user's, 2026-11-12), one step per approval, each stopped with a file-by-file summary,
the checks, the notebooks' md5 and the commit message in a copyable code block:
1. **A review for overcomplication, before the MLflow plan** (read-only; planned first in plan
   mode). Is the code overcomplicated, and can it be simplified? Two areas:
   - **the hyperparameter tuning:** the package `src/age_group_prediction/hyperparameter_tuning/`
     (`params.py`, `search_spaces.py`, `components.py`, `builders.py`, `aggregation.py`,
     `cross_validation.py`, `__init__.py`; about 1240 lines) and the notebooks' tuning cells
     (the run settings, the loops, the records, the runs and scores tables, F4's two functions,
     `build_trials_table`);
   - **the visualization** (only in the notebooks; no `src` module plots): `03`'s
     `forest_figure`, `ridge_figure`, `permutation_figure`, `beeswarm_figure`, the waterfall
     cell, 7.3's count and share figures, and `02`'s EDA figure cells.

   Each finding judged against the user's rules (§3's "do not overcomplicate", §4's "The user's
   style", the API preferences): what can be removed, merged or made plainer; its evidence (the
   lines, what reads it, what a change would break or change in the outputs); a recommendation
   and its trade-off. The findings go into a new plan doc in `docs/`, as sub-tasks the user
   accepts or rejects one by one; each accepted simplification is its own stop, its outputs
   unchanged unless the user decides otherwise (Check C equal to the close's run), a valid path
   kept (the study cache's names, the records' keys), a `src` change its own approved stop.
2. **Then the MLflow plan** (in plan mode, after the review's decisions): the MLflow runs and
   D4 (EXPERIMENT_NOTEBOOK_PLAN.md: the comparison table and the final run, E11), and what
   happens to the old `tracking/` package (the old stack's; the roadmap deletes it).
3. **E11's run** of the test part on the user's cache is the user's, at any time.

The user's preferences:
- plan docs in `docs/`, split into sub-tasks validated one at a time;
- each sub-task planned first (the facts re-verified with read-only probes; design questions
  with evidence and a recommendation, their context explained in the chat before asking), then
  implemented after approval;
- each sub-task stopped with a file-by-file summary, the checks, the notebooks' md5 and the
  commit message in a copyable code block;
- marimo's UI terms explained;
- the implementation kept simple, with meaningful names;
- the user commits; marimo's editor may trim returns when the user saves (check the md5 and
  show the diff before each sub-task).

**The prompt for the next session:** (for an Opus 5.5 session; S1 only)

```text
Read docs/SIMPLIFICATION_REVIEW_PLAN.md in full (the status, §2 the sub-tasks at a glance,
§3 how a sub-task is done, §4's S1), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the status at
the top, §4 (how to work, git and the editor, the checks since PR 7's close, the traps, the
iCloud notes, the user's style) and §6. Then the code S1 names in
notebooks/03_hyperparameter_tuning.py: the bootstrap evaluator's cell, the best-runs cell, the
paired-difference cell, the test evaluation cell and the test figures cell.
Verify the state first:
- the branch feat/mlflow-runs, HEAD my commit of the handoff's end-of-session update (on
  9b5baf0, the review's docs), `git status` clean;
- the notebooks' md5 (`cat <file> | md5`): 02_objective_eda.py
  373c1c39f717935cb08ce14ff6e05a3a, 03_hyperparameter_tuning.py 47c8ce343350475eebe8c2007a00397e;
- no iCloud-offloaded files: `find .git src notebooks tests docs configs -flags +dataless -type f
  | grep -vc __pycache__` is 0.
If anything differs (my marimo editor may have saved over a notebook: trimmed returns, an empty
cell), stop and show me the diff. Then copy checks/, probes/, viewer/, the logs and the pickles
from the scratchpad the handoff's top status names into your scratchpad, set each script's S=
to it, and compile the pycache (§4's iCloud notes). If that scratchpad is gone, tell me before
rewriting anything.
Then do sub-task S1 only (the bootstrap statistics and the paired difference as two
functions), exactly as the review plan's S1 describes: plan it first in plan mode (re-verify
its line numbers and facts read-only, list the exact edits), wait for my go, implement it, run
the checks of the review plan's §3 (the runner copied from run_close_7.sh, Check C equal to
check_c_close_7_tuning.pkl and check_c_close_7_eda.pkl with nothing excepted, and S1's
mutation). The outputs must not change. Do not start S2.
Do not do S5 or S7 in this session: they are planned for another model.
Don't run the test evaluation on my cache: that run is mine (E11). My marimo session may be
open: tell me before editing the notebook and remind me to reload it after (not to save from
it). Keep the implementation simple; no private helpers; a notebook function reads no notebook
global. Stop with a file-by-file summary, the checks, the notebooks' md5 and the commit message
in a copyable code block; tick S1 and update the status lines in the review plan and at the top
of the handoff. I commit myself: never commit, no Co-Authored-By line, no "Generated with
Claude Code" in PR text, never git checkout/stash/reset/mv.
```

**The prompt for the S5 session** (a Fable session; S5.0 first, each stop approved):

```text
Read docs/SIMPLIFICATION_REVIEW_PLAN.md (the status, §2, §3 how a sub-task is done, §4's S5;
S1-S4, S6 and S8 are done, S7 was dropped), then docs/EXPERIMENT_NOTEBOOK_HANDOFF.md: the
status at the top, §4 (how to work, git and the editor, the checks, the traps, the iCloud notes,
the user's style) and §6. Then the figure code S5 names: notebooks/03_hyperparameter_tuning.py's
forest_figure, ridge_figure, permutation_figure, beeswarm_figure, the waterfall, the two count
figures and the shares bars, and notebooks/02_objective_eda.py's two figure cells.
Verify the state first: the branch feat/mlflow-runs, HEAD my commit of S8 (on 81988ea),
`git status` clean; the notebooks' md5 as the handoff's top status; no iCloud-offloaded files.
If anything differs, stop and show me the diff. Copy the scratchpad the top status names into
yours, set each script's S= to it, compile the pycache; update the four probe scripts the top
status lists before S5.0.
Then plan S5 in plan mode, starting with S5.0 (read-only): screenshots of each figure as today
and with the shared style, shown to me as pairs, and your recommendation: a plotly template or a
style_figure function. Wait for my choice. Then S5.1, S5.2, S5.3, one stop each with my approval:
every frame equal to check_c_s8_*, each figure's traces equal and its effective layout equal (or
the screenshots alike), screenshots before and after shown to me.
Don't run the test evaluation on my cache (E11). My marimo session may be open: tell me before
editing a notebook and remind me to reload it after. Keep it simple; no private helpers; a
notebook function reads no notebook global. Stop each step with a file-by-file summary, the
checks, the notebooks' md5 and the commit message in a copyable code block; tick and update the
status lines. I commit myself: never commit, no Co-Authored-By line, no "Generated with Claude
Code" in PR text, never git checkout/stash/reset/mv.
```

## 7. The MLflow part: the brief for the plan

Written 2026-11-14 for the session that plans it. Facts here were read from the code on HEAD
`10570a8`; the plan re-verifies them. What MLflow itself does is stated as a practice to check
against the docs, not as a verified fact.

### 7.1 The goal, and what is out of scope

**The goal:** the tuning notebook's results become MLflow runs: each run's settings and best
parameters, its metrics, its tables, its figures and its artifacts, so that the runs can be
compared in the MLflow UI and a result can be traced to its data, seed and code.

**Out of scope:**
- no re-tuning: the 50 stored studies are loaded, never recomputed;
- the outputs of both notebooks stay as they are (Check C equal to `check_c_s5_3_*`);
- the repo root's `mlflow.db` and `mlartifacts/` are the canonical store of the old stack's
  final evaluation and **must never be written**;
- E11's run of the test part on the user's cache stays the user's.

### 7.2 The setup that exists

- **MLflow 3.16.0** (`mlflow>=3.16,<4`, the optional dependency group `tracking`) and Optuna
  4.9.0, both in `~/.venvs/age-group-prediction` and the project's `.venv`.
- **The scratch store:** `.env` (template `.env.example`) sets
  `MLFLOW_TRACKING_URI=sqlite:///.mlflow-local/mlflow.db`,
  `MLFLOW_EXPERIMENT_NAME=age-group-local` and
  `AGE_GROUP_MLFLOW_ARTIFACT_LOCATION=.mlflow-local/mlartifacts`. The notebook is run with
  `uv run --env-file .env --group notebook --group tracking marimo edit <notebook>`.
- **Neither notebook imports `mlflow` yet.** What was written for it: `flatten` and
  `config_hash` in both notebooks' data cell (the simulator's config as dotted keys, and its
  SHA-256, the data's version).
- **The old `tracking/` package** (`src/age_group_prediction/tracking/`, 1,858 lines:
  `runs.py`, `candidates.py`, `evidence.py`, `final.py`, `pyfunc_model.py`, `settings.py`) and
  [MLFLOW_EXPERIMENTS_GUIDE.md](MLFLOW_EXPERIMENTS_GUIDE.md) belong to the old stack. They
  cannot log the new models; the roadmap deletes them
  ([MODEL_REIMPLEMENTATION_PLAN.md](MODEL_REIMPLEMENTATION_PLAN.md) §5).
- **The earlier decisions,** in [EXPERIMENT_NOTEBOOK_PLAN.md](EXPERIMENT_NOTEBOOK_PLAN.md): E9
  (what one run logs), E10 (inline calls first, then functions in one new module
  `mlflow_runs.py`, no class), E11 (the final run, refit on train + validation, tagged
  `final=true`), D1e (the guard that refuses the canonical store), D2–D5. Their dated notes say
  which parts are superseded: there is no study per cohort, no `TuningResult`, no
  `feature_variant`; the tuning (D2, D3) and the final evaluation (E11, PR 7) already exist in
  the notebook without MLflow.

### 7.3 The flow today

`notebooks/03_hyperparameter_tuning.py`, in order. The names are the notebook's; a logging cell
would read them.

1. **The data:** `DATA_SETTINGS`, the simulated frame, `config_hash`.
2. **The split:** `train_age_group`, `val_age_group`, `test_age_group` (each with `X`, `Y`,
   `exposure`, `groups`, `ids`); one `seed`.
3. **The metrics:** `METRICS` (six), `OBJECTIVE_METRIC` (the studies' objective, RMSE),
   `SELECTION_METRIC` (the best run's rule, RMSE).
4. **The tuner and the cache:** `tuner` (a `CrossValidationTuner`; `n_trials` 100); `studies_dir`,
   a folder named after the data's hash, the split and the trial settings, holding one Optuna
   journal file per study, named by `build_study_name`.
5. **The independent cohorts model** (the button `run_model1`): 8 run settings
   (`MODEL1_RUN_SETTINGS`: family × exposure), one joint study each. `MODEL1_RUNS` holds a record
   per run: the settings, `feature_transformers`, `components` (their `to_dict()` is the
   declaration), the fitted `model`, `cv_best`, `n_complete`, `n_failed`, `seconds`, `scores` (a
   point score per dataset, cohort and metric). The tables `model1_runs_df`, `model1_scores_df`.
6. **The total times probability model** (the button `run_model2`): 16 run settings
   (`MODEL2_RUN_SETTINGS`), `MODEL2_RUNS`, `model2_runs_df`, `model2_scores_df`.
7. **The best runs:** `best_runs` (one record per model, the lowest validation composite
   `SELECTION_METRIC`); `best_runs_val_scores_df` (the point score and the bootstrap's mean,
   median, sd and 95% bounds), `best_replicate_scores`; the paired difference
   `best_difference_df`, `best_difference_replicates`; the figures `best_runs_figure`,
   `best_difference_figure` (a forest or a ridge, by a menu).
8. **The inspection** (the button `run_inspection`): `best_runs_permutation`, `best_runs_shap`,
   `importance_df`, `permutation_figures`, `shap_beeswarm_figures`.
9. **The test evaluation** (the button `run_test_evaluation`; **E11: the user's click on the
   real cache**): `test_models` (refit on train + validation), `test_predictions`,
   `test_scores_df`, `test_replicate_scores`, `test_difference_df`, `val_against_test_df`,
   `test_runs_figure`, `test_difference_figure`; `test_shap`, `test_permutation`,
   `test_importance_df`, `test_permutation_figures`, `test_beeswarm_figures`.
10. **The reading of the test predictions:** `test_buildings_df`, `test_building_scores_df`,
    `test_waterfall_figures`, `test_counts_histogram`, `test_counts_scatter`, the selection's
    tables and `test_selection_shares_bars`. Most follow menus (a model, a cohort, a
    neighborhood, a building), so a logged figure is one menu state.

`notebooks/02_objective_eda.py` (the button `run_eda`): three objectives per model, Model 2 by
coordinate descent and by the joint method; `eda_model1_df`, `eda_model2_df`,
`eda_model2_joint_df`; the trials tables `eda_model1_trials_df`, `eda_model2_trials_df`,
`eda_model2_joint_trials_df` (built by `build_trials_table`: a row per trial with its id, state,
seconds, objective, the six metrics, the transformers' names and the hyperparameters);
`eda_best_df`; `eda_figures`, `eda_metric_figures`. **The tuning notebook keeps no trials:** its
records hold the best model only (3.4, M14), and the trials are read back from the stored
studies.

### 7.4 What to log: the inventory to place

The plan places each item in a run, or says why it is left out.

| Kind | Items |
|---|---|
| Parameters | the run's settings (the model, the family or families, `use_exposure`, the sharing flags); the data's `config_hash` and the config's dotted keys; the split's method and sizes, `n_train` / `n_val` / `n_test`; `seed` and the study's seed; `n_trials`, `n_startup_trials`, `n_splits`, the objective; the search space; **the best parameters**, per component (the study's `best_params`, and the components' `to_dict()`) |
| Metrics | `cv_best`; every point score per dataset (train, validation), cohort and metric; for the best runs the bootstrap's mean, median, sd and bounds, and the paired difference; `seconds`, `n_complete`, `n_failed`; the test scores **only** in the final run |
| Tables | **the trials dataframe of each study**; the runs and scores tables; `importance_df` and `test_importance_df`; `val_against_test_df`; `test_buildings_df` and `test_building_scores_df`; from the EDA, the trials tables and `eda_best_df` |
| Figures | the forest and the ridge (the runs and the difference, validation and test); the permutation figures; the beeswarms; the waterfalls; the two count figures; the shares bars; from the EDA, `eda_figures` and `eda_metric_figures` |
| Artifacts | the fitted model; the components' declarations and the best parameters as JSON; the study's journal file; the feature transformers' description; the bootstrap replicates, if the plan finds a reader for them |
| Tags and lineage | the model's label, the family, the stage (a tuning run, a best run, the final run), the git commit, the notebook; the dataset (its hash, its rows) |

### 7.5 MLflow practices to apply

Each is to be **checked against the MLflow 3.16 docs before it is planned** (the
`searching-mlflow-docs` skill); the handoff's author did not verify them in this repo.

- **One experiment, set once** in a guarded cell (D1e): the tracking URI read from the
  environment, the canonical store refused, no run opened at import.
- **A run per study, the trials as a logged table.** 24 runs with a trials table each, against
  2,400 child runs (one per trial) that the UI must list and the store must hold. The child-run
  form is the usual Optuna pattern and makes each trial filterable; state both with their cost
  and let the user choose (§7.7).
- **`mlflow.log_table`** for a frame the UI should show and `load_table` should read back;
  `log_artifact` for a file nobody queries.
- **`mlflow.log_figure`** takes a plotly figure and writes HTML, which keeps the hover text.
  `kaleido` is not installed, so a PNG is not available without a new dependency.
- **`mlflow.log_dict`** for JSON (the best parameters, the components' declarations).
- **Parameters are flat and short:** dotted keys (`flatten` exists); a long value (the search
  space) is better as a JSON artifact than as a parameter.
- **Metric names** in one scheme, for example `<dataset>/<cohort>/<metric>`, so the UI groups
  them; one logged value per name (these are not training curves).
- **The dataset's lineage** through `mlflow.data` and `mlflow.log_input`, the digest the
  `config_hash`.
- **The model as an MLflow 3 logged model** with a signature and an input example, if the
  flavor can carry this model (§7.6); otherwise as a plain artifact.
- **Tags, not free text,** for what a search filters on; the git commit as a tag.
- **Reading back:** `mlflow.search_runs` returns a frame; a comparison table needs nothing
  more.

### 7.6 The traps of this repo

- **marimo reruns cells, and a click loads the cache.** A logging call inside a tune cell would
  log again at every click and every rerun. Logging needs its own button, and a rule for a run
  that already exists: skip it, replace it, or refuse. The study's name (`build_study_name`) is
  the natural key, as it is for the study cache.
- **The fitted models need cloudpickle:** `pickle` fails on a feature transformer's lambda
  (§4's traps). And `predict(X, exposure=...)` takes a second input, which a plain scikit-learn
  flavor's signature does not carry; the old `tracking/pyfunc_model.py` shows one way the old
  stack wrapped it.
- **The checks:** Check C runs each notebook's 3-trial copy with every button clicked under
  `PYTHONWARNINGS=error`, with `MLFLOW_TRACKING_URI=sqlite:///$S/mlflow.db` (the scratchpad). A
  logging cell must pass there, and must not make the 3-trial copy write the user's store. A
  unit test uses a store in `tmp_path` and `pytest.importorskip("mlflow")`. The suite deselects
  6 MLflow warnings of the old stack; a new warning under `-W error` fails a run.
- **The characterization tests** pin that no model is fitted outside a run button and that
  every cell holding `tuner.tune_` holds `mo.stop(not `; D1e adds "the script opens no run".
- **Importing the package imports the old stack** (pyro, about 3 s; §5). A new module is not
  imported from the package root (E10).
- **`mo.ui.table` and the menus:** a figure in the notebook is one menu state; decide which
  states are logged (the defaults, or each model and cohort).
- **The user's rules** (§4, and the API preferences): a function only if it is reused; `src`
  returns the library's object and the caller builds the frames; nothing global, settings
  injected; no private helpers; a notebook function reads no notebook global.

### 7.7 The open questions for the user

Each is asked with the interactive question tool: the options, the evidence, the
recommendation first.

1. **The run structure:** a run per study with the trials as a table; or a parent run per study
   with a child run per trial; and whether the two best runs and the final run are runs of
   their own or tags on existing ones.
2. **Where the logging code lives:** inline in the notebook's cells, or functions in
   `src/age_group_prediction/mlflow_runs.py` (E10), and from which sub-task on.
3. **What triggers logging:** one "Log to MLflow" button for everything computed so far, or one
   per section; and what happens when the run exists.
4. **The model:** an MLflow 3 logged model (which flavor, with the exposure), or a cloudpickle
   artifact.
5. **D4's comparison table:** the notebook already has the runs tables, the best runs and PR
   7's validation-against-test table. Is a table read back with `search_runs` still wanted?
6. **The EDA notebook:** does it log anything (its 50 studies' trials tables and figures), or
   is MLflow the tuning notebook's only?
7. **The final run and its guard:** logged from the test button's results, tagged `final=true`,
   refused when one exists in the experiment (D4)? On the user's click only.
8. **The old `tracking/` package and its guide:** left untouched, or deleted in this work.
9. **The figures' menu states** to log, and whether the EDA's 27 figures are worth their size.

### 7.8 How the plan is written, and who implements it

- **The plan:** `docs/MLFLOW_RUNS_PLAN.md`, by Fable in plan mode, in
  [the review plan](SIMPLIFICATION_REVIEW_PLAN.md)'s form: the question and the verdict; the
  sub-tasks at a glance (what the user sees change, the size, the model to implement with); how
  a sub-task is done; then each sub-task with its evidence, exact steps, validation, mutation
  and commit message.
- **The implementing model:** Opus 5.5 for every sub-task whose steps can be written exactly
  and whose check says plainly whether it is right. Fable only where a design choice is made
  from a probe (for example how the model is logged, if the docs leave it open); the plan says
  why for each.
- **Each sub-task is one stop:** planned in plan mode first, the user's go, the checks of §4,
  a file-by-file summary, the notebooks' md5, the commit message in a copyable code block.
- **A first sub-task worth considering:** a read-only probe on the 3-trial copy with a store in
  the scratchpad, logging one run by hand and reading it back (the table, a figure, the model),
  so that every later step rests on a call that was seen to work.
