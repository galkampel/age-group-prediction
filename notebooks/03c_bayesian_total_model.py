import marimo

__generated_with = "0.24.0"
app = marimo.App()


@app.cell
def _():
    import sys

    import marimo as mo
    import numpy as np
    import pandas as pd

    # Python 3.13 on macOS skips the venv's hidden .pth file that points at src.
    # Every cell depends on `mo`, so this runs before any project import.
    _src = str(mo.notebook_dir().parent / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)
    return mo, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Age Group Prediction: the Bayesian total alone

    How many children a building has, with a whole distribution instead of one
    number: the NB2 total of `docs/MODEL3_PLAN.md` §3, neighborhoods left out,
    trained by stochastic variational inference (SVI).

    1. Setup: the data, the split, the folds and the count feature sets of
       `03_hyperparameter_tuning.py`.
    2. One fit, step by step, with the default priors.
    3. Its evaluation on the training and the validation buildings.
    4. The calibration check: whether the predicted distributions can be trusted.

    The tuning follows. The test part is not read here.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Setup

    ### Data generation

    The synthetic population of `02_objective_eda.py`, where it is described;
    the same code as `03_hyperparameter_tuning.py` (a test pins the two
    notebooks' setup equal).
    """)
    return


@app.cell
def _():
    import hashlib
    import json

    from age_group_prediction.feature_engineering import (
        Center,
        CenterByReferencePoint,
        DomainScale,
        FeatureTransformer,
        Interaction,
        Log,
        OneHot,
        Plan,
        Quadratic,
        RelativeSaturation,
        Standardize,
    )
    from age_group_prediction.preprocessing import ExposureTransformer, ShareTransformer
    from age_group_prediction.splitting import Splitter
    from age_group_prediction.utils import AgeGroupDataset
    from student_simulator import (
        ApartmentSimulator,
        BuildingSimulator,
        CohortCompositionSimulator,
        NeighborhoodSimulator,
        StudentPopulationSimulator,
        TotalChildrenSimulator,
        load_simulation_config,
    )

    return (
        AgeGroupDataset,
        ApartmentSimulator,
        BuildingSimulator,
        Center,
        CenterByReferencePoint,
        CohortCompositionSimulator,
        DomainScale,
        ExposureTransformer,
        FeatureTransformer,
        Interaction,
        Log,
        NeighborhoodSimulator,
        OneHot,
        Plan,
        Quadratic,
        RelativeSaturation,
        ShareTransformer,
        Splitter,
        Standardize,
        StudentPopulationSimulator,
        TotalChildrenSimulator,
        hashlib,
        json,
        load_simulation_config,
    )


@app.cell
def _(load_simulation_config, mo):
    project_root = mo.notebook_dir().parent
    config_path = project_root / "configs" / "simulation.yml"
    n_neighborhoods = 150  # the config has 60
    buildings_per_neighborhood_rate = 9.0
    simulation_seed = None  # None: the config's seed; an int overrides it

    base_config = load_simulation_config(config_path)
    # Validated, unlike model_copy: each value is coerced to its field's type
    # (9 to 9.0), so the config hash does not depend on how it was typed.
    config = base_config.with_overrides(
        {
            "simulation": {
                "n_neighborhoods": n_neighborhoods,
                **({} if simulation_seed is None else {"seed": simulation_seed}),
            },
            "building": {
                "buildings_per_neighborhood_rate": buildings_per_neighborhood_rate
            },
        }
    )
    # The effective values, read back from the config: what every logged run will hold.
    DATA_SETTINGS = {
        "config_path": str(config_path.relative_to(project_root)),
        "n_neighborhoods": config.simulation.n_neighborhoods,
        "buildings_per_neighborhood_rate": config.building.buildings_per_neighborhood_rate,
        "simulation_seed": config.simulation.seed,
    }

    DATA_SETTINGS
    return DATA_SETTINGS, config, project_root


@app.cell
def _(
    ApartmentSimulator,
    BuildingSimulator,
    CohortCompositionSimulator,
    NeighborhoodSimulator,
    ShareTransformer,
    StudentPopulationSimulator,
    TotalChildrenSimulator,
    config,
    mo,
):
    simulator = StudentPopulationSimulator(
        NeighborhoodSimulator(config.simulation, config.neighborhood),
        BuildingSimulator(config.simulation, config.building, config.transforms),
        ApartmentSimulator(config.simulation, config.building.room_mix),
        TotalChildrenSimulator(
            config.simulation, config.total_children, config.transforms
        ),
        CohortCompositionSimulator(
            config.simulation, config.cohort, config.transforms, config.total_children
        ),
        n_neighborhoods=config.simulation.n_neighborhoods,
        seed=config.simulation.seed,
    )
    simulation_res = simulator.simulate()
    df = simulation_res.dataset
    share_cols = ("3_rooms", "4_rooms", "5_rooms", "6_rooms")
    share_transformer = ShareTransformer(share_cols, reference_column="3_rooms")
    df = share_transformer.fit_transform(df)
    mo.md(f"```text\n{df.head().to_string(index=False)}\n```")
    return (df,)


@app.cell
def _(ExposureTransformer, df):
    targets = ["n_kindergarten", "n_elementary", "n_highschool"]
    exposure_col = "n_apartments"
    groups_col = "neighborhood_id"
    id_col = "building_id"
    X, Y = df.drop(columns=[id_col, groups_col, *targets]), df[targets]
    groups, ids = df[groups_col], df[id_col]
    # Checks every exposure is finite and > 0; the models leave that to it.
    exposure = ExposureTransformer(exposure_col).fit_transform(df)

    print(X.shape, Y.shape, groups.shape, exposure.shape)
    return X, Y, exposure, groups, ids


@app.cell
def _(DATA_SETTINGS, X, config, df, groups, hashlib, json, mo, pd):
    def flatten(mapping: dict, prefix: str = "") -> dict:
        """``{"a": {"b": 1}}`` to ``{"a.b": 1}``: MLflow parameters are flat."""
        flat = {}
        for key, value in mapping.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                flat.update(flatten(value, f"{name}."))
            else:
                flat[name] = value
        return flat

    config_params = flatten(config.model_dump())
    # The data's version: the effective config (overrides included). Keys
    # sorted, so the hash does not depend on the dump's order.
    config_hash = hashlib.sha256(
        json.dumps(config_params, sort_keys=True).encode()
    ).hexdigest()

    print(
        "data_settings "
        + " ".join(f"{name}={value}" for name, value in DATA_SETTINGS.items())
    )
    print(
        f"data rows={len(df)} neighborhoods={groups.nunique()} "
        f"config_hash={config_hash}"
    )
    mo.vstack(
        [
            mo.md(
                f"```text\n{pd.DataFrame([DATA_SETTINGS]).to_string(index=False)}\n```"
            ),
            mo.md(
                f"**{len(df):,} buildings** in {groups.nunique()} neighborhoods; "
                f"{len(config_params)} configuration parameters."
            ),
            mo.md(f"```text\nconfig hash: {config_hash}\n```"),
            mo.md(f"```text\n{X.head().to_string(index=False)}\n```"),
        ]
    )
    return


@app.cell
def _(pd, project_root):
    import os
    import subprocess
    import warnings
    from pathlib import Path

    import mlflow

    # The store: a scratch sqlite file and an artifact folder, from the environment (.env);
    # never the canonical store at the repo root, which an unset URI would open (MLflow's
    # default is sqlite:///mlflow.db in the working directory) (D1e).
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME")
    artifact_location = os.environ.get("AGE_GROUP_MLFLOW_ARTIFACT_LOCATION")
    if tracking_uri is None:
        raise ValueError(
            "MLFLOW_TRACKING_URI is unset: MLflow would use sqlite:///mlflow.db, the canonical store"
        )
    if not tracking_uri.startswith("sqlite:///"):
        raise ValueError(
            f"MLFLOW_TRACKING_URI must be a sqlite:/// URI, got {tracking_uri!r}"
        )
    # A relative path resolves against the working directory, as SQLAlchemy resolves it.
    if (
        Path(tracking_uri.removeprefix("sqlite:///")).resolve()
        == (project_root / "mlflow.db").resolve()
    ):
        raise ValueError(f"MLFLOW_TRACKING_URI {tracking_uri!r} is the canonical store")
    if experiment_name is None:
        raise ValueError("MLFLOW_EXPERIMENT_NAME is unset")
    if artifact_location is None:
        raise ValueError("AGE_GROUP_MLFLOW_ARTIFACT_LOCATION is unset")
    if Path(artifact_location).resolve() == (project_root / "mlartifacts").resolve():
        raise ValueError(
            f"AGE_GROUP_MLFLOW_ARTIFACT_LOCATION {artifact_location!r} is the canonical one"
        )
    # pandas 3 warns inside two MLflow calls (M0): log_table's select_dtypes on a str
    # column, and log_input's schema on an int column. Each filtered by its category,
    # message and module, so any other warning still shows.
    warnings.filterwarnings(
        "ignore",
        category=pd.errors.Pandas4Warning,
        message="For backward compatibility, 'str' dtypes are included by select_dtypes",
        module="mlflow.tracking.client",
    )
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message="Hint: Inferred schema contains integer",
        module="mlflow.types.utils",
    )
    # MLflow reads the two variables checked above at every call, so no global is set
    # (no set_tracking_uri, no set_experiment). The experiment is created here, with its
    # artifact location: MLflow would create it on the first run without one. An
    # experiment that exists keeps the location it was created with, which MLflow uses
    # over the variable: it must be the variable's.
    _experiment = mlflow.get_experiment_by_name(experiment_name)
    if _experiment is None:
        mlflow.create_experiment(
            experiment_name, artifact_location=str(Path(artifact_location).resolve())
        )
    elif _experiment.artifact_location != str(Path(artifact_location).resolve()):
        raise ValueError(
            f"the experiment {experiment_name!r} stores its artifacts in "
            f"{_experiment.artifact_location!r}, not in "
            f"AGE_GROUP_MLFLOW_ARTIFACT_LOCATION {artifact_location!r}"
        )
    # The code's version, tags of every logged run: the notebook, HEAD, and whether a tracked
    # file differs from it; git runs in src (in Check C's copy a link to the repo).
    code_tags = {
        "notebook": "notebooks/03c_bayesian_total_model.py",
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root / "src",
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "git_dirty": str(
            bool(
                subprocess.run(
                    ["git", "status", "--porcelain", "--untracked-files=no"],
                    cwd=project_root / "src",
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
            )
        ).lower(),
    }
    print(f"experiment={experiment_name} tracking_uri={tracking_uri}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Settings

    The seed, the split and the folds of `03_hyperparameter_tuning.py`; the
    tuning's own settings come with the tuning.
    """)
    return


@app.cell
def _(mo, pd):
    seed = 42
    split_method = "random"  # "random", "stratified_by_group" or "grouped"
    test_size = 0.2  # share of the whole table
    val_size = 0.2  # share of the whole table, so 0.25 of the remainder
    n_splits = 5

    EXPERIMENT_SETTINGS = {
        "seed": seed,
        "split_method": split_method,
        "test_size": test_size,
        "val_size": val_size,
        "n_splits": n_splits,
    }
    print(
        "experiment_settings "
        + " ".join(f"{name}={value}" for name, value in EXPERIMENT_SETTINGS.items())
    )
    mo.md(f"```text\n{pd.DataFrame([EXPERIMENT_SETTINGS]).to_string(index=False)}\n```")
    return n_splits, seed, split_method, test_size, val_size


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train, validation and test split

    The split and the folds of `02_objective_eda.py`, where they are
    described. The test part is cut off and not kept.
    """)
    return


@app.cell
def _(
    AgeGroupDataset,
    Splitter,
    X,
    Y,
    df,
    exposure,
    groups,
    ids,
    seed,
    split_method,
    test_size,
    val_size,
):
    splitter = Splitter(split_method)
    # random reads none
    split_groups = None if split_method == "random" else groups
    train_val_index, test_index = splitter.train_test_indices(
        df, split_groups, test_size=test_size, random_state=seed
    )
    groups_train_val = (
        None if split_groups is None else split_groups.iloc[train_val_index]
    )
    train_sub, val_sub = splitter.train_test_indices(
        df.iloc[train_val_index],
        groups_train_val,
        test_size=val_size / (1 - test_size),
        random_state=seed,
    )
    # The second call returns positions inside the remainder: map them back
    # to table positions.
    train_index, val_index = train_val_index[train_sub], train_val_index[val_sub]
    # One record per part, each component taken at the part's positions.
    train_age_group, val_age_group = (
        AgeGroupDataset(
            X=X.iloc[index],
            Y=Y.iloc[index],
            exposure=exposure.iloc[index],
            groups=groups.iloc[index],
            ids=ids.iloc[index],
        )
        for index in (train_index, val_index)
    )
    print(
        f"split n_train={len(train_index)} n_val={len(val_index)} "
        f"n_test={len(test_index)}"
    )
    return splitter, train_age_group, val_age_group


@app.cell
def _(n_splits, seed, split_method, splitter, train_age_group):
    cv = splitter.cv(n_splits=n_splits, random_state=seed)
    # What cv.split takes: the training rows' groups, or None under random,
    # since KFold warns when given groups (an error under -W error).
    cv_groups = None if split_method == "random" else train_age_group.groups
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Feature sets

    The seven candidates of the count GLMs in `03_hyperparameter_tuning.py`,
    the same declarations. `n_apartments` is the exposure, never a feature.
    """)
    return


@app.cell
def _(
    Center,
    CenterByReferencePoint,
    DomainScale,
    Log,
    OneHot,
    Plan,
    Quadratic,
    RelativeSaturation,
    Standardize,
):
    # §8.0: the 3-room share is the omitted reference.
    ROOM_SHARES = ("4_rooms_share", "5_rooms_share", "6_rooms_share")
    # The treatments, named for what they do; each variant below applies them
    # to its columns. scale_by: DomainScale divides by it, so a one-unit
    # change of the output is 0.1 or 2 of the input.
    standardize_plan = Plan(name="standardize", transforms=(Standardize(),))
    center_scale_by_tenth_plan = Plan(
        name="center_scale_by_0.1", transforms=(Center(), DomainScale(scale=0.1))
    )
    scale_by_two_plan = Plan(name="scale_by_2", transforms=(DomainScale(scale=2.0),))
    # The categorical columns and their levels, each column's first level its
    # reference, which the linear models drop.
    CATEGORIES = {
        "school_status": ("none", "existing", "planned"),
        "project_type": ("urban_renewal", "new_area"),
    }
    one_hot_drop_first_plan = Plan(
        name="one_hot_drop_first",
        transforms=(OneHot(categories=CATEGORIES, drop="first"),),
    )
    square_around_zero_plan = Plan(
        name="square_around_0",
        transforms=(CenterByReferencePoint(reference_point=0.0), Quadratic()),
    )
    # The log of the household's excess over one adult, standardized.
    log_excess_household_plan = Plan(
        name="log_excess_household",
        transforms=(
            CenterByReferencePoint(reference_point=1.0),
            Log(),
            Standardize(),
        ),
    )
    # §8.5.2: the column becomes <column>_sat.
    relative_saturation_plan = Plan(
        name="relative_saturation", transforms=(RelativeSaturation(),)
    )
    return (
        CATEGORIES,
        ROOM_SHARES,
        center_scale_by_tenth_plan,
        log_excess_household_plan,
        one_hot_drop_first_plan,
        relative_saturation_plan,
        scale_by_two_plan,
        square_around_zero_plan,
        standardize_plan,
    )


@app.cell
def _(
    CATEGORIES,
    FeatureTransformer,
    Interaction,
    ROOM_SHARES,
    center_scale_by_tenth_plan,
    log_excess_household_plan,
    one_hot_drop_first_plan,
    relative_saturation_plan,
    scale_by_two_plan,
    square_around_zero_plan,
    standardize_plan,
):
    # §8.2: the base of every GLM, count or probability model; n_apartments is
    # the exposure only, never a plan's column.
    glm_base = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
    )
    # §8.5: candidates 2-4, each changing the count model's plans once.
    count__ses_quadratic = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
            (square_around_zero_plan, ["ses"]),
        ),
    )
    count__daycare_log1p = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (relative_saturation_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
    )
    count__room_share_x_household_size = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
        interactions=tuple(
            Interaction(left=share, right="avg_household_size") for share in ROOM_SHARES
        ),
    )
    # z(log(H - 1)) in place of z(H) (docs/FEATURE_TRANSFORMATIONS.md §4.5).
    count__log_excess_household = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "median_age"]),
            (log_excess_household_plan, ["avg_household_size"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
    )
    # §6.2: the second choice; §6.5: the total-stage pair.
    count__room_share_x_ses = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
        interactions=tuple(
            Interaction(left=share, right="ses") for share in ROOM_SHARES
        ),
    )
    count__room_share_x_household_size_and_ses = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
        interactions=(
            *(
                Interaction(left=share, right="avg_household_size")
                for share in ROOM_SHARES
            ),
            *(Interaction(left=share, right="ses") for share in ROOM_SHARES),
        ),
    )

    # The candidates by name, in the order a trial draws them.
    COUNT_FEATURE_TRANSFORMERS = {
        "glm_base": glm_base,
        "count__ses_quadratic": count__ses_quadratic,
        "count__daycare_log1p": count__daycare_log1p,
        "count__room_share_x_household_size": count__room_share_x_household_size,
        "count__room_share_x_ses": count__room_share_x_ses,
        "count__room_share_x_household_size_and_ses": (
            count__room_share_x_household_size_and_ses
        ),
        "count__log_excess_household": count__log_excess_household,
    }
    return (COUNT_FEATURE_TRANSFORMERS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) One fit, step by step

    For building $b$ with $A_b$ apartments and features $x_b$:

    $$
    \log\mu_b = \log A_b + \beta_0 + x_b^\top\beta, \qquad
    C_b \sim \mathrm{NB2}(\mu_b, \delta), \qquad
    \mathrm{Var}(C_b) = \mu_b\,(1 + \delta\mu_b)
    $$

    $$
    \beta_0 \sim \mathcal N\Big(\log\tfrac{\sum_b C_b}{\sum_b A_b},\ 0.5^2\Big), \qquad
    \beta \sim \mathcal N(0,\ 0.25^2), \qquad
    \log(1/\delta) \sim \mathcal N(3,\ 1.5^2)
    $$

    SVI moves the **guide**, one Normal over all the parameters, toward their
    posterior. Each training step takes a draw from the guide and lowers the
    loss, the negative ELBO: how badly the draw explains the children of the
    step's buildings, scaled to all of them, plus how far the guide is from the
    priors.
    """)
    return


@app.cell
def _():
    # The project's Bayesian classes first: the package loads LightGBM before
    # torch and sets float64.
    # isort: off
    from age_group_prediction.modeling.bayesian import (
        BayesianTotalModel,
        SVISettings,
        compute_total_intercept_center,
        create_total_children_dataset,
        fit_svi,
    )

    import torch
    from pyro.infer import Predictive, Trace_ELBO
    from pyro.infer.autoguide import AutoMultivariateNormal, init_to_mean

    # isort: on
    return (
        AutoMultivariateNormal,
        BayesianTotalModel,
        Predictive,
        SVISettings,
        Trace_ELBO,
        compute_total_intercept_center,
        create_total_children_dataset,
        fit_svi,
        init_to_mean,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The datasets.** `create_total_children_dataset` turns an age group dataset
    into the tensors the model takes, named as the model's arguments. The feature
    transformer is fitted on the training buildings only and applied to both parts.
    """)
    return


@app.cell
def _(
    COUNT_FEATURE_TRANSFORMERS,
    create_total_children_dataset,
    train_age_group,
    val_age_group,
):
    from sklearn.base import clone

    # A copy is fitted, as the project's models do: the declaration stays unfitted.
    total_feature_transformer = clone(
        COUNT_FEATURE_TRANSFORMERS["count__log_excess_household"]
    ).fit(train_age_group.X)
    train_dataset = create_total_children_dataset(
        train_age_group, total_feature_transformer
    )
    val_dataset = create_total_children_dataset(
        val_age_group, total_feature_transformer
    )
    print(
        "train_dataset "
        + " ".join(f"{name}={tuple(v.shape)}" for name, v in train_dataset[:].items())
    )
    return total_feature_transformer, train_dataset, val_dataset


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The model**, with the default priors. The prior center of $\beta_0$ is the
    log of the training buildings' children per apartment.
    """)
    return


@app.cell
def _(
    BayesianTotalModel,
    compute_total_intercept_center,
    total_feature_transformer,
    train_age_group,
    train_dataset,
    val_dataset,
):
    intercept_prior_center = compute_total_intercept_center(
        train_age_group.Y.sum(axis=1), train_age_group.exposure
    )
    total_model = BayesianTotalModel(
        n_features=len(total_feature_transformer.feature_names_),
        intercept_prior_center=intercept_prior_center,
    )
    # The model does not check it: a single column would spread over every
    # coefficient without an error.
    for _dataset in (train_dataset, val_dataset):
        _n_columns = _dataset[:]["X"].shape[1]
        if _n_columns != total_model.n_features:
            raise ValueError(
                f"X has {_n_columns} columns, the model {total_model.n_features} features"
            )
    print(
        f"intercept_prior_center={intercept_prior_center:.4f} "
        f"n_features={total_model.n_features}"
    )
    return (total_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The training.** `fit_svi` makes shuffled batches from the training
    dataset and trains the guide on them with Adam, 100 steps to an epoch.
    The learning rate is halved when the loss goes flat, and the fit stops after 10
    epochs without an improvement of 0.001 per building.

    `batch_size` is the number of buildings in a step. With `None` it is all of
    them: they fit easily in memory, and the loss is steadier than with 256 or
    128, at the same memory.

    The guide and the loss are made in the training cell on purpose: training
    changes the guide in place, so a guide from another cell would continue its
    old fit when only the training runs again.
    """)
    return


@app.cell
def _(
    AutoMultivariateNormal,
    SVISettings,
    Trace_ELBO,
    fit_svi,
    init_to_mean,
    seed,
    total_model,
    train_dataset,
):
    import time

    # batch_size: None for all the training buildings, or a number, such as 256
    # for data too large for one batch. The other settings are the defaults.
    svi_settings = SVISettings(batch_size=None)
    # Starts at the prior means, with a small spread.
    guide = AutoMultivariateNormal(
        total_model, init_loc_fn=init_to_mean, init_scale=0.1
    )
    loss_fn = Trace_ELBO()(total_model, guide)
    _training_start = time.perf_counter()
    svi_fit = fit_svi(loss_fn, train_dataset, svi_settings, rng=seed)
    training_seconds = time.perf_counter() - _training_start
    if not svi_fit.stopped_early:
        raise RuntimeError(
            f"the fit has not converged in {svi_settings.max_steps} steps"
        )
    print(svi_settings)
    return svi_fit, svi_settings, training_seconds


@app.cell
def _(np, svi_fit, svi_settings, training_seconds):
    import plotly.graph_objects as go

    training_losses = svi_fit.negative_elbo_per_building  # one per step
    epoch_losses = training_losses.reshape(-1, svi_settings.steps_per_epoch).mean(
        axis=1
    )
    print(
        f"fit steps={len(training_losses)} seconds={training_seconds:.1f} "
        f"final_loss={epoch_losses[-1]:.4f} "
        f"(stopped by itself; the maximum is {svi_settings.max_steps} steps)"
    )
    loss_figure = go.Figure(
        go.Scatter(
            x=svi_settings.steps_per_epoch * np.arange(1, len(epoch_losses) + 1),
            y=epoch_losses,
            mode="lines+markers",
            line={"color": "#1f77b4", "width": 2},
            hovertemplate="step %{x}: %{y:.4f}<extra></extra>",
        )
    )
    loss_figure.update_layout(
        title="The training loss, each point the mean of 100 steps",
        xaxis_title="training step",
        yaxis_title="negative ELBO per building",
        template="plotly_white",
        height=400,
    )
    loss_figure
    return (go,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The draws.** One call of Pyro's `Predictive` per dataset draws the
    parameters from the trained guide 1,000 times and, for each of these draws, a
    total for every building from its NB2. The observed totals are not passed, so the model
    draws them.

    The spread of a building's 1,000 totals holds both the uncertainty about the
    parameters and the building's own chance.
    """)
    return


@app.cell
def _(
    Predictive,
    seed,
    svi_fit,
    torch,
    total_model,
    train_dataset,
    val_dataset,
):
    posterior_predictive = Predictive(
        total_model, guide=svi_fit.guide, num_samples=1_000
    )
    # Pyro draws from torch's global random state, so that is what is seeded.
    torch.manual_seed(seed)
    # Each call returns the drawn parameters and, under "total", the drawn totals.
    posterior_draws = {
        dataset_name: posterior_predictive(
            X=dataset[:]["X"], log_exposure=dataset[:]["log_exposure"]
        )
        for dataset_name, dataset in (
            ("train", train_dataset),
            ("validation", val_dataset),
        )
    }
    # (n_draws, n_buildings) each: a column is a row of the dataset.
    predicted_total_draws = {
        dataset_name: draws["total"].numpy()
        for dataset_name, draws in posterior_draws.items()
    }
    observed_totals = {
        "train": train_dataset[:]["totals"].numpy(),
        "validation": val_dataset[:]["totals"].numpy(),
    }
    return observed_totals, posterior_draws, predicted_total_draws


@app.cell
def _(mo, np, pd, posterior_draws, total_feature_transformer):
    # Either dataset's parameter draws would do: both come from the same guide.
    # squeeze: Pyro gives each parameter a buildings dimension of size 1.
    parameter_draws = {
        name: posterior_draws["train"][name].squeeze(1).numpy()
        for name in ("intercept", "coefficients", "log_inverse_dispersion")
    }
    # One column per parameter, one row per draw.
    parameter_draws_df = pd.DataFrame(
        parameter_draws["coefficients"],
        columns=total_feature_transformer.feature_names_,
    )
    parameter_draws_df.insert(0, "intercept", parameter_draws["intercept"])
    parameter_draws_df["δ (overdispersion)"] = np.exp(
        -parameter_draws["log_inverse_dispersion"]
    )
    parameter_summary_df = pd.DataFrame(
        {
            "mean": parameter_draws_df.mean(),
            "2.5%": parameter_draws_df.quantile(0.025),
            "97.5%": parameter_draws_df.quantile(0.975),
        }
    ).rename_axis("parameter")
    print(f"\nparameters\n{parameter_summary_df.round(4).to_string()}")
    mo.vstack(
        [
            mo.md(
                "**The parameters: mean and 95% interval.** On the log scale but "
                "for δ; each coefficient per one unit of its transformed feature: a room share's "
                "unit is 10 percentage points, avg_household_size's one SD of "
                "log(household size - 1). project_type_new_area at 0.27 means "
                "exp(0.27) = 1.31 times the children of an urban-renewal building "
                "with the same apartments and other features.\n\n"
                "δ looks small but matters: a total's variance is μ + δμ². At "
                "δ = 0.063, a building with an expected total of 27 has an SD of 8.5 "
                "children, against a Poisson's 5.2."
            ),
            mo.ui.table(parameter_summary_df.round(4).reset_index()),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3) Evaluation

    Two kinds of scores, each against the observed totals:

    - **Point scores**, on one number per building, the mean of its drawn
      totals: the Poisson deviance, MAE, RMSE, WMAPE and bias
      (predicted − observed).
    - **Distribution scores**, on all of a building's drawn totals: the CRPS, the
      error of the whole distribution in children; and for the 50%, 80% and 95%
      intervals, the share of buildings inside (coverage) and the mean width.
    """)
    return


@app.cell
def _():
    from functools import partial

    from age_group_prediction.scoring import (
        Metric,
        compute_metrics,
        crps_loss,
        interval_coverage,
        mean_absolute_error_loss,
        mean_bias_error,
        mean_interval_width,
        mean_poisson_deviance_loss,
        randomized_pit,
        root_mean_squared_error_loss,
        wmape_loss,
    )

    POINT_METRICS = (
        Metric("poisson_deviance", mean_poisson_deviance_loss),
        Metric("mae", mean_absolute_error_loss),
        Metric("rmse", root_mean_squared_error_loss),
        Metric("wmape", wmape_loss),
        Metric("bias", mean_bias_error),
    )

    # An interval runs between two quantiles of a building's drawn totals.
    INTERVAL_50 = {"lower_quantile": 0.25, "upper_quantile": 0.75}
    INTERVAL_80 = {"lower_quantile": 0.10, "upper_quantile": 0.90}
    INTERVAL_95 = {"lower_quantile": 0.025, "upper_quantile": 0.975}
    DISTRIBUTION_METRICS = (
        Metric("crps", crps_loss),
        Metric("coverage_50", partial(interval_coverage, **INTERVAL_50)),
        Metric("coverage_80", partial(interval_coverage, **INTERVAL_80)),
        Metric("coverage_95", partial(interval_coverage, **INTERVAL_95)),
        Metric("width_50", partial(mean_interval_width, **INTERVAL_50)),
        Metric("width_80", partial(mean_interval_width, **INTERVAL_80)),
        Metric("width_95", partial(mean_interval_width, **INTERVAL_95)),
    )
    return (
        DISTRIBUTION_METRICS,
        INTERVAL_50,
        INTERVAL_80,
        INTERVAL_95,
        POINT_METRICS,
        compute_metrics,
        randomized_pit,
    )


@app.cell
def _(
    DISTRIBUTION_METRICS,
    POINT_METRICS,
    compute_metrics,
    mo,
    observed_totals,
    pd,
    predicted_total_draws,
):
    # The point prediction: the mean of a building's drawn totals, (n_buildings,).
    predicted_totals = {
        dataset_name: total_draws.mean(axis=0)
        for dataset_name, total_draws in predicted_total_draws.items()
    }

    def score_datasets(predictions, metrics):
        """A row per dataset. ``predictions``: {dataset: its predicted totals, or their draws}."""
        return pd.concat(
            {
                dataset_name: compute_metrics(
                    observed_totals[dataset_name], dataset_predictions, metrics
                )
                for dataset_name, dataset_predictions in predictions.items()
            },
            names=["dataset"],
        ).droplevel("cohort")

    point_scores_df = score_datasets(predicted_totals, POINT_METRICS)
    distribution_scores_df = score_datasets(predicted_total_draws, DISTRIBUTION_METRICS)
    print(f"\npoint_scores\n{point_scores_df.round(3).to_string()}")
    print(f"\ndistribution_scores\n{distribution_scores_df.round(3).to_string()}")
    mo.vstack(
        [
            mo.md(
                "**The point scores of the total**, in children but for "
                "poisson_deviance and wmape"
            ),
            mo.ui.table(point_scores_df.round(3).reset_index()),
            mo.md(
                "**The distribution scores of the total**, in children but for coverage"
            ),
            mo.ui.table(distribution_scores_df.round(3).reset_index()),
        ]
    )
    return (predicted_totals,)


@app.cell
def _(
    DISTRIBUTION_METRICS,
    POINT_METRICS,
    compute_metrics,
    mo,
    observed_totals,
    pd,
    predicted_total_draws,
    predicted_totals,
):
    SIZE_GROUPS = (1, 2, 3, 4)  # 1 the smallest totals

    def assign_size_groups(totals):
        """Each building's group, (n_buildings,): equal-count groups by ``totals``."""
        ranks = pd.Series(totals).rank(method="first")
        return pd.qcut(ranks, len(SIZE_GROUPS), labels=False).to_numpy() + 1

    def score_size_groups(predictions, metrics):
        """A row per dataset and size group, the groups by the predicted total.

        ``predictions``: {dataset: its predicted totals, or their draws}; the
        buildings are the last axis of both.
        """
        rows = []
        for dataset_name, dataset_predictions in predictions.items():
            size_groups = assign_size_groups(predicted_totals[dataset_name])
            for size_group in SIZE_GROUPS:
                in_group = size_groups == size_group
                group_predicted_totals = predicted_totals[dataset_name][in_group]
                scores = compute_metrics(
                    observed_totals[dataset_name][in_group],
                    dataset_predictions[..., in_group],
                    metrics,
                )
                rows.append(
                    {
                        "dataset": dataset_name,
                        "group": size_group,
                        "n": in_group.sum(),
                        "pred_min": group_predicted_totals.min(),
                        "pred_max": group_predicted_totals.max(),
                        **scores.iloc[0],
                    }
                )
        return pd.DataFrame(rows)

    point_size_groups_df = score_size_groups(predicted_totals, POINT_METRICS)
    distribution_size_groups_df = score_size_groups(
        predicted_total_draws, DISTRIBUTION_METRICS
    )
    print(
        f"\npoint_size_groups\n{point_size_groups_df.round(3).to_string(index=False)}"
    )
    print(
        "\ndistribution_size_groups\n"
        f"{distribution_size_groups_df.round(3).to_string(index=False)}"
    )
    mo.vstack(
        [
            mo.md(
                "**The point scores by size:** each dataset's buildings in 4 "
                "equal-count groups by their predicted total (1 the smallest; pred_min "
                "and pred_max the group's predicted range), as notebook 04 groups "
                "Models 1 and 2. Between datasets, compare wmape: the other scores "
                "also grow with the buildings."
            ),
            mo.ui.table(point_size_groups_df.round(3)),
            mo.md(
                "**The distribution scores by size**, the same groups. Between "
                "datasets, compare coverage."
            ),
            mo.ui.table(distribution_size_groups_df.round(3)),
        ]
    )
    return SIZE_GROUPS, assign_size_groups


@app.cell
def _(
    SIZE_GROUPS,
    assign_size_groups,
    go,
    mo,
    np,
    observed_totals,
    predicted_total_draws,
    predicted_totals,
):
    from plotly.subplots import make_subplots
    from scipy.stats import gaussian_kde

    def compute_densities(true_totals, drawn_totals):
        """A grid of totals and both densities on it, smoothed by the same number of children."""
        true_kde = gaussian_kde(true_totals)
        # gaussian_kde smooths by factor * SD children: the draws' factor undoes their own SD.
        drawn_kde = gaussian_kde(
            drawn_totals,
            bw_method=true_kde.factor
            * true_totals.std(ddof=1)
            / drawn_totals.std(ddof=1),
        )
        largest_total = max(true_totals.max(), np.quantile(drawn_totals, 0.999))
        grid = np.linspace(0, largest_total, 200)
        return grid, true_kde(grid), drawn_kde(grid)

    ridge_figure = make_subplots(
        rows=1,
        cols=len(predicted_total_draws),
        subplot_titles=list(predicted_total_draws),
        shared_yaxes=True,
        horizontal_spacing=0.03,
    )
    for _panel, (_dataset_name, _total_draws) in enumerate(
        predicted_total_draws.items(), start=1
    ):
        _size_groups = assign_size_groups(predicted_totals[_dataset_name])
        for _group in SIZE_GROUPS:
            _in_group = _size_groups == _group
            _true = observed_totals[_dataset_name][_in_group]
            _drawn = _total_draws[:, _in_group].ravel()
            print(
                f"totals {_dataset_name} group {_group}: "
                f"true mean {_true.mean():.1f} SD {_true.std(ddof=1):.1f}; "
                f"drawn mean {_drawn.mean():.1f} SD {_drawn.std(ddof=1):.1f}"
            )
            _grid, _true_density, _drawn_density = compute_densities(_true, _drawn)
            # The row's higher curve reaches 0.85 of the way to the next row.
            _scale = 0.85 / max(_true_density.max(), _drawn_density.max())
            for _name, _totals, _density, _color, _fill, _mark_height in (
                (
                    "predicted totals, all draws",
                    _drawn,
                    _drawn_density,
                    "#7b8794",
                    "rgba(154, 165, 177, 0.45)",
                    0.4,
                ),
                (
                    "true totals",
                    _true,
                    _true_density,
                    "#1f77b4",
                    "rgba(31, 119, 180, 0.25)",
                    0.2,
                ),
            ):
                ridge_figure.add_trace(
                    go.Scatter(
                        # Closed along the row's baseline, so that it fills.
                        x=[_grid[0], *_grid, _grid[-1]],
                        y=[_group, *(_group + _scale * _density), _group],
                        mode="lines",
                        fill="toself",
                        fillcolor=_fill,
                        line={"color": _color, "width": 2},
                        name=_name,
                        legendgroup=_name,
                        showlegend=_panel == 1 and _group == SIZE_GROUPS[0],
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=_panel,
                )
                ridge_figure.add_trace(
                    go.Scatter(
                        x=[_totals.mean()] * 2,
                        y=[_group, _group + _mark_height],
                        mode="lines",
                        line={"color": _color, "width": 3},
                        legendgroup=_name,
                        showlegend=False,
                        hovertemplate=f"{_name}: mean %{{x:.1f}}<extra></extra>",
                    ),
                    row=1,
                    col=_panel,
                )
    ridge_figure.update_xaxes(title_text="children in a building", matches="x")
    ridge_figure.update_yaxes(title_text="size group (1 = smallest)", col=1)
    ridge_figure.update_yaxes(tickvals=SIZE_GROUPS)
    ridge_figure.update_layout(
        template="plotly_white",
        height=550,
        margin={"t": 110},
        legend={"orientation": "h", "y": 1.1, "yanchor": "bottom"},
    )
    mo.vstack(
        [
            mo.md(
                "**The true totals against the predicted totals, by size:** a row per "
                "size group (by predicted total, as in the tables above). Blue is the buildings' true totals, "
                "gray all their drawn totals, each with a mark at its mean. Heights "
                "compare within a row only.\n\n"
                "Similar curves mean the predictions have the right level and spread "
                "for buildings of that size. A gray mark to the right of the blue one "
                "suggests predictions too high, a wider gray curve predictions too "
                "spread out. A validation row has only about 76 buildings (228 in "
                "train), so small gaps are expected by chance. The largest validation "
                "group is the one to watch: its mean is about 4 children too high, "
                "near the edge of what a right model gives, and its true totals are "
                "less spread than predicted (SD 26 against 33), slightly beyond "
                "it.\n\n"
                "Gray is all the draws, not each building's mean: the means leave out "
                "a building's own chance, so they would look too narrow. The figure "
                "compares groups; the next one shows single buildings."
            ),
            ridge_figure,
        ]
    )
    return (make_subplots,)


@app.cell
def _(
    INTERVAL_95,
    go,
    make_subplots,
    mo,
    np,
    observed_totals,
    predicted_total_draws,
    predicted_totals,
):
    totals_figure = make_subplots(
        rows=1,
        cols=len(predicted_total_draws),
        subplot_titles=[
            f"{dataset_name} ({total_draws.shape[1]} buildings)"
            for dataset_name, total_draws in predicted_total_draws.items()
        ],
        shared_yaxes=True,
        horizontal_spacing=0.03,
    )
    for _panel, (_dataset_name, _total_draws) in enumerate(
        predicted_total_draws.items(), start=1
    ):
        _predicted_totals = predicted_totals[_dataset_name]
        _interval_lower, _interval_upper = np.quantile(
            _total_draws, list(INTERVAL_95.values()), axis=0
        )
        _largest_prediction = _predicted_totals.max()
        for _trace in (
            go.Scatter(
                x=_predicted_totals,
                y=_predicted_totals,
                mode="markers",
                marker={"size": 1, "color": "#9aa5b1"},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": _interval_upper - _predicted_totals,
                    "arrayminus": _predicted_totals - _interval_lower,
                    "color": "rgba(154, 165, 177, 0.5)",
                    "thickness": 1.5,
                    "width": 0,
                },
                name="95% interval",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=[0, _largest_prediction],
                y=[0, _largest_prediction],
                mode="lines",
                line={"color": "#52514e", "width": 1, "dash": "dash"},
                name="observed = predicted",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=_predicted_totals,
                y=observed_totals[_dataset_name],
                mode="markers",
                marker={"size": 5, "color": "#1f77b4"},
                customdata=np.column_stack([_interval_lower, _interval_upper]),
                name="observed total",
                hovertemplate=(
                    "predicted %{x:.1f} [%{customdata[0]:.0f}, %{customdata[1]:.0f}]"
                    "<br>observed %{y}<extra></extra>"
                ),
            ),
        ):
            _trace.update(legendgroup=_trace.name, showlegend=_panel == 1)
            totals_figure.add_trace(_trace, row=1, col=_panel)
    totals_figure.update_xaxes(title_text="predicted total (children)")
    totals_figure.update_yaxes(title_text="observed total (children)", col=1)
    totals_figure.update_layout(
        template="plotly_white",
        height=550,
        margin={"t": 110},
        # itemsizing: the interval's tiny marker is readable in the legend.
        legend={
            "orientation": "h",
            "y": 1.1,
            "yanchor": "bottom",
            "itemsizing": "constant",
        },
    )
    mo.vstack(
        [
            mo.md(
                "**The observed total (y) against the predicted total (x)**, a point "
                "per building, with its 95% interval in gray. Points spread evenly "
                "around the dashed line mean the predictions are right on average. "
                "Whether the intervals have the right width is another question: the "
                "coverage above is a first check of it."
            ),
            totals_figure,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4) Calibration check

    Can the predicted distributions be trusted: does an 80% interval hold 80% of
    the buildings?

    Each building gets one number, its **PIT** (probability integral transform):
    where its true total falls among its 1,000 drawn totals. If 600 draws are
    below the true total and 40 equal it, the PIT is a random number between 0.60
    and 0.64. A total is a whole number, so ties are common, and they are split at
    random.

    If the predicted distributions are right, the PITs are spread evenly from 0
    to 1. Otherwise their shape shows what is wrong:

    - many near 0 **and** near 1 (a U): the intervals are too narrow;
    - many in the middle (a hump): the intervals are too wide;
    - many near 0: the predictions are too high; many near 1: too low.

    A mean PIT of 0.5 rules out predictions that are too high or too low overall,
    but not a wrong width: a U and a hump have a mean of 0.5 too. So read it with
    the coverage and the figure.
    """)
    return


@app.cell
def _(
    INTERVAL_50,
    INTERVAL_80,
    INTERVAL_95,
    SIZE_GROUPS,
    assign_size_groups,
    mo,
    np,
    observed_totals,
    pd,
    predicted_total_draws,
    predicted_totals,
    randomized_pit,
    seed,
):
    from scipy.stats import binom

    # One generator for both datasets, so each gets its own random numbers.
    _rng = np.random.default_rng(seed)
    pit_values = {
        dataset_name: randomized_pit(observed_totals[dataset_name], total_draws, _rng)
        for dataset_name, total_draws in predicted_total_draws.items()
    }

    _rows = []
    for _dataset_name, _dataset_pit in pit_values.items():
        _size_groups = assign_size_groups(predicted_totals[_dataset_name])
        for _group in ("all", *SIZE_GROUPS):
            _pit = (
                _dataset_pit
                if _group == "all"
                else _dataset_pit[_size_groups == _group]
            )
            _n = len(_pit)
            # The mean of n even values from 0 to 1 has the SD 1 / sqrt(12 n).
            _margin = 1.96 / np.sqrt(12 * _n)
            _row = {
                "dataset": _dataset_name,
                "group": str(_group),
                "n": _n,
                "mean_pit": f"{_pit.mean():.3f}",
                "mean_pit_chance": f"{0.5 - _margin:.3f} to {0.5 + _margin:.3f}",
            }
            for _level, _interval in (
                (0.50, INTERVAL_50),
                (0.80, INTERVAL_80),
                (0.95, INTERVAL_95),
            ):
                _inside = (_interval["lower_quantile"] <= _pit) & (
                    _pit <= _interval["upper_quantile"]
                )
                # Each building is inside with probability _level: a binomial count.
                _low, _high = binom.ppf([0.025, 0.975], _n, _level) / _n
                _row[f"coverage_{_level:.0%}"] = f"{_inside.mean():.1%}"
                _row[f"chance_{_level:.0%}"] = f"{_low:.1%} to {_high:.1%}"
            _rows.append(_row)
    calibration_df = pd.DataFrame(_rows)
    print(f"\ncalibration\n{calibration_df.to_string(index=False)}")
    mo.vstack(
        [
            mo.md(
                "**Coverage and mean PIT**, for all buildings and by size (the groups "
                "of section 3, by predicted total; 1 the smallest). Beside each value "
                "is its chance range: where a right model's value falls 95% of the "
                "time. A mean PIT below its range means predictions too high, above it "
                "too low. Coverage above its range means intervals too wide, below it "
                "usually too narrow; shifted predictions lower it too, so read the "
                "mean PIT with it.\n\n"
                "On all validation buildings the 50, 80 and 95% intervals hold 50, 80 "
                "and 94%: no sign of a wrong width. The mean PIT, 0.470, is just "
                "inside its range, a slight lean toward predictions too high, as the "
                "bias of +1.1 children in section 3.\n\n"
                "The largest validation group, the one to watch, leans as in section "
                "3: predictions a little too high (mean PIT 0.442), and 50 and 80% "
                "intervals that hold a little more than they should (57 and 86%). All "
                "are inside their ranges: no clear sign of an error. These are the "
                "same 76 buildings, so this is not a second, independent check.\n\n"
                "Of the 40 values about 2 fall outside by chance; here 1 does, barely: "
                "the smallest validation group's mean PIT, 0.433 against 0.436 "
                "(another random split of the ties can move it inside). The ranges "
                "treat the buildings as independent and leave out the fit's own "
                "error. Buildings of one neighborhood err together, so the mean PIT's "
                "range is somewhat too narrow, in training too. Training also looks "
                "better than new buildings would, since the fit has seen it."
            ),
            mo.ui.table(calibration_df),
        ]
    )
    return binom, pit_values


@app.cell
def _(binom, go, make_subplots, mo, np, pit_values):
    from scipy.stats import kstwo

    N_BARS = 10
    pit_figure = make_subplots(
        rows=2,
        cols=len(pit_values),
        subplot_titles=[
            f"{dataset_name} ({len(pit)} buildings)"
            for dataset_name, pit in pit_values.items()
        ],
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.03,
        vertical_spacing=0.06,
    )
    _levels = np.linspace(0, 1, 201)
    for _panel, _pit in enumerate(pit_values.values(), start=1):
        _n = len(_pit)
        _bar_shares = np.histogram(_pit, bins=N_BARS, range=(0, 1))[0] / _n
        _bar_low, _bar_high = binom.ppf([0.025, 0.975], _n, 1 / N_BARS) / _n
        _share_up_to_level = (_pit[:, None] <= _levels).mean(axis=0)
        # Kolmogorov-Smirnov: a right model's whole curve stays inside 95% of the time.
        _curve_limit = kstwo.ppf(0.95, _n)
        pit_figure.add_trace(
            go.Bar(
                x=(np.arange(N_BARS) + 0.5) / N_BARS,
                y=_bar_shares,
                width=0.9 / N_BARS,
                marker={"color": "rgba(31, 119, 180, 0.6)"},
                hovertemplate="PIT around %{x:.2f}: %{y:.1%}<extra></extra>",
            ),
            row=1,
            col=_panel,
        )
        pit_figure.add_trace(
            go.Scatter(
                x=_levels,
                y=_share_up_to_level - _levels,
                mode="lines",
                line={"color": "#1f77b4", "width": 2},
                hovertemplate="PIT up to %{x:.2f}: %{y:+.1%}<extra></extra>",
            ),
            row=2,
            col=_panel,
        )
        # After the data: plotly draws no band on an empty panel.
        for _row, _low, _high, _expected in (
            (1, _bar_low, _bar_high, 1 / N_BARS),
            (2, -_curve_limit, _curve_limit, 0),
        ):
            pit_figure.add_hrect(
                y0=_low,
                y1=_high,
                fillcolor="rgba(154, 165, 177, 0.35)",
                line_width=0,
                row=_row,
                col=_panel,
            )
            pit_figure.add_hline(
                y=_expected,
                line={"color": "#52514e", "width": 1, "dash": "dash"},
                row=_row,
                col=_panel,
            )
        _largest_gap = np.abs(_share_up_to_level - _levels).max()
        print(
            f"pit {list(pit_values)[_panel - 1]}: "
            f"bars {np.round(100 * _bar_shares, 1).tolist()} % "
            f"(chance {_bar_low:.1%} to {_bar_high:.1%}); "
            f"curve's largest gap {_largest_gap:.1%} (chance up to {_curve_limit:.1%})"
        )
    pit_figure.update_xaxes(range=[0, 1])
    pit_figure.update_xaxes(title_text="PIT", row=2)
    pit_figure.update_yaxes(tickformat=".0%")
    # Fixed ranges: the bands would otherwise stretch or leave the axes.
    pit_figure.update_yaxes(range=[0, 0.16], row=1)
    pit_figure.update_yaxes(range=[-0.1, 0.1], row=2)
    pit_figure.update_yaxes(title_text="share of buildings", row=1, col=1)
    pit_figure.update_yaxes(
        title_text="running total of the bars,<br>minus a right model's", row=2, col=1
    )
    pit_figure.update_layout(template="plotly_white", height=650, showlegend=False)
    mo.vstack(
        [
            mo.md(
                "**The shape of the PIT.** Each building is counted once, at its PIT. "
                "Top: the share of buildings in each tenth; a right model gives about "
                "10% in each (dashed). Bottom: the running total of the bars, minus "
                "what a right model would have by then. On validation, 23% of the "
                "buildings have a PIT up to 0.2, where a right model has 20%, so the "
                "curve is at +3%. It ends at 0, when every building is counted. Gray "
                "is the chance range.\n\n"
                "Judge by the curve: its band holds for the whole curve at once, while "
                "each bar has a band of its own, so even a right model has a bar "
                "outside in about 1 case in 3. A curve above zero means predictions "
                "too high, below zero too low; above and then below, intervals too "
                "narrow; below and then above, too wide. The band says little near 0 "
                "and 1: for the 95% interval read the table.\n\n"
                "Both curves stay inside. Training's stays near zero. Validation's is "
                "above zero from about 0.1 to 0.9, by up to 6 points of the 8 allowed: "
                "the slight lean toward predictions too high of the table above, not "
                "enough to call an error."
            ),
            pit_figure,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
