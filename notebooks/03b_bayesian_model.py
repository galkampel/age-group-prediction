import marimo

__generated_with = "0.25.2"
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
    # Age Group Prediction: the Bayesian total-times-probability model

    The Bayesian model of `docs/MODEL3_PLAN.md` §3: each building's children
    drawn from an NB2 total, then split into the three cohorts by a
    Dirichlet-multinomial. This notebook holds what is specific to it.

    1. Data generation and 2. the split, as `03_hyperparameter_tuning.py`.
    3. The prior predictive check (M18): what the priors allow before any fit.

    The tuning sections follow in a later PR; `04_model_inspection.py` will
    read their best run.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Data generation

    The synthetic population of `02_objective_eda.py`, where it is described;
    the same code as `03_hyperparameter_tuning.py`, except that X keeps
    `neighborhood_id`: the Bayesian model reads it as the group column, and
    the feature transformers drop it.
    """)
    return


@app.cell
def _():
    from age_group_prediction.feature_engineering import (
        Center,
        CenterByReferencePoint,
        DomainScale,
        FeatureTransformer,
        Interaction,
        Log,
        OneHot,
        Plan,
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
        ShareTransformer,
        Splitter,
        Standardize,
        StudentPopulationSimulator,
        TotalChildrenSimulator,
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
    # Validated, unlike model_copy: each value is coerced to its field's type.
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
    return (config,)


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
    df = simulator.simulate().dataset
    share_transformer = ShareTransformer(
        ("3_rooms", "4_rooms", "5_rooms", "6_rooms"), reference_column="3_rooms"
    )
    df = share_transformer.fit_transform(df)
    mo.md(f"```text\n{df.head().to_string(index=False)}\n```")
    return (df,)


@app.cell
def _(ExposureTransformer, df):
    targets = ["n_kindergarten", "n_elementary", "n_highschool"]
    exposure_col = "n_apartments"
    groups_col = "neighborhood_id"
    id_col = "building_id"
    # X keeps the neighborhood id (the model's group column, never a feature)
    # and n_apartments (the model's exposure).
    X, Y = df.drop(columns=[id_col, *targets]), df[targets]
    groups, ids = df[groups_col], df[id_col]
    # Checks every exposure is finite and > 0.
    exposure = ExposureTransformer(exposure_col).fit_transform(df)

    print(X.shape, Y.shape, groups.shape, exposure.shape)
    return X, Y, exposure, groups, ids


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) Train, validation and test split

    The split of `02_objective_eda.py`, where it is described; the same code
    and settings as `03_hyperparameter_tuning.py`.
    """)
    return


@app.cell
def _():
    seed = 42
    split_method = "random"  # "random", "stratified_by_group" or "grouped"
    test_size = 0.2  # share of the whole table
    val_size = 0.2  # share of the whole table, so 0.25 of the remainder
    return seed, split_method, test_size, val_size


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
    # Validation and test wait for the tuning sections.
    train_age_group, _val_age_group, _test_age_group = (
        AgeGroupDataset(
            X=X.iloc[index],
            Y=Y.iloc[index],
            exposure=exposure.iloc[index],
            groups=groups.iloc[index],
            ids=ids.iloc[index],
        )
        for index in (train_index, val_index, test_index)
    )
    print(
        f"split n_train={len(train_index)} n_val={len(val_index)} "
        f"n_test={len(test_index)}"
    )
    return (train_age_group,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3) The prior predictive check

    Before any fit, each setting draws 1,000 pretend datasets of the 913
    training buildings from its priors alone: a parameter set θ from the
    prior p(θ), then each building's counts from p(ỹ | θ), so the draws come
    from

    $$p(\tilde y) = \int p(\tilde y \mid \theta)\, p(\theta)\, d\theta .$$

    They are compared with what the training data shows, on the scales an
    analyst reads: children per apartment and each cohort's share. Good
    priors cover the training values with room to spare and rule out the
    absurd (dozens of children per apartment, a cohort that is always 0).

    **Features**: the two transformers the model starts from
    (`docs/MODEL3_PLAN.md` M25), as in the probe A1: the total's
    `count__log_excess_household` and the split's
    `probability__room_share_x_daycare`, both from
    `03_hyperparameter_tuning.py`.
    """)
    return


@app.cell
def _(
    Center,
    CenterByReferencePoint,
    DomainScale,
    FeatureTransformer,
    Interaction,
    Log,
    OneHot,
    Plan,
    Standardize,
    train_age_group,
):
    # §8.0: the 3-room share is the omitted reference.
    ROOM_SHARES = ("4_rooms_share", "5_rooms_share", "6_rooms_share")
    standardize_plan = Plan(name="standardize", transforms=(Standardize(),))
    center_scale_by_tenth_plan = Plan(
        name="center_scale_by_0.1", transforms=(Center(), DomainScale(scale=0.1))
    )
    scale_by_two_plan = Plan(name="scale_by_2", transforms=(DomainScale(scale=2.0),))
    CATEGORIES = {
        "school_status": ("none", "existing", "planned"),
        "project_type": ("urban_renewal", "new_area"),
    }
    one_hot_drop_first_plan = Plan(
        name="one_hot_drop_first",
        transforms=(OneHot(categories=CATEGORIES, drop="first"),),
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
    # The total's features: z(log(H - 1)) in place of z(H).
    count__log_excess_household = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "median_age"]),
            (log_excess_household_plan, ["avg_household_size"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
    )
    # The split's features: each room share times daycares / 2.
    probability__room_share_x_daycare = FeatureTransformer(
        column_plans=(
            (standardize_plan, ["ses", "avg_household_size", "median_age"]),
            (center_scale_by_tenth_plan, list(ROOM_SHARES)),
            (scale_by_two_plan, ["n_daycares_500m"]),
            (one_hot_drop_first_plan, list(CATEGORIES)),
        ),
        interactions=tuple(
            Interaction(left=share, right="n_daycares_500m") for share in ROOM_SHARES
        ),
    )
    total_feature_transformer = count__log_excess_household.fit(train_age_group.X)
    probability_feature_transformer = probability__room_share_x_daycare.fit(
        train_age_group.X
    )
    return probability_feature_transformer, total_feature_transformer


@app.cell
def _(train_age_group):
    # The project's Bayesian classes; the package loads LightGBM before torch.
    from age_group_prediction.modeling.bayesian import (
        BayesianCohortProbabilityModel,
        BayesianTotalModel,
        BayesianTotalTimesProbabilityModel,
        NeighborhoodEffect,
        compute_cohort_intercept_centers,
        compute_log_exposure_center,
        compute_total_intercept_center,
    )

    COHORTS = [column.removeprefix("n_") for column in train_age_group.Y.columns]
    # Elementary, the probability step's reference cohort (M60).
    REFERENCE_INDEX = COHORTS.index("elementary")
    # The prior centers, computed once from the training rows.
    training_totals = train_age_group.Y.sum(axis=1)  # C_b, (913,)
    training_apartments = train_age_group.exposure  # A_b, checked > 0, (913,)
    # The total's β0 prior center with the exposure, log(Σ C_b / Σ A_b) ...
    total_intercept_center = compute_total_intercept_center(
        training_totals, training_apartments
    )
    # ... and without it, every building as 1 apartment: log of the mean total.
    total_intercept_center_without_exposure = compute_total_intercept_center(
        training_totals
    )
    # θ's center: the mean of log A_b.
    log_exposure_center = compute_log_exposure_center(training_apartments)
    # γ0's prior centers, kindergarten and high school against elementary.
    cohort_intercept_centers = compute_cohort_intercept_centers(
        train_age_group.Y, REFERENCE_INDEX
    )
    print(
        "prior_centers: "
        f"total β0 {total_intercept_center:.4f} "
        f"(without exposure {total_intercept_center_without_exposure:.4f}), "
        f"θ center {log_exposure_center:.4f}, "
        f"γ0 {', '.join(f'{center:.4f}' for center in cohort_intercept_centers)}"
    )
    return (
        BayesianCohortProbabilityModel,
        BayesianTotalModel,
        BayesianTotalTimesProbabilityModel,
        COHORTS,
        NeighborhoodEffect,
        REFERENCE_INDEX,
        cohort_intercept_centers,
        log_exposure_center,
        total_intercept_center,
        total_intercept_center_without_exposure,
    )


@app.cell
def _(
    BayesianCohortProbabilityModel,
    BayesianTotalModel,
    COHORTS,
    NeighborhoodEffect,
    REFERENCE_INDEX,
    cohort_intercept_centers,
    log_exposure_center,
    probability_feature_transformer,
    total_feature_transformer,
    total_intercept_center,
    total_intercept_center_without_exposure,
    train_age_group,
):
    def build_neighborhood_effect(level, effects_per_neighborhood):
        """The neighborhood effect at ``level`` ("ignored", "fixed_effects" or "hierarchical"), None when ignored."""
        if level == "ignored":
            return None
        return NeighborhoodEffect(
            train_age_group.X["neighborhood_id"],
            level=level,
            effects_per_neighborhood=effects_per_neighborhood,
        )

    def build_total_model(neighborhood_level, exposure_setting):
        """The total, before any fit.

        ``exposure_setting``: "none", "exposure" or "exposure_and_size" (the
        size coefficient θ on top of the exposure).
        """
        if exposure_setting == "none":
            intercept_center = total_intercept_center_without_exposure
        elif exposure_setting in ("exposure", "exposure_and_size"):
            intercept_center = total_intercept_center
        else:
            raise ValueError(f"unknown exposure_setting: {exposure_setting!r}")
        return BayesianTotalModel(
            len(total_feature_transformer.feature_names_),
            intercept_center,
            log_exposure_center=(
                log_exposure_center if exposure_setting == "exposure_and_size" else None
            ),
            neighborhood_effect=build_neighborhood_effect(neighborhood_level, 1),
        )

    def build_probability_model(neighborhood_level):
        """The probability step, before any fit; ``neighborhood_level`` as above."""
        return BayesianCohortProbabilityModel(
            len(probability_feature_transformer.feature_names_),
            cohort_intercept_centers,
            REFERENCE_INDEX,
            # One effect per free cohort: kindergarten and high school.
            neighborhood_effect=build_neighborhood_effect(
                neighborhood_level, len(COHORTS) - 1
            ),
        )

    return build_probability_model, build_total_model


@app.cell
def _(
    BayesianTotalTimesProbabilityModel,
    build_probability_model,
    build_total_model,
    probability_feature_transformer,
    seed,
    total_feature_transformer,
    train_age_group,
):
    n_prior_draws = 1_000
    # (total's neighborhood level, exposure setting, probability step's
    # neighborhood level).
    # The two steps share no parameter, so each neighborhood level is checked
    # on both steps at once, and θ and "no exposure" with neighborhoods ignored.
    PRIOR_SETTINGS = {
        "neighborhoods ignored": ("ignored", "exposure", "ignored"),
        "fixed effects": ("fixed_effects", "exposure", "fixed_effects"),
        "hierarchical": ("hierarchical", "exposure", "hierarchical"),
        "size coefficient": ("ignored", "exposure_and_size", "ignored"),
        "no exposure": ("ignored", "none", "ignored"),
    }
    # Each a TotalTimesProbabilityDraws; its cohort_counts (1000, 913, 3).
    prior_draws = {}
    for _name, _setting in PRIOR_SETTINGS.items():
        _total_level, _exposure_setting, _probability_level = _setting
        _model = BayesianTotalTimesProbabilityModel(
            total_model=build_total_model(_total_level, _exposure_setting),
            probability_model=build_probability_model(_probability_level),
            total_feature_transformer=total_feature_transformer,
            probability_feature_transformer=probability_feature_transformer,
            exposure_column=None if _exposure_setting == "none" else "n_apartments",
        )
        prior_draws[_name] = _model.sample_draws(
            train_age_group.X, n_draws=n_prior_draws, random_state=seed
        )
    return (prior_draws,)


@app.cell
def _(COHORTS, REFERENCE_INDEX, np, pd, train_age_group):
    QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    apartments = train_age_group.exposure.to_numpy(dtype=float)  # A_b, (913,)
    # Training's smallest and largest buildings by apartments, about 10% each
    # (ties at the cut included), (913,) each.
    small_buildings = apartments <= np.quantile(apartments, 0.1)
    large_buildings = apartments >= np.quantile(apartments, 0.9)
    # The training counts as one dataset, (1, 913, 3), so one function reads both.
    training_counts = train_age_group.Y.to_numpy()[None]

    def building_values(counts):
        """Each per-building quantity, pooled over the datasets: name -> 1-D array.

        ``counts``: (n_datasets, 913, 3). Cohorts first, then the total.
        """
        totals = counts.sum(axis=-1)  # C_b per dataset, (n_datasets, 913)
        with_child = totals > 0  # (n_datasets, 913)
        values = {}
        for k, cohort in enumerate(COHORTS):
            cohort_counts = counts[..., k]  # (n_datasets, 913)
            values[f"{cohort}: children per apartment"] = (
                cohort_counts / apartments
            ).ravel()
            values[f"{cohort}: share, buildings with a child"] = (
                cohort_counts[with_child] / totals[with_child]
            )
        rate = totals / apartments  # (n_datasets, 913)
        values["total: children per apartment"] = rate.ravel()
        values["total: children per apartment, smallest ~10% of buildings"] = rate[
            :, small_buildings
        ].ravel()
        values["total: children per apartment, largest ~10% of buildings"] = rate[
            :, large_buildings
        ].ravel()
        values["total: children per building"] = totals.ravel()
        return values

    def dataset_values(counts):
        """Each citywide quantity, one value per dataset: name -> (n_datasets,)."""
        totals = counts.sum(axis=-1)  # (n_datasets, 913)
        children = totals.sum(axis=1)  # the city's children, (n_datasets,)
        values = {}
        for k, cohort in enumerate(COHORTS):
            values[f"{cohort}: share, citywide"] = counts[..., k].sum(axis=1) / children
            values[f"{cohort}: buildings with no {cohort} child"] = (
                counts[..., k] == 0
            ).mean(axis=1)
        values["total: children per apartment, citywide"] = children / apartments.sum()
        values["total: buildings above 3 children per apartment"] = (
            totals / apartments > 3
        ).mean(axis=1)
        values["total: buildings with no child"] = (totals == 0).mean(axis=1)
        values["total: largest children per building"] = totals.max(axis=1)
        return values

    def parameter_values(draws):
        """The parameters no outcome row isolates, from the steps' draws: name -> (n_draws,)."""
        total_draws, probability_draws = draws.total_draws, draws.probability_draws
        values = {
            # log(1/δ): (n_draws, 1)
            "total: δ (building noise)": np.exp(
                -total_draws["log_inverse_dispersion"].numpy()
            ).ravel()
        }
        if "neighborhood_scale" in total_draws:  # σ_u: (n_draws, 1, 1)
            values["total: σ_u"] = total_draws["neighborhood_scale"].numpy().ravel()
        # log ξ: (n_draws, 1)
        values["probability: ξ (concentration)"] = np.exp(
            probability_draws["log_concentration"].numpy()
        ).ravel()
        if "neighborhood_scale" in probability_draws:
            scales = probability_draws[
                "neighborhood_scale"
            ].numpy()  # σ_v: (n_draws, 1, 2)
            free_cohorts = [c for i, c in enumerate(COHORTS) if i != REFERENCE_INDEX]
            for j, cohort in enumerate(free_cohorts):
                values[f"probability: σ_v, {cohort}"] = scales[..., j].ravel()
        return values

    def quantile_table(draws):
        """Per-building quantities' quantiles, training beside the priors, then the parameters' (priors only)."""
        quantile_columns = [f"{q:.0%}" for q in QUANTILES]
        training = building_values(training_counts)
        rows = {}
        for name, values in building_values(draws.cohort_counts).items():
            rows[(name, "training")] = np.quantile(training[name], QUANTILES)
            rows[(name, "priors")] = np.quantile(values, QUANTILES)
        for name, values in parameter_values(draws).items():
            rows[(name, "priors")] = np.quantile(values, QUANTILES)
        return pd.DataFrame(
            list(rows.values()),
            index=pd.MultiIndex.from_tuples(rows, names=["quantity", "data"]),
            columns=quantile_columns,
        )

    def citywide_table(draws):
        """Citywide quantities: training's one value beside the priors' mean and 5%, 50%, 95% over datasets."""
        training = dataset_values(training_counts)
        rows = {
            name: [
                training[name][0],
                values.mean(),
                *np.quantile(values, (0.05, 0.5, 0.95)),
            ]
            for name, values in dataset_values(draws.cohort_counts).items()
        }
        return pd.DataFrame.from_dict(
            rows,
            orient="index",
            columns=[
                "training",
                "priors mean",
                "priors 5%",
                "priors 50%",
                "priors 95%",
            ],
        ).rename_axis("quantity")

    return building_values, citywide_table, quantile_table, training_counts


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The tables.** Per setting, the per-building quantities (training's 913
    buildings beside the 1,000 × 913 simulated ones, pooled), then the
    citywide ones (one value per dataset). Under "no exposure" the model never
    sees the apartments, so its per-apartment rows divide by the real
    apartments: they show the missing offset, and children per building is
    the row that setting models.
    """)
    return


@app.cell
def _(citywide_table, mo, prior_draws, quantile_table):
    _views = []
    for _name, _draws in prior_draws.items():
        _quantiles = quantile_table(_draws)
        _citywide = citywide_table(_draws)
        print(f"\nprior_check setting={_name!r}")
        if _name == "no exposure":
            print(
                "(the model never sees the apartments: its per-apartment rows "
                "divide by the real apartments)"
            )
        print(_quantiles.to_string(float_format="{:.4g}".format))
        print(_citywide.to_string(float_format="{:.4g}".format))
        _views += [
            mo.md(f"### {_name}"),
            mo.ui.table(_quantiles.round(4).reset_index()),
            mo.ui.table(_citywide.round(4).reset_index()),
        ]
    mo.vstack(_views)
    return


@app.cell
def _(COHORTS, building_values, np, prior_draws, training_counts):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    FIGURE_SETTINGS = ["neighborhoods ignored", "fixed effects", "hierarchical"]
    # (quantity, row title, bin width, upper end of the x axis): each cohort's
    # share, then the rate cut at 4, so training's 0.2-1.8 is not flattened by
    # the tail.
    FIGURE_ROWS = [
        *(
            (f"{cohort}: share, buildings with a child", f"{cohort} share", 0.05, 1.0)
            for cohort in COHORTS
        ),
        ("total: children per apartment", "children per apartment", 0.1, 4.0),
    ]

    def density_bars(values, bin_width, upper):
        """Bin centers and densities of ``values``, bins centered on 0, ``bin_width``, 2 ``bin_width``, …, those up to ``upper``.

        Centered bins keep a share of exactly 0 or 1 in a bin of its own. The
        density is over the full range, so the cut tail keeps its mass.
        """
        n_bins = int(np.ceil(values.max() / bin_width)) + 1
        edges = bin_width * (np.arange(n_bins + 1) - 0.5)
        density, _ = np.histogram(values, bins=edges, density=True)
        centers = edges[:-1] + bin_width / 2
        shown = centers <= upper
        return centers[shown], density[shown]

    _training = building_values(training_counts)
    prior_check_figure = make_subplots(
        rows=len(FIGURE_ROWS),
        cols=len(FIGURE_SETTINGS),
        column_titles=FIGURE_SETTINGS,
        row_titles=[row_title for _, row_title, _, _ in FIGURE_ROWS],
        horizontal_spacing=0.04,
        vertical_spacing=0.06,
    )
    for _column, _setting in enumerate(FIGURE_SETTINGS, start=1):
        _priors = building_values(prior_draws[_setting].cohort_counts)
        for _row, (_quantity, _, _width, _upper) in enumerate(FIGURE_ROWS, start=1):
            for _label, _values, _color in (
                ("priors", _priors[_quantity], "#9aa5b1"),
                ("training", _training[_quantity], "#1f77b4"),
            ):
                _x, _y = density_bars(_values, _width, _upper)
                prior_check_figure.add_trace(
                    go.Bar(
                        x=_x,
                        y=_y,
                        name=_label,
                        legendgroup=_label,
                        marker_color=_color,
                        opacity=0.6,
                        showlegend=_row == 1 and _column == 1,
                    ),
                    row=_row,
                    col=_column,
                )
    prior_check_figure.update_layout(
        barmode="overlay",
        bargap=0,
        height=900,
        template="plotly_white",
        title=(
            "Prior draws against the training buildings (densities; "
            "shares among buildings with a child)"
        ),
    )
    prior_check_figure.update_annotations(font_size=11)
    prior_check_figure
    return


if __name__ == "__main__":
    app.run()
