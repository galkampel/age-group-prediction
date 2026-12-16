"""The Bayesian total: its Pyro model against the equations written with scipy, its fit and predict, and its recovery of known values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, NoReturn

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first.
# isort: off
from age_group_prediction.feature_engineering import (
    Center,
    CenterByReferencePoint,
    DomainScale,
    FeatureTransformer,
    Log,
    OneHot,
    Plan,
    Standardize,
)
from age_group_prediction.modeling.bayesian import (
    NeighborhoodEffect,
    NutsDiagnostics,
    NutsSampler,
)
from age_group_prediction.modeling.bayesian.total import (
    BayesianTotalModel,
    TotalInputs,
)
from tests.unit.bayesian_simulation import (
    posterior_beside_truth,
    simulate_totals,
    simulated_buildings,
)

import torch
from pyro import poutine

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 100
FEATURES = RNG.normal(size=(N_ROWS, 3))
APARTMENTS = RNG.integers(4, 60, size=N_ROWS).astype(float)
TOTALS = RNG.poisson(0.8 * APARTMENTS).astype(float)

INTERCEPT = -0.2
COEFFICIENTS = np.array([0.1, -0.05, 0.2])
LOG_INVERSE_DISPERSION = 2.8

X = pd.DataFrame(FEATURES, columns=["a", "b", "c"])
# Float, so a forgotten copy of the totals would come out read-only (pandas 3).
Y = pd.Series(TOTALS)

# J = 3 neighborhoods, ids 20, 10, 30 in order of first appearance, so their
# indices 0, 1, 2 differ from the ids. Integers: the ids that would silently
# become a feature if their column reached the design matrix.
NEIGHBORHOOD_IDS = np.array([20, 10, 30])[np.arange(N_ROWS) % 3]  # (n_rows,)
NEIGHBORHOOD_INDICES = np.arange(N_ROWS) % 3  # (n_rows,)
# The id column first, so a column picked by position would be the ids.
X_WITH_NEIGHBORHOODS = pd.DataFrame({"neighborhood_id": NEIGHBORHOOD_IDS, **X})


# Two hand-written draws far apart, so the mean of μ over the draws differs
# from μ at one draw or at the mean draw.
DRAWS = {
    "total_intercept": np.array([-0.5, 0.5]),
    "total_coefficients": np.array([[0.1, 0.0, -0.2], [-0.3, 0.2, 0.1]]),
    "total_log_inverse_dispersion": np.array([3.0, 3.0]),
    # Read only by a model fitted with the size coefficient.
    "total_size_coefficient": np.array([0.4, -0.2]),
    # Read only by a model fitted with the neighborhood effect: σ_u (D,) and
    # z (D, J); the spreads differ per draw.
    "total_neighborhood_scale": np.array([0.5, 2.0]),
    "total_neighborhood_standardized_effects": np.array(
        [[1.0, -1.0, 0.4], [0.3, 0.2, -0.6]]
    ),
}
# u per draw and neighborhood, (D, J), and per draw and row, (D, n_rows).
NEIGHBORHOOD_EFFECTS = (
    DRAWS["total_neighborhood_scale"][:, None]
    * DRAWS["total_neighborhood_standardized_effects"]
)
NEIGHBORHOOD_EFFECTS_PER_ROW = NEIGHBORHOOD_EFFECTS[:, NEIGHBORHOOD_INDICES]
DIAGNOSTICS = NutsDiagnostics(
    worst_r_hat=1.0, smallest_effective_sample_size=2.0, n_divergences=0
)


def _tiny_sampler() -> NutsSampler:
    # Behavior, not accuracy: one chain of 20 + 20. At this length a chain
    # often never moves, with a NaN R-hat and many divergences.
    return NutsSampler(n_chains=1, n_warmup=20, n_draws=20)


class _HandWrittenDrawsSampler(NutsSampler):
    """Returns ``DRAWS`` in place of NUTS, and records the inputs it was given."""

    def sample(
        self, pyro_model: Callable[..., None], *model_args: object
    ) -> tuple[dict[str, np.ndarray], NutsDiagnostics]:
        self.model_args_ = model_args
        return DRAWS, DIAGNOSTICS


class _FailingSampler(NutsSampler):
    """Fails at ``sample``, after the feature transformer was fitted."""

    def sample(self, *args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("sampling failed")


def _centered() -> FeatureTransformer:
    """Each column centered on its training mean."""
    return FeatureTransformer(
        tuple(
            (Plan(name=column, transforms=(Center(),)), [column])
            for column in X.columns
        )
    )


def _with_neighborhoods(
    unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
    level: Literal["hierarchical", "fixed_effects"] = "hierarchical",
) -> BayesianTotalModel:
    """A model with the total's neighborhood effect on the hand-written draws, ids in ``neighborhood_id``."""
    return BayesianTotalModel(
        sampler=_HandWrittenDrawsSampler(),
        use_exposure=True,
        neighborhood_effect=NeighborhoodEffect(
            step="total", level=level, unseen_neighborhoods=unseen_neighborhoods
        ),
        neighborhood_column="neighborhood_id",
    )


def _expected_predictions(
    features: np.ndarray, neighborhood_effects_per_row: np.ndarray | float
) -> np.ndarray:
    """The mean over the two draws of μ = A exp(β0 + xβ + u), (n_rows,), written out."""
    log_means = (
        np.log(APARTMENTS)
        + DRAWS["total_intercept"][:, None]
        + DRAWS["total_coefficients"] @ features.T
        + neighborhood_effects_per_row
    )  # (D, n_rows)
    return (np.exp(log_means[0]) + np.exp(log_means[1])) / 2


def _recorded_inputs(sampler: _HandWrittenDrawsSampler) -> TotalInputs:
    (inputs,) = sampler.model_args_
    assert isinstance(inputs, TotalInputs)
    return inputs


@pytest.mark.parametrize(
    ("with_exposure", "size_coefficient", "with_neighborhoods"),
    [
        (True, None, False),
        (False, None, False),
        (True, 0.3, False),
        (True, None, True),
    ],
    ids=["exposure", "no exposure", "size coefficient", "neighborhood effect"],
)
def test_the_log_density_equals_section_3_written_with_scipy(
    with_exposure: bool, size_coefficient: float | None, with_neighborhoods: bool
) -> None:
    # Without an exposure every exposure is 1: the offset is 0 and the
    # intercept's center is the log of the mean total per row.
    exposure = APARTMENTS if with_exposure else np.ones(N_ROWS)
    log_exposure = np.log(exposure)
    center = float(np.log(TOTALS.sum() / exposure.sum()))
    log_exposure_center = None if size_coefficient is None else log_exposure.mean()
    neighborhood_effect = None
    if with_neighborhoods:
        neighborhood_effect = NeighborhoodEffect(step="total").fit(NEIGHBORHOOD_IDS)
    inputs = TotalInputs(
        X=FEATURES,
        log_exposure=log_exposure,
        log_exposure_center=log_exposure_center,
        neighborhood_effect=neighborhood_effect,
        neighborhood_indices=NEIGHBORHOOD_INDICES if with_neighborhoods else None,
        intercept_prior_center=center,
        totals=TOTALS,
    )

    parameters = {
        "total_intercept": torch.tensor(INTERCEPT),
        "total_coefficients": torch.as_tensor(COEFFICIENTS),
        "total_log_inverse_dispersion": torch.tensor(LOG_INVERSE_DISPERSION),
    }
    if size_coefficient is not None:
        parameters["total_size_coefficient"] = torch.tensor(size_coefficient)
    if with_neighborhoods:
        # One draw of σ_u, (), and z, (J,).
        scale = DRAWS["total_neighborhood_scale"][1]
        standardized_effects = DRAWS["total_neighborhood_standardized_effects"][1]
        parameters["total_neighborhood_scale"] = torch.tensor(scale)
        parameters["total_neighborhood_standardized_effects"] = torch.as_tensor(
            standardized_effects
        )
    conditioned = poutine.condition(BayesianTotalModel.pyro_model, data=parameters)
    pyro_log_density = poutine.trace(conditioned).get_trace(inputs).log_prob_sum()

    # The equations with the prior numbers written out, not the module's constants.
    log_mean = log_exposure + INTERCEPT + FEATURES @ COEFFICIENTS
    size_prior = 0.0
    if size_coefficient is not None:
        log_mean += size_coefficient * (log_exposure - log_exposure.mean())
        size_prior = stats.norm.logpdf(size_coefficient, 0.0, 0.5)
    neighborhood_prior = 0.0
    if with_neighborhoods:
        # u_j[b] = σ_u z_j[b] at each row's neighborhood, (n_rows,).
        log_mean += scale * standardized_effects[NEIGHBORHOOD_INDICES]
        # σ_u ~ HalfNormal(0.5) and each z_j ~ N(0, 1).
        neighborhood_prior = (
            stats.halfnorm.logpdf(scale, scale=0.5)
            + stats.norm.logpdf(standardized_effects).sum()
        )
    mean = np.exp(log_mean)
    inverse_dispersion = np.exp(LOG_INVERSE_DISPERSION)  # r = 1/δ
    expected = (
        size_prior
        + neighborhood_prior
        + stats.norm.logpdf(INTERCEPT, center, 0.5)
        + stats.norm.logpdf(COEFFICIENTS, 0.0, 0.25).sum()
        + stats.norm.logpdf(LOG_INVERSE_DISPERSION, 3.0, 1.5)
        # scipy's nbinom(n, p) has mean n (1 - p) / p: with n = r and
        # p = r / (r + μ) its mean is μ and its variance μ (1 + μ / r).
        + stats.nbinom.logpmf(
            TOTALS, inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
        ).sum()
    )
    assert float(pyro_log_density) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("with_exposure", [True, False])
def test_the_prior_center_is_the_log_of_the_rows_children_per_apartment(
    with_exposure: bool,
) -> None:
    sampler = _HandWrittenDrawsSampler()
    exposure = APARTMENTS if with_exposure else None

    BayesianTotalModel(sampler=sampler, use_exposure=with_exposure).fit(X, Y, exposure)

    # Without an exposure every building counts as 1 apartment: the log of
    # the mean total per row.
    apartments = APARTMENTS.sum() if with_exposure else N_ROWS
    assert _recorded_inputs(sampler).intercept_prior_center == pytest.approx(
        np.log(TOTALS.sum() / apartments), rel=1e-12
    )


def test_a_missing_exposure_raises() -> None:
    # A forgotten exposure would silently drop the offset.
    model = BayesianTotalModel(sampler=_HandWrittenDrawsSampler(), use_exposure=True)
    with pytest.raises(ValueError, match="pass `exposure`"):
        model.fit(X, Y)


def test_the_size_coefficient_without_the_exposure_raises() -> None:
    # θ scales the log of the apartments: an exposure passed but not used
    # would leave θ multiplying zeros.
    model = BayesianTotalModel(
        sampler=_HandWrittenDrawsSampler(), size_coefficient=True
    )
    with pytest.raises(ValueError, match="size coefficient needs the exposure"):
        model.fit(X, Y, APARTMENTS)


def test_a_y_of_one_column_raises() -> None:
    # A (n, 1) y would broadcast against the (n,) means and fit silently.
    model = BayesianTotalModel(sampler=_HandWrittenDrawsSampler())
    with pytest.raises(ValueError, match="one-dimensional"):
        model.fit(X, Y.to_frame())


def test_x_and_y_of_different_lengths_raise() -> None:
    # A one-row X would broadcast its mean to every total silently.
    model = BayesianTotalModel(sampler=_HandWrittenDrawsSampler())
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        model.fit(X.iloc[:1], Y)


def test_a_failed_run_leaves_a_fitted_model_as_it_was() -> None:
    # A transformer set before the sampling succeeded would center new rows
    # on the failed run's statistics, beside the old draws.
    model = BayesianTotalModel(
        sampler=_HandWrittenDrawsSampler(), feature_transformer=_centered()
    ).fit(X, Y)
    before = model.predict(X)

    with pytest.raises(RuntimeError, match="sampling failed"):
        model.set_params(sampler=_FailingSampler()).fit(X + 5.0, Y)

    np.testing.assert_array_equal(model.predict(X), before)


def test_a_failed_run_leaves_the_neighborhood_effect_as_it_was() -> None:
    # Set before the sampling, the failed run's ids would map the old draws'
    # effects to other neighborhoods.
    model = _with_neighborhoods().fit(X_WITH_NEIGHBORHOODS, Y, APARTMENTS)
    before = model.predict(X_WITH_NEIGHBORHOODS, APARTMENTS)
    # The ids in another order of first appearance: 20, 30, 10.
    reordered = X_WITH_NEIGHBORHOODS.iloc[::-1]

    with pytest.raises(RuntimeError, match="sampling failed"):
        model.set_params(sampler=_FailingSampler()).fit(reordered, Y, APARTMENTS)

    np.testing.assert_array_equal(
        model.predict(X_WITH_NEIGHBORHOODS, APARTMENTS), before
    )


def test_fit_builds_fresh_writable_float_arrays() -> None:
    # torch.as_tensor warns on the read-only arrays pandas 3 gives.
    sampler = _HandWrittenDrawsSampler()

    BayesianTotalModel(sampler=sampler, use_exposure=True).fit(X, Y, APARTMENTS)

    inputs = _recorded_inputs(sampler)
    for array in (inputs.X, inputs.log_exposure, inputs.totals):
        assert array.dtype == np.float64
        assert array.flags.writeable
    assert not np.shares_memory(inputs.X, X.to_numpy())


def test_fit_hands_the_sampler_the_fitted_features_the_log_exposure_and_the_totals() -> (
    None
):
    sampler = _HandWrittenDrawsSampler()

    model = BayesianTotalModel(
        sampler=sampler, feature_transformer=_centered(), use_exposure=True
    ).fit(X, Y, APARTMENTS)

    inputs = _recorded_inputs(sampler)
    np.testing.assert_allclose(inputs.X, (X - X.mean()).to_numpy(), rtol=1e-12)
    np.testing.assert_array_equal(inputs.log_exposure, np.log(APARTMENTS))
    np.testing.assert_array_equal(inputs.totals, TOTALS)
    assert model.diagnostics_ is DIAGNOSTICS
    # predict centers new rows on the training means, not on their own.
    shifted = (X + 5.0 - X.mean()).to_numpy()
    expected = np.mean(
        [
            np.exp(np.log(APARTMENTS) + intercept + shifted @ coefficients)
            for intercept, coefficients in zip(
                DRAWS["total_intercept"], DRAWS["total_coefficients"], strict=True
            )
        ],
        axis=0,
    )
    np.testing.assert_allclose(model.predict(X + 5.0, APARTMENTS), expected, rtol=1e-12)


def test_fit_turns_integer_columns_into_floats() -> None:
    # An integer X would break the matrix product with the float coefficients
    # in torch.
    sampler = _HandWrittenDrawsSampler()

    BayesianTotalModel(sampler=sampler).fit(X.round().astype(int), Y.astype(int))

    inputs = _recorded_inputs(sampler)
    assert inputs.X.dtype == np.float64
    assert inputs.totals.dtype == np.float64


def test_the_size_term_is_centered_on_the_training_mean_of_log_apartments() -> None:
    sampler = _HandWrittenDrawsSampler()
    model = BayesianTotalModel(
        sampler=sampler, use_exposure=True, size_coefficient=True
    ).fit(X, Y, APARTMENTS)

    training_center = np.log(APARTMENTS).mean()
    assert _recorded_inputs(sampler).log_exposure_center == pytest.approx(
        training_center, rel=1e-12
    )
    assert model.log_exposure_center_ == pytest.approx(training_center, rel=1e-12)

    # New rows three times as large: their own mean of log A is larger by
    # log 3, so centering them on it would give other numbers.
    new_apartments = 3 * APARTMENTS
    log_new = np.log(new_apartments)
    mean_per_draw = [
        np.exp(
            log_new
            + size_coefficient * (log_new - training_center)
            + intercept
            + FEATURES @ coefficients
        )
        for intercept, coefficients, size_coefficient in zip(
            DRAWS["total_intercept"],
            DRAWS["total_coefficients"],
            DRAWS["total_size_coefficient"],
            strict=True,
        )
    ]
    expected = (mean_per_draw[0] + mean_per_draw[1]) / 2
    np.testing.assert_allclose(model.predict(X, new_apartments), expected, rtol=1e-12)
    # As fitted, not as currently set.
    model.set_params(size_coefficient=False)
    np.testing.assert_allclose(model.predict(X, new_apartments), expected, rtol=1e-12)


def test_without_the_size_coefficient_there_is_no_center() -> None:
    sampler = _HandWrittenDrawsSampler()

    model = BayesianTotalModel(sampler=sampler, use_exposure=True).fit(X, Y, APARTMENTS)

    assert _recorded_inputs(sampler).log_exposure_center is None
    assert model.log_exposure_center_ is None


@pytest.mark.parametrize("with_exposure", [True, False])
def test_predict_averages_the_expected_total_over_the_draws(
    with_exposure: bool,
) -> None:
    # A 20 + 20 fit often has one distinct draw, which could not tell the
    # mean of μ from μ at that draw: the two hand-written draws can.
    exposure = APARTMENTS if with_exposure else None
    model = BayesianTotalModel(
        sampler=_HandWrittenDrawsSampler(), use_exposure=with_exposure
    ).fit(X, Y, exposure)

    log_exposure = np.log(APARTMENTS) if with_exposure else 0.0
    mean_per_draw = [
        np.exp(log_exposure + intercept + FEATURES @ coefficients)
        for intercept, coefficients in zip(
            DRAWS["total_intercept"], DRAWS["total_coefficients"], strict=True
        )
    ]
    expected = (mean_per_draw[0] + mean_per_draw[1]) / 2
    np.testing.assert_allclose(model.predict(X, exposure), expected, rtol=1e-12)
    # The columns are picked by name, so their order does not matter.
    np.testing.assert_array_equal(
        model.predict(X[["c", "b", "a"]], exposure), model.predict(X, exposure)
    )


def test_predict_follows_how_the_model_was_fitted() -> None:
    # Not the current use_exposure, which set_params may change after the fit.
    model = BayesianTotalModel(sampler=_tiny_sampler(), use_exposure=True).fit(
        X, Y, APARTMENTS
    )
    model.set_params(use_exposure=False)

    with pytest.raises(ValueError, match="pass `exposure`"):
        model.predict(X)


@pytest.mark.parametrize("with_effect", [False, True], ids=["ignored", "effect"])
def test_the_id_column_never_enters_the_design_matrix(with_effect: bool) -> None:
    # Without a transformer X is the design matrix itself, so only the
    # model's own drop keeps the integer ids out of it.
    sampler = _HandWrittenDrawsSampler()
    neighborhood_effect = NeighborhoodEffect(step="total") if with_effect else None

    model = BayesianTotalModel(
        sampler=sampler,
        neighborhood_effect=neighborhood_effect,
        neighborhood_column="neighborhood_id",
    ).fit(X_WITH_NEIGHBORHOODS, Y)

    np.testing.assert_array_equal(_recorded_inputs(sampler).X, FEATURES)  # (n_rows, 3)
    assert model.feature_names_ == ["a", "b", "c"]


def test_fit_hands_the_sampler_each_rows_neighborhood_index_and_a_fitted_copy_of_the_effect() -> (
    None
):
    sampler = _HandWrittenDrawsSampler()
    neighborhood_effect = NeighborhoodEffect(step="total")

    model = BayesianTotalModel(
        sampler=sampler,
        neighborhood_effect=neighborhood_effect,
        neighborhood_column="neighborhood_id",
    ).fit(X_WITH_NEIGHBORHOODS, Y)

    inputs = _recorded_inputs(sampler)
    # Indices, not ids, in order of first appearance: 20 → 0, 10 → 1, 30 → 2.
    np.testing.assert_array_equal(inputs.neighborhood_indices, NEIGHBORHOOD_INDICES)
    assert inputs.neighborhood_effect is model.neighborhood_effect_
    assert model.neighborhood_effect_ is not None
    assert model.neighborhood_effect_.neighborhood_ids_.tolist() == [20, 10, 30]
    # A fitted copy: the setting stays unfitted, for the next fit.
    assert not hasattr(neighborhood_effect, "neighborhood_ids_")


def test_without_a_neighborhood_effect_the_sampler_gets_none() -> None:
    sampler = _HandWrittenDrawsSampler()

    BayesianTotalModel(sampler=sampler, neighborhood_column="neighborhood_id").fit(
        X_WITH_NEIGHBORHOODS, Y
    )

    inputs = _recorded_inputs(sampler)
    assert inputs.neighborhood_effect is None
    assert inputs.neighborhood_indices is None


@pytest.mark.parametrize(
    ("neighborhood_effect", "neighborhood_column", "message"),
    [
        (NeighborhoodEffect(step="total"), None, "needs neighborhood_column"),
        (
            NeighborhoodEffect(step="probability"),
            "neighborhood_id",
            "needs step='total'",
        ),
    ],
    ids=["no column", "another step"],
)
def test_a_neighborhood_effect_without_a_column_or_of_another_step_raises(
    neighborhood_effect: NeighborhoodEffect,
    neighborhood_column: str | None,
    message: str,
) -> None:
    model = BayesianTotalModel(
        sampler=_HandWrittenDrawsSampler(),
        neighborhood_effect=neighborhood_effect,
        neighborhood_column=neighborhood_column,
    )
    with pytest.raises(ValueError, match=message):
        model.fit(X_WITH_NEIGHBORHOODS, Y)


def test_predict_adds_each_rows_neighborhood_effect_per_draw() -> None:
    model = _with_neighborhoods().fit(X_WITH_NEIGHBORHOODS, Y, APARTMENTS)

    expected = _expected_predictions(FEATURES, NEIGHBORHOOD_EFFECTS_PER_ROW)
    np.testing.assert_allclose(
        model.predict(X_WITH_NEIGHBORHOODS, APARTMENTS), expected, rtol=1e-12
    )
    # As fitted, not as currently set.
    model.set_params(neighborhood_effect=None, neighborhood_column=None)
    np.testing.assert_allclose(
        model.predict(X_WITH_NEIGHBORHOODS, APARTMENTS), expected, rtol=1e-12
    )


@pytest.mark.parametrize(
    ("level", "seen_effects_per_row"),
    [
        # σ_u z per draw at each row's neighborhood, (D, n_rows)
        ("hierarchical", NEIGHBORHOOD_EFFECTS_PER_ROW),
        # z itself: σ is 1, and the hand-written σ draws are not read
        (
            "fixed_effects",
            DRAWS["total_neighborhood_standardized_effects"][:, NEIGHBORHOOD_INDICES],
        ),
    ],
    ids=["hierarchical", "fixed effects"],
)
def test_an_unseen_neighborhood_gets_the_features_prediction_under_zero(
    level: Literal["hierarchical", "fixed_effects"], seen_effects_per_row: np.ndarray
) -> None:
    # Under "zero" an unseen neighborhood gets no effect, so its rows get the
    # features' prediction; the seen ones keep theirs. The other rules are
    # the effect's own tests.
    model = _with_neighborhoods(unseen_neighborhoods="zero", level=level).fit(
        X_WITH_NEIGHBORHOODS, Y, APARTMENTS
    )
    new_rows = X_WITH_NEIGHBORHOODS.assign(
        neighborhood_id=np.where(np.arange(N_ROWS) < 10, 40, NEIGHBORHOOD_IDS)
    )

    # The first 10 rows' effect replaced by 0, (D, n_rows).
    neighborhood_effects_per_row = seen_effects_per_row.copy()
    neighborhood_effects_per_row[:, :10] = 0.0
    np.testing.assert_allclose(
        model.predict(new_rows, APARTMENTS),
        _expected_predictions(FEATURES, neighborhood_effects_per_row),
        rtol=1e-12,
    )


# The recovery case: the true values are what the real training buildings show.
# β0 and β: the fit of this total on the 913 training buildings with these
# same columns, rounded. β0 is the log rate at zero features, not the log of
# the 0.84 children per apartment: the daycare column and the indicators are
# not centered.
TRUE_INTERCEPT = -0.41
TRUE_COEFFICIENTS = {
    "ses": 0.03,
    "median_age": -0.06,
    "avg_household_size": 0.49,
    "4_rooms_share": 0.03,
    "5_rooms_share": 0.08,
    "6_rooms_share": 0.08,
    "n_daycares_500m": -0.01,
    "school_status_existing": 0.10,
    "school_status_planned": -0.02,
    "project_type_new_area": 0.27,
}
# δ, the training buildings' value by moments.
TRUE_DISPERSION = 0.058
# θ, the training buildings' slope of children per apartment on size alone:
# the largest buildings have fewer. Given the features it is about 0, which
# could not show that the fit finds a size effect.
TRUE_SIZE_COEFFICIENT = -0.10


def _real_total_feature_transformer() -> FeatureTransformer:
    """The transformer of the real total's 10 columns, as notebook 03's count__log_excess_household."""
    room_shares = ["4_rooms_share", "5_rooms_share", "6_rooms_share"]
    categories = {
        "school_status": ("none", "existing", "planned"),
        "project_type": ("urban_renewal", "new_area"),
    }
    return FeatureTransformer(
        column_plans=(
            (
                Plan(name="standardize", transforms=(Standardize(),)),
                ["ses", "median_age"],
            ),
            (
                # The log of the household's excess over one adult, standardized.
                Plan(
                    name="log_excess_household",
                    transforms=(
                        CenterByReferencePoint(reference_point=1.0),
                        Log(),
                        Standardize(),
                    ),
                ),
                ["avg_household_size"],
            ),
            (
                Plan(
                    name="center_scale_by_0.1",
                    transforms=(Center(), DomainScale(scale=0.1)),
                ),
                room_shares,
            ),
            (
                Plan(name="scale_by_2", transforms=(DomainScale(scale=2.0),)),
                ["n_daycares_500m"],
            ),
            (
                Plan(
                    name="one_hot_drop_first",
                    transforms=(OneHot(categories=categories, drop="first"),),
                ),
                list(categories),
            ),
        )
    )


def _real_buildings() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """913 real-looking buildings, as many as the training rows.

    The buildings themselves, their apartments (n,) and the real total's 10
    features (n, 10); only their children are simulated by each test.
    """
    buildings = simulated_buildings(n_buildings=913, random_state=0)
    apartments = buildings["n_apartments"].to_numpy(dtype=float)
    features = _real_total_feature_transformer().fit_transform(buildings)
    return buildings, apartments, features


def _true_coefficients(features: pd.DataFrame) -> np.ndarray:
    """β in the features' column order, (10,); by name, so a misspelled column raises."""
    return pd.Series(TRUE_COEFFICIENTS)[features.columns].to_numpy()


def _intercept_coefficients_and_dispersion(
    model: BayesianTotalModel,
) -> tuple[pd.Series, pd.DataFrame]:
    """The true β0, β and log(1/δ) by name, and their draws, one column each, (n_draws, 12)."""
    truth = pd.Series(
        {
            "intercept": TRUE_INTERCEPT,
            **TRUE_COEFFICIENTS,
            "log(1/dispersion)": -np.log(TRUE_DISPERSION),
        }
    )
    draws = model.parameter_draws_
    draws_table = pd.DataFrame(
        {
            "intercept": draws["total_intercept"],
            # One column per feature, (n_draws,) each, in the fitted order.
            **dict(
                zip(model.feature_names_, draws["total_coefficients"].T, strict=True)
            ),
            "log(1/dispersion)": draws["total_log_inverse_dispersion"],
        }
    )
    return truth, draws_table


def _assert_the_diagnostics_meet_the_limits(model: BayesianTotalModel) -> None:
    """The limits a fit must meet to count."""
    print(model.diagnostics_)
    assert model.diagnostics_.worst_r_hat <= 1.01
    assert model.diagnostics_.smallest_effective_sample_size >= 400
    assert model.diagnostics_.n_divergences == 0


@pytest.mark.slow
def test_the_fit_recovers_the_values_the_totals_were_simulated_with() -> None:
    # Real-looking buildings; only their children are drawn, from the model's
    # own equation with known values.
    _, apartments, features = _real_buildings()
    totals = simulate_totals(
        features=features.to_numpy(dtype=float),
        apartments=apartments,
        intercept=TRUE_INTERCEPT,
        coefficients=_true_coefficients(features),
        size_coefficient=TRUE_SIZE_COEFFICIENT,
        neighborhood_effects=np.zeros(len(features)),
        dispersion=TRUE_DISPERSION,
        rng=np.random.default_rng(0),
    )

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianTotalModel(
        sampler=NutsSampler(), use_exposure=True, size_coefficient=True
    ).fit(features, pd.Series(totals, index=features.index), apartments)

    truth, draws = _intercept_coefficients_and_dispersion(model)
    truth["size coefficient"] = TRUE_SIZE_COEFFICIENT
    draws["size coefficient"] = model.parameter_draws_["total_size_coefficient"]
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())

    # Each true value within 3 posterior standard deviations of the posterior
    # mean: a correct model fails this about 3.5% of the time over 13 values,
    # while a wrong sign or a missing term is tens of deviations off.
    assert (posterior["sds_off"].abs() < 3).all()
    _assert_the_diagnostics_meet_the_limits(model)


# σ_u: the spread between neighborhoods the real training buildings show, about
# 12% in children per apartment. With about 6 buildings per neighborhood, each
# neighborhood's estimate is pulled about halfway to 0, as in the real fit.
TRUE_NEIGHBORHOOD_SCALE = 0.12


def _neighborhood_case() -> tuple[pd.DataFrame, pd.Series, np.ndarray, pd.Series]:
    """The real buildings with their ids, totals simulated with a neighborhood effect, and the true effects.

    Returns X with the ``neighborhood_id`` column, the totals, the apartments
    (n,), and the true u_j = σ_u z_j by id, (J,).
    """
    buildings, apartments, features = _real_buildings()
    neighborhood_ids = buildings["neighborhood_id"].to_numpy()  # (n,)
    rng = np.random.default_rng(0)
    # The true u_j, indexed by the sorted ids, not in the fit's order of
    # first appearance: a match by position would fail.
    sorted_ids = np.unique(neighborhood_ids)
    true_effects = pd.Series(
        TRUE_NEIGHBORHOOD_SCALE * rng.standard_normal(len(sorted_ids)),
        index=sorted_ids,
    )
    totals = simulate_totals(
        features=features.to_numpy(dtype=float),
        apartments=apartments,
        intercept=TRUE_INTERCEPT,
        coefficients=_true_coefficients(features),
        # Only the neighborhood effect is new here; θ has its own case.
        size_coefficient=0.0,
        # Each building's u_j[b], (n,), looked up by its id.
        neighborhood_effects=true_effects[neighborhood_ids].to_numpy(),
        dispersion=TRUE_DISPERSION,
        rng=rng,
    )
    return (
        features.assign(neighborhood_id=neighborhood_ids),
        pd.Series(totals, index=features.index),
        apartments,
        true_effects,
    )


def _coverage_and_correlation_of_the_effects(
    model: BayesianTotalModel, true_effects: pd.Series
) -> tuple[float, float]:
    """How well the fitted u_j find the true ones, matched by id.

    The share of the true u_j inside their 95% posterior intervals, and the
    correlation of the posterior means with the true u_j.
    """
    neighborhood_effect = model.neighborhood_effect_
    assert neighborhood_effect is not None
    # u per draw and fitted neighborhood, (n_draws, J), in the fit's order.
    effect_draws = neighborhood_effect.predict_draws(
        model.parameter_draws_, neighborhood_effect.neighborhood_ids_
    )
    lower, upper = np.quantile(effect_draws, [0.025, 0.975], axis=0)  # (J,) each
    # The true u in the same order, matched by id, (J,).
    fitted_true_effects = true_effects[neighborhood_effect.neighborhood_ids_].to_numpy()
    coverage = np.mean((lower <= fitted_true_effects) & (fitted_true_effects <= upper))
    # Wide intervals cover the truth even when matched to the wrong ids; the
    # posterior means' correlation with the truth would then be about 0.
    posterior_means = effect_draws.mean(axis=0)  # (J,)
    correlation = np.corrcoef(posterior_means, fitted_true_effects)[0, 1]
    print(
        f"{len(fitted_true_effects)} neighborhoods, coverage {coverage:.3f}, "
        f"mean interval width {np.mean(upper - lower):.3f}, "
        f"correlation {correlation:.3f}"
    )
    return float(coverage), float(correlation)


@pytest.mark.slow
def test_the_hierarchical_fit_recovers_the_spread_and_each_neighborhoods_effect() -> (
    None
):
    X_with_ids, totals, apartments, true_effects = _neighborhood_case()

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianTotalModel(
        sampler=NutsSampler(),
        use_exposure=True,
        neighborhood_effect=NeighborhoodEffect(step="total"),
        neighborhood_column="neighborhood_id",
    ).fit(X_with_ids, totals, apartments)

    truth, draws = _intercept_coefficients_and_dispersion(model)
    truth["neighborhood scale"] = TRUE_NEIGHBORHOOD_SCALE
    draws["neighborhood scale"] = model.parameter_draws_["total_neighborhood_scale"]
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())
    coverage, _ = _coverage_and_correlation_of_the_effects(model, true_effects)

    # Each single value within 3 posterior standard deviations (13 values).
    assert (posterior["sds_off"].abs() < 3).all()
    # σ_u learned from the data: a σ_u left at its wide prior (mean 0.40,
    # SD 0.30) would pass the rule above but not this one.
    scale = posterior.loc["neighborhood scale"]
    assert scale["posterior_mean"] > 3 * scale["posterior_sd"]
    # The neighborhoods' effects: a correct model's 95% interval misses 5% of the time,
    # so each inside would fail a correct model; at least 90% inside does not.
    assert coverage >= 0.90
    _assert_the_diagnostics_meet_the_limits(model)


@pytest.mark.slow
def test_the_fixed_effects_fit_recovers_the_values_and_each_neighborhoods_effect() -> (
    None
):
    # The hierarchical case's buildings, totals and true effects (σ_u = 0.12),
    # fitted with σ fixed at 1: each neighborhood free.
    X_with_ids, totals, apartments, true_effects = _neighborhood_case()

    # 4 chains of 500 warmup + 500 draws, with a dense mass matrix: the
    # intercept and the neighborhood-level coefficients trade off against
    # the free effects, and with the default diagonal one the chains barely
    # move along those directions (R-hat 1.11, 31 effective draws).
    model = BayesianTotalModel(
        sampler=NutsSampler(full_mass=True),
        use_exposure=True,
        neighborhood_effect=NeighborhoodEffect(step="total", level="fixed_effects"),
        neighborhood_column="neighborhood_id",
    ).fit(X_with_ids, totals, apartments)

    truth, draws = _intercept_coefficients_and_dispersion(model)
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())
    coverage, correlation = _coverage_and_correlation_of_the_effects(
        model, true_effects
    )

    # σ is the constant 1, not a parameter: without this, a level that was
    # silently ignored would pass every rule below.
    assert "total_neighborhood_scale" not in model.parameter_draws_
    # Each single value within 3 posterior standard deviations (12 values).
    # The free effects can take over the intercept's and the neighborhood-level
    # features' job, so only z's prior pins those, to about 1/√149 ≈ 0.08:
    # their posteriors are wide, and on them this rule is weak.
    assert (posterior["sds_off"].abs() < 3).all()
    assert coverage >= 0.90
    # The intervals are wide here, so coverage alone would pass effects
    # matched to the wrong neighborhoods. A neighborhood of about 6 buildings
    # knows its effect to about 0.12, as wide as the effects' own spread:
    # a correlation near 0.7 if found, near 0 if not.
    assert correlation > 0.3
    _assert_the_diagnostics_meet_the_limits(model)
