"""The Bayesian total: its Pyro model against the equations written with scipy, its fit and predict, and its recovery of known values."""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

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
from age_group_prediction.modeling.bayesian import NutsDiagnostics, NutsSampler
from age_group_prediction.modeling.bayesian.total import (
    BayesianTotalModel,
    TotalInputs,
)
from tests.unit.bayesian_simulation import simulate_totals, simulated_buildings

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


# Two hand-written draws far apart, so the mean of μ over the draws differs
# from μ at one draw or at the mean draw.
DRAWS = {
    "total_intercept": np.array([-0.5, 0.5]),
    "total_coefficients": np.array([[0.1, 0.0, -0.2], [-0.3, 0.2, 0.1]]),
    "total_log_inverse_dispersion": np.array([3.0, 3.0]),
    # Read only by a model fitted with the size coefficient.
    "total_size_coefficient": np.array([0.4, -0.2]),
}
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


def _recorded_inputs(sampler: _HandWrittenDrawsSampler) -> TotalInputs:
    (inputs,) = sampler.model_args_
    assert isinstance(inputs, TotalInputs)
    return inputs


@pytest.mark.parametrize(
    ("with_exposure", "size_coefficient"),
    [(True, None), (False, None), (True, 0.3)],
    ids=["exposure", "no exposure", "size coefficient"],
)
def test_the_log_density_equals_section_3_written_with_scipy(
    with_exposure: bool, size_coefficient: float | None
) -> None:
    # Without an exposure every exposure is 1: the offset is 0 and the
    # intercept's center is the log of the mean total per row.
    exposure = APARTMENTS if with_exposure else np.ones(N_ROWS)
    log_exposure = np.log(exposure)
    center = float(np.log(TOTALS.sum() / exposure.sum()))
    log_exposure_center = None if size_coefficient is None else log_exposure.mean()
    inputs = TotalInputs(
        X=FEATURES,
        log_exposure=log_exposure,
        log_exposure_center=log_exposure_center,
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
    conditioned = poutine.condition(BayesianTotalModel.pyro_model, data=parameters)
    pyro_log_density = poutine.trace(conditioned).get_trace(inputs).log_prob_sum()

    # The equations with the prior numbers written out, not the module's constants.
    log_mean = log_exposure + INTERCEPT + FEATURES @ COEFFICIENTS
    size_prior = 0.0
    if size_coefficient is not None:
        log_mean += size_coefficient * (log_exposure - log_exposure.mean())
        size_prior = stats.norm.logpdf(size_coefficient, 0.0, 0.5)
    mean = np.exp(log_mean)
    inverse_dispersion = np.exp(LOG_INVERSE_DISPERSION)  # r = 1/δ
    expected = (
        size_prior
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


@pytest.mark.slow
def test_the_fit_recovers_the_values_the_totals_were_simulated_with() -> None:
    # Real-looking buildings, as many as the training rows; only their
    # children are drawn, from the model's own equation with known values.
    buildings = simulated_buildings(n_buildings=913, random_state=0)
    apartments = buildings["n_apartments"].to_numpy(dtype=float)
    features = _real_total_feature_transformer().fit_transform(buildings)
    # By name, so a misspelled or missing column raises instead of shifting.
    coefficients = pd.Series(TRUE_COEFFICIENTS)[features.columns].to_numpy()
    totals = simulate_totals(
        features=features.to_numpy(dtype=float),
        apartments=apartments,
        intercept=TRUE_INTERCEPT,
        coefficients=coefficients,
        size_coefficient=TRUE_SIZE_COEFFICIENT,
        dispersion=TRUE_DISPERSION,
        rng=np.random.default_rng(0),
    )

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianTotalModel(
        sampler=NutsSampler(), use_exposure=True, size_coefficient=True
    ).fit(features, pd.Series(totals, index=features.index), apartments)

    draws = model.parameter_draws_
    posterior = pd.DataFrame(
        {
            "true": [
                TRUE_INTERCEPT,
                *coefficients,
                -np.log(TRUE_DISPERSION),
                TRUE_SIZE_COEFFICIENT,
            ],
            "posterior_mean": [
                draws["total_intercept"].mean(),
                *draws["total_coefficients"].mean(axis=0),
                draws["total_log_inverse_dispersion"].mean(),
                draws["total_size_coefficient"].mean(),
            ],
            "posterior_sd": [
                draws["total_intercept"].std(),
                *draws["total_coefficients"].std(axis=0),
                draws["total_log_inverse_dispersion"].std(),
                draws["total_size_coefficient"].std(),
            ],
        },
        index=[
            "intercept",
            *features.columns,
            "log(1/dispersion)",
            "size coefficient",
        ],
    )
    posterior["sds_off"] = (
        posterior["posterior_mean"] - posterior["true"]
    ) / posterior["posterior_sd"]
    print(posterior.round(4).to_string())
    print(model.diagnostics_)

    # Each true value within 3 posterior standard deviations of the posterior
    # mean: a correct model fails this about 3.5% of the time over 13 values,
    # while a wrong sign or a missing term is tens of deviations off.
    assert (posterior["sds_off"].abs() < 3).all()
    # The limits a fit must meet to count.
    assert model.diagnostics_.worst_r_hat <= 1.01
    assert model.diagnostics_.smallest_effective_sample_size >= 400
    assert model.diagnostics_.n_divergences == 0
