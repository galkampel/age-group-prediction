"""The Bayesian total: its Pyro model against the equations written with scipy, and its fit and predict."""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first.
# isort: off
from age_group_prediction.feature_engineering import Center, FeatureTransformer, Plan
from age_group_prediction.modeling.bayesian import NutsDiagnostics, NutsSampler
from age_group_prediction.modeling.bayesian.total import (
    BayesianTotalModel,
    TotalInputs,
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


# Two hand-written draws far apart, so the mean of μ over the draws differs
# from μ at one draw or at the mean draw.
DRAWS = {
    "total_intercept": np.array([-0.5, 0.5]),
    "total_coefficients": np.array([[0.1, 0.0, -0.2], [-0.3, 0.2, 0.1]]),
    "total_log_inverse_dispersion": np.array([3.0, 3.0]),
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


@pytest.mark.parametrize("with_exposure", [True, False])
def test_the_log_density_equals_section_3_written_with_scipy(
    with_exposure: bool,
) -> None:
    # Without an exposure every exposure is 1: the offset is 0 and the
    # intercept's center is the log of the mean total per row.
    exposure = APARTMENTS if with_exposure else np.ones(N_ROWS)
    log_exposure = np.log(exposure)
    center = float(np.log(TOTALS.sum() / exposure.sum()))
    inputs = TotalInputs(
        X=FEATURES,
        log_exposure=log_exposure,
        intercept_prior_center=center,
        totals=TOTALS,
    )

    parameters = {
        "total_intercept": torch.tensor(INTERCEPT),
        "total_coefficients": torch.as_tensor(COEFFICIENTS),
        "total_log_inverse_dispersion": torch.tensor(LOG_INVERSE_DISPERSION),
    }
    conditioned = poutine.condition(BayesianTotalModel.pyro_model, data=parameters)
    pyro_log_density = poutine.trace(conditioned).get_trace(inputs).log_prob_sum()

    # The equations with the prior numbers written out, not the module's constants.
    mean = np.exp(log_exposure + INTERCEPT + FEATURES @ COEFFICIENTS)
    inverse_dispersion = np.exp(LOG_INVERSE_DISPERSION)  # r = 1/δ
    expected = (
        stats.norm.logpdf(INTERCEPT, center, 0.5)
        + stats.norm.logpdf(COEFFICIENTS, 0.0, 0.25).sum()
        + stats.norm.logpdf(LOG_INVERSE_DISPERSION, 3.0, 1.5)
        # scipy's nbinom(n, p) has mean n (1 - p) / p: with n = r and
        # p = r / (r + μ) its mean is μ and its variance μ (1 + μ / r).
        + stats.nbinom.logpmf(
            TOTALS, inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
        ).sum()
    )
    assert pyro_log_density.item() == pytest.approx(expected, rel=1e-10)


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
