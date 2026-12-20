"""The Bayesian total as a Pyro model, without a fit: its log density against the equations written with scipy, its checks, and the shapes of its draws."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import BayesianTotalModel, TotalPriors

import torch
from pyro import poutine
from pyro.infer import Predictive

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 100
FEATURES = RNG.normal(size=(N_ROWS, 3))
APARTMENTS = RNG.integers(4, 60, size=N_ROWS).astype(float)
TOTALS = RNG.poisson(0.8 * APARTMENTS).astype(float)

# Hand-set parameter values, none 0, and the intercept away from its prior
# center, so a dropped term or a dropped center changes the log density.
INTERCEPT = -0.2
COEFFICIENTS = np.array([0.1, -0.05, 0.2])
LOG_INVERSE_DISPERSION = 2.8
SIZE_COEFFICIENT = 0.3
INTERCEPT_PRIOR_CENTER = -0.17
# θ's center: the training rows' mean of log A_b, as the caller computes it.
LOG_EXPOSURE_CENTER = float(np.log(APARTMENTS).mean())
# θ is ignored by a model without the size term.
PARAMETERS = {
    "intercept": torch.tensor(INTERCEPT),
    "coefficients": torch.tensor(COEFFICIENTS),
    "log_inverse_dispersion": torch.tensor(LOG_INVERSE_DISPERSION),
    "size_coefficient": torch.tensor(SIZE_COEFFICIENT),
}
N_DRAWS = 20


def _tensors(
    n_rows: int = N_ROWS, with_exposure: bool = True, log_exposure_shift: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """X, log A_b and the totals of the first ``n_rows`` rows, as the caller makes them.

    Without an exposure log A_b is 0: every building counts as 1 apartment.
    ``log_exposure_shift`` is added to log A_b only; the totals stay.
    """
    apartments = APARTMENTS[:n_rows] if with_exposure else np.ones(n_rows)
    return (
        torch.tensor(FEATURES[:n_rows]),
        torch.tensor(np.log(apartments) + log_exposure_shift),
        torch.tensor(TOTALS[:n_rows]),
    )


def _pyro_log_density(
    model: BayesianTotalModel,
    with_exposure: bool = True,
    n_buildings: int | None = None,
    log_exposure_shift: float = 0.0,
) -> float:
    """The model's log density at ``PARAMETERS`` on the observed totals, from its trace."""
    conditioned = poutine.condition(model, data=PARAMETERS)
    trace = poutine.trace(conditioned).get_trace(
        *_tensors(with_exposure=with_exposure, log_exposure_shift=log_exposure_shift),
        n_buildings=n_buildings,
    )
    return float(trace.log_prob_sum())


def _scipy_log_priors(
    intercept_width: float = 0.5,
    coefficient_width: float = 0.25,
    log_inverse_dispersion_center: float = 3.0,
    log_inverse_dispersion_width: float = 1.5,
    size_coefficient_width: float | None = None,
) -> float:
    """§3's priors at the hand-set values; the defaults are §3's numbers written out.

    ``size_coefficient_width``: θ's prior width (§3: 0.5); None, no θ.
    """
    log_priors = (
        stats.norm.logpdf(INTERCEPT, INTERCEPT_PRIOR_CENTER, intercept_width)
        + stats.norm.logpdf(COEFFICIENTS, 0.0, coefficient_width).sum()
        + stats.norm.logpdf(
            LOG_INVERSE_DISPERSION,
            log_inverse_dispersion_center,
            log_inverse_dispersion_width,
        )
    )
    if size_coefficient_width is not None:
        log_priors += stats.norm.logpdf(SIZE_COEFFICIENT, 0.0, size_coefficient_width)
    return float(log_priors)


def _scipy_log_likelihood(
    log_exposure: np.ndarray | float, log_exposure_center: float | None = None
) -> float:
    """§3's NB2 likelihood of the totals at the hand-set values.

    ``log_exposure_center``: with it, log μ_b gains θ (log A_b - center); None, no θ.
    """
    log_mean = log_exposure + INTERCEPT + FEATURES @ COEFFICIENTS  # (n_rows,)
    if log_exposure_center is not None:
        log_mean = log_mean + SIZE_COEFFICIENT * (log_exposure - log_exposure_center)
    mean = np.exp(log_mean)  # μ_b
    inverse_dispersion = np.exp(LOG_INVERSE_DISPERSION)  # r = 1/δ
    # scipy's nbinom(n, p) has mean n (1 - p) / p: with n = r and
    # p = r / (r + μ) its mean is μ and its variance μ (1 + μ / r).
    return float(
        stats.nbinom.logpmf(
            TOTALS, inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
        ).sum()
    )


@pytest.mark.parametrize("with_exposure", [True, False], ids=["exposure", "none"])
def test_the_log_density_equals_section_3_written_with_scipy(
    with_exposure: bool,
) -> None:
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    # Without an exposure every building counts as 1 apartment: log A_b = 0.
    log_exposure = np.log(APARTMENTS) if with_exposure else 0.0
    expected = _scipy_log_priors() + _scipy_log_likelihood(log_exposure)
    assert _pyro_log_density(model, with_exposure) == pytest.approx(expected, rel=1e-10)


def test_the_size_term_equals_section_3_written_with_scipy() -> None:
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
    )

    expected = _scipy_log_priors(size_coefficient_width=0.5) + _scipy_log_likelihood(
        np.log(APARTMENTS), LOG_EXPOSURE_CENTER
    )
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_the_size_term_is_centered_on_the_training_mean_not_the_rows_own() -> None:
    # New rows three times as large: their own mean of log A_b is larger by
    # log 3. On the training rows the two centers agree, so only new rows
    # tell them apart; centered on their own mean, each row would be off by
    # θ log 3.
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
    )

    expected = _scipy_log_priors(size_coefficient_width=0.5) + _scipy_log_likelihood(
        np.log(3 * APARTMENTS), LOG_EXPOSURE_CENTER
    )
    assert _pyro_log_density(model, log_exposure_shift=np.log(3)) == pytest.approx(
        expected, rel=1e-10
    )


def test_the_prior_numbers_reach_the_log_density() -> None:
    priors = TotalPriors(
        intercept_width=1.0,
        coefficient_width=0.5,
        log_inverse_dispersion_center=2.0,
        log_inverse_dispersion_width=0.7,
        size_coefficient_width=0.9,
    )
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, priors, log_exposure_center=LOG_EXPOSURE_CENTER
    )

    expected = _scipy_log_priors(1.0, 0.5, 2.0, 0.7, 0.9) + _scipy_log_likelihood(
        np.log(APARTMENTS), LOG_EXPOSURE_CENTER
    )
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_without_a_center_the_model_has_no_size_coefficient() -> None:
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    trace = poutine.trace(model).get_trace(*_tensors())

    assert "size_coefficient" not in trace.nodes


def test_the_size_term_wants_the_exposure() -> None:
    # Without an exposure log A_b is all 0: θ would multiply a constant and
    # trade off with β0 silently.
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
    )

    with pytest.raises(ValueError, match="the size coefficient needs the exposure"):
        model(*_tensors(with_exposure=False))


def test_a_minibatch_counts_its_likelihood_for_all_the_training_buildings() -> None:
    # The 100 rows as a batch of 400 buildings: the likelihood counts 4
    # times, the priors once, so each step estimates the full-data ELBO.
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    expected = _scipy_log_priors() + 4 * _scipy_log_likelihood(np.log(APARTMENTS))
    assert _pyro_log_density(model, n_buildings=400) == pytest.approx(
        expected, rel=1e-10
    )
    # As many buildings as rows: a scale of 1, allowed.
    assert _pyro_log_density(model, n_buildings=N_ROWS) == pytest.approx(
        _pyro_log_density(model), rel=1e-12
    )


@pytest.mark.parametrize("with_exposure", [True, False], ids=["exposure", "none"])
def test_the_intercept_center_is_the_log_of_the_rows_children_per_apartment(
    with_exposure: bool,
) -> None:
    exposure = APARTMENTS if with_exposure else None

    # Without an exposure every building counts as 1 apartment: the log of
    # the mean total per row.
    apartments = APARTMENTS.sum() if with_exposure else N_ROWS
    assert BayesianTotalModel.intercept_center(TOTALS, exposure) == pytest.approx(
        np.log(TOTALS.sum() / apartments), rel=1e-12
    )


def test_forward_wants_x_with_one_column_per_coefficient() -> None:
    # (X * coefficients).sum(-1) would broadcast one column, or a single row
    # of 3 values, against the three coefficients silently.
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)
    X, log_exposure, totals = _tensors()

    with pytest.raises(ValueError, match=r"X must be \(n_rows, 3\)"):
        model(X[:, :1], log_exposure, totals)
    with pytest.raises(ValueError, match=r"X must be \(n_rows, 3\)"):
        model(X[0], log_exposure[:3], totals[:3])


@pytest.mark.parametrize("name", ["log_exposure", "totals"])
@pytest.mark.parametrize(
    "reshape",
    [lambda v: v[:, None], lambda v: v[:1], lambda v: v[:-1]],
    ids=["a column", "a single value", "one short"],
)
def test_forward_wants_one_value_per_row(
    name: str, reshape: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    # A column or a single value would broadcast silently; one short raises
    # later and less clearly.
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)
    X, log_exposure, totals = _tensors()
    arguments = {"log_exposure": log_exposure, "totals": totals}
    arguments[name] = reshape(arguments[name])

    with pytest.raises(ValueError, match=f"{name} must hold one value per row"):
        model(X, **arguments)


def test_forward_wants_n_buildings_no_fewer_than_the_rows() -> None:
    # E.g. the training count passed when predicting more rows.
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    with pytest.raises(ValueError, match="cannot be fewer than the 100 rows"):
        model(*_tensors(), n_buildings=50)


def test_forward_returns_the_totals() -> None:
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    trace = poutine.trace(model).get_trace(*_tensors())

    assert trace.nodes["_RETURN"]["value"] is trace.nodes["total"]["value"]


def _prior_draws(
    log_exposure_center: float | None = None,
) -> tuple[BayesianTotalModel, dict[str, torch.Tensor]]:
    """The model and ``N_DRAWS`` draws from its priors on the rows, no totals observed."""
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, log_exposure_center=log_exposure_center
    )
    X, log_exposure, _ = _tensors()
    return model, Predictive(model, num_samples=N_DRAWS)(X, log_exposure)


def test_prior_draws_have_one_total_per_draw_and_row() -> None:
    _, draws = _prior_draws()

    # Pyro's shapes: a parameter outside the plate gets a size-1 dimension.
    assert draws["intercept"].shape == (N_DRAWS, 1)
    assert draws["coefficients"].shape == (N_DRAWS, 1, 3)
    assert draws["log_inverse_dispersion"].shape == (N_DRAWS, 1)
    assert draws["total"].shape == (N_DRAWS, N_ROWS)


def test_prior_draws_with_the_size_term_have_one_size_coefficient_per_draw() -> None:
    _, draws = _prior_draws(LOG_EXPOSURE_CENTER)

    assert draws["size_coefficient"].shape == (N_DRAWS, 1)
    assert draws["total"].shape == (N_DRAWS, N_ROWS)


@pytest.mark.parametrize(
    "log_exposure_center",
    [None, LOG_EXPOSURE_CENTER],
    ids=["no size term", "size term"],
)
@pytest.mark.parametrize("n_rows", [N_ROWS, 7], ids=["same rows", "new rows"])
def test_parameter_draws_fed_back_reach_the_model_and_give_one_total_per_row(
    n_rows: int, log_exposure_center: float | None
) -> None:
    # Fed back, each draw reaches the model with its size-1 dimension, as a
    # guide's draws will: β is (1, 3), which a model written with X @
    # coefficients would fail on. The prior draws alone would not show it:
    # Predictive adds the dimension to its output only. The model holds no
    # row count, so any number of new rows works.
    model, draws = _prior_draws(log_exposure_center)
    # The parameters only: a "total" left in would be fixed to its old values.
    parameter_draws = {name: value for name, value in draws.items() if name != "total"}
    X, log_exposure, _ = _tensors(n_rows)

    fed_back = Predictive(model, posterior_samples=parameter_draws)(X, log_exposure)

    assert fed_back["total"].shape == (N_DRAWS, n_rows)
