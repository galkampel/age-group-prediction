"""The Bayesian probability step as a Pyro model, without a fit: its log density against the equations written with scipy, its checks, and the shapes of its draws."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats
from scipy.special import softmax

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianCohortProbabilityModel,
    ProbabilityPriors,
)

import torch
from pyro import poutine
from pyro.infer import Predictive

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 100
# 4 features against 3 cohorts, so a swapped axis changes a shape.
FEATURES = RNG.normal(size=(N_ROWS, 4))
# kg, el, hs: unequal means, every cohort with a child.
COHORT_COUNTS = RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)).astype(float)
# Elementary, the middle column, so a 0 appended last or first fails.
REFERENCE_INDEX = 1

# Hand-set parameter values, none 0, every coefficient different, and the
# intercepts away from their unequal prior centers, so a dropped term, a
# dropped center or a swapped axis changes the log density.
INTERCEPT_PRIOR_CENTERS = (-0.34, -0.11)
INTERCEPTS = np.array([-0.3, 0.2])  # (K - 1,)
COEFFICIENTS = np.array(  # (P, K - 1)
    [[0.2, -0.1], [0.05, 0.3], [-0.4, 0.15], [0.1, -0.25]]
)
LOG_CONCENTRATION = 4.0
PARAMETERS = {
    "intercepts": torch.tensor(INTERCEPTS),
    "coefficients": torch.tensor(COEFFICIENTS),
    "log_concentration": torch.tensor(LOG_CONCENTRATION),
}
N_DRAWS = 20


def _model(reference_index: int = REFERENCE_INDEX) -> BayesianCohortProbabilityModel:
    return BayesianCohortProbabilityModel(4, INTERCEPT_PRIOR_CENTERS, reference_index)


def _tensors(n_rows: int = N_ROWS) -> tuple[torch.Tensor, torch.Tensor]:
    """X and the counts of the first ``n_rows`` rows, as the caller makes them."""
    return torch.tensor(FEATURES[:n_rows]), torch.tensor(COHORT_COUNTS[:n_rows])


def _pyro_log_density(
    model: BayesianCohortProbabilityModel, n_buildings: int | None = None
) -> float:
    """The model's log density at ``PARAMETERS`` on the observed counts, from its trace."""
    conditioned = poutine.condition(model, data=PARAMETERS)
    trace = poutine.trace(conditioned).get_trace(*_tensors(), n_buildings=n_buildings)
    return float(trace.log_prob_sum())


def _scipy_shares(reference_index: int = REFERENCE_INDEX) -> np.ndarray:
    """§3's p_b at the hand-set values, (n_rows, 3), the reference's logit 0 at its position."""
    free_logits = INTERCEPTS + FEATURES @ COEFFICIENTS  # (n_rows, 2)
    cohort_logits = np.insert(free_logits, reference_index, 0.0, axis=1)
    return softmax(cohort_logits, axis=1)


def _scipy_log_priors(
    intercept_width: float = 0.5,
    coefficient_width: float = 0.25,
    log_concentration_center: float = 3.0,
    log_concentration_width: float = 1.5,
) -> float:
    """§3's priors at the hand-set values; the defaults are §3's numbers written out."""
    return float(
        stats.norm.logpdf(INTERCEPTS, INTERCEPT_PRIOR_CENTERS, intercept_width).sum()
        + stats.norm.logpdf(COEFFICIENTS, 0.0, coefficient_width).sum()
        + stats.norm.logpdf(
            LOG_CONCENTRATION, log_concentration_center, log_concentration_width
        )
    )


def _scipy_log_likelihood(reference_index: int = REFERENCE_INDEX) -> float:
    """§3's DM(C_b, ξ p_b) of each building's counts given its total, summed."""
    concentration = np.exp(LOG_CONCENTRATION) * _scipy_shares(reference_index)
    return float(
        stats.dirichlet_multinomial.logpmf(
            COHORT_COUNTS, concentration, COHORT_COUNTS.sum(axis=1)
        ).sum()
    )


@pytest.mark.parametrize("reference_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_the_log_density_equals_section_3_written_with_scipy(
    reference_index: int,
) -> None:
    model = _model(reference_index)

    expected = _scipy_log_priors() + _scipy_log_likelihood(reference_index)
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_the_prior_numbers_reach_the_log_density() -> None:
    priors = ProbabilityPriors(
        intercept_width=1.0,
        coefficient_width=0.5,
        log_concentration_center=2.0,
        log_concentration_width=0.7,
    )

    model = BayesianCohortProbabilityModel(
        4, INTERCEPT_PRIOR_CENTERS, REFERENCE_INDEX, priors
    )

    expected = _scipy_log_priors(1.0, 0.5, 2.0, 0.7) + _scipy_log_likelihood()
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_a_minibatch_counts_its_likelihood_for_all_the_training_buildings() -> None:
    # The 100 rows as a batch of 400 buildings: the likelihood counts 4
    # times, the priors once, so each step estimates the full-data ELBO.
    model = _model()

    expected = _scipy_log_priors() + 4 * _scipy_log_likelihood()
    assert _pyro_log_density(model, n_buildings=400) == pytest.approx(
        expected, rel=1e-10
    )
    # As many buildings as rows: a scale of 1, allowed.
    assert _pyro_log_density(model, n_buildings=N_ROWS) == pytest.approx(
        _pyro_log_density(model), rel=1e-12
    )


def test_the_intercept_centers_are_the_log_of_each_cohorts_children_against_the_reference() -> (
    None
):
    children = COHORT_COUNTS.sum(axis=0)  # kg, el, hs

    centers = BayesianCohortProbabilityModel.intercept_centers(
        COHORT_COUNTS, REFERENCE_INDEX
    )

    # kg and hs against el, in the columns' order.
    assert centers == pytest.approx(
        (np.log(children[0] / children[1]), np.log(children[2] / children[1])),
        rel=1e-12,
    )


def test_a_cohort_without_a_child_has_no_center() -> None:
    cohort_counts = COHORT_COUNTS.copy()
    cohort_counts[:, 2] = 0.0

    with pytest.raises(ValueError, match="every cohort needs a child"):
        BayesianCohortProbabilityModel.intercept_centers(cohort_counts, REFERENCE_INDEX)


@pytest.mark.parametrize("reference_index", [3, -1], ids=["past the end", "negative"])
def test_a_reference_index_outside_the_cohorts_raises(reference_index: int) -> None:
    # Slicing would take 3 of 3 as the last position and -1 as the second.
    with pytest.raises(ValueError, match="reference_index must be a position"):
        _model(reference_index)
    with pytest.raises(ValueError, match="reference_index must be a position"):
        BayesianCohortProbabilityModel.intercept_centers(COHORT_COUNTS, reference_index)


def test_forward_wants_x_with_one_column_per_feature() -> None:
    # The broadcast-safe product would spread one column, or a single row of
    # 4 values, over the coefficients silently.
    model = _model()
    X, cohort_counts = _tensors()

    with pytest.raises(ValueError, match=r"X must be \(n_rows, 4\)"):
        model(X[:, :1], cohort_counts)
    with pytest.raises(ValueError, match=r"X must be \(n_rows, 4\)"):
        model(X[0], cohort_counts[:4])


@pytest.mark.parametrize(
    "reshape",
    [lambda c: c[:, :2], lambda c: c[:, 0], lambda c: c[:-1]],
    ids=["a cohort short", "a vector", "one row short"],
)
def test_forward_wants_one_row_of_counts_per_row_of_x(
    reshape: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    model = _model()
    X, cohort_counts = _tensors()

    with pytest.raises(
        ValueError, match=r"cohort_counts must be \(n_rows, n_cohorts\)"
    ):
        model(X, reshape(cohort_counts))


def test_forward_wants_n_buildings_no_fewer_than_the_rows() -> None:
    # E.g. the training count passed when predicting more rows.
    with pytest.raises(ValueError, match="cannot be fewer than the 100 rows"):
        _model()(*_tensors(), n_buildings=50)


def test_forward_returns_and_records_each_buildings_shares() -> None:
    conditioned = poutine.condition(_model(), data=PARAMETERS)

    trace = poutine.trace(conditioned).get_trace(*_tensors())

    shares = trace.nodes["shares"]["value"]
    assert trace.nodes["_RETURN"]["value"] is shares
    torch.testing.assert_close(
        shares, torch.tensor(_scipy_shares()), rtol=1e-12, atol=0.0
    )


def _prior_draws() -> tuple[BayesianCohortProbabilityModel, dict[str, torch.Tensor]]:
    """The model and ``N_DRAWS`` draws from its priors on the rows, no counts observed."""
    model = _model()
    X, _ = _tensors()
    return model, Predictive(model, num_samples=N_DRAWS)(X)


def test_prior_draws_have_one_row_of_shares_per_draw_and_building() -> None:
    _, draws = _prior_draws()

    # Pyro's shapes: a parameter outside the plate gets a size-1 dimension.
    assert draws["intercepts"].shape == (N_DRAWS, 1, 2)
    assert draws["coefficients"].shape == (N_DRAWS, 1, 4, 2)
    assert draws["log_concentration"].shape == (N_DRAWS, 1)
    assert draws["shares"].shape == (N_DRAWS, N_ROWS, 3)
    # Without counts there is no count site: the caller splits drawn totals.
    assert "cohort_counts" not in draws


@pytest.mark.parametrize("n_rows", [N_ROWS, 7], ids=["same rows", "new rows"])
def test_parameter_draws_fed_back_give_each_rows_shares(n_rows: int) -> None:
    # Fed back, each draw reaches the model with its size-1 dimension, as a
    # guide's draws will: γ0 is (1, 2), γ (1, 4, 2). A row's shares depend
    # only on the parameters and its own features, so they equal the prior
    # draws' shares of that row. (Unlike the total's test, this one does not
    # catch X @ coefficients: with a coefficient matrix, @ batches over the
    # size-1 dimension and gives the same values.)
    model, draws = _prior_draws()
    # The parameters only: with "shares" in, Predictive returns nothing.
    parameter_draws = {name: value for name, value in draws.items() if name != "shares"}
    X, _ = _tensors(n_rows)

    fed_back = Predictive(model, posterior_samples=parameter_draws)(X)

    assert fed_back["shares"].shape == (N_DRAWS, n_rows, 3)
    torch.testing.assert_close(fed_back["shares"], draws["shares"][:, :n_rows])
