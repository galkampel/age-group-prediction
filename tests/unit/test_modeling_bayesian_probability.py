"""The Bayesian probability step as a Pyro model, without a fit: its log density against the equations written with scipy, with and without the neighborhood effect at both its levels, its checks, the shapes of its draws, and its prior centers."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import softmax

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianCohortProbabilityModel,
    NeighborhoodEffect,
    ProbabilityPriors,
    compute_cohort_intercept_centers,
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
# Ids not in index order: the indices follow their first appearance.
NEIGHBORHOOD_IDS = RNG.choice(["N_40", "N_10", "N_30", "N_20"], size=N_ROWS)
# The scipy side reads v by id in this order, independently of the effect.
SEEN_NEIGHBORHOOD_IDS = pd.unique(NEIGHBORHOOD_IDS)
N_NEIGHBORHOODS = len(SEEN_NEIGHBORHOOD_IDS)
NEIGHBORHOOD_INDICES = NeighborhoodEffect(NEIGHBORHOOD_IDS).create_neighborhood_indices(
    NEIGHBORHOOD_IDS
)

# Hand-set parameter values, none 0, every coefficient different, and the
# intercepts away from their unequal prior centers, so a dropped term, a
# dropped center or a swapped axis changes the log density.
INTERCEPT_PRIOR_CENTERS = (-0.34, -0.11)
INTERCEPTS = np.array([-0.3, 0.2])  # (K - 1,)
COEFFICIENTS = np.array(  # (P, K - 1)
    [[0.2, -0.1], [0.05, 0.3], [-0.4, 0.15], [0.1, -0.25]]
)
LOG_CONCENTRATION = 4.0
# One σ_v per free cohort, not 1 and unequal, and every z different per
# cohort and per neighborhood, so a building reading another neighborhood's
# effects, or the cohorts swapped, changes the log density. A fixed-level
# model must ignore σ_v: there v = z.
NEIGHBORHOOD_SCALES = np.array([0.15, 0.4])  # (K - 1,)
STANDARDIZED_EFFECTS = np.array(  # (J, K - 1)
    [[0.4, -0.7], [-0.9, 0.5], [1.3, 0.2], [-0.2, -1.1]]
)
# σ_v and z are ignored by a model without the effect.
PARAMETERS = {
    "intercepts": torch.tensor(INTERCEPTS),
    "coefficients": torch.tensor(COEFFICIENTS),
    "log_concentration": torch.tensor(LOG_CONCENTRATION),
    "neighborhood_scale": torch.tensor(NEIGHBORHOOD_SCALES),
    "neighborhood_standardized_effects": torch.tensor(STANDARDIZED_EFFECTS),
}
N_DRAWS = 20


def _model(
    reference_index: int = REFERENCE_INDEX,
    neighborhood_effect: NeighborhoodEffect | None = None,
) -> BayesianCohortProbabilityModel:
    return BayesianCohortProbabilityModel(
        4,
        INTERCEPT_PRIOR_CENTERS,
        reference_index,
        neighborhood_effect=neighborhood_effect,
    )


def _neighborhood_effect(
    level: Literal["hierarchical", "fixed_effects"] = "hierarchical",
    handle_unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
) -> NeighborhoodEffect:
    """The rows' neighborhood effect with one effect per free cohort."""
    return NeighborhoodEffect(
        NEIGHBORHOOD_IDS,
        level=level,
        handle_unseen_neighborhoods=handle_unseen_neighborhoods,
        effects_per_neighborhood=2,
    )


def _tensors(n_rows: int = N_ROWS) -> tuple[torch.Tensor, torch.Tensor]:
    """X and the counts of the first ``n_rows`` rows, as the caller makes them."""
    return torch.tensor(FEATURES[:n_rows]), torch.tensor(COHORT_COUNTS[:n_rows])


def _pyro_log_density(
    model: BayesianCohortProbabilityModel, n_buildings: int | None = None
) -> float:
    """The model's log density at ``PARAMETERS`` on the observed counts, from its trace.

    The rows' neighborhood indices are passed when the model has the effect.
    """
    neighborhood_indices = (
        None
        if model.neighborhood_effect is None
        else torch.tensor(NEIGHBORHOOD_INDICES)
    )
    conditioned = poutine.condition(model, data=PARAMETERS)
    trace = poutine.trace(conditioned).get_trace(
        *_tensors(),
        n_buildings=n_buildings,
        neighborhood_indices=neighborhood_indices,
    )
    return float(trace.log_prob_sum())


def _scipy_shares(
    reference_index: int = REFERENCE_INDEX,
    neighborhood_effects: np.ndarray | float = 0.0,
) -> np.ndarray:
    """§3's p_b at the hand-set values, (n_rows, 3), the reference's logit 0 at its position.

    ``neighborhood_effects``: each building's v_j[b],k, (n_rows, 2), added to
    the free logits.
    """
    free_logits = (
        INTERCEPTS + FEATURES @ COEFFICIENTS + neighborhood_effects
    )  # (n_rows, 2)
    cohort_logits = np.insert(free_logits, reference_index, 0.0, axis=1)
    return softmax(cohort_logits, axis=1)


def _scipy_neighborhood_log_priors(scale_prior_width: float | None = 0.5) -> float:
    """§3's σ_v,k ~ HalfNormal(0.5) and z_j,k ~ N(0, 1) at the hand-set values.

    ``scale_prior_width``: σ_v's prior width; None, the fixed level, z's terms only.
    """
    log_priors = stats.norm.logpdf(STANDARDIZED_EFFECTS).sum()
    if scale_prior_width is not None:
        log_priors += stats.halfnorm.logpdf(
            NEIGHBORHOOD_SCALES, scale=scale_prior_width
        ).sum()
    return float(log_priors)


def _scipy_neighborhood_effects(
    scales: np.ndarray | float = NEIGHBORHOOD_SCALES,
) -> np.ndarray:
    """Each building's row v_j[b],k = scale_k z_j,k, read by its neighborhood id: (n_rows, 2).

    ``scales``: σ_v at the hierarchical level; the fixed level passes s = 1.0.
    """
    effects_by_id = dict(zip(SEEN_NEIGHBORHOOD_IDS, scales * STANDARDIZED_EFFECTS))
    return np.array([effects_by_id[id_] for id_ in NEIGHBORHOOD_IDS])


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


def _scipy_log_likelihood(
    reference_index: int = REFERENCE_INDEX,
    neighborhood_effects: np.ndarray | float = 0.0,
) -> float:
    """§3's DM(C_b, ξ p_b) of each building's counts given its total, summed."""
    concentration = np.exp(LOG_CONCENTRATION) * _scipy_shares(
        reference_index, neighborhood_effects
    )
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


@pytest.mark.parametrize(
    "n_buildings, likelihood_scale", [(None, 1), (400, 4)], ids=["all rows", "batch"]
)
@pytest.mark.parametrize("level", ["hierarchical", "fixed_effects"])
@pytest.mark.parametrize("reference_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_the_neighborhood_effect_equals_section_3_written_with_scipy(
    reference_index: int,
    level: Literal["hierarchical", "fixed_effects"],
    n_buildings: int | None,
    likelihood_scale: int,
) -> None:
    # Each building reads its own neighborhood's row of effects, one per free
    # cohort: σ_v,k z_j,k, or z_j,k at the fixed level (s = 1, no σ_v). As a
    # batch of 400 buildings the likelihood counts 4 times, every prior once:
    # the effect's too.
    model = _model(reference_index, _neighborhood_effect(level))
    hierarchical = level == "hierarchical"

    expected = (
        _scipy_log_priors()
        + _scipy_neighborhood_log_priors(0.5 if hierarchical else None)
        + likelihood_scale
        * _scipy_log_likelihood(
            reference_index,
            _scipy_neighborhood_effects(NEIGHBORHOOD_SCALES if hierarchical else 1.0),
        )
    )
    assert _pyro_log_density(model, n_buildings) == pytest.approx(expected, rel=1e-10)


def test_the_prior_numbers_reach_the_log_density() -> None:
    priors = ProbabilityPriors(
        intercept_width=1.0,
        coefficient_width=0.5,
        log_concentration_center=2.0,
        log_concentration_width=0.7,
    )

    model = BayesianCohortProbabilityModel(
        4,
        INTERCEPT_PRIOR_CENTERS,
        REFERENCE_INDEX,
        priors,
        neighborhood_effect=NeighborhoodEffect(
            NEIGHBORHOOD_IDS, scale_prior_width=0.8, effects_per_neighborhood=2
        ),
    )

    expected = (
        _scipy_log_priors(1.0, 0.5, 2.0, 0.7)
        + _scipy_neighborhood_log_priors(0.8)
        + _scipy_log_likelihood(neighborhood_effects=_scipy_neighborhood_effects())
    )
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_a_minibatch_counts_its_likelihood_for_all_the_training_buildings() -> None:
    # The 100 rows as a batch of 400 buildings: the likelihood counts 4
    # times, the priors once, so each step estimates the full-data ELBO.
    model = _model()

    expected = _scipy_log_priors() + 4 * _scipy_log_likelihood()
    assert _pyro_log_density(model, n_buildings=400) == pytest.approx(
        expected, rel=1e-10
    )
    # As many buildings as rows: a scale of 1.
    assert _pyro_log_density(model, n_buildings=N_ROWS) == pytest.approx(
        _pyro_log_density(model), rel=1e-12
    )


@pytest.mark.parametrize("reference_index", [3, -1], ids=["past the end", "negative"])
def test_a_reference_index_outside_the_cohorts_raises(reference_index: int) -> None:
    # Slicing would take 3 of 3 as the last position and -1 as the second.
    with pytest.raises(ValueError, match="reference_index must be a position"):
        _model(reference_index)


@pytest.mark.parametrize("effects_per_neighborhood", [1, 3])
def test_an_effect_without_one_effect_per_free_cohort_raises(
    effects_per_neighborhood: int,
) -> None:
    # 1 would spread one effect over both free cohorts silently.
    effect = NeighborhoodEffect(
        NEIGHBORHOOD_IDS, effects_per_neighborhood=effects_per_neighborhood
    )

    with pytest.raises(ValueError, match="one effect per free cohort"):
        _model(neighborhood_effect=effect)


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
    # Without counts there is no count site: sample_draws splits drawn totals.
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


def test_prior_draws_with_the_effect_have_one_effect_per_neighborhood_and_cohort() -> (
    None
):
    model = _model(neighborhood_effect=_neighborhood_effect())
    X, _ = _tensors()

    draws = Predictive(model, num_samples=N_DRAWS)(
        X, neighborhood_indices=torch.tensor(NEIGHBORHOOD_INDICES)
    )

    # σ_v outside every plate, one event of the free cohorts: (N_DRAWS, 1, 2).
    # z in the neighborhoods' plate, an event of the free cohorts.
    assert draws["neighborhood_scale"].shape == (N_DRAWS, 1, 2)
    assert draws["neighborhood_standardized_effects"].shape == (
        N_DRAWS,
        N_NEIGHBORHOODS,
        2,
    )
    assert draws["shares"].shape == (N_DRAWS, N_ROWS, 3)


# Seen rows mixed with two unseen neighborhoods, J and J + 1, the first on two rows.
NEW_ROWS_NEIGHBORHOOD_INDICES = [
    2,
    N_NEIGHBORHOODS,
    N_NEIGHBORHOODS + 1,
    N_NEIGHBORHOODS,
    0,
    N_NEIGHBORHOODS + 1,
    3,
]
NEW_ROWS_UNSEEN = [1, 2, 3, 5]


@pytest.mark.parametrize(
    "neighborhood_indices, n_unseen",
    [(NEIGHBORHOOD_INDICES.tolist(), 0), (NEW_ROWS_NEIGHBORHOOD_INDICES, 2)],
    ids=["same rows", "new rows with unseen neighborhoods"],
)
@pytest.mark.parametrize(
    "level, handle_unseen_neighborhoods",
    [("hierarchical", "drawn"), ("fixed_effects", "zero")],
)
def test_parameter_draws_fed_back_with_the_effect_give_each_rows_shares(
    level: Literal["hierarchical", "fixed_effects"],
    handle_unseen_neighborhoods: Literal["drawn", "zero"],
    neighborhood_indices: list[int],
    n_unseen: int,
) -> None:
    # Fed back, σ_v (hierarchical only) reaches the model as (1, 2) and z as
    # (J, 2). Under "drawn" an unseen neighborhood takes a fresh donor per
    # draw, one for both cohorts (the draws do not hold one); under "zero" it
    # gets no effect and no donor site.
    model = _model(
        neighborhood_effect=_neighborhood_effect(level, handle_unseen_neighborhoods)
    )
    X, _ = _tensors()
    draws = Predictive(model, num_samples=N_DRAWS)(
        X, neighborhood_indices=torch.tensor(NEIGHBORHOOD_INDICES)
    )
    # The parameters only: with "shares" in, Predictive returns nothing.
    parameter_draws = {name: value for name, value in draws.items() if name != "shares"}
    n_rows = len(neighborhood_indices)
    X, _ = _tensors(n_rows)

    fed_back = Predictive(model, posterior_samples=parameter_draws)(
        X, neighborhood_indices=torch.tensor(neighborhood_indices)
    )

    assert fed_back["shares"].shape == (N_DRAWS, n_rows, 3)
    # A donor per draw and unseen neighborhood under "drawn"; none when every
    # one is seen, nor under "zero".
    if handle_unseen_neighborhoods == "drawn" and n_unseen:
        assert fed_back["unseen_neighborhood_donors"].shape == (N_DRAWS, n_unseen)
    else:
        assert "unseen_neighborhood_donors" not in fed_back
    if handle_unseen_neighborhoods == "zero" and n_unseen:
        # No effect: an unseen row's shares are those of the same draws
        # without the effect, so the effect reached each row by its index.
        step_draws = {
            name: parameter_draws[name]
            for name in ("intercepts", "coefficients", "log_concentration")
        }
        without_effect = Predictive(_model(), posterior_samples=step_draws)(X)
        torch.testing.assert_close(
            fed_back["shares"][:, NEW_ROWS_UNSEEN],
            without_effect["shares"][:, NEW_ROWS_UNSEEN],
        )


# --- Prior centers -------------------------------------------------------------


def test_the_intercept_centers_are_the_log_of_each_cohorts_children_against_the_reference() -> (
    None
):
    children = COHORT_COUNTS.sum(axis=0)  # kg, el, hs

    centers = compute_cohort_intercept_centers(COHORT_COUNTS, REFERENCE_INDEX)

    # kg and hs against el, in the columns' order.
    assert centers == pytest.approx(
        (np.log(children[0] / children[1]), np.log(children[2] / children[1])),
        rel=1e-12,
    )


def test_a_cohort_without_a_child_has_no_center() -> None:
    cohort_counts = COHORT_COUNTS.copy()
    cohort_counts[:, 2] = 0  # no high-school child

    with pytest.raises(ValueError, match="every cohort needs a child"):
        compute_cohort_intercept_centers(cohort_counts, REFERENCE_INDEX)


@pytest.mark.parametrize("reference_index", [3, -1], ids=["past the end", "negative"])
def test_a_reference_index_outside_the_columns_has_no_centers(
    reference_index: int,
) -> None:
    # numpy would take -1 as the last column silently.
    with pytest.raises(ValueError, match="reference_index must be a position"):
        compute_cohort_intercept_centers(COHORT_COUNTS, reference_index)
