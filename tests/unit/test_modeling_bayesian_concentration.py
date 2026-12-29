"""The Bayesian concentration step as a Pyro model, without a fit: the concentrations it returns and its priors against the equations written with scipy, with and without the neighborhood effect at both its levels and the size slope, its checks, and its prior centers."""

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
    BayesianCohortConcentrationModel,
    NeighborhoodEffect,
    NeighborhoodIndexTransformer,
    ConcentrationPriors,
    compute_cohort_intercept_centers,
)

import torch
from pyro import poutine

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 100
# 4 features against 3 cohorts, so a swapped axis changes a shape.
FEATURES = RNG.normal(size=(N_ROWS, 4))
APARTMENTS = RNG.integers(13, 160, size=N_ROWS).astype(float)
LOG_EXPOSURE = torch.tensor(np.log(APARTMENTS))
# kg, el, hs: unequal means, every cohort with a child.
COHORT_COUNTS = RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)).astype(float)
# Elementary, the middle column, so a 0 appended last or first fails.
REFERENCE_INDEX = 1
# Ids not in index order: the indices follow their first appearance.
NEIGHBORHOOD_IDS = RNG.choice(["N_40", "N_10", "N_30", "N_20"], size=N_ROWS)
# The scipy side reads v by id in this order, independently of the effect.
SEEN_NEIGHBORHOOD_IDS = pd.unique(NEIGHBORHOOD_IDS)
N_NEIGHBORHOODS = len(SEEN_NEIGHBORHOOD_IDS)
NEIGHBORHOOD_INDICES = NeighborhoodIndexTransformer().fit_transform(NEIGHBORHOOD_IDS)

# Hand-set parameter values, none 0, every coefficient different, and the
# intercepts away from their unequal prior centers, so a dropped term, a
# dropped center or a swapped axis changes the concentrations or the priors.
INTERCEPT_PRIOR_CENTERS = (-0.34, -0.11)
INTERCEPTS = np.array([-0.3, 0.2])  # (K - 1,)
COEFFICIENTS = np.array(  # (P, K - 1)
    [[0.2, -0.1], [0.05, 0.3], [-0.4, 0.15], [0.1, -0.25]]
)
LOG_CONCENTRATION = 4.0
# The size slope, read only by a model with a center.
SIZE_COEFFICIENT = 0.4
# The training rows' mean log A_b, as compute_log_exposure_center gives it
# (about 35.5 apartments); unlike the test rows' own means, so a slope
# centered on the rows' own mean changes the concentrations.
LOG_EXPOSURE_CENTER = 3.571
# One σ_v per free cohort, not 1 and unequal, and every z different per
# cohort and per neighborhood, so a building reading another neighborhood's
# effects, or the cohorts swapped, changes the concentrations. A fixed-level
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
    "size_coefficient": torch.tensor(SIZE_COEFFICIENT),
    "neighborhood_scale": torch.tensor(NEIGHBORHOOD_SCALES),
    "neighborhood_standardized_effects": torch.tensor(STANDARDIZED_EFFECTS),
}


def _model(
    reference_index: int = REFERENCE_INDEX,
    neighborhood_effect: NeighborhoodEffect | None = None,
    log_exposure_center: float | None = None,
) -> BayesianCohortConcentrationModel:
    return BayesianCohortConcentrationModel(
        4,
        INTERCEPT_PRIOR_CENTERS,
        reference_index,
        log_exposure_center=log_exposure_center,
        neighborhood_effect=neighborhood_effect,
    )


def _neighborhood_effect(
    level: Literal["hierarchical", "fixed_effects"] = "hierarchical",
    handle_unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
) -> NeighborhoodEffect:
    """The rows' neighborhood effect with one effect per free cohort."""
    return NeighborhoodEffect(
        N_NEIGHBORHOODS,
        level=level,
        handle_unseen_neighborhoods=handle_unseen_neighborhoods,
        effects_per_neighborhood=2,
    )


def _concentration_and_log_priors(
    model: BayesianCohortConcentrationModel,
    parameters: dict[str, torch.Tensor] = PARAMETERS,
) -> tuple[torch.Tensor, float]:
    """What ``forward`` returns at ``parameters``, and the log density of its sites: the priors alone.

    The rows' log apartments are always passed; their neighborhood indices
    when the model has the effect.
    """
    neighborhood_indices = (
        None
        if model.neighborhood_effect is None
        else torch.tensor(NEIGHBORHOOD_INDICES)
    )
    trace = poutine.trace(poutine.condition(model, data=parameters)).get_trace(
        torch.tensor(FEATURES), LOG_EXPOSURE, neighborhood_indices=neighborhood_indices
    )
    concentration = trace.nodes["_RETURN"]["value"]
    assert concentration is not None
    return concentration, float(trace.log_prob_sum())


def _scipy_concentration(
    reference_index: int = REFERENCE_INDEX,
    neighborhood_effects: np.ndarray | float = 0.0,
) -> np.ndarray:
    """§3's ξ p_b at the hand-set values, (n_rows, 3), the reference's logit 0 at its position.

    ``neighborhood_effects``: each building's v_j[b],k, (n_rows, 2), added to
    the free logits.
    """
    free_logits = (
        INTERCEPTS + FEATURES @ COEFFICIENTS + neighborhood_effects
    )  # (n_rows, 2)
    cohort_logits = np.insert(free_logits, reference_index, 0.0, axis=1)
    return np.exp(LOG_CONCENTRATION) * softmax(cohort_logits, axis=1)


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
    size_coefficient_width: float | None = None,
) -> float:
    """§3's priors at the hand-set values; the defaults are §3's numbers written out.

    ``size_coefficient_width``: the size slope's prior width (§3: 0.5); None, no slope.
    """
    log_priors = (
        stats.norm.logpdf(INTERCEPTS, INTERCEPT_PRIOR_CENTERS, intercept_width).sum()
        + stats.norm.logpdf(COEFFICIENTS, 0.0, coefficient_width).sum()
        + stats.norm.logpdf(
            LOG_CONCENTRATION, log_concentration_center, log_concentration_width
        )
    )
    if size_coefficient_width is not None:
        log_priors += stats.norm.logpdf(SIZE_COEFFICIENT, 0.0, size_coefficient_width)
    return float(log_priors)


@pytest.mark.parametrize("reference_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_the_concentrations_and_the_priors_equal_section_3_written_with_scipy(
    reference_index: int,
) -> None:
    concentration, log_priors = _concentration_and_log_priors(_model(reference_index))

    np.testing.assert_allclose(
        concentration.numpy(), _scipy_concentration(reference_index), rtol=1e-12
    )
    # The step has no likelihood of its own: its sites are the priors.
    assert log_priors == pytest.approx(_scipy_log_priors(), rel=1e-10)


@pytest.mark.parametrize("level", ["hierarchical", "fixed_effects"])
@pytest.mark.parametrize("reference_index", [0, 1, 2], ids=["first", "middle", "last"])
def test_the_neighborhood_effect_equals_section_3_written_with_scipy(
    reference_index: int, level: Literal["hierarchical", "fixed_effects"]
) -> None:
    # Each building reads its own neighborhood's row of effects, one per free
    # cohort: σ_v,k z_j,k, or z_j,k at the fixed level (s = 1, no σ_v).
    hierarchical = level == "hierarchical"

    concentration, log_priors = _concentration_and_log_priors(
        _model(reference_index, _neighborhood_effect(level))
    )

    effects = _scipy_neighborhood_effects(NEIGHBORHOOD_SCALES if hierarchical else 1.0)
    np.testing.assert_allclose(
        concentration.numpy(),
        _scipy_concentration(reference_index, effects),
        rtol=1e-12,
    )
    assert log_priors == pytest.approx(
        _scipy_log_priors()
        + _scipy_neighborhood_log_priors(0.5 if hierarchical else None),
        rel=1e-10,
    )


def test_the_prior_numbers_reach_the_log_density() -> None:
    priors = ConcentrationPriors(
        intercept_width=1.0,
        coefficient_width=0.5,
        log_concentration_center=2.0,
        log_concentration_width=0.7,
        size_coefficient_width=0.9,
    )

    model = BayesianCohortConcentrationModel(
        4,
        INTERCEPT_PRIOR_CENTERS,
        REFERENCE_INDEX,
        priors,
        log_exposure_center=LOG_EXPOSURE_CENTER,
        neighborhood_effect=NeighborhoodEffect(
            N_NEIGHBORHOODS, scale_prior_width=0.8, effects_per_neighborhood=2
        ),
    )

    _, log_priors = _concentration_and_log_priors(model)
    assert log_priors == pytest.approx(
        _scipy_log_priors(1.0, 0.5, 2.0, 0.7, size_coefficient_width=0.9)
        + _scipy_neighborhood_log_priors(0.8),
        rel=1e-10,
    )


# --- The size slope ----------------------------------------------------------------


def test_without_a_center_there_is_no_slope_and_the_exposure_is_not_read() -> None:
    model = _model()

    trace = poutine.trace(poutine.condition(model, data=PARAMETERS)).get_trace(
        torch.tensor(FEATURES), LOG_EXPOSURE
    )
    without_exposure = poutine.condition(model, data=PARAMETERS)(torch.tensor(FEATURES))

    assert "size_coefficient" not in trace.nodes
    np.testing.assert_allclose(
        trace.nodes["_RETURN"]["value"].numpy(), _scipy_concentration(), rtol=1e-12
    )
    torch.testing.assert_close(without_exposure, trace.nodes["_RETURN"]["value"])


def test_the_size_slope_scales_each_buildings_concentrations_by_hand() -> None:
    # Four buildings, small to large; 4 rows against 3 cohorts, so ξ_b put on
    # the cohorts' axis raises. Their own mean of log A_b (3.78) is not the
    # center (3.571).
    apartments = np.array([12.0, 36.0, 140.0, 60.0])
    features = FEATURES[:4]
    model = _model(log_exposure_center=LOG_EXPOSURE_CENTER)

    trace = poutine.trace(poutine.condition(model, data=PARAMETERS)).get_trace(
        torch.tensor(features), torch.tensor(np.log(apartments))
    )
    without_slope = poutine.condition(_model(), data=PARAMETERS)(torch.tensor(features))

    # ξ_b = exp(log ξ + slope (log A_b - center)), α_b = ξ_b p_b.
    concentrations = np.exp(
        LOG_CONCENTRATION + SIZE_COEFFICIENT * (np.log(apartments) - 3.571)
    )
    free_logits = INTERCEPTS + features @ COEFFICIENTS
    shares = softmax(np.insert(free_logits, REFERENCE_INDEX, 0.0, axis=1), axis=1)
    concentration = trace.nodes["_RETURN"]["value"]
    np.testing.assert_allclose(
        concentration.numpy(), concentrations[:, None] * shares, rtol=1e-12
    )
    # The expected shares are those of the model without the slope.
    torch.testing.assert_close(
        concentration / concentration.sum(-1, keepdim=True),
        without_slope / without_slope.sum(-1, keepdim=True),
    )
    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors(size_coefficient_width=0.5), rel=1e-10
    )


def test_a_center_without_an_exposure_raises() -> None:
    model = _model(log_exposure_center=LOG_EXPOSURE_CENTER)

    with pytest.raises(ValueError, match="forward needs log_exposure"):
        model(torch.tensor(FEATURES))


@pytest.mark.parametrize(
    "with_effect, log_exposure_center",
    [(False, None), (True, None), (False, LOG_EXPOSURE_CENTER)],
    ids=["no effect", "effect", "size slope"],
)
def test_a_leading_draw_dimension_gives_the_same_concentrations(
    with_effect: bool, log_exposure_center: float | None
) -> None:
    # Predictive on the composite feeds a guide's draw back with a size-1
    # dimension in front: γ0 (1, 2), γ (1, 4, 2), log ξ (1,), the slope (1,),
    # σ_v (1, 2). z is in a plate, so it stays (J, 2).
    in_a_plate = "neighborhood_standardized_effects"
    draw = {
        name: value if name == in_a_plate else value[None]
        for name, value in PARAMETERS.items()
    }
    model = _model(
        neighborhood_effect=_neighborhood_effect() if with_effect else None,
        log_exposure_center=log_exposure_center,
    )

    concentration, _ = _concentration_and_log_priors(model, draw)

    expected, _ = _concentration_and_log_priors(model)
    assert concentration.shape == (N_ROWS, 3)
    torch.testing.assert_close(concentration, expected)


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
        N_NEIGHBORHOODS, effects_per_neighborhood=effects_per_neighborhood
    )

    with pytest.raises(ValueError, match="one effect per free cohort"):
        _model(neighborhood_effect=effect)


# Seen rows mixed with two unseen neighborhoods, J and J + 1, each on two rows.
NEW_ROWS_NEIGHBORHOOD_INDICES = [
    2,
    N_NEIGHBORHOODS,
    N_NEIGHBORHOODS + 1,
    N_NEIGHBORHOODS,
    0,
    N_NEIGHBORHOODS + 1,
    3,
]


@pytest.mark.parametrize(
    "level, handle_unseen_neighborhoods",
    [("hierarchical", "drawn"), ("hierarchical", "zero"), ("fixed_effects", "zero")],
)
def test_an_unseen_neighborhood_takes_a_donors_effects_or_none(
    level: Literal["hierarchical", "fixed_effects"],
    handle_unseen_neighborhoods: Literal["drawn", "zero"],
) -> None:
    # Under "drawn" an unseen neighborhood takes one seen neighborhood's
    # effects, the same one for both cohorts; under "zero" it gets none and
    # there is no donor site.
    model = _model(
        neighborhood_effect=_neighborhood_effect(level, handle_unseen_neighborhoods)
    )
    n_rows = len(NEW_ROWS_NEIGHBORHOOD_INDICES)
    torch.manual_seed(0)

    trace = poutine.trace(poutine.condition(model, data=PARAMETERS)).get_trace(
        torch.tensor(FEATURES[:n_rows]),
        neighborhood_indices=torch.tensor(NEW_ROWS_NEIGHBORHOOD_INDICES),
    )

    scales = NEIGHBORHOOD_SCALES if level == "hierarchical" else 1.0
    seen_effects = scales * STANDARDIZED_EFFECTS  # (J, 2)
    if handle_unseen_neighborhoods == "drawn":
        donors = trace.nodes["unseen_neighborhood_donors"]["value"]  # (2,)
        unseen_effects = seen_effects[np.asarray(donors)]
    else:
        assert "unseen_neighborhood_donors" not in trace.nodes
        unseen_effects = np.zeros((2, 2))
    # Each new row's effects, (7, 2): the seen neighborhoods', then the unseen.
    effects = np.vstack((seen_effects, unseen_effects))[NEW_ROWS_NEIGHBORHOOD_INDICES]
    free_logits = INTERCEPTS + FEATURES[:n_rows] @ COEFFICIENTS + effects
    cohort_logits = np.insert(free_logits, REFERENCE_INDEX, 0.0, axis=1)
    np.testing.assert_allclose(
        np.asarray(trace.nodes["_RETURN"]["value"]),
        np.exp(LOG_CONCENTRATION) * softmax(cohort_logits, axis=1),
        rtol=1e-12,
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
