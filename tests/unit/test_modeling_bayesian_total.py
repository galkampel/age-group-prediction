"""The Bayesian total as a Pyro model, without a fit: its log density against the equations written with scipy, with and without the neighborhood effect at both its levels, the shapes of its draws, and its prior centers."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianTotalModel,
    NeighborhoodEffect,
    NeighborhoodIndexTransformer,
    TotalPriors,
    compute_log_exposure_center,
    compute_total_intercept_center,
    create_total_children_dataset,
)

import torch
from pyro import poutine
from pyro.infer import Predictive

# isort: on

from age_group_prediction.feature_engineering import FeatureTransformer, Plan
from age_group_prediction.utils import AgeGroupDataset

RNG = np.random.default_rng(0)
N_ROWS = 100
FEATURES = RNG.normal(size=(N_ROWS, 3))
APARTMENTS = RNG.integers(4, 60, size=N_ROWS).astype(float)
TOTALS = RNG.poisson(0.8 * APARTMENTS).astype(float)
# Ids not in index order: the indices follow their first appearance.
NEIGHBORHOOD_IDS = RNG.choice(["N_40", "N_10", "N_30", "N_20"], size=N_ROWS)
# The scipy side reads u by id in this order, independently of the effect.
SEEN_NEIGHBORHOOD_IDS = pd.unique(NEIGHBORHOOD_IDS)
N_NEIGHBORHOODS = len(SEEN_NEIGHBORHOOD_IDS)
NEIGHBORHOOD_INDICES = NeighborhoodIndexTransformer().fit_transform(NEIGHBORHOOD_IDS)

# Hand-set parameter values, none 0, and the intercept away from its prior
# center, so a dropped term or a dropped center changes the log density.
INTERCEPT = -0.2
COEFFICIENTS = np.array([0.1, -0.05, 0.2])
LOG_INVERSE_DISPERSION = 2.8
SIZE_COEFFICIENT = 0.3
# σ_u not 1 and every z different, so a building reading another
# neighborhood's effect changes the log density. A fixed-level model must
# ignore σ_u: there u = z.
NEIGHBORHOOD_SCALE = 0.15
STANDARDIZED_EFFECTS = np.array([0.4, -0.9, 1.3, -0.2])
INTERCEPT_PRIOR_CENTER = -0.17
# θ's center: the training rows' mean of log A_b, as the caller computes it.
LOG_EXPOSURE_CENTER = float(np.log(APARTMENTS).mean())
# θ, σ_u and z are ignored by a model without the size term or the effect.
# The effect has one effect per neighborhood: σ_u (1,), z (J, 1).
PARAMETERS = {
    "intercept": torch.tensor(INTERCEPT),
    "coefficients": torch.tensor(COEFFICIENTS),
    "log_inverse_dispersion": torch.tensor(LOG_INVERSE_DISPERSION),
    "size_coefficient": torch.tensor(SIZE_COEFFICIENT),
    "neighborhood_scale": torch.tensor([NEIGHBORHOOD_SCALE]),
    "neighborhood_standardized_effects": torch.tensor(STANDARDIZED_EFFECTS[:, None]),
}
N_DRAWS = 20


def _tensors(
    n_rows: int = N_ROWS, with_exposure: bool = True, log_exposure_shift: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """X, log A_b and the totals of the first ``n_rows`` rows, as the caller makes them.

    Without an exposure log A_b is None. ``log_exposure_shift`` is added to
    log A_b only; the totals stay.
    """
    log_exposure = (
        torch.tensor(np.log(APARTMENTS[:n_rows]) + log_exposure_shift)
        if with_exposure
        else None
    )
    return torch.tensor(FEATURES[:n_rows]), log_exposure, torch.tensor(TOTALS[:n_rows])


def _pyro_log_density(
    model: BayesianTotalModel,
    with_exposure: bool = True,
    n_buildings: int | None = None,
    log_exposure_shift: float = 0.0,
) -> float:
    """The model's log density at ``PARAMETERS`` on the observed totals, from its trace.

    The rows' neighborhood indices are passed when the model has the effect.
    """
    neighborhood_indices = (
        None
        if model.neighborhood_effect is None
        else torch.tensor(NEIGHBORHOOD_INDICES)
    )
    conditioned = poutine.condition(model, data=PARAMETERS)
    trace = poutine.trace(conditioned).get_trace(
        *_tensors(with_exposure=with_exposure, log_exposure_shift=log_exposure_shift),
        n_buildings=n_buildings,
        neighborhood_indices=neighborhood_indices,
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


def _scipy_neighborhood_log_priors(scale_prior_width: float | None = 0.5) -> float:
    """§3's σ_u ~ HalfNormal(0.5) and z_j ~ N(0, 1) at the hand-set values.

    ``scale_prior_width``: σ_u's prior width; None, the fixed level, z's terms only.
    """
    log_priors = stats.norm.logpdf(STANDARDIZED_EFFECTS).sum()
    if scale_prior_width is not None:
        log_priors += stats.halfnorm.logpdf(NEIGHBORHOOD_SCALE, scale=scale_prior_width)
    return float(log_priors)


def _scipy_neighborhood_effects(scale: float = NEIGHBORHOOD_SCALE) -> np.ndarray:
    """Each building's u_j[b] = scale z_j, read by its neighborhood id: (n_rows,).

    ``scale``: σ_u at the hierarchical level; the fixed level passes s = 1.0.
    """
    effect_by_id = dict(zip(SEEN_NEIGHBORHOOD_IDS, scale * STANDARDIZED_EFFECTS))
    return np.array([effect_by_id[id_] for id_ in NEIGHBORHOOD_IDS])


def _scipy_log_likelihood(
    log_exposure: np.ndarray | float,
    log_exposure_center: float | None = None,
    neighborhood_effects: np.ndarray | float = 0.0,
) -> float:
    """§3's NB2 likelihood of the totals at the hand-set values.

    ``log_exposure_center``: with it, log μ_b gains θ (log A_b - center); None, no θ.
    ``neighborhood_effects``: each building's u_j[b], added to log μ_b.
    """
    log_mean = (
        log_exposure + INTERCEPT + FEATURES @ COEFFICIENTS + neighborhood_effects
    )  # (n_rows,)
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

    # Without an exposure (None) every building counts as 1 apartment: log A_b = 0.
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


def test_the_size_term_without_an_exposure_raises() -> None:
    model = BayesianTotalModel(
        3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
    )

    with pytest.raises(ValueError, match="forward needs log_exposure"):
        model(torch.tensor(FEATURES))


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


@pytest.mark.parametrize(
    "n_buildings, likelihood_scale", [(None, 1), (400, 4)], ids=["all rows", "batch"]
)
@pytest.mark.parametrize("level", ["hierarchical", "fixed_effects"])
def test_the_neighborhood_effect_equals_section_3_written_with_scipy(
    level: Literal["hierarchical", "fixed_effects"],
    n_buildings: int | None,
    likelihood_scale: int,
) -> None:
    # Each building reads its own neighborhood's effect: σ_u z, or z at the
    # fixed level (s = 1, no σ_u). As a batch of 400 buildings the likelihood
    # counts 4 times, every prior once: the effect's too.
    model = BayesianTotalModel(
        3,
        INTERCEPT_PRIOR_CENTER,
        neighborhood_effect=NeighborhoodEffect(N_NEIGHBORHOODS, level=level),
    )
    hierarchical = level == "hierarchical"

    expected = (
        _scipy_log_priors()
        + _scipy_neighborhood_log_priors(0.5 if hierarchical else None)
        + likelihood_scale
        * _scipy_log_likelihood(
            np.log(APARTMENTS),
            neighborhood_effects=_scipy_neighborhood_effects(
                NEIGHBORHOOD_SCALE if hierarchical else 1.0
            ),
        )
    )
    assert _pyro_log_density(model, n_buildings=n_buildings) == pytest.approx(
        expected, rel=1e-10
    )


def test_an_effect_with_more_than_one_effect_per_neighborhood_raises() -> None:
    # The total would use only the first, silently.
    effect = NeighborhoodEffect(N_NEIGHBORHOODS, effects_per_neighborhood=2)

    with pytest.raises(ValueError, match="one effect per neighborhood"):
        BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER, neighborhood_effect=effect)


def test_the_prior_numbers_reach_the_log_density() -> None:
    priors = TotalPriors(
        intercept_width=1.0,
        coefficient_width=0.5,
        log_inverse_dispersion_center=2.0,
        log_inverse_dispersion_width=0.7,
        size_coefficient_width=0.9,
    )
    model = BayesianTotalModel(
        3,
        INTERCEPT_PRIOR_CENTER,
        priors,
        log_exposure_center=LOG_EXPOSURE_CENTER,
        neighborhood_effect=NeighborhoodEffect(N_NEIGHBORHOODS, scale_prior_width=0.8),
    )

    expected = (
        _scipy_log_priors(1.0, 0.5, 2.0, 0.7, 0.9)
        + _scipy_neighborhood_log_priors(0.8)
        + _scipy_log_likelihood(
            np.log(APARTMENTS),
            LOG_EXPOSURE_CENTER,
            neighborhood_effects=_scipy_neighborhood_effects(),
        )
    )
    assert _pyro_log_density(model) == pytest.approx(expected, rel=1e-10)


def test_without_a_center_the_model_has_no_size_coefficient() -> None:
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    trace = poutine.trace(model).get_trace(*_tensors())

    assert "size_coefficient" not in trace.nodes


def test_a_minibatch_counts_its_likelihood_for_all_the_training_buildings() -> None:
    # The 100 rows as a batch of 400 buildings: the likelihood counts 4
    # times, the priors once, so each step estimates the full-data ELBO.
    model = BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER)

    expected = _scipy_log_priors() + 4 * _scipy_log_likelihood(np.log(APARTMENTS))
    assert _pyro_log_density(model, n_buildings=400) == pytest.approx(
        expected, rel=1e-10
    )
    # As many buildings as rows: a scale of 1.
    assert _pyro_log_density(model, n_buildings=N_ROWS) == pytest.approx(
        _pyro_log_density(model), rel=1e-12
    )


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


def test_prior_draws_with_the_effect_have_one_effect_per_neighborhood() -> None:
    model = BayesianTotalModel(
        3,
        INTERCEPT_PRIOR_CENTER,
        neighborhood_effect=NeighborhoodEffect(N_NEIGHBORHOODS),
    )
    X, log_exposure, _ = _tensors()

    draws = Predictive(model, num_samples=N_DRAWS)(
        X, log_exposure, neighborhood_indices=torch.tensor(NEIGHBORHOOD_INDICES)
    )

    # σ_u outside every plate: a size-1 dimension, then its event of one
    # effect. z in the neighborhoods' plate: one per neighborhood, each an
    # event of one effect.
    assert draws["neighborhood_scale"].shape == (N_DRAWS, 1, 1)
    assert draws["neighborhood_standardized_effects"].shape == (
        N_DRAWS,
        N_NEIGHBORHOODS,
        1,
    )
    assert draws["total"].shape == (N_DRAWS, N_ROWS)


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


@pytest.mark.parametrize(
    "neighborhood_indices, n_unseen",
    [(NEIGHBORHOOD_INDICES.tolist(), 0), (NEW_ROWS_NEIGHBORHOOD_INDICES, 2)],
    ids=["same rows", "new rows with unseen neighborhoods"],
)
@pytest.mark.parametrize(
    "level, handle_unseen_neighborhoods",
    [("hierarchical", "drawn"), ("fixed_effects", "zero")],
)
def test_parameter_draws_fed_back_with_the_effect_give_one_total_per_row(
    level: Literal["hierarchical", "fixed_effects"],
    handle_unseen_neighborhoods: Literal["drawn", "zero"],
    neighborhood_indices: list[int],
    n_unseen: int,
) -> None:
    # Fed back, σ_u (hierarchical only) reaches the model as (1, 1) and z as
    # (J, 1). Under "drawn" an unseen neighborhood takes a fresh donor per draw
    # (the draws do not hold one); under "zero" it gets 0 and no donor site.
    model = BayesianTotalModel(
        3,
        INTERCEPT_PRIOR_CENTER,
        neighborhood_effect=NeighborhoodEffect(
            N_NEIGHBORHOODS,
            level=level,
            handle_unseen_neighborhoods=handle_unseen_neighborhoods,
        ),
    )
    X, log_exposure, _ = _tensors()
    draws = Predictive(model, num_samples=N_DRAWS)(
        X, log_exposure, neighborhood_indices=torch.tensor(NEIGHBORHOOD_INDICES)
    )
    parameter_draws = {name: value for name, value in draws.items() if name != "total"}
    n_rows = len(neighborhood_indices)
    X, log_exposure, _ = _tensors(n_rows)

    fed_back = Predictive(model, posterior_samples=parameter_draws)(
        X, log_exposure, neighborhood_indices=torch.tensor(neighborhood_indices)
    )

    assert fed_back["total"].shape == (N_DRAWS, n_rows)
    # A donor per draw and unseen neighborhood under "drawn"; none when every
    # one is seen, nor under "zero".
    if handle_unseen_neighborhoods == "drawn" and n_unseen:
        assert fed_back["unseen_neighborhood_donors"].shape == (N_DRAWS, n_unseen)
    else:
        assert "unseen_neighborhood_donors" not in fed_back


# --- Prior centers -------------------------------------------------------------


@pytest.mark.parametrize("with_exposure", [True, False], ids=["exposure", "none"])
def test_the_intercept_center_is_the_log_of_the_rows_children_per_apartment(
    with_exposure: bool,
) -> None:
    exposure = APARTMENTS if with_exposure else None

    # Without an exposure every building counts as 1 apartment: the log of
    # the mean total per row.
    apartments = APARTMENTS.sum() if with_exposure else N_ROWS
    assert compute_total_intercept_center(TOTALS, exposure) == pytest.approx(
        np.log(TOTALS.sum() / apartments), rel=1e-12
    )


def test_the_log_exposure_center_is_the_mean_log_apartments() -> None:
    # log 1, log e, log e²: a mean of 1.
    assert compute_log_exposure_center([1.0, np.e, np.e**2]) == pytest.approx(
        1.0, rel=1e-12
    )


# --- The dataset ---------------------------------------------------------------


def test_the_dataset_holds_the_models_inputs_row_by_row() -> None:
    buildings = AgeGroupDataset(
        X=pd.DataFrame({"ses": [0.5, -1.0, 2.0], "median_age": [30.0, 35.0, 40.0]}),
        Y=pd.DataFrame({"kindergarten": [1, 0, 4], "elementary": [2, 3, 5]}),
        exposure=pd.Series([4, 10, 25]),
        groups=pd.Series(["N_1", "N_1", "N_2"]),
        ids=pd.Series(["B_1", "B_2", "B_3"]),
    )
    # One plan without a transform: the columns pass through.
    transformer = FeatureTransformer(
        column_plans=((Plan(name="passthrough"), ["ses", "median_age"]),)
    ).fit(buildings.X)

    tensors = create_total_children_dataset(buildings, transformer)[:]

    assert tensors.keys() == {"X", "log_exposure", "totals"}
    expected_X = torch.tensor([[0.5, 30.0], [-1.0, 35.0], [2.0, 40.0]])
    assert torch.equal(tensors["X"], expected_X)
    # One-dimensional: a column would give a wrong density without an error.
    expected_log_exposure = torch.tensor(np.log([4.0, 10.0, 25.0]))
    assert torch.equal(tensors["log_exposure"], expected_log_exposure)
    assert torch.equal(tensors["totals"], torch.tensor([3.0, 3.0, 9.0]))
    # The names are the arguments of the model's forward.
    trace = poutine.trace(BayesianTotalModel(2, INTERCEPT_PRIOR_CENTER)).get_trace(
        **tensors
    )
    torch.testing.assert_close(trace.nodes["total"]["value"], tensors["totals"])
