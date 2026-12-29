"""The Bayesian composite model, in its two forms: its log density against the equations written with scipy, its checks, draws whose cohorts sum to the drawn total, a short fit followed by predictions on new rows, the concentration step's size slope, no exposure, and neighborhood effects in either step or both."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import softmax

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianCohortConcentrationModel,
    BayesianCompositeModel,
    BayesianTotalModel,
    NeighborhoodEffect,
    NeighborhoodIndexTransformer,
    SVISettings,
    compute_cohort_intercept_centers,
    compute_log_exposure_center,
    compute_total_intercept_center,
    create_cohort_counts_dataset,
    fit_svi,
)

import torch
from pyro import poutine
from pyro.infer import Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoGuideList, AutoMultivariateNormal, init_to_mean
from torch.utils.data import StackDataset

# isort: on

from age_group_prediction.feature_engineering import FeatureTransformer, Plan
from age_group_prediction.utils import AgeGroupDataset

Form = Literal["dirichlet_multinomial", "total_times_probability"]
Level = Literal["hierarchical", "fixed_effects"]
UnseenRule = Literal["error", "zero", "drawn"]
both_forms = pytest.mark.parametrize(
    "form", ["dirichlet_multinomial", "total_times_probability"]
)

RNG = np.random.default_rng(0)
N_ROWS = 60
N_NEW_ROWS = 7
N_DRAWS = 20
APARTMENTS = RNG.integers(4, 60, size=N_ROWS).astype(float)
# kg, el, hs: unequal means, one building without children and one with a
# single child.
COHORT_COUNTS = RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)).astype(float)
COHORT_COUNTS[0] = 0.0
COHORT_COUNTS[1] = [0.0, 1.0, 0.0]
TOTALS = COHORT_COUNTS.sum(axis=1)
# Elementary, the reference (M60).
REFERENCE_INDEX = 1

# The rows' tensors, by forward's argument names: 3 features for the total
# and 4 for the concentration step, so swapped ones raise.
INPUTS = {
    "X_total": torch.tensor(RNG.normal(size=(N_ROWS, 3))),
    "X_concentration": torch.tensor(RNG.normal(size=(N_ROWS, 4))),
    "log_exposure": torch.tensor(np.log(APARTMENTS)),
}
TRAIN_INPUTS = {**INPUTS, "cohort_counts": torch.tensor(COHORT_COUNTS)}
NEW_INPUTS = {
    "X_total": torch.tensor(RNG.normal(size=(N_NEW_ROWS, 3))),
    "X_concentration": torch.tensor(RNG.normal(size=(N_NEW_ROWS, 4))),
    "log_exposure": torch.tensor(np.log(RNG.uniform(4, 60, size=N_NEW_ROWS))),
}

INTERCEPT_PRIOR_CENTER = compute_total_intercept_center(TOTALS, APARTMENTS)
LOG_EXPOSURE_CENTER = compute_log_exposure_center(APARTMENTS)
INTERCEPT_PRIOR_CENTERS = compute_cohort_intercept_centers(
    COHORT_COUNTS, REFERENCE_INDEX
)

# Hand-set parameter values, none 0 and all different: the two steps' sites
# of one name ("coefficients") have different values and shapes.
PARAMETERS = {
    "total/intercept": torch.tensor(-1.2),
    "total/coefficients": torch.tensor([0.1, -0.05, 0.2]),
    "total/log_inverse_dispersion": torch.tensor(2.8),
    "total/size_coefficient": torch.tensor(0.3),
    "concentration/intercepts": torch.tensor([-0.3, 0.2]),
    "concentration/coefficients": torch.tensor(
        [[0.2, -0.1], [0.05, 0.3], [-0.4, 0.15], [0.1, -0.25]]
    ),
    "concentration/log_concentration": torch.tensor(2.5),
}


# Each row's neighborhood index among J = 4 seen neighborhoods, each on a row.
J = 4
NEIGHBORHOOD_INDICES = np.concatenate(([0, 1, 2, 3], RNG.integers(J, size=N_ROWS - 4)))
NEIGHBORHOODS = {"neighborhood_indices": torch.tensor(NEIGHBORHOOD_INDICES)}
# Two unseen neighborhoods, J and J + 1, the first on two rows.
NEW_NEIGHBORHOODS = {"neighborhood_indices": torch.tensor([J, 1, 3, J + 1, 0, J, 1])}
# σ and z of each step, all different, so another neighborhood's, step's or
# cohort's effect changes the result; (1,) and (J, 1), (2,) and (J, 2).
NEIGHBORHOOD_PARAMETERS = {
    "total/neighborhood_scale": torch.tensor([0.3]),
    "total/neighborhood_standardized_effects": torch.tensor(
        [[0.5], [-1.2], [0.8], [2.0]]
    ),
    "concentration/neighborhood_scale": torch.tensor([0.6, 0.4]),
    "concentration/neighborhood_standardized_effects": torch.tensor(
        [[0.4, -0.7], [-0.9, 0.5], [1.3, 0.2], [-0.2, -1.1]]
    ),
}
EFFECTS_PER_NEIGHBORHOOD = {"total": 1, "concentration": 2}


def _effects(
    steps: tuple[str, ...] = ("total", "concentration"),
    level: Level = "hierarchical",
    handle_unseen_neighborhoods: UnseenRule = "error",
) -> dict[str, NeighborhoodEffect]:
    """A neighborhood effect for each of ``steps``."""
    return {
        step: NeighborhoodEffect(
            J,
            level=level,
            handle_unseen_neighborhoods=handle_unseen_neighborhoods,
            effects_per_neighborhood=EFFECTS_PER_NEIGHBORHOOD[step],
        )
        for step in steps
    }


def _model(
    form: Form,
    smoothing_pseudocount: float = 0.5,
    size_slope: bool = False,
    effects: dict[str, NeighborhoodEffect] | None = None,
) -> BayesianCompositeModel:
    """The composite with the size coefficient θ, its prior centers from the rows.

    ``size_slope``: the concentration step's ξ varies with size too.
    ``effects``: the steps' neighborhood effects by step, none by default.
    """
    effects = effects or {}
    return BayesianCompositeModel(
        BayesianTotalModel(
            3,
            INTERCEPT_PRIOR_CENTER,
            log_exposure_center=LOG_EXPOSURE_CENTER,
            neighborhood_effect=effects.get("total"),
        ),
        BayesianCohortConcentrationModel(
            4,
            INTERCEPT_PRIOR_CENTERS,
            REFERENCE_INDEX,
            log_exposure_center=LOG_EXPOSURE_CENTER if size_slope else None,
            neighborhood_effect=effects.get("concentration"),
        ),
        cohort_counts_form=form,
        smoothing_pseudocount=smoothing_pseudocount,
    )


def _model_without_size_terms(form: Form) -> BayesianCompositeModel:
    """The composite without θ and without the size slope: it may go without an exposure."""
    return BayesianCompositeModel(
        BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER),
        BayesianCohortConcentrationModel(4, INTERCEPT_PRIOR_CENTERS, REFERENCE_INDEX),
        cohort_counts_form=form,
    )


def _draws(
    form: Form, seed: int, inputs: dict[str, torch.Tensor] = INPUTS
) -> dict[str, torch.Tensor]:
    """``N_DRAWS`` draws from the priors."""
    torch.manual_seed(seed)
    return Predictive(_model(form), num_samples=N_DRAWS)(**inputs)


# --- The log density -------------------------------------------------------------


def _scipy_log_priors() -> float:
    """§3's priors at ``PARAMETERS``."""
    values = {name: value.numpy() for name, value in PARAMETERS.items()}
    # Each parameter's prior center and width.
    priors = {
        "total/intercept": (INTERCEPT_PRIOR_CENTER, 0.5),
        "total/coefficients": (0.0, 0.25),
        "total/log_inverse_dispersion": (3.0, 1.5),
        "total/size_coefficient": (0.0, 0.5),
        "concentration/intercepts": (INTERCEPT_PRIOR_CENTERS, 0.5),
        "concentration/coefficients": (0.0, 0.25),
        "concentration/log_concentration": (3.0, 1.5),
    }
    return float(
        sum(
            stats.norm.logpdf(values[name], center, width).sum()
            for name, (center, width) in priors.items()
        )
    )


def _scipy_mean_and_concentration(
    size_slope: float = 0.0,
    total_effects: np.ndarray | float = 0.0,
    cohort_effects: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's μ_b, (n_rows,), and α_b, (n_rows, 3), at ``PARAMETERS``.

    ``size_slope``: the concentration step's slope on log ξ, on the training
    center of log A_b; 0 is one ξ for every building. ``total_effects`` are
    the rows' u_j[b], (n_rows,), ``cohort_effects`` their v_j[b],k, (n_rows, 2).
    """
    values = {name: value.numpy() for name, value in PARAMETERS.items()}
    log_apartments = np.log(APARTMENTS)
    mean = np.exp(  # μ_b
        log_apartments
        + values["total/size_coefficient"] * (log_apartments - LOG_EXPOSURE_CENTER)
        + values["total/intercept"]
        + INPUTS["X_total"].numpy() @ values["total/coefficients"]
        + total_effects
    )
    free_logits = (
        values["concentration/intercepts"]
        + INPUTS["X_concentration"].numpy() @ values["concentration/coefficients"]
        + cohort_effects
    )
    shares = softmax(np.insert(free_logits, REFERENCE_INDEX, 0.0, axis=1), axis=1)
    log_concentration = values["concentration/log_concentration"] + size_slope * (
        log_apartments - LOG_EXPOSURE_CENTER
    )  # log ξ_b, (n_rows,)
    return mean, np.exp(log_concentration)[:, None] * shares


def _scipy_log_likelihood(
    form: Form,
    size_slope: float = 0.0,
    total_effects: np.ndarray | float = 0.0,
    cohort_effects: np.ndarray | float = 0.0,
) -> float:
    """§10.1's NB2 total plus the form's own last step, summed over the rows."""
    mean, concentration = _scipy_mean_and_concentration(
        size_slope, total_effects, cohort_effects
    )
    inverse_dispersion = np.exp(
        PARAMETERS["total/log_inverse_dispersion"].item()
    )  # 1/δ
    log_total = stats.nbinom.logpmf(
        TOTALS, inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
    ).sum()
    if form == "dirichlet_multinomial":
        log_cohorts = stats.dirichlet_multinomial.logpmf(
            COHORT_COUNTS, concentration, TOTALS.astype(int)
        ).sum()
    else:
        # The shares of the buildings with children; scipy takes one α a call.
        log_cohorts = sum(
            stats.dirichlet.logpdf((counts + 0.5) / (counts.sum() + 1.5), alpha)
            for counts, alpha in zip(COHORT_COUNTS, concentration, strict=True)
            if counts.sum() > 0
        )
    return float(log_total + log_cohorts)


@both_forms
@pytest.mark.parametrize(
    "n_buildings, likelihood_scale",
    [(None, 1), (4 * N_ROWS, 4)],
    ids=["all rows", "a minibatch"],
)
def test_the_log_density_equals_the_equations_written_with_scipy(
    form: Form, n_buildings: int | None, likelihood_scale: int
) -> None:
    # As a batch of 4 times as many buildings, both likelihoods (the total's
    # and the cohorts') count 4 times and every prior once.
    conditioned = poutine.condition(_model(form), data=PARAMETERS)

    trace = poutine.trace(conditioned).get_trace(
        **TRAIN_INPUTS, n_buildings=n_buildings
    )

    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors() + likelihood_scale * _scipy_log_likelihood(form),
        rel=1e-10,
    )


@both_forms
def test_at_a_slope_of_0_the_log_density_is_todays_and_the_slopes_prior(
    form: Form,
) -> None:
    # ξ_b = ξ for every building: only the slope's own prior term is added.
    conditioned = poutine.condition(
        _model(form, size_slope=True),
        data={**PARAMETERS, "concentration/size_coefficient": torch.tensor(0.0)},
    )

    trace = poutine.trace(conditioned).get_trace(**TRAIN_INPUTS)

    assert "concentration/size_coefficient" in trace.nodes
    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors()
        + _scipy_log_likelihood(form)
        + stats.norm.logpdf(0.0, 0.0, 0.5),
        rel=1e-10,
    )


@both_forms
def test_the_size_slope_reaches_the_cohorts_likelihood(form: Form) -> None:
    # Each building's ξ_b from its own log apartments, on the training center.
    conditioned = poutine.condition(
        _model(form, size_slope=True),
        data={**PARAMETERS, "concentration/size_coefficient": torch.tensor(0.4)},
    )

    trace = poutine.trace(conditioned).get_trace(**TRAIN_INPUTS)

    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors()
        + _scipy_log_likelihood(form, size_slope=0.4)
        + stats.norm.logpdf(0.4, 0.0, 0.5),
        rel=1e-10,
    )


@both_forms
def test_without_an_exposure_the_log_density_is_that_of_one_apartment_each(
    form: Form,
) -> None:
    conditioned = poutine.condition(_model_without_size_terms(form), data=PARAMETERS)
    without_exposure = {
        name: value for name, value in TRAIN_INPUTS.items() if name != "log_exposure"
    }
    zeros = {**TRAIN_INPUTS, "log_exposure": torch.zeros(N_ROWS)}

    log_densities = [
        float(poutine.trace(conditioned).get_trace(**inputs).log_prob_sum())
        for inputs in (without_exposure, zeros)
    ]

    assert log_densities[0] == log_densities[1]


# --- Training and prediction by one forward ----------------------------------------


@both_forms
def test_with_counts_forward_observes_them_and_without_them_it_draws(
    form: Form,
) -> None:
    model = poutine.condition(_model(form), data=PARAMETERS)
    # The site that carries the cohorts' likelihood, and what it observes.
    if form == "dirichlet_multinomial":
        cohort_site, observed_cohorts = "cohort_counts", torch.tensor(COHORT_COUNTS)
    else:
        cohort_site = "probabilities"
        observed_cohorts = torch.tensor((COHORT_COUNTS + 0.5) / (TOTALS[:, None] + 1.5))
    torch.manual_seed(0)

    trained = poutine.trace(model).get_trace(**TRAIN_INPUTS)
    predicted = poutine.trace(model).get_trace(**INPUTS)

    for name, observed in (
        ("total/total", torch.tensor(TOTALS)),
        (cohort_site, observed_cohorts),
    ):
        assert trained.nodes[name]["is_observed"]
        torch.testing.assert_close(trained.nodes[name]["value"], observed)
        assert not predicted.nodes[name]["is_observed"]
    # At the same parameters, both draw or score by the same total's mean and
    # the same concentrations.
    trained_cohorts: Any = trained.nodes[cohort_site]["fn"]
    if form == "total_times_probability":
        trained_cohorts = trained_cohorts.base_dist  # inside the childless mask
    for trained_fn, predicted_fn, attribute in (
        (
            trained.nodes["total/total"]["fn"],
            predicted.nodes["total/total"]["fn"],
            "mean",
        ),
        (trained_cohorts, predicted.nodes[cohort_site]["fn"], "concentration"),
    ):
        torch.testing.assert_close(
            getattr(trained_fn, attribute), getattr(predicted_fn, attribute)
        )
    # In training the counts are the real ones, in both forms.
    torch.testing.assert_close(
        trained.nodes["cohort_counts"]["value"], TRAIN_INPUTS["cohort_counts"]
    )
    # forward returns the counts, observed or drawn.
    for trace in (trained, predicted):
        assert trace.nodes["_RETURN"]["value"] is trace.nodes["cohort_counts"]["value"]


@both_forms
def test_every_draws_cohorts_sum_to_its_drawn_total(form: Form) -> None:
    draws = _draws(form, seed=0)

    counts, totals = draws["cohort_counts"], draws["total/total"]
    sites = {*PARAMETERS, "total/total", "cohort_counts"}
    if form == "dirichlet_multinomial":
        assert draws.keys() == sites
        assert torch.equal(counts, counts.round())
        assert torch.equal(counts.sum(-1), totals)
    else:
        assert draws.keys() == {*sites, "probabilities"}
        assert torch.equal(counts, totals[..., None] * draws["probabilities"])
        torch.testing.assert_close(counts.sum(-1), totals)
    assert counts.shape == (N_DRAWS, N_ROWS, 3)
    assert (counts >= 0).all()
    assert len(counts.unique(dim=0)) == N_DRAWS


@both_forms
def test_without_an_exposure_the_draws_are_those_of_one_apartment_each(
    form: Form,
) -> None:
    # Without θ and the size slope, no exposure (None) and zeros give the
    # same draws under the same seed: the slope off adds no site and reads
    # nothing.
    without_exposure = {k: v for k, v in INPUTS.items() if k != "log_exposure"}
    zeros = {**INPUTS, "log_exposure": torch.zeros(N_ROWS)}
    model = _model_without_size_terms(form)

    torch.manual_seed(0)
    first = Predictive(model, num_samples=N_DRAWS)(**without_exposure)
    torch.manual_seed(0)
    again = Predictive(model, num_samples=N_DRAWS)(**zeros)

    assert first.keys() == again.keys()
    assert "concentration/size_coefficient" not in first
    for name, values in first.items():
        assert torch.equal(values, again[name]), name


@both_forms
def test_the_same_torch_seed_gives_the_same_draws(form: Form) -> None:
    first, again, other = (_draws(form, seed=seed) for seed in (3, 3, 4))

    assert first.keys() == again.keys()
    for name, values in first.items():
        assert torch.equal(values, again[name]), name
        assert not torch.equal(values, other[name]), name


@both_forms
@pytest.mark.parametrize("batch_size", [None, 16], ids=["full batch", "minibatches"])
def test_a_short_fit_then_draws_for_new_rows(
    form: Form, batch_size: int | None
) -> None:
    model = _model(form)
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)

    fit = fit_svi(
        Trace_ELBO()(model, guide),
        StackDataset(**TRAIN_INPUTS),  # type: ignore[arg-type]
        SVISettings(max_steps=100, batch_size=batch_size),
        rng=0,
    )
    torch.manual_seed(0)
    draws = Predictive(model, guide=fit.guide, num_samples=N_DRAWS)(**NEW_INPUTS)

    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()
    counts = draws["cohort_counts"]
    assert counts.shape == (N_DRAWS, N_NEW_ROWS, 3)
    torch.testing.assert_close(counts.sum(-1), draws["total/total"])
    # The parameters come from the guide, which starts with an SD of 0.1, not
    # from the priors, whose SD is 1.5.
    for name in ("total/log_inverse_dispersion", "concentration/log_concentration"):
        assert float(draws[name].std()) < 0.5, name


@both_forms
def test_with_the_size_slope_a_short_fit_then_draws_for_new_rows(form: Form) -> None:
    model = _model(form, size_slope=True)
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)

    fit = fit_svi(
        Trace_ELBO()(model, guide),
        StackDataset(**TRAIN_INPUTS),  # type: ignore[arg-type]
        SVISettings(max_steps=100),
        rng=0,
    )
    torch.manual_seed(0)
    draws = Predictive(model, guide=fit.guide, num_samples=N_DRAWS)(**NEW_INPUTS)

    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()
    # Each draw has its own slope.
    slopes = draws["concentration/size_coefficient"]
    assert slopes.numel() == N_DRAWS
    assert len(slopes.unique()) == N_DRAWS
    counts = draws["cohort_counts"]
    assert counts.shape == (N_DRAWS, N_NEW_ROWS, 3)
    torch.testing.assert_close(counts.sum(-1), draws["total/total"])


# --- Neighborhood effects --------------------------------------------------------


def _scipy_effects(step: str, level: Level = "hierarchical") -> np.ndarray:
    """§3's effects of ``step`` per seen neighborhood, (J, k): σ z, or z at fixed effects (s = 1)."""
    z = NEIGHBORHOOD_PARAMETERS[f"{step}/neighborhood_standardized_effects"].numpy()
    if level == "fixed_effects":
        return z
    return NEIGHBORHOOD_PARAMETERS[f"{step}/neighborhood_scale"].numpy() * z


def _scipy_effects_log_prior(step: str, level: Level = "hierarchical") -> float:
    """z ~ N(0, 1) and, hierarchical only, σ ~ HalfNormal(0.5), at the hand-set values."""
    z = NEIGHBORHOOD_PARAMETERS[f"{step}/neighborhood_standardized_effects"].numpy()
    log_prior = stats.norm.logpdf(z).sum()
    if level == "hierarchical":
        scale = NEIGHBORHOOD_PARAMETERS[f"{step}/neighborhood_scale"].numpy()
        log_prior += stats.halfnorm.logpdf(scale, scale=0.5).sum()
    return float(log_prior)


def _mean_and_concentration(
    form: Form, trace: poutine.Trace
) -> tuple[torch.Tensor, torch.Tensor]:
    """The μ_b and α_b a prediction trace draws from."""
    cohort_site = (
        "cohort_counts" if form == "dirichlet_multinomial" else "probabilities"
    )
    total_distribution: Any = trace.nodes["total/total"]["fn"]
    cohort_distribution: Any = trace.nodes[cohort_site]["fn"]
    return total_distribution.mean, cohort_distribution.concentration


def _guide_per_step(model: BayesianCompositeModel) -> AutoGuideList:
    """One full covariance per step, as the composite's docstring writes it."""
    guide = AutoGuideList(model)
    for other_step in ("concentration/", "total/"):
        one_step = poutine.block(
            model,
            hide_fn=lambda site, other=other_step: str(site["name"]).startswith(other),
        )
        guide.append(
            AutoMultivariateNormal(one_step, init_loc_fn=init_to_mean, init_scale=0.1)
        )
    return guide


@both_forms
@pytest.mark.parametrize("level", ["hierarchical", "fixed_effects"])
@pytest.mark.parametrize(
    "n_buildings, likelihood_scale",
    [(None, 1), (4 * N_ROWS, 4)],
    ids=["all rows", "a minibatch"],
)
def test_with_both_effects_the_log_density_equals_the_equations_written_with_scipy(
    form: Form, level: Level, n_buildings: int | None, likelihood_scale: int
) -> None:
    # On a minibatch the effects' priors count once, as the other priors.
    conditioned = poutine.condition(
        _model(form, effects=_effects(level=level)),
        data={**PARAMETERS, **NEIGHBORHOOD_PARAMETERS},
    )

    trace = poutine.trace(conditioned).get_trace(
        **TRAIN_INPUTS, **NEIGHBORHOODS, n_buildings=n_buildings
    )

    log_likelihood = _scipy_log_likelihood(
        form,
        total_effects=_scipy_effects("total", level)[NEIGHBORHOOD_INDICES, 0],
        cohort_effects=_scipy_effects("concentration", level)[NEIGHBORHOOD_INDICES],
    )
    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors()
        + _scipy_effects_log_prior("total", level)
        + _scipy_effects_log_prior("concentration", level)
        + likelihood_scale * log_likelihood,
        rel=1e-10,
    )


@both_forms
@pytest.mark.parametrize("step", ["total", "concentration"])
def test_an_effect_in_one_step_leaves_the_other_step_unchanged(
    form: Form, step: str
) -> None:
    conditioned = poutine.condition(
        _model(form, effects=_effects(steps=(step,))),
        data={**PARAMETERS, **NEIGHBORHOOD_PARAMETERS},
    )

    trace = poutine.trace(conditioned).get_trace(**INPUTS, **NEIGHBORHOODS)

    row_effects = _scipy_effects(step)[NEIGHBORHOOD_INDICES]  # (n_rows, k)
    expected = (
        _scipy_mean_and_concentration(total_effects=row_effects[:, 0])
        if step == "total"
        else _scipy_mean_and_concentration(cohort_effects=row_effects)
    )
    for value, expected_value in zip(
        _mean_and_concentration(form, trace), expected, strict=True
    ):
        assert value.numpy() == pytest.approx(expected_value, rel=1e-10)


@both_forms
@pytest.mark.parametrize("rule", ["zero", "drawn"])
def test_unseen_neighborhoods_get_no_effect_or_their_donors_in_both_steps(
    form: Form, rule: UnseenRule
) -> None:
    # Rows 0 and 2 are in one unseen neighborhood, row 1 in another; under
    # "drawn" each step has its own donors.
    indices = NEIGHBORHOOD_INDICES.copy()
    indices[:3] = [J, J + 1, J]
    donors = {"total": [3, 0], "concentration": [1, 2]}
    conditioned = poutine.condition(
        _model(form, effects=_effects(handle_unseen_neighborhoods=rule)),
        data={
            **PARAMETERS,
            **NEIGHBORHOOD_PARAMETERS,
            **{
                f"{step}/unseen_neighborhood_donors": torch.tensor(step_donors)
                for step, step_donors in donors.items()
            },
        },
    )

    trace = poutine.trace(conditioned).get_trace(
        **INPUTS, neighborhood_indices=torch.tensor(indices)
    )

    row_effects = {}
    for step, step_donors in donors.items():
        effects = _scipy_effects(step)
        unseen = effects[step_donors] if rule == "drawn" else 0 * effects[:2]
        row_effects[step] = np.vstack((effects, unseen))[indices]
    expected = _scipy_mean_and_concentration(
        total_effects=row_effects["total"][:, 0],
        cohort_effects=row_effects["concentration"],
    )
    for value, expected_value in zip(
        _mean_and_concentration(form, trace), expected, strict=True
    ):
        assert value.numpy() == pytest.approx(expected_value, rel=1e-10)


@both_forms
def test_parallel_draws_use_each_draws_own_parameters_as_sequential_ones(
    form: Form,
) -> None:
    # Everything on: both effects, unseen neighborhoods drawn, θ and the size
    # slope. As many draws as rows, so draws read as rows would not raise.
    model = _model(
        form, size_slope=True, effects=_effects(handle_unseen_neighborhoods="drawn")
    )
    inputs = {**NEW_INPUTS, **NEW_NEIGHBORHOODS}
    torch.manual_seed(0)
    draws = Predictive(model, num_samples=N_NEW_ROWS)(**inputs)
    parameter_draws = {
        name: values
        for name, values in draws.items()
        if name not in ("total/total", "probabilities", "cohort_counts")
    }
    assert "total/unseen_neighborhood_donors" in parameter_draws

    parallel_trace = Predictive(
        model, posterior_samples=parameter_draws
    ).get_vectorized_trace(**inputs)
    sequential = [
        _mean_and_concentration(
            form,
            poutine.trace(
                poutine.condition(
                    model, data={name: v[draw] for name, v in parameter_draws.items()}
                )
            ).get_trace(**inputs),
        )
        for draw in range(N_NEW_ROWS)
    ]

    means, concentrations = _mean_and_concentration(form, parallel_trace)
    assert means.shape == (N_NEW_ROWS, N_NEW_ROWS)
    torch.testing.assert_close(means, torch.stack([mean for mean, _ in sequential]))
    torch.testing.assert_close(
        concentrations, torch.stack([alpha for _, alpha in sequential])
    )


@both_forms
def test_after_a_short_fit_parallel_and_sequential_draws_have_one_distribution(
    form: Form, recwarn: pytest.WarningsRecorder
) -> None:
    n_draws = 2_000
    model = _model(form, effects=_effects(handle_unseen_neighborhoods="drawn"))
    guide = _guide_per_step(model)

    fit = fit_svi(
        Trace_ELBO()(model, guide),
        StackDataset(**TRAIN_INPUTS, **NEIGHBORHOODS),  # type: ignore[arg-type]
        SVISettings(max_steps=100),
        rng=0,
    )
    inputs = {**NEW_INPUTS, **NEW_NEIGHBORHOODS}
    torch.manual_seed(0)
    parallel, sequential = (
        Predictive(model, guide=fit.guide, num_samples=n_draws, parallel=is_parallel)(
            **inputs
        )
        for is_parallel in (True, False)
    )

    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()
    # The guide holds every parameter; a missing one would come from its prior.
    assert fit.guide(**inputs).keys() == {*PARAMETERS, *NEIGHBORHOOD_PARAMETERS}
    # The plate's renamed site is no problem, and fit_svi keeps it quiet.
    assert not [w for w in recwarn if "plate statements" in str(w.message)]
    assert parallel.keys() == sequential.keys()
    for name, values in parallel.items():
        if not name.startswith("_"):
            assert values.shape == sequential[name].shape, name
    for draws in (parallel, sequential):
        counts = draws["cohort_counts"]
        assert counts.shape == (n_draws, N_NEW_ROWS, 3)
        torch.testing.assert_close(counts.sum(-1), draws["total/total"])
    # Each row's and cohort's mean, then variance (the mean squared deviation).
    counts = [draws["cohort_counts"] for draws in (parallel, sequential)]
    squared_deviations = [(c - c.mean(0)) ** 2 for c in counts]
    for first, second in (counts, squared_deviations):
        standard_error = ((first.var(0) + second.var(0)) / n_draws).sqrt()
        assert ((first.mean(0) - second.mean(0)).abs() < 5 * standard_error).all()


@both_forms
def test_the_same_torch_seed_gives_the_same_parallel_draws(form: Form) -> None:
    model = _model(form, effects=_effects(handle_unseen_neighborhoods="drawn"))
    predictive = Predictive(model, num_samples=N_DRAWS, parallel=True)

    draws = []
    for seed in (3, 3, 4):
        torch.manual_seed(seed)
        draws.append(predictive(**NEW_INPUTS, **NEW_NEIGHBORHOODS))

    first, again, other = draws
    assert first.keys() == again.keys()
    for name, values in first.items():
        assert torch.equal(values, again[name]), name
        assert not torch.equal(values, other[name]), name


# --- Checks ----------------------------------------------------------------------


def test_effects_with_different_numbers_of_neighborhoods_raise() -> None:
    # One index vector serves both steps: with J = 3 in one step, index 3 would
    # be a seen neighborhood in the other step and an unseen one here.
    effects = {
        **_effects(steps=("total",)),
        "concentration": NeighborhoodEffect(J - 1, effects_per_neighborhood=2),
    }

    with pytest.raises(ValueError, match="the same n_neighborhoods; got 4 and 3"):
        _model("dirichlet_multinomial", effects=effects)


@pytest.mark.parametrize("step", ["total", "concentration"])
def test_an_effect_without_neighborhood_indices_raises(step: str) -> None:
    model = _model("dirichlet_multinomial", effects=_effects(steps=(step,)))

    with pytest.raises(ValueError, match="forward needs neighborhood_indices"):
        model(**INPUTS)


@pytest.mark.parametrize("name", ["X_total", "X_concentration"])
def test_a_feature_tensor_of_the_wrong_width_raises(name: str) -> None:
    # One column would spread over every coefficient silently.
    one_column = {**INPUTS, name: INPUTS[name][:, :1]}

    with pytest.raises(ValueError, match=f"{name} has 1 columns"):
        _model("dirichlet_multinomial")(**one_column)


def test_an_unknown_form_raises() -> None:
    with pytest.raises(ValueError, match="cohort_counts_form must be"):
        _model("dirichlet")  # type: ignore[arg-type]


def test_the_default_form_is_the_dirichlet_multinomial() -> None:
    model = BayesianCompositeModel(
        BayesianTotalModel(3, INTERCEPT_PRIOR_CENTER),
        BayesianCohortConcentrationModel(4, INTERCEPT_PRIOR_CENTERS, REFERENCE_INDEX),
    )

    assert model.cohort_counts_form == "dirichlet_multinomial"


def test_a_pseudocount_of_0_raises() -> None:
    # A share of 0 would give an infinite log density.
    with pytest.raises(ValueError, match="smoothing_pseudocount must be above 0"):
        _model("total_times_probability", smoothing_pseudocount=0.0)


def test_the_pseudocount_reaches_the_shares_it_trains_on() -> None:
    model = _model("total_times_probability", smoothing_pseudocount=1.0)

    trace = poutine.trace(model).get_trace(**TRAIN_INPUTS)

    torch.testing.assert_close(
        trace.nodes["probabilities"]["value"],
        torch.tensor((COHORT_COUNTS + 1.0) / (TOTALS[:, None] + 3.0)),
    )


# --- The dataset -----------------------------------------------------------------

TOTAL_COLUMNS = ["t0", "t1", "t2"]
CONCENTRATION_COLUMNS = ["c0", "c1", "c2", "c3"]


def _buildings(
    inputs: dict[str, torch.Tensor],
    cohort_counts: np.ndarray,
    apartments: np.ndarray,
    neighborhood_ids: list[str],
    first_index: int,
) -> AgeGroupDataset:
    """A table of the rows whose features are ``inputs``', its pandas index from ``first_index``, not 0."""
    index = pd.RangeIndex(first_index, first_index + len(neighborhood_ids))
    X = pd.DataFrame(
        torch.cat((inputs["X_total"], inputs["X_concentration"]), dim=1).numpy(),
        columns=[*TOTAL_COLUMNS, *CONCENTRATION_COLUMNS],
        index=index,
    )
    return AgeGroupDataset(
        X=X,
        Y=pd.DataFrame(cohort_counts, columns=["kg", "el", "hs"], index=index),
        exposure=pd.Series(apartments, index=index),
        groups=pd.Series(neighborhood_ids, index=index),
        ids=pd.Series([f"B_{i}" for i in index], index=index),
    )


# The training ids by NEIGHBORHOOD_INDICES: rows 0-3 are neighborhoods 0, 1, 2, 3
# in order, so the fitted transformer gives each id its index and J = 4.
TRAIN_BUILDINGS = _buildings(
    TRAIN_INPUTS,
    COHORT_COUNTS,
    APARTMENTS,
    [f"N_{index}" for index in NEIGHBORHOOD_INDICES],
    first_index=100,
)
# Ids whose indices are NEW_NEIGHBORHOODS: new_a and new_b unseen, J and J + 1.
NEW_BUILDINGS = _buildings(
    NEW_INPUTS,
    np.zeros((N_NEW_ROWS, 3)),  # popped before the draws
    np.exp(NEW_INPUTS["log_exposure"].numpy()),
    ["new_a", "N_1", "N_3", "new_b", "N_0", "new_a", "N_1"],
    first_index=500,
)
# One plan without a transform: each step's columns pass through.
TOTAL_FEATURES = FeatureTransformer(
    column_plans=((Plan(name="passthrough"), TOTAL_COLUMNS),)
).fit(TRAIN_BUILDINGS.X)
CONCENTRATION_FEATURES = FeatureTransformer(
    column_plans=((Plan(name="passthrough"), CONCENTRATION_COLUMNS),)
).fit(TRAIN_BUILDINGS.X)
NEIGHBORHOOD_INDEX_TRANSFORMER = NeighborhoodIndexTransformer().fit(
    TRAIN_BUILDINGS.groups
)


def _dataset(
    buildings: AgeGroupDataset,
    use_exposure: bool = True,
    neighborhood_index_transformer: NeighborhoodIndexTransformer
    | None = NEIGHBORHOOD_INDEX_TRANSFORMER,
) -> dict[str, torch.Tensor]:
    """All of ``create_cohort_counts_dataset``'s rows, by name."""
    return create_cohort_counts_dataset(
        buildings,
        TOTAL_FEATURES,
        CONCENTRATION_FEATURES,
        use_exposure=use_exposure,
        neighborhood_index_transformer=neighborhood_index_transformer,
    )[:]


def test_the_dataset_holds_the_composites_inputs_row_by_row() -> None:
    tensors = _dataset(TRAIN_BUILDINGS)

    expected = {**TRAIN_INPUTS, **NEIGHBORHOODS}
    assert tensors.keys() == expected.keys()
    for name, values in expected.items():
        assert torch.equal(tensors[name], values), name
    for name in ("X_total", "X_concentration", "log_exposure", "cohort_counts"):
        assert tensors[name].dtype == torch.float64, name
    assert tensors["neighborhood_indices"].dtype == torch.int64
    # One-dimensional: a column would give a wrong density without an error.
    assert tensors["log_exposure"].shape == (N_ROWS,)
    assert tensors["neighborhood_indices"].shape == (N_ROWS,)
    assert NEIGHBORHOOD_INDEX_TRANSFORMER.n_neighborhoods_ == J
    # The names are the arguments of the composite's forward.
    model = _model("dirichlet_multinomial", effects=_effects())
    trace = poutine.trace(model).get_trace(**tensors)
    assert torch.equal(trace.nodes["cohort_counts"]["value"], tensors["cohort_counts"])


@pytest.mark.parametrize(
    "use_exposure, neighborhood_index_transformer, left_out",
    [
        (False, NEIGHBORHOOD_INDEX_TRANSFORMER, "log_exposure"),
        (True, None, "neighborhood_indices"),
    ],
    ids=["without the exposure", "without the neighborhoods"],
)
def test_the_dataset_leaves_out_what_it_is_not_given(
    use_exposure: bool,
    neighborhood_index_transformer: NeighborhoodIndexTransformer | None,
    left_out: str,
) -> None:
    tensors = _dataset(TRAIN_BUILDINGS, use_exposure, neighborhood_index_transformer)

    assert tensors.keys() == {*TRAIN_INPUTS, *NEIGHBORHOODS} - {left_out}


def test_the_dataset_gives_new_rows_the_training_indices_and_unseen_ones_the_next() -> (
    None
):
    tensors = _dataset(NEW_BUILDINGS)

    # Seen ids keep their training index; new_a gets J on both its rows, new_b J + 1.
    assert torch.equal(
        tensors["neighborhood_indices"], NEW_NEIGHBORHOODS["neighborhood_indices"]
    )


def test_a_size_term_with_a_dataset_made_without_the_exposure_raises() -> None:
    tensors = _dataset(
        TRAIN_BUILDINGS, use_exposure=False, neighborhood_index_transformer=None
    )
    model = _model("dirichlet_multinomial")  # with θ

    with pytest.raises(ValueError, match="forward needs log_exposure"):
        model(**tensors)


@pytest.mark.parametrize(
    "with_neighborhoods", [False, True], ids=["no neighborhoods", "both effects"]
)
def test_a_short_fit_on_the_dataset_then_draws_for_new_rows(
    with_neighborhoods: bool,
) -> None:
    if with_neighborhoods:
        model = _model(
            "dirichlet_multinomial",
            effects=_effects(handle_unseen_neighborhoods="drawn"),
        )
        guide = _guide_per_step(model)
        index_transformer = NEIGHBORHOOD_INDEX_TRANSFORMER
    else:
        model = _model("dirichlet_multinomial")
        guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)
        index_transformer = None
    train_dataset = create_cohort_counts_dataset(
        TRAIN_BUILDINGS,
        TOTAL_FEATURES,
        CONCENTRATION_FEATURES,
        neighborhood_index_transformer=index_transformer,
    )

    fit = fit_svi(
        Trace_ELBO()(model, guide), train_dataset, SVISettings(max_steps=100), rng=0
    )
    inputs = _dataset(NEW_BUILDINGS, neighborhood_index_transformer=index_transformer)
    inputs.pop("cohort_counts")
    torch.manual_seed(0)
    # parallel=True only with a neighborhood effect (the composite's docstring).
    draws = Predictive(
        model, guide=fit.guide, num_samples=N_DRAWS, parallel=with_neighborhoods
    )(**inputs)

    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()
    counts = draws["cohort_counts"]
    assert counts.shape == (N_DRAWS, N_NEW_ROWS, 3)
    torch.testing.assert_close(counts.sum(-1), draws["total/total"])
