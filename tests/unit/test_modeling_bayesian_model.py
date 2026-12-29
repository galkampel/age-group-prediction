"""The Bayesian composite model, in its two forms: its log density against the equations written with scipy, its checks, draws whose cohorts sum to the drawn total, a short fit followed by predictions on new rows, the concentration step's size slope, and no exposure."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from scipy import stats
from scipy.special import softmax

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianCohortConcentrationModel,
    BayesianCompositeModel,
    BayesianTotalModel,
    SVISettings,
    compute_cohort_intercept_centers,
    compute_log_exposure_center,
    compute_total_intercept_center,
    fit_svi,
)

import torch
from pyro import poutine
from pyro.infer import Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoMultivariateNormal, init_to_mean
from torch.utils.data import StackDataset

# isort: on

Form = Literal["dirichlet_multinomial", "total_times_probability"]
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


def _model(
    form: Form, smoothing_pseudocount: float = 0.5, size_slope: bool = False
) -> BayesianCompositeModel:
    """The composite with the size coefficient θ, its prior centers from the rows.

    ``size_slope``: the concentration step's ξ varies with size too.
    """
    return BayesianCompositeModel(
        BayesianTotalModel(
            3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
        ),
        BayesianCohortConcentrationModel(
            4,
            INTERCEPT_PRIOR_CENTERS,
            REFERENCE_INDEX,
            log_exposure_center=LOG_EXPOSURE_CENTER if size_slope else None,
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


def _scipy_log_likelihood(form: Form, size_slope: float = 0.0) -> float:
    """§10.1's NB2 total plus the form's own last step, summed over the rows.

    ``size_slope``: the concentration step's slope on log ξ, on the training
    center of log A_b; 0 is one ξ for every building.
    """
    values = {name: value.numpy() for name, value in PARAMETERS.items()}
    log_apartments = np.log(APARTMENTS)
    mean = np.exp(  # μ_b
        log_apartments
        + values["total/size_coefficient"] * (log_apartments - LOG_EXPOSURE_CENTER)
        + values["total/intercept"]
        + INPUTS["X_total"].numpy() @ values["total/coefficients"]
    )
    inverse_dispersion = np.exp(values["total/log_inverse_dispersion"])  # 1/δ
    free_logits = (
        values["concentration/intercepts"]
        + INPUTS["X_concentration"].numpy() @ values["concentration/coefficients"]
    )
    shares = softmax(np.insert(free_logits, REFERENCE_INDEX, 0.0, axis=1), axis=1)
    log_concentration = values["concentration/log_concentration"] + size_slope * (
        log_apartments - LOG_EXPOSURE_CENTER
    )  # log ξ_b, (n_rows,)
    concentration = np.exp(log_concentration)[:, None] * shares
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


# --- Checks ----------------------------------------------------------------------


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
