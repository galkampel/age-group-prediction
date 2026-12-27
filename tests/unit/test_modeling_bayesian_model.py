"""The Bayesian composite model: its log density against the equations written with scipy, its width check, draws whose cohorts sum to the drawn total, and a short fit followed by predictions on new rows."""

from __future__ import annotations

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

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 60
N_NEW_ROWS = 7
N_DRAWS = 20
APARTMENTS = RNG.integers(4, 60, size=N_ROWS).astype(float)
# kg, el, hs: unequal means, one building without children.
COHORT_COUNTS = RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)).astype(float)
COHORT_COUNTS[0] = 0.0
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


def _model() -> BayesianCompositeModel:
    """The composite with the size coefficient θ, its prior centers from the rows."""
    return BayesianCompositeModel(
        BayesianTotalModel(
            3, INTERCEPT_PRIOR_CENTER, log_exposure_center=LOG_EXPOSURE_CENTER
        ),
        BayesianCohortConcentrationModel(4, INTERCEPT_PRIOR_CENTERS, REFERENCE_INDEX),
    )


def _draws(
    seed: int, inputs: dict[str, torch.Tensor] = INPUTS
) -> dict[str, torch.Tensor]:
    """``N_DRAWS`` draws from the priors."""
    torch.manual_seed(seed)
    return Predictive(_model(), num_samples=N_DRAWS)(**inputs)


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


def _scipy_log_likelihood() -> float:
    """§10.1's NB2 total plus the Dirichlet-multinomial split, summed over the rows."""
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
    concentration = np.exp(values["concentration/log_concentration"]) * shares
    return float(
        stats.nbinom.logpmf(
            TOTALS, inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
        ).sum()
        + stats.dirichlet_multinomial.logpmf(
            COHORT_COUNTS, concentration, TOTALS.astype(int)
        ).sum()
    )


@pytest.mark.parametrize(
    "n_buildings, likelihood_scale",
    [(None, 1), (4 * N_ROWS, 4)],
    ids=["all rows", "a minibatch"],
)
def test_the_log_density_equals_the_equations_written_with_scipy(
    n_buildings: int | None, likelihood_scale: int
) -> None:
    # As a batch of 4 times as many buildings, both likelihoods (the total's
    # and the split's) count 4 times and every prior once.
    conditioned = poutine.condition(_model(), data=PARAMETERS)

    trace = poutine.trace(conditioned).get_trace(
        **TRAIN_INPUTS, n_buildings=n_buildings
    )

    assert float(trace.log_prob_sum()) == pytest.approx(
        _scipy_log_priors() + likelihood_scale * _scipy_log_likelihood(), rel=1e-10
    )


# --- Training and prediction by one forward ----------------------------------------


def test_with_counts_forward_observes_them_and_without_them_it_draws() -> None:
    model = poutine.condition(_model(), data=PARAMETERS)
    torch.manual_seed(0)

    trained = poutine.trace(model).get_trace(**TRAIN_INPUTS)
    predicted = poutine.trace(model).get_trace(**INPUTS)

    for name, observed in (
        ("total/total", torch.tensor(TOTALS)),
        ("cohort_counts", TRAIN_INPUTS["cohort_counts"]),
    ):
        assert trained.nodes[name]["is_observed"]
        torch.testing.assert_close(trained.nodes[name]["value"], observed)
        assert not predicted.nodes[name]["is_observed"]
    # At the same parameters, both draw or score by the same total's mean and
    # the same concentrations.
    for name, attribute in (
        ("total/total", "mean"),
        ("cohort_counts", "concentration"),
    ):
        torch.testing.assert_close(
            getattr(trained.nodes[name]["fn"], attribute),
            getattr(predicted.nodes[name]["fn"], attribute),
        )
    # forward returns the counts, observed or drawn.
    for trace in (trained, predicted):
        assert trace.nodes["_RETURN"]["value"] is trace.nodes["cohort_counts"]["value"]


def test_every_draws_cohorts_sum_to_its_drawn_total() -> None:
    draws = _draws(seed=0)

    assert draws.keys() == {*PARAMETERS, "total/total", "cohort_counts"}
    counts = draws["cohort_counts"]
    assert counts.shape == (N_DRAWS, N_ROWS, 3)
    assert (counts >= 0).all()
    assert torch.equal(counts, counts.round())
    assert torch.equal(counts.sum(-1), draws["total/total"])
    assert len(counts.unique(dim=0)) == N_DRAWS


def test_the_same_torch_seed_gives_the_same_draws() -> None:
    first, again, other = _draws(seed=3), _draws(seed=3), _draws(seed=4)

    assert first.keys() == again.keys()
    for name, values in first.items():
        assert torch.equal(values, again[name]), name
        assert not torch.equal(values, other[name]), name


@pytest.mark.parametrize("batch_size", [None, 16], ids=["full batch", "minibatches"])
def test_a_short_fit_then_draws_for_new_rows(batch_size: int | None) -> None:
    model = _model()
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)

    fit = fit_svi(
        Trace_ELBO()(model, guide),
        TRAIN_INPUTS,
        SVISettings(max_steps=100, batch_size=batch_size),
        rng=0,
    )
    torch.manual_seed(0)
    draws = Predictive(model, guide=fit.guide, num_samples=N_DRAWS)(**NEW_INPUTS)

    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()
    counts = draws["cohort_counts"]
    assert counts.shape == (N_DRAWS, N_NEW_ROWS, 3)
    assert torch.equal(counts.sum(-1), draws["total/total"])
    # The parameters come from the guide, which starts with an SD of 0.1, not
    # from the priors, whose SD is 1.5.
    for name in ("total/log_inverse_dispersion", "concentration/log_concentration"):
        assert float(draws[name].std()) < 0.5, name


# --- Checks ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["X_total", "X_concentration"])
def test_a_feature_tensor_of_the_wrong_width_raises(name: str) -> None:
    # One column would spread over every coefficient silently.
    one_column = {**INPUTS, name: INPUTS[name][:, :1]}

    with pytest.raises(ValueError, match=f"{name} has 1 columns"):
        _model()(**one_column)
