"""The Bayesian total's Pyro model against §3's equations written with scipy (§8.7)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first (M37).
# isort: off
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


@pytest.mark.parametrize("with_exposure", [True, False])
def test_the_log_density_equals_section_3_written_with_scipy(
    with_exposure: bool,
) -> None:
    # Without an exposure every exposure is 1 (M38): the offset is 0 and the
    # intercept's center is the log of the mean total per row.
    exposure = APARTMENTS if with_exposure else np.ones(N_ROWS)
    log_exposure = np.log(exposure)
    center = float(np.log(TOTALS.sum() / exposure.sum()))
    inputs = TotalInputs(
        features=FEATURES,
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

    # §3 with its numbers written out, not the module's constants.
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
