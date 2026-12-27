"""The Dirichlet-multinomial that draws when totals differ per row: its sums, moments and density, and its use in a plate."""

from __future__ import annotations

import numpy as np
import pytest

# The project before torch: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import DirichletMultinomial

import pyro
import pyro.distributions as dist
import torch
from pyro.infer import Predictive

# isort: on

# Three buildings and three cohorts, one building without children.
CONCENTRATION = torch.tensor([[2.0, 3.0, 4.0], [0.5, 1.0, 0.7], [6.0, 2.0, 1.0]])
TOTALS = torch.tensor([12.0, 0.0, 40.0])


@pytest.mark.parametrize(
    "distribution, sample_shape",
    [
        (DirichletMultinomial(CONCENTRATION, TOTALS), (50,)),
        (DirichletMultinomial(CONCENTRATION.expand(50, 3, 3), TOTALS), ()),
        (DirichletMultinomial(CONCENTRATION, TOTALS).expand((50, 3)), ()),
    ],
    ids=["a sample shape", "a concentration per draw", "expanded"],
)
def test_each_row_sums_to_its_own_total(
    distribution: DirichletMultinomial, sample_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(0)

    counts = distribution.sample(sample_shape)

    assert counts.shape == (50, 3, 3)
    assert (counts >= 0).all()
    assert torch.equal(counts, counts.round())
    assert torch.equal(counts.sum(-1), TOTALS.expand(50, 3))
    # Every draw its own, not one draw repeated along the first dimension.
    assert len(counts.unique(dim=0)) > 1


def test_the_draws_have_the_dirichlet_multinomials_moments() -> None:
    # C = 12 and 40, unequal α: Cov = C (diag(p) - p pᵀ) (C + ξ) / (1 + ξ),
    # with ξ = Σ α and p = α / ξ; a plain multinomial lacks the last factor.
    # At 100,000 draws the means' noise is below 0.03 and the covariances'
    # about 1% of the largest variance.
    rows = [0, 2]
    torch.manual_seed(0)
    draws = DirichletMultinomial(CONCENTRATION[rows], TOTALS[rows]).sample((100_000,))

    for i, row in enumerate(rows):
        alpha, total = CONCENTRATION[row].numpy(), TOTALS[row].item()
        concentration = alpha.sum()  # ξ
        shares = alpha / concentration  # p
        covariance = (
            total
            * (np.diag(shares) - np.outer(shares, shares))
            * (total + concentration)
            / (1 + concentration)
        )
        counts = draws[:, i].numpy()
        np.testing.assert_allclose(counts.mean(axis=0), total * shares, atol=0.1)
        np.testing.assert_allclose(
            np.cov(counts, rowvar=False), covariance, atol=0.03 * covariance.max()
        )


def test_the_log_density_is_pyros() -> None:
    torch.manual_seed(0)
    ours = DirichletMultinomial(CONCENTRATION, TOTALS)
    pyros = dist.DirichletMultinomial(CONCENTRATION, TOTALS)
    counts = ours.sample((5,))

    assert torch.equal(ours.log_prob(counts), pyros.log_prob(counts))
    assert torch.equal(
        ours.expand((5, 3)).log_prob(counts), pyros.expand((5, 3)).log_prob(counts)
    )


def test_it_draws_inside_a_plate() -> None:
    def model() -> None:
        with pyro.plate("buildings", 3):
            # One concentration for every row: the plate expands it.
            total = pyro.sample("total", dist.Poisson(20.0))
            pyro.sample("counts", DirichletMultinomial(CONCENTRATION[0], total))

    torch.manual_seed(0)
    draws = Predictive(model, num_samples=20)()

    assert draws["counts"].shape == (20, 3, 3)
    assert len(draws["total"].unique()) > 1
    assert torch.equal(draws["counts"].sum(-1), draws["total"])
