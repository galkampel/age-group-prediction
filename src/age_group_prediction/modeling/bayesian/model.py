"""The Bayesian composite model: a building's total and its cohort counts in one Pyro model.

The equations are written out in docs/MODEL3_PLAN.md §10.1. One ``forward``
trains and predicts: ``fit_svi`` trains a guide on it, and Pyro's
``Predictive(model, guide=guide)`` draws from it. The caller makes the tensors.
"""

from __future__ import annotations

import pyro
import torch
from pyro.contrib.autoname import scope
from pyro.nn import PyroModule

from .concentration import BayesianCohortConcentrationModel
from .distributions import DirichletMultinomial
from .total import BayesianTotalModel

__all__ = ["BayesianCompositeModel"]


class BayesianCompositeModel(PyroModule):
    """Each building's total, split into cohorts by a Dirichlet-multinomial.

    ``C_b ~ NB2(μ_b, δ)`` from the total step, then
    ``counts_b ~ DM(C_b, α_b)`` with ``α_b = ξ p_b`` from the concentration
    step. Drawn counts are whole numbers that sum to the building's drawn total.

    Both steps are built without a neighborhood effect: ``forward`` does not
    take neighborhoods yet (docs/MODEL3_PLAN.md §10.4, W6).
    """

    def __init__(
        self,
        total_model: BayesianTotalModel,
        concentration_model: BayesianCohortConcentrationModel,
    ) -> None:
        super().__init__()
        self.total_model = total_model
        self.concentration_model = concentration_model

    def forward(
        self,
        X_total: torch.Tensor,
        X_concentration: torch.Tensor,
        log_exposure: torch.Tensor,
        cohort_counts: torch.Tensor | None = None,
        n_buildings: int | None = None,
    ) -> torch.Tensor:
        """The cohort counts, (n_rows, n_cohorts): observed when given (training), drawn when None (prediction).

        ``X_total`` and ``X_concentration`` are each step's features, (n_rows,
        its ``n_features``); ``log_exposure`` is log A_b, (n_rows,), zeros
        without an exposure. ``n_buildings``: the number of training buildings
        when the rows are a minibatch of them; None when they are all the rows.

        The sites are ``total/...``, ``concentration/...`` and ``cohort_counts``.
        """
        # One column would spread over every coefficient silently.
        for name, X, n_features in (
            ("X_total", X_total, self.total_model.n_features),
            ("X_concentration", X_concentration, self.concentration_model.n_features),
        ):
            if X.shape[-1] != n_features:
                raise ValueError(
                    f"{name} has {X.shape[-1]} columns, but its step has "
                    f"{n_features} coefficients"
                )
        n_rows = len(X_total)
        n_buildings = n_rows if n_buildings is None else n_buildings
        observed_totals = None if cohort_counts is None else cohort_counts.sum(-1)
        # Both steps have a site "coefficients": the scopes keep them apart.
        with scope(prefix="total"):
            # C_b, (n_rows,): the observed totals, or drawn ones.
            totals = self.total_model(
                X_total, log_exposure, observed_totals, n_buildings
            )
        with scope(prefix="concentration"):
            # α_b = ξ p_b, (n_rows, n_cohorts); it never reads the total.
            concentration = self.concentration_model(X_concentration)
        # A minibatch's likelihood counts n_buildings / n_rows times, as in
        # the total's own plate.
        with pyro.plate("buildings", size=n_buildings, subsample_size=n_rows):
            return pyro.sample(
                "cohort_counts",
                DirichletMultinomial(concentration, totals),
                obs=cohort_counts,
            )
