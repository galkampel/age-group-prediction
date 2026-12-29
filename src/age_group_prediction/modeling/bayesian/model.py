"""The Bayesian composite model: a building's total and its cohort counts in one Pyro model.

The equations are written out in docs/MODEL3_PLAN.md §10.1. One ``forward``
trains and predicts: ``fit_svi`` trains a guide on it, and Pyro's
``Predictive(model, guide=guide)`` draws from it. The caller makes the tensors.
"""

from __future__ import annotations

from typing import Literal

import pyro
import pyro.distributions as dist
import torch
from pyro.contrib.autoname import scope
from pyro.nn import PyroModule

from .concentration import BayesianCohortConcentrationModel
from .distributions import DirichletMultinomial
from .total import BayesianTotalModel

__all__ = ["BayesianCompositeModel"]


class BayesianCompositeModel(PyroModule):
    """Each building's total ``C_b ~ NB2(μ_b, δ)``, then its cohort counts.

    Both forms use the total step and the concentration step's
    ``α_b = ξ p_b``; ``cohort_counts_form`` chooses how the counts are made:

    - ``"dirichlet_multinomial"``: the total is split, ``counts_b ~ DM(C_b, α_b)``.
      Drawn counts are whole numbers that sum to the building's drawn total.
    - ``"total_times_probability"``: ``counts_b = C_b s_b`` with
      ``s_b ~ Dirichlet(α_b)``. Drawn counts sum to the drawn total, up to
      rounding, but are not whole numbers.

    The ``"total_times_probability"`` form trains on each building's shares. At a
    share of 0 the Dirichlet's log density is infinite, so ``smoothing_pseudocount`` is
    added to every count first: with 0.5, the counts 0 / 3 / 1 give the shares
    0.5 / 5.5, 3.5 / 5.5 and 1.5 / 5.5. The other form does not use it.

    Both steps are built without a neighborhood effect: ``forward`` does not
    take neighborhoods yet (docs/MODEL3_PLAN.md §10.4, W6).
    """

    def __init__(
        self,
        total_model: BayesianTotalModel,
        concentration_model: BayesianCohortConcentrationModel,
        cohort_counts_form: Literal[
            "dirichlet_multinomial", "total_times_probability"
        ] = "dirichlet_multinomial",
        smoothing_pseudocount: float = 0.5,
    ) -> None:
        super().__init__()
        # forward would take any other form as "total_times_probability".
        if cohort_counts_form not in (
            "dirichlet_multinomial",
            "total_times_probability",
        ):
            raise ValueError(
                "cohort_counts_form must be 'dirichlet_multinomial' or "
                f"'total_times_probability'; got {cohort_counts_form!r}"
            )
        if smoothing_pseudocount <= 0:
            raise ValueError(
                f"smoothing_pseudocount must be above 0; got {smoothing_pseudocount}"
            )
        self.total_model = total_model
        self.concentration_model = concentration_model
        self.cohort_counts_form = cohort_counts_form
        self.smoothing_pseudocount = smoothing_pseudocount

    def forward(
        self,
        X_total: torch.Tensor,
        X_concentration: torch.Tensor,
        log_exposure: torch.Tensor | None = None,
        cohort_counts: torch.Tensor | None = None,
        n_buildings: int | None = None,
    ) -> torch.Tensor:
        """The cohort counts, (n_rows, n_cohorts): observed when given (training), drawn when None (prediction).

        ``X_total`` and ``X_concentration`` are each step's features, (n_rows,
        its ``n_features``); ``log_exposure`` is log A_b, (n_rows,), None
        without an exposure; both steps read it, the total for its offset and
        θ, the concentration step for its size slope. A step with a size term
        raises when it is None. ``n_buildings``: the number of training buildings
        when the rows are a minibatch of them; None when they are all the rows.

        The sites are ``total/...``, ``concentration/...`` and
        ``cohort_counts``, and ``probabilities`` in the
        ``"total_times_probability"`` form.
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
        # Both steps have a site "coefficients" (and "size_coefficient" with
        # their size terms): the scopes keep them apart.
        with scope(prefix="total"):
            # C_b, (n_rows,): the observed totals, or drawn ones.
            totals = self.total_model(
                X_total, log_exposure, observed_totals, n_buildings
            )
        with scope(prefix="concentration"):
            # α_b = ξ_b p_b, (n_rows, n_cohorts); it never reads the total.
            concentration = self.concentration_model(X_concentration, log_exposure)
        # A minibatch's likelihood counts n_buildings / n_rows times, as in
        # the total's own plate.
        with pyro.plate("buildings", size=n_buildings, subsample_size=n_rows):
            # "dirichlet_multinomial"
            if self.cohort_counts_form == "dirichlet_multinomial":
                return pyro.sample(
                    "cohort_counts",
                    DirichletMultinomial(concentration, totals),
                    obs=cohort_counts,
                )
            # "total_times_probability"
            if cohort_counts is None:
                # Prediction: the probabilities are drawn from the Dirichlet.
                probabilities = pyro.sample(
                    "probabilities", dist.Dirichlet(concentration)
                )
                cohort_counts = totals[..., None] * probabilities
            else:
                # Training: the smoothed observed shares are observed.
                smoothed_counts = cohort_counts + self.smoothing_pseudocount
                # A building without children has no shares: its term is masked out.
                has_children = cohort_counts.sum(-1) > 0
                pyro.sample(
                    "probabilities",
                    dist.Dirichlet(concentration).mask(has_children),
                    obs=smoothed_counts / smoothed_counts.sum(-1, keepdim=True),
                )
            # Recorded for Predictive; it adds nothing to the log density.
            return pyro.deterministic("cohort_counts", cohort_counts, event_dim=1)
