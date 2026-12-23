"""The probability step: how a building's children divide into cohorts, a Dirichlet-multinomial, as a Pyro model.

The equations and the priors are written out in docs/MODEL3_PLAN.md §3.
``BayesianTotalTimesProbabilityModel``'s ``create_step_inputs`` makes the
tensors; the model takes them ready.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from numpy.typing import ArrayLike
from pyro.nn import PyroModule

from .neighborhood_effect import NeighborhoodEffect

__all__ = [
    "BayesianCohortProbabilityModel",
    "ProbabilityPriors",
    "compute_cohort_intercept_centers",
]


@dataclass(frozen=True, kw_only=True)
class ProbabilityPriors:
    """The probability step's prior numbers that come from no data; a trial may change any of them.

    The intercepts' centers are computed from the training rows, so they are
    the model's own argument (``intercept_prior_centers``), not a field here.
    """

    # γ0_k ~ N(center_k, 0.5²): with elementary the reference, a kindergarten
    # share of 0.14–0.46 (5%–95%) around the training rows' 27.3%.
    intercept_width: float = 0.5
    # γ_k ~ N(0, 0.25²): weak; with 13 features the spread of the logits
    # between buildings is 0.77 on the log scale, against about 0.65 observed.
    coefficient_width: float = 0.25
    # log ξ ~ N(3, 1.5²): weak; no training measurement to center it on ...
    log_concentration_center: float = 3.0
    # ... and a ξ of about 1.7–240 (5%–95%), from shares that vary freely to a plain multinomial.
    log_concentration_width: float = 1.5


# The default priors: §3's numbers. One frozen record, shared by every model
# built without its own.
DEFAULT_PROBABILITY_PRIORS = ProbabilityPriors()


def compute_cohort_intercept_centers(
    cohort_counts: ArrayLike, reference_index: int
) -> tuple[float, ...]:
    """The probability step's γ0 prior centers: log(n_k / n_ref), each free cohort's children against the reference's.

    ``cohort_counts`` is (n_rows, n_cohorts); the centers come in the
    columns' order, the reference left out.
    """
    children = np.asarray(cohort_counts, dtype=float).sum(axis=0)  # n_k, (K,)
    # numpy would take -1 as the last column silently.
    if not 0 <= reference_index < len(children):
        raise ValueError(
            f"reference_index must be a position among the {len(children)} "
            f"columns of cohort_counts; got {reference_index}"
        )
    # A cohort without a child would have a center of log 0.
    if (children == 0).any():
        raise ValueError(
            f"every cohort needs a child; children per cohort: {children.tolist()}"
        )
    free_children = np.delete(children, reference_index)
    return tuple(np.log(free_children / children[reference_index]).tolist())


class BayesianCohortProbabilityModel(PyroModule):
    """A Dirichlet-multinomial split of each building's children into cohorts.

    Each cohort k other than the reference has a logit
    ``G_b,k = γ0_k + w_bᵀγ_k [+ v_j[b],k]``, its log-odds against the reference,
    ``log(p_b,k / p_b,ref)``; the reference's logit is 0, since only
    differences between logits matter. The expected shares are their softmax,
    ``p_b,k = exp(G_b,k) / Σ_l exp(G_b,l)``, and given the building's total
    ``C_b`` the counts are ``DM(C_b, ξ p_b)``:
    ``Var(C_b,k | C_b) = C_b p_b,k (1 - p_b,k) (C_b + ξ) / (1 + ξ)``. ξ is how
    closely a building follows its expected shares; a large ξ is a plain
    multinomial.

    With ``neighborhood_effect``, each free cohort's logit gains the
    building's neighborhood effect for that cohort, ``v_j[b],k`` (σ_v,k z_j[b],k
    at the hierarchical level, s z_j[b],k at fixed effects), and ``forward``
    takes each building's ``neighborhood_indices``; None means neighborhoods
    are ignored. The effect must give one effect per free cohort
    (``NeighborhoodEffect(..., effects_per_neighborhood=n_cohorts - 1)``).

    ``n_features`` is the number of columns of the transformed features;
    ``intercept_prior_centers`` are γ0's prior centers, one per free cohort
    in the count columns' order, from the training rows
    (``compute_cohort_intercept_centers``);
    ``reference_index`` is the reference cohort's
    position among the count columns (elementary, M60). The counts go in and
    the shares come out in the columns' own order.
    """

    def __init__(
        self,
        n_features: int,
        intercept_prior_centers: tuple[float, ...],
        reference_index: int,
        priors: ProbabilityPriors = DEFAULT_PROBABILITY_PRIORS,
        neighborhood_effect: NeighborhoodEffect | None = None,
    ) -> None:
        super().__init__()
        n_cohorts = len(intercept_prior_centers) + 1
        # Slicing would take 3 of 3 as "last" and -1 as "second" silently.
        if not 0 <= reference_index < n_cohorts:
            raise ValueError(
                f"reference_index must be a position among the {n_cohorts} "
                f"cohorts, 0 to {n_cohorts - 1}; got {reference_index}"
            )
        # One effect per free cohort: 1 would spread one effect over every
        # free cohort silently; any other count would raise in forward's +.
        if (
            neighborhood_effect is not None
            and neighborhood_effect.effects_per_neighborhood != n_cohorts - 1
        ):
            raise ValueError(
                "neighborhood_effect must give one effect per free cohort, "
                f"effects_per_neighborhood={n_cohorts - 1}; got "
                f"{neighborhood_effect.effects_per_neighborhood}"
            )
        self.n_features = n_features
        self.intercept_prior_centers = intercept_prior_centers
        self.reference_index = reference_index
        self.priors = priors
        self.neighborhood_effect = neighborhood_effect

    def forward(
        self,
        X: torch.Tensor,
        cohort_counts: torch.Tensor | None = None,
        n_buildings: int | None = None,
        neighborhood_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The priors, each building's shares and, given ``cohort_counts``, the DM likelihood; returns the shares.

        ``X`` is (n_rows, n_features), ``cohort_counts`` (n_rows, n_cohorts),
        ``neighborhood_indices`` (n_rows,). ``n_buildings``: the number of
        training buildings when ``X`` is a minibatch of them; None (always at
        prediction) when ``X`` is all the rows. ``neighborhood_indices``: each
        row's neighborhood (``NeighborhoodEffect.create_neighborhood_indices``),
        when the model has a neighborhood effect. No input is checked here
        (M101): ``create_step_inputs`` checks X's width, where it makes the
        tensors.

        The shares p_b, (n_rows, n_cohorts), are the site ``shares``, which
        adds nothing to the density. Without counts there is no
        ``cohort_counts`` site: a DM cannot draw counts when the totals differ
        per row, so ``BayesianTotalTimesProbabilityModel.sample_draws``
        splits drawn totals. With counts, ``Predictive`` also returns the
        observed ``cohort_counts`` as they are. Leave ``shares`` out of draws fed back through
        ``Predictive(posterior_samples=...)``: with it in, ``Predictive``
        returns nothing, without an error.

        Every parameter is sampled here, outside the buildings' plate, and may
        carry a leading draw dimension (Predictive gives γ as
        (1, n_features, n_cohorts - 1)): hence the broadcast-safe
        ``(X[:, :, None] * coefficients).sum(-2)`` (M85), as the total's.
        """
        n_rows = len(X)
        n_free_cohorts = len(self.intercept_prior_centers)
        n_buildings = n_rows if n_buildings is None else n_buildings
        intercepts = pyro.sample(
            "intercepts",  # (n_cohorts - 1,): γ0_k
            # One vector parameter: an event, not a plate.
            dist.Normal(
                torch.tensor(self.intercept_prior_centers), self.priors.intercept_width
            ).to_event(1),
        )
        coefficients = pyro.sample(
            "coefficients",  # (n_features, n_cohorts - 1): γ_k, one column per free cohort
            # One matrix parameter: both its dimensions one event.
            dist.Normal(
                torch.zeros(self.n_features, n_free_cohorts),
                self.priors.coefficient_width,
            ).to_event(2),
        )
        log_concentration = pyro.sample(
            # log ξ, ξ the total of the Dirichlet's concentrations, α_b = ξ p_b
            # (brms calls it the precision φ)
            "log_concentration",
            dist.Normal(
                self.priors.log_concentration_center,
                self.priors.log_concentration_width,
            ),
        )
        # Each free cohort's log-odds against the reference: X[:, :, None] is
        # (n_rows, n_features, 1); times the coefficients, (n_features,
        # n_cohorts - 1), it is (n_rows, n_features, n_cohorts - 1); summed over
        # the features (dim -2), (n_rows, n_cohorts - 1).
        free_logits = intercepts + (X[:, :, None] * coefficients).sum(-2)
        if self.neighborhood_effect is not None:
            # Each building's v_j[b],k, (n_rows, n_cohorts - 1), one per free
            # cohort. Sampled outside the buildings' plate: on a minibatch the
            # effect's priors count once, as the others.
            free_logits = free_logits + self.neighborhood_effect(neighborhood_indices)
        # The reference's logit, one 0 per row, (n_rows, 1): zeros shaped like
        # one free cohort's column (the slice is there only for its shape, and
        # keeps a leading draw dimension if there is one).
        reference_logit = torch.zeros_like(free_logits[..., :1])
        # Put at its position, so the logits follow the count columns' order,
        # (n_rows, n_cohorts): position 0 puts it first, n_cohorts - 1 last.
        cohort_logits = torch.cat(
            (
                free_logits[..., : self.reference_index],
                reference_logit,
                free_logits[..., self.reference_index :],
            ),
            dim=-1,
        )
        shares = torch.softmax(cohort_logits, dim=-1)  # p_b
        # The buildings are independent given the parameters: a plate, scaled
        # for a minibatch as the total's (the likelihood n_buildings / n_rows
        # times, the priors once). One building's counts are one outcome, tied
        # by their sum: the distribution's own event over the cohorts.
        with pyro.plate("buildings", size=n_buildings, subsample_size=n_rows):
            # Per building, so inside the plate: the rows are the plate's
            # dimension, each row's shares one event.
            pyro.deterministic("shares", shares, event_dim=1)
            if cohort_counts is not None:
                pyro.sample(
                    "cohort_counts",
                    dist.DirichletMultinomial(
                        # ξ p_b; [..., None] keeps ξ's draw dimension off
                        # the rows' dimension of the shares.
                        concentration=torch.exp(log_concentration)[..., None] * shares,
                        # Each row's sum: Pyro validates the counts against
                        # total_count, whose default of 1 would fail.
                        total_count=cohort_counts.sum(dim=-1),
                    ),
                    obs=cohort_counts,
                )
        return shares
