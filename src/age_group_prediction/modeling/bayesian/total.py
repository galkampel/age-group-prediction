"""The total: how many children a building has, an NB2 count, as a Pyro model.

The equations and the priors are written out in docs/MODEL3_PLAN.md §3.
``create_total_children_dataset`` makes the tensors the model takes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from numpy.typing import ArrayLike
from pyro.nn import PyroModule
from torch.utils.data import StackDataset

from ...feature_engineering import FeatureTransformer
from ...utils import AgeGroupDataset
from .neighborhood_effect import NeighborhoodEffect

__all__ = [
    "BayesianTotalModel",
    "TotalPriors",
    "compute_log_exposure_center",
    "compute_total_intercept_center",
    "create_total_children_dataset",
]


@dataclass(frozen=True, kw_only=True)
class TotalPriors:
    """The total's prior numbers that come from no data; a trial may change any of them.

    The intercept's center is computed from the training rows, so it is the
    model's own argument (``intercept_prior_center``), not a field here.
    """

    # β0 ~ N(center, 0.5²): a citywide 0.37–1.9 children per apartment (5%–95%).
    intercept_width: float = 0.5
    # β ~ N(0, 0.25²): weak; with 10 features the spread between buildings is 0.56 on the log scale.
    coefficient_width: float = 0.25
    # log(1/δ) ~ N(3, 1.5²): the center is the training value by moments, δ ≈ 0.058 (e^-3 = 0.05) ...
    log_inverse_dispersion_center: float = 3.0
    # ... and the width keeps the prior weak: a noise δ of 0.004–0.5.
    log_inverse_dispersion_width: float = 1.5
    # θ ~ N(0, 0.5²): weak, centered on children proportional to apartments (θ = 0).
    size_coefficient_width: float = 0.5


# The default priors: §3's numbers. One frozen record, shared by every model
# built without its own.
DEFAULT_TOTAL_PRIORS = TotalPriors()


def compute_total_intercept_center(
    totals: ArrayLike, exposure: ArrayLike | None = None
) -> float:
    """The total's β0 prior center: the log of the rows' children per apartment, log(Σ C_b / Σ A_b).

    Without an exposure every building counts as 1 apartment: the log of
    the mean total per row. −inf, with numpy's divide warning, if every
    total is 0.
    """
    totals = np.asarray(totals, dtype=float)
    apartments = (
        len(totals) if exposure is None else np.asarray(exposure, dtype=float).sum()
    )
    return float(np.log(totals.sum() / apartments))


def compute_log_exposure_center(exposure: ArrayLike) -> float:
    """θ's center: the training rows' mean log apartments, the mean of log A_b."""
    return float(np.log(np.asarray(exposure, dtype=float)).mean())


def create_total_children_dataset(
    age_group_dataset: AgeGroupDataset, feature_transformer: FeatureTransformer
) -> StackDataset:
    """The total model's tensors, a row per building: features, log apartments, observed total.

    ``feature_transformer`` is already fitted, on the training buildings; the
    exposure is already checked, by ``ExposureTransformer`` (a 0 has no log).
    """
    X = feature_transformer.transform(age_group_dataset.X).to_numpy(dtype=float)
    log_exposure = np.log(age_group_dataset.exposure.to_numpy(dtype=float))
    totals = age_group_dataset.Y.sum(axis=1).to_numpy(dtype=float)
    # Named as BayesianTotalModel.forward's arguments.
    tensors = {
        "X": torch.tensor(X),  # (n_buildings, n_features)
        # (n_buildings,): as (n_buildings, 1) the density would be wrong,
        # without an error.
        "log_exposure": torch.tensor(log_exposure),
        "totals": torch.tensor(totals),  # (n_buildings,)
    }
    return StackDataset(**tensors)  # type: ignore[arg-type]  # typed for Datasets


class BayesianTotalModel(PyroModule):
    """An NB2 total: ``log μ_b = log A_b + β0 + x_bᵀβ [+ u_j[b]]`` and ``C_b ~ NB2(μ_b, δ)``.

    ``Var(C_b) = μ_b (1 + δ μ_b)``: δ is what a whole building shares beyond
    counting noise. Without an exposure ``forward`` takes None for
    ``log A_b``: every building counts as 1 apartment, so the offset drops out.

    With ``log_exposure_center``, ``log μ_b`` gains the size term
    ``θ (log A_b - log_exposure_center)``: the size's full coefficient is
    ``1 + θ``, and θ = 0 is children proportional to apartments. The center
    is the training rows' mean of ``log A_b``
    (``compute_log_exposure_center``); None means no θ. θ needs the
    exposure: ``forward`` raises when it is None.

    With ``neighborhood_effect``, ``log μ_b`` gains the building's
    neighborhood effect ``u_j[b]`` (σ_u z_j[b] at the hierarchical level, s z_j[b]
    at fixed effects), and ``forward`` takes each building's
    ``neighborhood_indices``; None means neighborhoods are ignored. The
    effect must give one effect per neighborhood (its default).

    ``n_features`` is the number of columns of the transformed features, one
    coefficient each; ``intercept_prior_center`` is β0's prior center, from
    the training rows (``compute_total_intercept_center``).
    """

    def __init__(
        self,
        n_features: int,
        intercept_prior_center: float,
        priors: TotalPriors = DEFAULT_TOTAL_PRIORS,
        log_exposure_center: float | None = None,
        neighborhood_effect: NeighborhoodEffect | None = None,
    ) -> None:
        super().__init__()
        # One effect per neighborhood: with more, forward would use only the
        # first, silently.
        if (
            neighborhood_effect is not None
            and neighborhood_effect.effects_per_neighborhood != 1
        ):
            raise ValueError(
                "neighborhood_effect must give one effect per neighborhood, "
                "effects_per_neighborhood=1; got "
                f"{neighborhood_effect.effects_per_neighborhood}"
            )
        self.n_features = n_features
        self.intercept_prior_center = intercept_prior_center
        self.priors = priors
        self.log_exposure_center = log_exposure_center
        self.neighborhood_effect = neighborhood_effect

    def forward(
        self,
        X: torch.Tensor,
        log_exposure: torch.Tensor | None = None,
        totals: torch.Tensor | None = None,
        n_buildings: int | None = None,
        neighborhood_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The priors and the NB2 likelihood; observed on ``totals``, or drawing them when None.

        ``X`` is (n_rows, n_features), ``log_exposure``, ``totals`` and
        ``neighborhood_indices`` (n_rows,); ``log_exposure`` is None without
        an exposure. ``n_buildings``: the number of
        training buildings when ``X`` is a minibatch of them; None (always at
        prediction) when ``X`` is all the rows. ``neighborhood_indices``: each
        row's neighborhood (``NeighborhoodEffect.create_neighborhood_indices``),
        when the model has a neighborhood effect.

        Only a missing exposure, when θ needs it, raises here (M101): the composite's
        ``forward`` checks X's width; a caller of the total alone checks it itself.

        Every parameter is sampled here, outside the buildings' plate, and may
        carry a leading draw dimension (Predictive gives β as (1, n_features)):
        hence ``(X * coefficients).sum(-1)``, not ``X @ coefficients``.
        """
        n_rows = len(X)
        n_buildings = n_rows if n_buildings is None else n_buildings
        if log_exposure is None:
            if self.log_exposure_center is not None:
                raise ValueError(
                    "log_exposure_center is set, so forward needs log_exposure"
                )
            # No exposure: every building counts as 1 apartment, log 1 = 0.
            log_exposure = X.new_zeros(n_rows)
        intercept = pyro.sample(
            "intercept",
            dist.Normal(self.intercept_prior_center, self.priors.intercept_width),
        )
        coefficients = pyro.sample(
            "coefficients",
            # One vector parameter: an event, not a plate.
            dist.Normal(
                torch.zeros(self.n_features), self.priors.coefficient_width
            ).to_event(1),
        )
        log_inverse_dispersion = pyro.sample(
            "log_inverse_dispersion",
            dist.Normal(
                self.priors.log_inverse_dispersion_center,
                self.priors.log_inverse_dispersion_width,
            ),
        )
        log_mean = log_exposure + intercept + (X * coefficients).sum(-1)
        if self.log_exposure_center is not None:
            size_coefficient = pyro.sample(
                "size_coefficient",
                dist.Normal(0.0, self.priors.size_coefficient_width),
            )
            # Centered on the training mean, not the rows' own: β0 stays the
            # rate at an average building, and a row's mean does not depend
            # on the rows predicted with it.
            log_mean = log_mean + size_coefficient * (
                log_exposure - self.log_exposure_center
            )
        if self.neighborhood_effect is not None:
            # Each building's u_j[b]: the effect's one column, (n_rows,).
            # Sampled outside the buildings' plate: on a minibatch the
            # effect's priors count once, as the others.
            log_mean = log_mean + self.neighborhood_effect(neighborhood_indices)[..., 0]
        # The buildings are independent given the parameters: a plate. On a
        # minibatch of n_rows of n_buildings, it counts the batch's likelihood
        # n_buildings / n_rows times (the priors once), so each step estimates
        # the full-data ELBO. With fewer rows than n_buildings it also draws
        # random row indices, unused here: the batch is already chosen.
        with pyro.plate("buildings", size=n_buildings, subsample_size=n_rows):
            return pyro.sample(
                "total",
                # torch's NB with r = 1/δ "failures" and success log-odds
                # log μ - log r has mean μ and variance μ (1 + δ μ).
                dist.NegativeBinomial(
                    total_count=torch.exp(log_inverse_dispersion),
                    logits=log_mean - log_inverse_dispersion,
                ),
                obs=totals,
            )
