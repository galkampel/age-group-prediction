"""The neighborhood effect, a component that either step of Model 3 can take.

A neighborhood's effect is ``u_j = σ z_j``: σ, the spread between
neighborhoods, times ``z_j``, the neighborhood's standardized effect. The
component creates the effects; the step's model adds them: to ``log μ_b`` in
the total step, and to the cohort scores, one value per free cohort, in the
probability step. The equations are written out in docs/MODEL3_PLAN.md §3.

Dimensions: J neighborhoods seen at fit, n buildings, D posterior draws,
K - 1 free cohorts in the probability step.
"""

from __future__ import annotations

import zlib
from typing import Literal, Self

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

__all__ = ["NeighborhoodEffect"]

# σ ~ HalfNormal(0.5): weak; a Half-Cauchy's heavy tail slows NUTS.
NEIGHBORHOOD_SCALE_PRIOR_WIDTH = 0.5


class NeighborhoodEffect(BaseEstimator):
    """A hierarchical effect per neighborhood: ``u_j = σ z_j``, σ learned.

    Writing ``u_j`` as σ times a standard normal ``z_j`` is the same model as
    ``u_j ~ N(0, σ²)``, but NUTS samples it far better when neighborhoods have
    few buildings and σ is small.

    ``step`` is the model step that holds it, ``"total"`` or ``"probability"``;
    it names the parameters. ``unseen_neighborhoods`` says what a building in a
    neighborhood not seen at fit gets: ``"error"`` raises, so a mistyped id
    cannot silently get an effect; ``"zero"`` gives no effect; ``"drawn"``
    gives, per posterior draw, the effect of one seen neighborhood picked at
    random, each equally likely. ``random_state`` seeds those picks; ``None``
    gives fresh picks on each call.
    """

    def __init__(
        self,
        *,
        step: Literal["total", "probability"],
        unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
        random_state: int | None = None,
    ) -> None:
        # Stored verbatim: set_params assigns attributes without re-entering here.
        self.step = step
        self.unseen_neighborhoods = unseen_neighborhoods
        self.random_state = random_state

    def fit(self, neighborhood_ids: ArrayLike) -> Self:
        """Learn the J neighborhoods seen, ``neighborhood_ids_``, in order of first appearance."""
        # A misspelled step would otherwise become part of the parameters' names.
        if self.step not in ("total", "probability"):
            raise ValueError(f"unknown step: {self.step!r}")
        # Checked here too: otherwise a misspelled rule shows only at the first
        # unseen neighborhood, possibly long after the fit.
        if self.unseen_neighborhoods not in ("error", "zero", "drawn"):
            raise ValueError(
                f"unknown unseen_neighborhoods rule: {self.unseen_neighborhoods!r}"
            )
        # The ids seen, (J,)
        self.neighborhood_ids_ = pd.Index(pd.unique(np.asarray(neighborhood_ids)))
        return self

    def get_neighborhood_indices(self, neighborhood_ids: ArrayLike) -> np.ndarray:
        """Each building's neighborhood index j[b], (n,): 0 … J - 1, or -1 if not seen at fit."""
        check_is_fitted(self)
        return self.neighborhood_ids_.get_indexer(np.asarray(neighborhood_ids))

    def pyro_effects(
        self, neighborhood_indices: torch.Tensor, *, effect_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Inside the step's Pyro function: each building's neighborhood effect.

        Samples σ and z and returns ``u`` at each building's neighborhood,
        (n,) or (n, K - 1); the step's model adds it. ``effect_shape`` is one
        neighborhood's effect: ``()`` for the total, ``(K - 1,)`` for the
        probability step. ``neighborhood_indices``, (n,), are the training
        buildings', so never -1: torch would read -1 as the last neighborhood.
        Call it outside the buildings' plate: the effects are shared by
        buildings.
        """
        # 0 for the total: a single number. 1 for the probability step: one
        # vector over the cohorts, like the coefficients.
        n_event_dimensions = len(effect_shape)
        scale = pyro.sample(  # σ: () or (K - 1,)
            f"{self.step}_neighborhood_scale",
            dist.HalfNormal(
                torch.full(effect_shape, NEIGHBORHOOD_SCALE_PRIOR_WIDTH)
            ).to_event(n_event_dimensions),
        )
        # The neighborhoods' effects are separate, independent given σ: a plate.
        with pyro.plate(f"{self.step}_neighborhoods", len(self.neighborhood_ids_)):
            standardized_effects = pyro.sample(  # z: (J,) or (J, K - 1)
                f"{self.step}_neighborhood_standardized_effects",
                dist.Normal(torch.zeros(effect_shape), 1.0).to_event(
                    n_event_dimensions
                ),
            )
        neighborhood_effects = scale * standardized_effects  # u: (J,) or (J, K - 1)
        # Each building's neighborhood effect: (n,) or (n, K - 1).
        return neighborhood_effects[neighborhood_indices]

    def predict_draws(
        self, parameter_draws: dict[str, np.ndarray], neighborhood_ids: ArrayLike
    ) -> np.ndarray:
        """Each building's effect per draw, draws first: (D, n) or (D, n, K - 1)."""
        check_is_fitted(self)
        neighborhood_ids = np.asarray(neighborhood_ids)  # (n,)
        # σ: (D,) or (D, K - 1)
        scales = parameter_draws[f"{self.step}_neighborhood_scale"]
        # z: (D, J) or (D, J, K - 1)
        standardized_effects = parameter_draws[
            f"{self.step}_neighborhood_standardized_effects"
        ]
        # u per draw and neighborhood: (D, J) or (D, J, K - 1)
        neighborhood_effects = scales[:, None] * standardized_effects
        neighborhood_indices = self.get_neighborhood_indices(neighborhood_ids)  # (n,)
        # A copy, (D, n) or (D, n, K - 1). A building in an unseen neighborhood
        # has index -1 and takes the last neighborhood's effect here; every
        # rule below replaces it.
        neighborhood_effects_per_building = neighborhood_effects[
            :, neighborhood_indices
        ]
        is_in_unseen_neighborhood = neighborhood_indices == -1  # (n,)
        if not is_in_unseen_neighborhood.any():
            return neighborhood_effects_per_building
        # unseen_neighborhood_ids: the distinct unseen ids, (U,);
        # unseen_neighborhood_codes: each such building's position among them,
        # (n_unseen,). A missing id is one neighborhood of its own, as at fit.
        unseen_neighborhood_codes, unseen_neighborhood_ids = pd.factorize(
            neighborhood_ids[is_in_unseen_neighborhood], use_na_sentinel=False
        )
        if self.unseen_neighborhoods == "error":
            raise ValueError(
                f"neighborhoods not seen at fit: {unseen_neighborhood_ids.tolist()}"
            )
        elif self.unseen_neighborhoods == "zero":
            neighborhood_effects_per_building[:, is_in_unseen_neighborhood] = 0.0
        elif self.unseen_neighborhoods == "drawn":
            n_draws = len(neighborhood_effects)
            for unseen_neighborhood_code, unseen_neighborhood_id in enumerate(
                unseen_neighborhood_ids
            ):
                # Each unseen neighborhood has its own random stream, keyed by
                # its id, so a building's effect does not depend on the
                # buildings predicted with it (numpy's spawn() keys streams the
                # same way). crc32, not hash(): Python's hash of a string
                # changes from one process to the next. The id is read as
                # text: 7 and 7.0 are different keys, 7 and "7" the same, and
                # a missing id shares the key of an id named "nan".
                seed = np.random.SeedSequence(
                    self.random_state,
                    spawn_key=(zlib.crc32(str(unseen_neighborhood_id).encode()),),
                )
                rng = np.random.default_rng(seed)
                # Per draw, the seen neighborhood that lends its effect: (D,)
                donor_neighborhood_indices = rng.integers(
                    len(self.neighborhood_ids_), size=n_draws
                )
                # In draw d, the donor's effect in that draw: (D,) or (D, K - 1)
                donor_effects = neighborhood_effects[
                    np.arange(n_draws), donor_neighborhood_indices
                ]
                # This neighborhood's buildings, as positions among all n: (m,)
                building_indices = np.flatnonzero(is_in_unseen_neighborhood)[
                    unseen_neighborhood_codes == unseen_neighborhood_code
                ]
                # One donor per draw, shared by the neighborhood's m buildings:
                # (D, 1) or (D, 1, K - 1), repeated over the m buildings.
                donor_effects_for_buildings = donor_effects[:, None]
                # (D, m) or (D, m, K - 1)
                neighborhood_effects_per_building[:, building_indices] = (
                    donor_effects_for_buildings
                )
        else:
            raise ValueError(
                f"unknown unseen_neighborhoods rule: {self.unseen_neighborhoods!r}"
            )
        return neighborhood_effects_per_building
