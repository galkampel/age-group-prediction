"""The neighborhood effect, a Pyro sub-module that a step of the Bayesian composite model adds to its linear predictor.

A neighborhood's effect is ``u_j = scale × z_j``, with ``z_j ~ N(0, 1)`` the
neighborhood's standardized effect, at one of two levels:

- hierarchical: the scale is σ_u, the spread between neighborhoods, learned;
- fixed effects: the scale is a set number s (1 by default), not learned.

The total adds one effect per neighborhood; the concentration step adds one per
free cohort, ``v_j,k = scale_k × z_j,k``, each cohort with its own scale at
the hierarchical level.

The equations are written out in docs/MODEL3_PLAN.md §3.

Dimensions: J neighborhoods seen in training, n buildings (rows), U unseen
neighborhoods among the rows, k effects per neighborhood; a leading draw
dimension ``...`` may come first.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Literal

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from pyro.nn import PyroModule

__all__ = ["NeighborhoodEffect"]


class NeighborhoodEffect(PyroModule):
    """An effect per neighborhood, ``u_j = scale × z_j`` with ``z_j ~ N(0, 1)``.

    ``level`` chooses the scale:

    - ``"hierarchical"``: σ_u ~ HalfNormal(``scale_prior_width``), learned
      (the concentration step's σ_v, one per free cohort).
      Writing ``u_j`` as σ_u times a standard normal ``z_j`` is the same model
      as ``u_j ~ N(0, σ_u²)``, so a neighborhood with few buildings is pulled
      toward 0.
    - ``"fixed_effects"``: s = ``fixed_effects_scale``, not learned, so
      ``u_j ~ N(0, s²)`` and there is no σ site. The default 1 is about 8 times
      the spread measured between neighborhoods (0.12), so each neighborhood
      is free in practice. s is a prior width, not tuned by score: choosing
      it by score would choose the shrinkage, which is the hierarchical
      level's job.

    Each level ignores the other's setting: ``scale_prior_width`` at the fixed
    level, ``fixed_effects_scale`` at the hierarchical one.

    ``effects_per_neighborhood`` is k, the effects a neighborhood has, each
    with its own scale at the hierarchical level (σ_u of shape (k,); one s at
    fixed effects): ``forward`` returns a row of k per
    building, (n, k). The total uses 1 and takes its one column; the
    concentration step uses its free cohorts.

    ``training_neighborhood_ids`` are the training rows' neighborhood ids,
    duplicates allowed; the effect keeps them once each, in order of first
    appearance, as ``seen_neighborhood_ids`` (J of them).

    ``handle_unseen_neighborhoods`` says what a building in a neighborhood not
    seen in training gets:

    - ``"error"`` raises, so a mistyped id cannot silently get an effect;
    - ``"zero"`` gives no effect;
    - ``"drawn"`` gives, per draw, the effect of one seen neighborhood picked
      at random, each equally likely, shared by the unseen neighborhood's
      buildings; with k effects, the donor's whole row, so its effects keep
      their correlation. Hierarchical level only: unpooled effects carry their
      estimation noise, so a borrowed one would give an unseen neighborhood
      too wide an interval.

    The caller turns ids into indices with ``create_neighborhood_indices``.
    """

    def __init__(
        self,
        training_neighborhood_ids: Iterable[Hashable],
        level: Literal["hierarchical", "fixed_effects"] = "hierarchical",
        scale_prior_width: float = 0.5,
        fixed_effects_scale: float = 1.0,
        handle_unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
        effects_per_neighborhood: int = 1,
    ) -> None:
        super().__init__()
        # forward reads any level but "hierarchical" as fixed effects, and any
        # rule but "zero" as "drawn": a misspelled setting must raise here.
        if level not in ("hierarchical", "fixed_effects"):
            raise ValueError(
                f"level must be 'hierarchical' or 'fixed_effects'; got {level!r}"
            )
        if handle_unseen_neighborhoods not in ("error", "zero", "drawn"):
            raise ValueError(
                "handle_unseen_neighborhoods must be 'error', 'zero' or 'drawn'; "
                f"got {handle_unseen_neighborhoods!r}"
            )
        if level == "fixed_effects" and handle_unseen_neighborhoods == "drawn":
            raise ValueError(
                "handle_unseen_neighborhoods='drawn' needs the hierarchical level: "
                "fixed effects carry their estimation noise, so an unseen "
                "neighborhood would borrow too wide an effect; use 'error' or 'zero'"
            )
        # (J,): each training neighborhood once, in order of first appearance.
        # pd.Index, not np.asarray: a list's NaN would become the string 'nan'.
        self.seen_neighborhood_ids = pd.Index(training_neighborhood_ids).unique()
        self.level = level
        self.scale_prior_width = scale_prior_width
        self.fixed_effects_scale = fixed_effects_scale
        self.handle_unseen_neighborhoods = handle_unseen_neighborhoods
        # Not checked here: each step checks its effect's count (the total 1,
        # the concentration step its free cohorts).
        self.effects_per_neighborhood = effects_per_neighborhood

    @property
    def n_neighborhoods(self) -> int:
        """J, the neighborhoods seen in training."""
        return len(self.seen_neighborhood_ids)

    def create_neighborhood_indices(
        self, neighborhood_ids: Iterable[Hashable]
    ) -> np.ndarray:
        """Each row's neighborhood index, (n,): 0 … J - 1 if seen, J, J + 1, … if not.

        A seen id gets its position in ``seen_neighborhood_ids``; the unseen
        ids get J, J + 1, … in order of first appearance, one number per
        neighborhood, shared by its rows. All missing ids (None or NaN)
        together are one neighborhood, for ids of one type (strings, numbers).
        """
        row_neighborhood_ids = pd.Index(neighborhood_ids)  # (n,)
        # (n,): 0 … J - 1, or -1 if unseen
        neighborhood_indices = self.seen_neighborhood_ids.get_indexer(
            row_neighborhood_ids
        )
        is_unseen = neighborhood_indices == -1  # (n,)
        # Each unseen row's position among the distinct unseen ids, (n_unseen,):
        # 0 … U - 1. use_na_sentinel=False: a missing id gets a code of its own,
        # where the default -1 would make it J - 1, the last seen neighborhood.
        unseen_codes, _ = pd.factorize(
            row_neighborhood_ids[is_unseen], use_na_sentinel=False
        )
        neighborhood_indices[is_unseen] = self.n_neighborhoods + unseen_codes
        return neighborhood_indices

    def forward(self, neighborhood_indices: torch.Tensor | None) -> torch.Tensor:
        """σ_u (hierarchical only) and z sampled; returns each building's row of effects ``u_j[b]``, (..., n, k).

        ``neighborhood_indices``, (n,), from ``create_neighborhood_indices``:
        0 … J - 1 for a seen neighborhood, J and above for an unseen one. Call
        it outside the buildings' plate: the effects are shared by buildings,
        so on a minibatch their priors count once. None raises: a step whose
        caller left the indices out passes it on.

        Under ``"drawn"`` each unseen neighborhood gets the site
        ``unseen_neighborhood_donors``, the seen neighborhood whose effects it
        takes, (..., U), one for all its k effects. The site exists only for rows
        with an unseen neighborhood, so never in training; the guide does not
        have it, so ``Predictive`` draws a fresh pick per draw.
        """
        if neighborhood_indices is None:
            raise ValueError(
                "the model has a neighborhood effect, so forward needs "
                "neighborhood_indices (NeighborhoodEffect.create_neighborhood_indices)"
            )
        # torch would read -1 as the last neighborhood, silently.
        if (neighborhood_indices < 0).any():
            raise ValueError(
                "neighborhood_indices must be 0 or more: number unseen ids with "
                "NeighborhoodEffect.create_neighborhood_indices"
            )
        is_unseen = neighborhood_indices >= self.n_neighborhoods  # (n,)
        if self.handle_unseen_neighborhoods == "error" and is_unseen.any():
            unseen_rows = is_unseen.nonzero().flatten().tolist()
            raise ValueError(
                f"{len(unseen_rows)} rows are in neighborhoods not seen in training, "
                f"the first: {unseen_rows[:10]}"
            )
        # k: a neighborhood's effects are one event, (k,).
        n_effects = self.effects_per_neighborhood
        scale: torch.Tensor | float  # σ_u, a tensor, or s, a number
        if self.level == "hierarchical":
            scale = pyro.sample(  # σ_u: (..., k), one per effect
                "neighborhood_scale",
                dist.HalfNormal(self.scale_prior_width)
                .expand((n_effects,))
                .to_event(1),
            )
        else:  # "fixed_effects" (the constructor checked the level)
            # s is set, not learned: no σ site.
            scale = self.fixed_effects_scale  # s: a number
        # The neighborhoods' effects are independent given the scale: a plate.
        with pyro.plate("neighborhoods", self.n_neighborhoods):
            standardized_effects = pyro.sample(  # z: (..., J, k)
                "neighborhood_standardized_effects",
                dist.Normal(0.0, 1.0).expand((n_effects,)).to_event(1),
            )
        # u: (..., J, k); σ_u's k scales meet z's last dimension.
        neighborhood_effects = scale * standardized_effects
        n_unseen = int(neighborhood_indices.max()) + 1 - self.n_neighborhoods
        if n_unseen > 0:
            if self.handle_unseen_neighborhoods == "zero":
                # The "..." of u's (..., J, k): () in training and in the
                # sequential Predictive, (D,) when D draws come at once
                # (parallel=True).
                draw_shape = neighborhood_effects.shape[:-2]
                # No effect: zeros, (..., U, k), with u's dtype.
                unseen_effects = neighborhood_effects.new_zeros(
                    (*draw_shape, n_unseen, n_effects)
                )
            else:  # "drawn" (the constructor checked the rule)
                # Per unseen neighborhood, the seen neighborhood whose effects
                # it takes, each equally likely: (..., U), values 0 … J - 1.
                with pyro.plate("unseen_neighborhoods", n_unseen):
                    donor_indices = pyro.sample(
                        "unseen_neighborhood_donors",
                        dist.Categorical(
                            probs=torch.ones(self.n_neighborhoods)
                            / self.n_neighborhoods
                        ),
                    )
                # The donor's whole row of k effects, (..., U, k), each draw
                # its own donors: neighborhood_effects[..., donor_indices, :]
                # would read every draw's donors in every draw.
                unseen_effects = torch.take_along_dim(
                    neighborhood_effects, donor_indices[..., None], dim=-2
                )
            # The table of effects grows to (..., J + U, k): the seen rows,
            # then the unseen ones, so row J + i reads unseen neighborhood
            # i's. With J = 4: "drawn" with donors [3, 0] gives the rows
            # [u0, u1, u2, u3, u3, u0]; "zero" gives [u0, u1, u2, u3, 0, 0].
            neighborhood_effects = torch.cat(
                (neighborhood_effects, unseen_effects), dim=-2
            )
        # Each building's row of its neighborhood's effects: (..., n, k)
        return neighborhood_effects[..., neighborhood_indices, :]
