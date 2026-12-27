"""The distributions the Bayesian models need beyond Pyro's own."""

from __future__ import annotations

import pyro.distributions as dist
import torch

__all__ = ["DirichletMultinomial"]


class DirichletMultinomial(dist.DirichletMultinomial):
    """Pyro's Dirichlet-multinomial, able to draw when each row has its own total.

    Why Pyro's own class cannot serve the composite's ``forward``: the same
    ``pyro.sample`` statement trains and predicts. In training the counts are
    observed, so Pyro calls only ``log_prob``, which takes a total per row. At
    prediction nothing is observed, so Pyro calls ``sample``, and there
    Pyro 1.9.1 raises unless every row has the same total ("Inhomogeneous
    total count not supported by `sample`"): torch's multinomial takes one
    total for all rows. Buildings have different totals, 12 and 40 children.

    Only ``sample`` is replaced; the distribution is the same. ``sample`` goes
    cohort by cohort: a cohort against all the later ones together is a
    beta-binomial of the children left, and the last cohort gets the rest.
    """

    def sample(
        self, sample_shape: torch.Size | list[int] | tuple[int, ...] = ()
    ) -> torch.Tensor:
        """Counts, (*sample_shape, ..., n_rows, n_cohorts), each row summing to its total."""
        shape = self._extended_shape(sample_shape)
        concentration = self.concentration.expand(shape)
        children_left = self.total_count.expand(shape[:-1])  # (..., n_rows)
        cohort_counts = []
        for k in range(shape[-1] - 1):
            cohort_count = dist.BetaBinomial(
                concentration[..., k],
                concentration[..., k + 1 :].sum(-1),
                children_left,
            ).sample()
            cohort_counts.append(cohort_count)
            children_left = children_left - cohort_count
        return torch.stack([*cohort_counts, children_left], dim=-1)
