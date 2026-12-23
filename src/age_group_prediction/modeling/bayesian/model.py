"""The Bayesian total-times-probability model: the total's NB2 draws split into cohorts by the probability step's Dirichlet-multinomial.

The equations are written out in docs/MODEL3_PLAN.md §3. The class has no
training (M63): it makes each step's tensors from X (and y, for a fit) and
chains the two steps' draws into count draws.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyro.distributions as dist
import torch
from pyro.infer import Predictive
from pyro.nn import PyroModule

from ...feature_engineering import FeatureTransformer
from ...preprocessing import ExposureTransformer
from .probability import BayesianCohortProbabilityModel
from .total import BayesianTotalModel

__all__ = [
    "BayesianTotalTimesProbabilityModel",
    "TotalTimesProbabilityDraws",
    "draw_in_batches",
]

# Predictive keeps the full record of every draw until its call ends. With
# full-covariance guides 1,000 draws of 305 rows added 1.7 GB in one call and
# 0.6 GB in batches of 200 (V11b); 10,000 in one call would take about 17 GB.
DRAWS_PER_BATCH = 200


def draw_in_batches(
    model: PyroModule,
    guide: PyroModule | None,
    inputs: Mapping[str, torch.Tensor],
    n_draws: int,
) -> dict[str, torch.Tensor]:
    """``Predictive``'s draws by variable name, (n_draws, ...), made ``DRAWS_PER_BATCH`` at a time.

    From the priors when ``guide`` is None. The random numbers are torch's
    global ones, so the caller sets the seed, once for all the batches.
    """
    batches = [
        Predictive(
            model, guide=guide, num_samples=min(DRAWS_PER_BATCH, n_draws - start)
        )(**inputs)
        for start in range(0, n_draws, DRAWS_PER_BATCH)
    ]
    return {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]}


class TotalTimesProbabilityDraws(NamedTuple):
    """The draws of one ``sample_draws`` call, all made from its ``rng``.

    The two dicts are each step's ``Predictive`` output, Pyro's draws by site
    name. Parameter sites keep Pyro's size-1 dimension: the total's
    ``intercept``, for example, is (n_draws, 1) and its ``coefficients``
    (n_draws, 1, n_features). Under the unseen
    rule "drawn" with unseen rows, they also hold ``unseen_neighborhood_donors``.
    """

    cohort_counts: np.ndarray  # (n_draws, n_rows, n_cohorts), in y's columns' order
    total_draws: dict[str, torch.Tensor]  # the total's parameters and "total"
    probability_draws: dict[str, torch.Tensor]  # the probability step's and "shares"


class BayesianTotalTimesProbabilityModel:
    """Each building's children drawn from the total, then split into cohorts.

    A count draw is two steps (M47): the total draws the building's children,
    ``C_b ~ NB2(μ_b, δ)``; the probability step's shares ``p_b`` and ξ split
    them, ``(C_b,k)_k | C_b ~ DM(C_b, ξ p_b)``.

    The caller builds the parts from the training rows: the two feature
    transformers fitted; the prior centers by ``compute_total_intercept_center``,
    ``compute_log_exposure_center`` and ``compute_cohort_intercept_centers``;
    the two steps by their constructors, each with its neighborhood effect or
    None; then this class. Each step's guide, which the caller builds,
    is trained by ``fit_svi`` on ``create_step_inputs(step, X, y)``, and
    ``sample_draws`` takes the two guides.

    ``exposure_column`` names X's apartments column, the total's offset
    ``log A_b`` (unlike ``CountModel``'s ``exposure=`` argument); None means
    no exposure, every building as 1 apartment. Whether the same column is
    also a feature is the total's feature transformer's choice.
    ``neighborhood_column`` names X's neighborhood id column, read only when a
    step has a neighborhood effect and never a feature (M14).
    """

    def __init__(
        self,
        *,
        total_model: BayesianTotalModel,
        probability_model: BayesianCohortProbabilityModel,
        total_feature_transformer: FeatureTransformer,
        probability_feature_transformer: FeatureTransformer,
        exposure_column: str | None = "n_apartments",
        neighborhood_column: str = "neighborhood_id",
    ) -> None:
        # θ multiplies log A_b: without an exposure it multiplies a constant
        # and trades off with β0 silently (M38, M95).
        if total_model.log_exposure_center is not None and exposure_column is None:
            raise ValueError(
                "the total's size coefficient θ (log_exposure_center) needs "
                "an exposure_column"
            )
        self.total_model = total_model
        self.probability_model = probability_model
        self.total_feature_transformer = total_feature_transformer
        self.probability_feature_transformer = probability_feature_transformer
        self.exposure_column = exposure_column
        self.neighborhood_column = neighborhood_column

    def create_step_inputs(
        self,
        step: Literal["total", "probability"],
        X: pd.DataFrame,
        y: pd.DataFrame | None = None,
    ) -> dict[str, torch.Tensor]:
        """One step's ``forward`` arguments from X and, for a fit, y: all but ``n_buildings``.

        The total: ``X``, ``log_exposure`` and, given y, ``totals`` (y's row
        sums). The probability step: ``X`` and, given y, ``cohort_counts``
        (y's columns). Each, with a neighborhood effect, ``neighborhood_indices``.
        y is (n_rows, n_cohorts), the counts in its columns' order; its index
        must equal X's, so the targets are the same rows in the same order.
        """
        model: BayesianTotalModel | BayesianCohortProbabilityModel
        if step == "total":
            model = self.total_model
            transformer = self.total_feature_transformer
        elif step == "probability":
            model = self.probability_model
            transformer = self.probability_feature_transformer
        else:
            raise ValueError(f"step must be 'total' or 'probability'; got {step!r}")
        # A y of the right length in another order would train silently.
        if y is not None and not y.index.equals(X.index):
            raise ValueError(
                "y's index must equal X's: the same rows in the same order"
            )
        # (n_rows, n_features)
        features = transformer.transform(X).to_numpy(dtype=float)
        # One column would spread over every coefficient silently (M101).
        if features.shape[1] != model.n_features:
            raise ValueError(
                f"the {step} feature transformer gives {features.shape[1]} columns, "
                f"but the {step} step has {model.n_features} coefficients"
            )
        inputs = {"X": torch.tensor(features)}
        if step == "total":
            inputs["log_exposure"] = self.create_log_exposure(X)  # (n_rows,)
            if y is not None:
                # C_b, (n_rows,)
                inputs["totals"] = torch.tensor(y.sum(axis=1).to_numpy(dtype=float))
        elif y is not None:
            # (n_rows, n_cohorts)
            inputs["cohort_counts"] = torch.tensor(y.to_numpy(dtype=float))
        # The id column, never a feature (M14), turned into indices by the
        # step's own effect (M100).
        if model.neighborhood_effect is not None:
            inputs["neighborhood_indices"] = torch.tensor(  # (n_rows,)
                model.neighborhood_effect.create_neighborhood_indices(
                    X[self.neighborhood_column]
                )
            )
        return inputs

    def create_log_exposure(self, X: pd.DataFrame) -> torch.Tensor:
        """log A_b, (n_rows,); zeros without an exposure column, every building as 1 apartment."""
        if self.exposure_column is None:
            return torch.zeros(len(X))
        # A_b, one value per row; a 0 or NaN raises.
        exposure = ExposureTransformer(self.exposure_column).transform(X)
        return torch.tensor(np.log(exposure.to_numpy()))

    def sample_draws(
        self,
        X: pd.DataFrame,
        *,
        total_guide: PyroModule | None = None,
        probability_guide: PyroModule | None = None,
        n_draws: int = 1_000,
        rng: int | np.random.Generator | None = None,
    ) -> TotalTimesProbabilityDraws:
        """Count draws per building and cohort, with both steps' draws they were made from.

        Each step's parameters are drawn from its trained guide
        (``fit_svi(...).guide``), or from its priors when the guide is None.
        Each draw's counts sum to that draw's total and split it by that
        draw's shares. ``rng`` decides the random numbers, as in ``fit_svi``: a
        number repeats the draws, None gives new ones each time.
        """
        total_inputs = self.create_step_inputs("total", X)
        probability_inputs = self.create_step_inputs("probability", X)
        rng = np.random.default_rng(rng)
        # Pyro draws only from torch's global state, so it is seeded here from
        # rng; fork_rng puts the caller's state back on exit (M86).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(rng.integers(2**63)))
            total_draws = draw_in_batches(
                self.total_model, total_guide, total_inputs, n_draws
            )
            probability_draws = draw_in_batches(
                self.probability_model, probability_guide, probability_inputs, n_draws
            )
            # ξ: (n_draws, 1), then (n_draws, 1, 1) to meet each draw's shares.
            concentration = probability_draws["log_concentration"].exp()[..., None]
            # Each building's own shares in this draw, Dirichlet(ξ p_b), as
            # Pyro's DirichletMultinomial samples. ξ p_b and the drawn shares:
            # both (n_draws, n_rows, n_cohorts).
            drawn_shares = dist.Dirichlet(
                concentration * probability_draws["shares"]
            ).sample()
        totals = total_draws["total"].numpy().astype(np.int64)  # C_b: (n_draws, n_rows)
        # Each draw's total split by them: numpy's multinomial takes a total
        # per row, which torch's and Pyro's cannot (M98). The shares are
        # float64 (torch's default, set at import, M49), as numpy needs.
        # Counts: (n_draws, n_rows, n_cohorts).
        cohort_counts = rng.multinomial(totals, drawn_shares.numpy())
        return TotalTimesProbabilityDraws(cohort_counts, total_draws, probability_draws)
