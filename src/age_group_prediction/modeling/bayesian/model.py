"""The Bayesian total-times-probability model: the total's NB2 draws split into cohorts by the probability step's Dirichlet-multinomial.

The equations are written out in docs/MODEL3_PLAN.md §3. The class has no
training (M63): it makes each step's tensors from X and chains the two steps'
draws into count draws.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyro.distributions as dist
import torch
from numpy.typing import ArrayLike
from pyro.infer import Predictive

from ...feature_engineering import FeatureTransformer
from ...preprocessing import ExposureTransformer
from .probability import BayesianCohortProbabilityModel
from .total import BayesianTotalModel

__all__ = ["BayesianTotalTimesProbabilityModel", "TotalTimesProbabilityDraws"]


class TotalTimesProbabilityDraws(NamedTuple):
    """The draws of one ``sample_draws`` call, all made under its seed.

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
    transformers fitted; the prior centers by ``intercept_center`` and
    ``intercept_centers`` (θ's: ``float(np.log(X["n_apartments"]).mean())``);
    the neighborhood effects and the two steps; then this class.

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

    @staticmethod
    def intercept_center(totals: ArrayLike, exposure: ArrayLike | None = None) -> float:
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

    @staticmethod
    def intercept_centers(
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

    def create_step_inputs(
        self, step: Literal["total", "probability"], X: pd.DataFrame
    ) -> dict[str, torch.Tensor]:
        """One step's ``forward`` arguments from X: ``X`` and, with a neighborhood effect, ``neighborhood_indices``.

        The caller adds the rest: the total's
        ``log_exposure=self.create_log_exposure(X)`` and, in training, the step's
        targets and ``n_buildings`` (see the step's ``forward``).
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
        # (n_rows, n_features)
        features = transformer.transform(X).to_numpy(dtype=float)
        # One column would spread over every coefficient silently (M101).
        if features.shape[1] != model.n_features:
            raise ValueError(
                f"the {step} feature transformer gives {features.shape[1]} columns, "
                f"but the {step} step has {model.n_features} coefficients"
            )
        inputs = {"X": torch.tensor(features)}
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
        self, X: pd.DataFrame, *, n_draws: int = 1_000, random_state: int
    ) -> TotalTimesProbabilityDraws:
        """Count draws per building and cohort, with both steps' draws they were made from.

        The steps' parameters are drawn from their priors. Each draw's counts
        sum to that draw's total and split it by that draw's shares.
        ``random_state`` seeds torch (the steps' draws, the Dirichlet) and
        numpy (the multinomial); the caller's random states are left as they
        were, and the same seed gives the same draws.
        """
        total_inputs = self.create_step_inputs("total", X)
        probability_inputs = self.create_step_inputs("probability", X)
        log_exposure = self.create_log_exposure(X)  # (n_rows,)
        # fork_rng puts the caller's torch state back on exit (M86).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(random_state)
            total_draws = Predictive(self.total_model, num_samples=n_draws)(
                **total_inputs, log_exposure=log_exposure
            )
            probability_draws = Predictive(self.probability_model, num_samples=n_draws)(
                **probability_inputs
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
        cohort_counts = np.random.default_rng(random_state).multinomial(
            totals, drawn_shares.numpy()
        )
        return TotalTimesProbabilityDraws(cohort_counts, total_draws, probability_draws)
