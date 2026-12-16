"""Model 3's probability step: how a building's children divide into cohorts, a Dirichlet-multinomial fitted by NUTS.

The equations and the priors are written out in docs/MODEL3_PLAN.md §3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from numpy.typing import ArrayLike
from scipy.special import softmax
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from ...feature_engineering import FeatureTransformer
from ..base import BaseAgeGroupModel
from .sampling import NutsSampler

__all__ = ["BayesianCohortProbabilityModel", "ProbabilityInputs"]

# The priors. The intercepts' centers are computed from the training rows;
# every other number is fixed here. They are the probability step's own: the
# total's priors are other parameters, even where a number is the same.

# γ0_k ~ N(log(n_k / n_reference), 0.5²): with elementary the reference, a
# kindergarten share of 0.14–0.46 (5%–95%) around the training rows' 27.3%.
INTERCEPT_PRIOR_WIDTH = 0.5
# γ_k ~ N(0, 0.25²): weak; with 13 features the prior's spread of the logits
# between buildings is 0.77 on the log scale, against about 0.65 observed.
COEFFICIENT_PRIOR_WIDTH = 0.25
# log ξ ~ N(3, 1.5²): weak; no training measurement to center it on ...
LOG_CONCENTRATION_PRIOR_CENTER = 3.0
# ... and a ξ of about 1.7–240 (5%–95%), from shares that vary freely to a plain multinomial.
LOG_CONCENTRATION_PRIOR_WIDTH = 1.5


@dataclass(frozen=True, kw_only=True)
class ProbabilityInputs:
    """Everything ``pyro_model`` reads: numpy arrays only.

    No tensor, so a joblib worker unpickles it without loading torch before
    LightGBM.
    """

    X: np.ndarray  # (n_rows, n_features): w_b, the features
    # (n_cohorts - 1,): γ0's prior centers, log(n_k / n_reference) from the
    # training rows, one per free cohort
    intercept_prior_centers: np.ndarray
    # (n_rows, n_cohorts): C_b,k, the observed counts, the free cohorts first
    # and the reference cohort last
    counts: np.ndarray


class BayesianCohortProbabilityModel(BaseAgeGroupModel):
    """A Dirichlet-multinomial split of each building's children into cohorts.

    Each cohort k other than the reference has a logit
    ``G_b,k = γ0_k + w_bᵀγ_k``, its log-odds against the reference,
    ``log(p_b,k / p_b,ref)``; the reference cohort's logit is 0, since only
    differences between logits matter. The expected shares are their softmax,
    ``p_b,k = exp(G_b,k) / Σ_l exp(G_b,l)``, and given the building's total
    ``C_b`` the counts are ``DM(C_b, ξ p_b)``:
    ``Var(C_b,k | C_b) = C_b p_b,k (1 - p_b,k) (C_b + ξ) / (1 + ξ)``. ξ is how
    closely a building follows its expected shares; a large ξ is a plain
    multinomial. ``predict`` returns the expected shares, not counts.

    ``y`` is the cohort counts, one column per cohort, at least two, every
    cohort with a child; its sum per row is the building's total. The
    ``reference_cohort`` names y's column whose logit is 0 (required: it is
    part of the model, and must not depend on the columns' order). An exposure
    is ignored.
    """

    def __init__(
        self,
        *,
        sampler: NutsSampler,
        reference_cohort: str,
        feature_transformer: FeatureTransformer | None = None,
    ) -> None:
        # Stored verbatim: set_params assigns attributes without re-entering here.
        self.sampler = sampler
        self.reference_cohort = reference_cohort
        self.feature_transformer = feature_transformer

    @staticmethod
    def pyro_model(inputs: ProbabilityInputs) -> None:
        """The priors and the Dirichlet-multinomial likelihood, observed on ``inputs.counts``."""
        X = torch.as_tensor(inputs.X)  # (n_rows, n_features)
        counts = torch.as_tensor(inputs.counts)  # (n_rows, n_cohorts)
        n_rows, n_free_cohorts = len(counts), counts.shape[1] - 1

        intercepts = pyro.sample(
            "probability_intercepts",  # (n_cohorts - 1,): γ0_k
            # One vector parameter: to_event(1) makes its one dimension one
            # event, with one log-probability summed over its entries.
            dist.Normal(
                torch.as_tensor(inputs.intercept_prior_centers), INTERCEPT_PRIOR_WIDTH
            ).to_event(1),
        )
        coefficients = pyro.sample(
            "probability_coefficients",  # (n_features, n_cohorts - 1): γ_k, one column each
            # One matrix parameter: to_event(2) makes both its dimensions one
            # event, not independent copies a plate would declare.
            dist.Normal(
                torch.zeros(X.shape[1], n_free_cohorts), COEFFICIENT_PRIOR_WIDTH
            ).to_event(2),
        )
        log_concentration = pyro.sample(
            # (): log ξ, ξ the total of the Dirichlet's concentrations,
            # α_b = ξ p_b (brms calls it the precision φ)
            "probability_log_concentration",
            dist.Normal(LOG_CONCENTRATION_PRIOR_CENTER, LOG_CONCENTRATION_PRIOR_WIDTH),
        )
        # Each free cohort's log-odds against the reference, log(p_k / p_ref),
        # (n_rows, n_cohorts - 1); then the reference's logit 0 appended last,
        # as its column is in the counts, (n_rows, n_cohorts).
        free_logits = intercepts + X @ coefficients
        cohort_logits = torch.cat((free_logits, torch.zeros(n_rows, 1)), dim=-1)
        shares = torch.softmax(cohort_logits, dim=-1)  # (n_rows, n_cohorts): p_b
        # The buildings are independent given the parameters: a plate. One
        # building's counts are one outcome, tied by their sum: the
        # distribution's own event over the cohorts.
        with pyro.plate("probability_buildings", n_rows):
            pyro.sample(
                "cohort_counts",
                dist.DirichletMultinomial(
                    concentration=torch.exp(log_concentration) * shares,
                    # Each row's sum: Pyro reads the total from the counts,
                    # but validates them against total_count, whose default
                    # of 1 would fail.
                    total_count=counts.sum(dim=-1),
                ),
                obs=counts,
            )

    def fit(
        self, X: pd.DataFrame, y: pd.DataFrame, exposure: ArrayLike | None = None
    ) -> Self:
        """Sample γ0, γ and ξ given the rows of ``X`` and their cohort counts ``y``; ``exposure`` is ignored."""
        # Rows are paired by position. A one-row X would broadcast its shares
        # to every building silently.
        check_consistent_length(X, y)
        # Checked before y's columns are read, so a Series raises here too.
        if np.ndim(y) != 2 or y.shape[1] < 2:
            raise ValueError(
                "y needs one column of counts per cohort, at least two; "
                f"got shape {np.shape(y)}"
            )
        cohorts: list[str] = list(y.columns)
        if self.reference_cohort not in cohorts:
            raise ValueError(
                f"reference_cohort {self.reference_cohort!r} is not among "
                f"y's columns {cohorts}"
            )
        # The reference last, here only: pyro_model then appends its logit 0
        # last, as its column is in the counts.
        free_cohorts = [cohort for cohort in cohorts if cohort != self.reference_cohort]
        fit_order = [*free_cohorts, self.reference_cohort]
        # A fresh float64 copy: torch.as_tensor warns on the read-only arrays
        # pandas 3 gives.
        counts = np.array(y[fit_order], dtype=float)  # (n_rows, n_cohorts)
        # (n_cohorts,): n_k, each cohort's children, the reference last
        children_per_cohort = counts.sum(axis=0)
        # A cohort without a child would have a prior center of log 0.
        without_a_child = [
            cohort
            for cohort, n in zip(fit_order, children_per_cohort, strict=True)
            if n == 0
        ]
        if without_a_child:
            raise ValueError(
                f"no child is observed in cohorts {without_a_child}; drop them from y"
            )
        feature_transformer, X = self._fit_features(X, y)
        inputs = ProbabilityInputs(
            X=np.array(X, dtype=float),
            # γ0's centers: each free cohort's children against the reference's.
            intercept_prior_centers=np.log(
                children_per_cohort[:-1] / children_per_cohort[-1]
            ),
            counts=counts,
        )
        parameter_draws, diagnostics = self.sampler.sample(self.pyro_model, inputs)
        # Set together, only once the sampling succeeded.
        self.parameter_draws_ = parameter_draws
        self.diagnostics_ = diagnostics
        self.feature_transformer_ = feature_transformer
        # The coefficients' names, in their order; predict selects X's columns by them.
        self.feature_names_: list[str] = list(X.columns)
        # y's columns, for predict's frame; the draws' cohort axis, in order,
        # as feature_names_ labels the coefficients; and the reference.
        self.cohorts_ = cohorts
        self.free_cohorts_ = free_cohorts
        self.reference_cohort_ = self.reference_cohort
        return self

    def predict(
        self, X: pd.DataFrame, exposure: ArrayLike | None = None
    ) -> pd.DataFrame:
        """E[p_b,k] for each row of ``X``: each cohort's expected share averaged over the draws; ``exposure`` is ignored."""
        check_is_fitted(self)
        # By name, in the fitted order: the coefficients are matched by position.
        features = self._transform_features(X)[self.feature_names_].to_numpy(
            dtype=float
        )
        # (n_draws, n_cohorts - 1) and (n_draws, n_features, n_cohorts - 1)
        intercepts = self.parameter_draws_["probability_intercepts"]
        coefficients = self.parameter_draws_["probability_coefficients"]
        # The free cohorts' logits per draw and row, (n_draws, n_rows, n_cohorts - 1):
        # (n_rows, n_features) @ (n_draws, n_features, n_cohorts - 1) is one
        # matrix product per draw, and each draw's intercepts are added to
        # every row.
        free_logits = features @ coefficients + intercepts[:, None, :]
        # The reference's logit 0 appended last, as in pyro_model, (n_draws, n_rows, n_cohorts).
        reference_logits = np.zeros((*free_logits.shape[:2], 1))
        cohort_logits = np.concatenate((free_logits, reference_logits), axis=-1)
        shares = softmax(cohort_logits, axis=-1)  # p_b per draw, over the cohorts
        # The mean of p over the draws, not p at the mean draw, (n_rows, n_cohorts).
        expected_shares = shares.mean(axis=0)
        # Named in the fitted order, then put in y's order by name.
        return pd.DataFrame(
            expected_shares,
            columns=[*self.free_cohorts_, self.reference_cohort_],
            index=X.index,
        )[self.cohorts_]
