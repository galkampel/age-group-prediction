"""Model 3's total: how many children a building has, an NB2 count fitted by NUTS.

The equations and the priors are written out in docs/MODEL3_PLAN.md §3.
Neighborhoods are not in the model yet.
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
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from ...feature_engineering import FeatureTransformer
from ..base import BaseAgeGroupModel
from .sampling import NutsSampler

__all__ = ["BayesianTotalModel", "TotalInputs"]

# The priors. The intercept's center is computed from the training rows;
# every other number is fixed here. Priors are part of the model's
# definition, as the likelihood is, not settings.

# β0 ~ N(log(Σ C_b / Σ A_b), 0.5²): a citywide 0.37–1.9 children per apartment (5%–95%).
INTERCEPT_PRIOR_WIDTH = 0.5
# β ~ N(0, 0.25²): weak; with 10 features the spread between buildings is 0.56 on the log scale.
COEFFICIENT_PRIOR_WIDTH = 0.25
# log(1/δ) ~ N(3, 1.5²): the center is the training value by moments, δ ≈ 0.058 (e^-3 = 0.05) ...
LOG_INVERSE_DISPERSION_PRIOR_CENTER = 3.0
# ... and the width keeps the prior weak: a noise δ of 0.004–0.5.
LOG_INVERSE_DISPERSION_PRIOR_WIDTH = 1.5
# θ ~ N(0, 0.5²): weak, centered on children proportional to apartments (θ = 0).
SIZE_COEFFICIENT_PRIOR_WIDTH = 0.5


@dataclass(frozen=True, kw_only=True)
class TotalInputs:
    """Everything ``pyro_model`` reads, as numpy arrays and plain values.

    No tensor, so a joblib worker unpickles it without loading torch before
    LightGBM.
    """

    X: np.ndarray  # (n_rows, n_features): x_b, the features
    # (n_rows,): log A_b; without an exposure, zeros: every building counts as
    # 1 apartment, so the offset drops out
    log_exposure: np.ndarray
    # The training mean of log A_b, which the size term subtracts; None
    # without the size coefficient, and then the model has no θ
    log_exposure_center: float | None
    # β0's prior center, from the training rows
    intercept_prior_center: float
    totals: np.ndarray  # (n_rows,): C_b, the observed totals


class BayesianTotalModel(BaseAgeGroupModel):
    """An NB2 total: ``log μ_b = log A_b + β0 + x_bᵀβ`` and ``C_b ~ NB2(μ_b, δ)``.

    ``Var(C_b) = μ_b (1 + δ μ_b)``: δ is what a whole building shares beyond
    counting noise. Without an exposure, ``log A_b`` is 0: every building
    counts as 1 apartment, so the offset drops out. ``y`` is a Series,
    the total per row.

    With ``size_coefficient``, ``log μ_b`` gains ``θ (log A_b - mean log A)``,
    the mean over the training rows: the size's full coefficient is ``1 + θ``,
    and θ = 0 is children proportional to apartments.
    """

    def __init__(
        self,
        *,
        sampler: NutsSampler,
        feature_transformer: FeatureTransformer | None = None,
        use_exposure: bool = False,
        size_coefficient: bool = False,
    ) -> None:
        # Stored verbatim: set_params assigns attributes without re-entering here.
        self.sampler = sampler
        self.feature_transformer = feature_transformer
        self.use_exposure = use_exposure
        self.size_coefficient = size_coefficient

    @staticmethod
    def pyro_model(inputs: TotalInputs) -> None:
        """The priors and the NB2 likelihood, observed on ``inputs.totals``."""
        X = torch.as_tensor(inputs.X)
        log_exposure = torch.as_tensor(inputs.log_exposure)
        totals = torch.as_tensor(inputs.totals)

        intercept = pyro.sample(
            "total_intercept",
            dist.Normal(inputs.intercept_prior_center, INTERCEPT_PRIOR_WIDTH),
        )
        coefficients = pyro.sample(
            "total_coefficients",
            # One vector parameter: an event, not a plate.
            dist.Normal(torch.zeros(X.shape[1]), COEFFICIENT_PRIOR_WIDTH).to_event(1),
        )
        log_inverse_dispersion = pyro.sample(
            "total_log_inverse_dispersion",
            dist.Normal(
                LOG_INVERSE_DISPERSION_PRIOR_CENTER, LOG_INVERSE_DISPERSION_PRIOR_WIDTH
            ),
        )
        log_mean = log_exposure + intercept + X @ coefficients
        if inputs.log_exposure_center is not None:
            size_coefficient = pyro.sample(
                "total_size_coefficient", dist.Normal(0.0, SIZE_COEFFICIENT_PRIOR_WIDTH)
            )
            # Centered, so β0 stays the rate at a building of average size.
            log_mean = log_mean + size_coefficient * (
                log_exposure - inputs.log_exposure_center
            )
        # torch's NB with r = 1/δ "failures" and success log-odds log μ - log r
        # has mean μ and variance μ (1 + μ / r) = μ (1 + δ μ).
        # The buildings are independent given the parameters: a plate.
        with pyro.plate("total_buildings", len(totals)):
            pyro.sample(
                "total",
                dist.NegativeBinomial(
                    total_count=torch.exp(log_inverse_dispersion),
                    logits=log_mean - log_inverse_dispersion,
                ),
                obs=totals,
            )

    def fit(
        self, X: pd.DataFrame, y: pd.Series, exposure: ArrayLike | None = None
    ) -> Self:
        """Sample β0, β, δ and, with the size coefficient, θ given the rows of ``X`` and their totals ``y``; ``exposure`` is raw, not its log."""
        # θ scales the log of the apartments, which only the exposure gives;
        # without it θ would multiply zeros silently.
        if self.size_coefficient and not self.use_exposure:
            raise ValueError(
                "the size coefficient needs the exposure (use_exposure=True)"
            )
        # Rows are paired by position. A one-row X would broadcast its mean to
        # every total silently; Pyro's plate catches the other mismatches.
        check_consistent_length(X, y)
        exposure_values = self._check_exposure(X, exposure, expected=self.use_exposure)
        if exposure_values is None:
            # Every building counts as 1 apartment: the offset is 0.
            exposure_values = np.ones(len(X))
        # Fresh float64 copies, here and for X below: torch.as_tensor warns on
        # the read-only arrays pandas 3 gives, and an integer or boolean column
        # cannot break the matrix product.
        totals = np.array(y, dtype=float)
        # A column (n, 1), e.g. a one-column DataFrame, would broadcast against
        # the (n,) means into n × n terms and fit silently.
        if totals.ndim != 1:
            raise ValueError(f"y must be one-dimensional, got shape {totals.shape}")
        feature_transformer, X = self._fit_features(X, y)
        log_exposure = np.log(exposure_values)
        log_exposure_center = (
            float(log_exposure.mean()) if self.size_coefficient else None
        )
        inputs = TotalInputs(
            X=np.array(X, dtype=float),
            log_exposure=log_exposure,
            log_exposure_center=log_exposure_center,
            # β0's center: the log of the rows' children per apartment.
            intercept_prior_center=float(np.log(totals.sum() / exposure_values.sum())),
            totals=totals,
        )
        parameter_draws, diagnostics = self.sampler.sample(self.pyro_model, inputs)
        # Set together, only once the sampling succeeded.
        self.parameter_draws_ = parameter_draws
        self.diagnostics_ = diagnostics
        self.feature_transformer_ = feature_transformer
        # The coefficients' names, in their order; predict selects X's columns by them.
        self.feature_names_: list[str] = list(X.columns)
        # predict follows how the model was fitted, not the current setting,
        # which set_params may change later (as CountModel).
        self.use_exposure_ = self.use_exposure
        # predict centers new rows on it, as for the training rows.
        self.log_exposure_center_ = log_exposure_center
        return self

    def predict(self, X: pd.DataFrame, exposure: ArrayLike | None = None) -> np.ndarray:
        """E[μ_b] for each row of ``X``: the expected total averaged over the draws."""
        check_is_fitted(self)
        exposure_values = self._check_exposure(X, exposure, expected=self.use_exposure_)
        if exposure_values is None:
            exposure_values = np.ones(len(X))
        # By name, in the fitted order: the coefficients are matched by position.
        X = self._transform_features(X)[self.feature_names_]
        # (n_draws,) and (n_draws, n_features)
        intercepts = self.parameter_draws_["total_intercept"]
        coefficients = self.parameter_draws_["total_coefficients"]
        log_exposure = np.log(exposure_values)
        # log μ per draw and row, (n_draws, n_rows), as in pyro_model.
        log_mean = (
            log_exposure
            + intercepts[:, None]
            + coefficients @ X.to_numpy(dtype=float).T
        )
        # As fitted, not as currently set. Centered on the training mean, not
        # the new rows' own: a row's prediction must not depend on the rows
        # predicted with it.
        if self.log_exposure_center_ is not None:
            size_coefficients = self.parameter_draws_["total_size_coefficient"]
            log_mean += size_coefficients[:, None] * (
                log_exposure - self.log_exposure_center_
            )
        # The mean of μ over the draws, not μ at the mean draw.
        return np.exp(log_mean).mean(axis=0)  # (n_rows,)
