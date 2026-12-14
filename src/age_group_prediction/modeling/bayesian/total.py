"""Model 3's total: how many children a building has, an NB2 count fitted by NUTS.

The equations are docs/MODEL3_PLAN.md §3, the design §8.4. Neighborhoods are
not in the model yet (C7), nor the size coefficient (C5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyro
import pyro.distributions as dist
import torch

from ...feature_engineering import FeatureTransformer
from ..base import BaseAgeGroupModel
from .sampling import NutsSampler

__all__ = ["BayesianTotalModel", "TotalInputs"]

# The priors, §3's table (M16, M43). The intercept's center is computed from
# the training rows; every other number is fixed here. Priors are part of the
# model's definition, not settings (M43, M44); D4 decides how the sensitivity
# refit widens them.

# β0 ~ N(log(Σ C_b / Σ A_b), 0.5²): a citywide 0.37–1.9 children per apartment (5%–95%).
INTERCEPT_PRIOR_WIDTH = 0.5
# β ~ N(0, 0.25²): weak; with 10 features the spread between buildings is 0.56 on the log scale.
COEFFICIENT_PRIOR_WIDTH = 0.25
# log(1/δ) ~ N(3, 1.5²): the center is the training value by moments, δ ≈ 0.058 (e^-3 = 0.05) ...
LOG_INVERSE_DISPERSION_PRIOR_CENTER = 3.0
# ... and the width keeps the prior weak: a noise δ of 0.004–0.5.
LOG_INVERSE_DISPERSION_PRIOR_WIDTH = 1.5


@dataclass(frozen=True, kw_only=True)
class TotalInputs:
    """Everything ``pyro_model`` reads, as numpy arrays and plain values.

    No tensor, so a joblib worker unpickles it without loading torch before
    LightGBM (§8.2).
    """

    features: np.ndarray  # (n_rows, n_features): x_b
    # (n_rows,): log A_b; without an exposure, zeros: every building counts as
    # 1 apartment, so the offset drops out (M38)
    log_exposure: np.ndarray
    # β0's prior center, from the training rows (M16, M38)
    intercept_prior_center: float
    totals: np.ndarray  # (n_rows,): C_b, the observed totals


class BayesianTotalModel(BaseAgeGroupModel):
    """§3's NB2 total: ``log μ_b = log A_b + β0 + x_bᵀβ`` and ``C_b ~ NB2(μ_b, δ)``.

    ``Var(C_b) = μ_b (1 + δ μ_b)``: δ is what a whole building shares beyond
    counting noise. Without an exposure, ``log A_b`` is 0: every building
    counts as 1 apartment, so the offset drops out (M38).

    ``fit`` and ``predict`` come in C3; until then the class is abstract.
    """

    def __init__(
        self,
        *,
        sampler: NutsSampler,
        feature_transformer: FeatureTransformer | None = None,
        use_exposure: bool = False,
    ) -> None:
        # Stored verbatim: set_params assigns attributes without re-entering here.
        self.sampler = sampler
        self.feature_transformer = feature_transformer
        self.use_exposure = use_exposure

    @staticmethod
    def pyro_model(inputs: TotalInputs) -> None:
        """The priors and the NB2 likelihood, observed on ``inputs.totals``."""
        features = torch.as_tensor(inputs.features)
        log_exposure = torch.as_tensor(inputs.log_exposure)
        totals = torch.as_tensor(inputs.totals)

        intercept = pyro.sample(
            "total_intercept",
            dist.Normal(inputs.intercept_prior_center, INTERCEPT_PRIOR_WIDTH),
        )
        coefficients = pyro.sample(
            "total_coefficients",
            # One vector parameter: an event, not a plate (§8.9).
            dist.Normal(
                torch.zeros(features.shape[1]), COEFFICIENT_PRIOR_WIDTH
            ).to_event(1),
        )
        log_inverse_dispersion = pyro.sample(
            "total_log_inverse_dispersion",
            dist.Normal(
                LOG_INVERSE_DISPERSION_PRIOR_CENTER, LOG_INVERSE_DISPERSION_PRIOR_WIDTH
            ),
        )
        log_mean = log_exposure + intercept + features @ coefficients
        # torch's NB with r = 1/δ "failures" and success log-odds log μ - log r
        # has mean μ and variance μ (1 + μ / r) = μ (1 + δ μ).
        # The buildings are independent given the parameters: a plate (M50, §8.9).
        with pyro.plate("total_buildings", len(totals)):
            pyro.sample(
                "total",
                dist.NegativeBinomial(
                    total_count=torch.exp(log_inverse_dispersion),
                    logits=log_mean - log_inverse_dispersion,
                ),
                obs=totals,
            )
