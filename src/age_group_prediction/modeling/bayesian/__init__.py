"""The Bayesian total-times-probability model's parts in Pyro and PyTorch (design: docs/MODEL3_PLAN.md §9).

The total and the probability step are Pyro models (``PyroModule``), trained
apart. The neighborhood effect is a Pyro sub-module a step may hold.
``BayesianTotalTimesProbabilityModel`` holds both steps: its
``create_step_inputs`` and ``create_log_exposure`` make their tensors from X,
and its ``sample_draws`` chains their draws into count draws.

LightGBM is imported first, before any module here imports torch. On macOS a
process that loads torch before LightGBM crashes in a later LightGBM fit. Python runs this file before any module of the subpackage, so the
one line covers every module, and every joblib worker that unpickles one of
its functions.

Torch is then set once for the whole process to one thread and float64:
- One thread: LightGBM, sklearn and torch each load their own OpenMP, and with
  LightGBM loaded first any torch operation on several threads crashes the
  process, or hangs it after a multithreaded LightGBM fit.
- float64 and one thread make the same seed give the same draws to the bit.
Only the seed is set per fit, where the training is.
"""

import lightgbm  # noqa: F401  # must come before torch: see the docstring
import torch

from .model import BayesianTotalTimesProbabilityModel, TotalTimesProbabilityDraws
from .neighborhood_effect import NeighborhoodEffect
from .probability import (
    BayesianCohortProbabilityModel,
    ProbabilityPriors,
    compute_cohort_intercept_centers,
)
from .total import (
    BayesianTotalModel,
    TotalPriors,
    compute_log_exposure_center,
    compute_total_intercept_center,
)

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

__all__ = [
    "BayesianCohortProbabilityModel",
    "BayesianTotalModel",
    "BayesianTotalTimesProbabilityModel",
    "NeighborhoodEffect",
    "ProbabilityPriors",
    "TotalPriors",
    "TotalTimesProbabilityDraws",
    "compute_cohort_intercept_centers",
    "compute_log_exposure_center",
    "compute_total_intercept_center",
]
