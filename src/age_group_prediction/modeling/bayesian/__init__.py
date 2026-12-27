"""The Bayesian total-times-probability model's parts in Pyro and PyTorch (design: docs/MODEL3_PLAN.md §9).

The total and the probability step are Pyro models (``PyroModule``), trained
apart. The neighborhood effect is a Pyro sub-module a step may hold.
``BayesianTotalTimesProbabilityModel`` holds both steps: its
``create_step_inputs`` makes their tensors from X (and y, for a fit), and its
``sample_draws`` chains their draws into count draws. ``fit_svi`` trains a
step's guide, built by the caller, by SVI through Lightning.
``DirichletMultinomial`` draws splits of totals that differ per row, for the
composite model to come (docs/MODEL3_PLAN.md §10).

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

Pyro is set once to keep each module's parameters on the module
(``module_local_params``), not in Pyro's one global store: without it a
second guide fitted on the same model in one process would start from the
first one's parameters. It must come before any model is built; a model
built earlier fails at its first call. Lightning's information lines ("GPU
available", tips) are silenced once; its warnings still show.
"""

# isort: off
import lightgbm  # noqa: F401  # must come before torch: see the docstring
import logging

import pyro
import torch

# isort: on

from .distributions import DirichletMultinomial
from .inference import (
    DEFAULT_SVI_SETTINGS,
    LinkedBlocksGuide,
    SVIFit,
    SVILightningModule,
    SVISettings,
    fit_svi,
)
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
pyro.settings.set(module_local_params=True)
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)

__all__ = [
    "DEFAULT_SVI_SETTINGS",
    "BayesianCohortProbabilityModel",
    "BayesianTotalModel",
    "BayesianTotalTimesProbabilityModel",
    "DirichletMultinomial",
    "LinkedBlocksGuide",
    "NeighborhoodEffect",
    "ProbabilityPriors",
    "SVIFit",
    "SVILightningModule",
    "SVISettings",
    "TotalPriors",
    "TotalTimesProbabilityDraws",
    "compute_cohort_intercept_centers",
    "compute_log_exposure_center",
    "compute_total_intercept_center",
    "fit_svi",
]
