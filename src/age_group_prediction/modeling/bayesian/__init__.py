"""Model 3's Bayesian parts: NUTS in Pyro and PyTorch (docs/MODEL3_PLAN.md §8).

LightGBM is imported first, before any module here imports torch. On macOS a
process that loads torch before LightGBM crashes in a later LightGBM fit
(probe A3). Python runs this file before any module of the subpackage, so the
one line covers every module, and every joblib worker that unpickles one of
its functions (M37, M41).

Torch is then set once for the whole process to one thread and float64:
- One thread: LightGBM, sklearn and torch each load their own OpenMP, and with
  LightGBM loaded first any torch operation on several threads crashes the
  process, or hangs it after a multithreaded LightGBM fit (C1's record).
- float64 and one thread make the same seed give the same draws to the bit
  (probe P1, M20).
Only the seed is set per chain (``SeededTorch``), since each chain has its own.
"""

import lightgbm  # noqa: F401  # must come before torch: see the docstring
import torch

from .sampling import NutsDiagnostics, NutsSampler

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

__all__ = ["NutsDiagnostics", "NutsSampler"]
