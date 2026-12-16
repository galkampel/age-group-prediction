"""NUTS for Model 3: seeded torch, one process per chain, and a fit's diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from joblib import Parallel, delayed
from pyro.infer import MCMC, NUTS
from pyro.ops.stats import effective_sample_size, split_gelman_rubin
from sklearn.base import BaseEstimator

__all__ = ["NutsDiagnostics", "NutsSampler", "SeededTorch"]

# Each parameter's name (a Pyro "sample site", e.g. "total_coefficients") to its draws.
type Draws = dict[str, np.ndarray]


class SeededTorch:
    """Inside: torch's CPU generator seeded; on exit the caller's random state back.

    The one thread and float64 are set once, when the subpackage is imported
    (``__init__.py``); only the seed differs per chain. NUTS draws only from
    torch's CPU generator. ``pyro.set_rng_seed`` would also set numpy's and
    ``random``'s state, and ``torch.manual_seed`` would also reseed other
    devices' generators.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __enter__(self) -> None:
        self.caller_rng_state = torch.get_rng_state()
        torch.default_generator.manual_seed(self.seed)

    def __exit__(self, *exception: object) -> None:
        torch.set_rng_state(self.caller_rng_state)


@dataclass(frozen=True)
class NutsDiagnostics:
    """A fit's three convergence numbers; the limits are applied by the caller."""

    worst_r_hat: float
    smallest_effective_sample_size: float
    n_divergences: int

    @classmethod
    def from_chains(
        cls, chain_draws_dict: Draws, n_divergences: int
    ) -> NutsDiagnostics:
        """The worst split R-hat and smallest ESS over every value of every parameter.

        Each parameter's draws are ``(n_chains, n_draws, ...)``. numpy's ``max`` and ``min``
        return NaN if any element is NaN (a chain that never moved), where
        Python's ``max`` could drop it. Pyro's two functions are torch code;
        they run on the one thread set at the subpackage's import.
        """
        r_hats: list[np.ndarray] = []
        sizes: list[np.ndarray] = []
        for values in chain_draws_dict.values():
            tensor = torch.from_numpy(values)
            r_hats.append(split_gelman_rubin(tensor).numpy().ravel())
            sizes.append(effective_sample_size(tensor).numpy().ravel())
        return cls(
            worst_r_hat=float(np.max(np.concatenate(r_hats))),
            smallest_effective_sample_size=float(np.min(np.concatenate(sizes))),
            n_divergences=n_divergences,
        )


class NutsSampler(BaseEstimator):
    """NUTS with Pyro's defaults, its chains in parallel, one process each.

    Chain ``c`` is seeded ``random_state + c``, so the draws do not depend on
    whether the chains ran in parallel or in sequence. One chain runs in the
    calling process (joblib starts no process for one job).

    ``full_mass=True`` makes NUTS learn during warmup how the parameters move
    together (a dense mass matrix), so it can step along directions where
    several parameters trade off, as the intercept and the neighborhood-level
    coefficients do against free neighborhood effects. It does not help a
    learned spread, whose curved posterior a fixed matrix cannot follow, and
    it costs time there: keep the default unless a fit needs it.
    """

    def __init__(
        self,
        *,
        n_chains: int = 4,
        n_warmup: int = 500,
        n_draws: int = 500,
        full_mass: bool = False,
        random_state: int = 0,
    ) -> None:
        self.n_chains = n_chains
        self.n_warmup = n_warmup
        self.n_draws = n_draws
        self.full_mass = full_mass
        self.random_state = random_state

    def sample(
        self, pyro_model: Callable[..., None], *model_args: object
    ) -> tuple[Draws, NutsDiagnostics]:
        """Each parameter's draws, ``(n_chains * n_draws, ...)``, and the diagnostics.

        ``pyro_model`` must be importable by name and ``model_args`` numpy
        arrays or plain values, never tensors: a worker that unpickled a tensor
        would load torch before LightGBM.
        """
        # One run_chain per chain, each in its own process. The results come
        # back in chain order, one (draws, n_divergences) pair per chain.
        # "loky" named: inside a joblib worker the default is threads, which
        # would share torch's one random state between the chains.
        results = Parallel(n_jobs=self.n_chains, backend="loky")(
            delayed(self.run_chain)(pyro_model, chain, *model_args)
            for chain in range(self.n_chains)
        )
        chains_draws, divergences_per_chain = zip(*results)
        parameters = chains_draws[0].keys()  # every chain has the same parameters

        # Each parameter's draws stacked by chain, (n_chains, n_draws, ...),
        # where "..." is the parameter's own shape: R-hat compares the chains,
        # so the diagnostics need this shape.
        chain_draws_dict = {
            parameter: np.stack(
                [chain_draws[parameter] for chain_draws in chains_draws]
            )
            for parameter in parameters
        }
        diagnostics = NutsDiagnostics.from_chains(
            chain_draws_dict, n_divergences=sum(divergences_per_chain)
        )

        # The chains one after another, chain 0's draws first,
        # (n_chains * n_draws, ...): what a model stores and predicts from.
        draws = {
            parameter: np.concatenate(
                [chain_draws[parameter] for chain_draws in chains_draws]
            )
            for parameter in parameters
        }
        return draws, diagnostics

    def run_chain(
        self, pyro_model: Callable[..., None], chain: int, *model_args: object
    ) -> tuple[Draws, int]:
        """One NUTS chain, seeded ``random_state + chain``: its draws and divergences."""
        with SeededTorch(self.random_state + chain):
            mcmc = MCMC(
                NUTS(pyro_model, full_mass=self.full_mass),
                num_samples=self.n_draws,
                warmup_steps=self.n_warmup,
                disable_progbar=True,
            )
            mcmc.run(*model_args)
            n_divergences = len(mcmc.diagnostics()["divergences"]["chain 0"])
            draws = {
                parameter: values.numpy()
                for parameter, values in mcmc.get_samples().items()
            }
        return draws, n_divergences
