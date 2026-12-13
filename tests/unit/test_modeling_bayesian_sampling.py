"""The NUTS sampler on a one-parameter model whose posterior is known in closed form.

The model: ``mean ~ N(0, 1)`` and each observation ``~ N(mean, 1)``, so the
posterior is ``N(Σy / (n + 1), 1 / (n + 1))``. Real NUTS with one chain of
20 + 20 unless a test is about chains (M32); these tests check behavior, and
only the slow one checks accuracy.
"""

from __future__ import annotations

import ast
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from joblib import Parallel, delayed

# The project before torch and Pyro: it loads LightGBM first (M37), here and in
# the joblib worker that imports this module by name.
# isort: off
import age_group_prediction.modeling.bayesian as bayesian_package
from age_group_prediction.modeling import NutsDiagnostics, NutsSampler

import pyro
import pyro.distributions as dist
import torch
from pyro.ops.stats import effective_sample_size

# isort: on

OBSERVATIONS = np.random.default_rng(0).normal(2.0, 1.0, size=100)
TINY = {"n_chains": 1, "n_warmup": 20, "n_draws": 20}


def normal_mean_model(observations: np.ndarray) -> None:
    """``mean ~ N(0, 1)``; each observation ``~ N(mean, 1)``."""
    mean = pyro.sample("mean", dist.Normal(0.0, 1.0))
    with pyro.plate("rows", len(observations)):
        pyro.sample(
            "observations", dist.Normal(mean, 1.0), obs=torch.as_tensor(observations)
        )


def mean_draws(sampler: NutsSampler) -> np.ndarray:
    draws, _ = sampler.sample(normal_mean_model, OBSERVATIONS)
    return draws["mean"]


def two_chain_mean_draws() -> np.ndarray:
    return mean_draws(NutsSampler(n_chains=2, n_warmup=20, n_draws=20, random_state=7))


def test_the_same_seed_gives_the_same_draws() -> None:
    first = mean_draws(NutsSampler(**TINY, random_state=7))
    again = mean_draws(NutsSampler(**TINY, random_state=7))
    other_seed = mean_draws(NutsSampler(**TINY, random_state=8))

    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other_seed)


def test_two_chains_in_parallel_equal_two_one_chain_runs() -> None:
    in_parallel = two_chain_mean_draws()
    one_by_one = [mean_draws(NutsSampler(**TINY, random_state=s)) for s in (7, 8)]

    assert in_parallel.shape == (40,)
    np.testing.assert_array_equal(in_parallel, np.concatenate(one_by_one))


def test_a_fit_leaves_the_caller_random_state_unchanged() -> None:
    # One chain: joblib runs one job in this process, so the fit runs here.
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    random_state = random.getstate()

    mean_draws(NutsSampler(**TINY))

    assert torch.equal(torch.get_rng_state(), torch_state)
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_state[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_state[1])
    assert numpy_after[2:] == numpy_state[2:]
    assert random.getstate() == random_state


def test_a_fit_inside_a_joblib_worker_equals_the_same_fit_outside() -> None:
    # Inside a worker joblib's default is threads, which would share torch's
    # random state between the chains; the sampler names processes.
    (inside,) = Parallel(n_jobs=2)(delayed(two_chain_mean_draws)() for _ in range(1))

    np.testing.assert_array_equal(inside, two_chain_mean_draws())


def test_the_diagnostics_take_the_worst_element_of_every_site() -> None:
    # One chain of 4 draws; split R-hat compares its two halves. [0, 1 | 1, 2]:
    # within W = 0.5, estimate (1/2)·0.5 + var(0.5, 1.5) = 0.75, R-hat sqrt(1.5).
    # The other site's elements: sqrt(0.5) and sqrt(0.75).
    chain_draws_dict = {
        "worst": np.array([[0.0, 1.0, 1.0, 2.0]]),
        "other": np.array([[[0.0, 5.0], [1.0, 3.0], [0.0, 4.0], [1.0, 6.0]]]),
    }

    diagnostics = NutsDiagnostics.from_chains(chain_draws_dict, n_divergences=3)

    # Pyro's ESS of each element alone.
    expected_size = min(
        float(effective_sample_size(torch.from_numpy(values)).min())
        for values in chain_draws_dict.values()
    )
    assert diagnostics.worst_r_hat == pytest.approx(np.sqrt(1.5))
    assert diagnostics.smallest_effective_sample_size == expected_size
    assert diagnostics.n_divergences == 3


def test_a_nan_r_hat_is_the_worst() -> None:
    # A chain that never moved has R-hat 0 / 0. It comes after a finite value,
    # where Python's max would drop it.
    chain_draws_dict = {
        "moving": np.array([[0.0, 1.0, 1.0, 2.0]]),
        "stuck": np.ones((1, 4)),
    }

    diagnostics = NutsDiagnostics.from_chains(chain_draws_dict, n_divergences=0)

    assert np.isnan(diagnostics.worst_r_hat)


def test_the_first_import_of_the_bayesian_package_is_lightgbm() -> None:
    source = Path(bayesian_package.__file__).read_text(encoding="utf-8")
    imports = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Import | ast.ImportFrom)
    ]

    first = imports[0]
    assert isinstance(first, ast.Import)
    assert [alias.name for alias in first.names] == ["lightgbm"]


AFTER_THE_IMPORT = """
import age_group_prediction.modeling.bayesian
import numpy as np
import torch
from lightgbm import LGBMRegressor

assert torch.get_num_threads() == 1
assert torch.get_default_dtype() == torch.float64

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
LGBMRegressor(objective="poisson", n_estimators=20, verbosity=-1).fit(
    X, rng.poisson(2.0, size=200)
)
torch.randn(10_000_000).exp().sum()  # crashes or hangs at several threads
"""


def test_a_fresh_process_after_the_import() -> None:
    # The import sets torch once to one thread and float64; then a LightGBM fit
    # and torch work after it run. A fresh process, since this one has loaded
    # both already. The LightGBM fit cannot fail while the package root imports
    # the old stack, which loads LightGBM first; it becomes the guard once that
    # stack is deleted (M41).
    completed = subprocess.run(
        [sys.executable, "-c", AFTER_THE_IMPORT],
        check=False,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        },
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.slow
def test_the_sampled_mean_matches_the_known_posterior() -> None:
    n = len(OBSERVATIONS)
    posterior_mean = OBSERVATIONS.sum() / (n + 1)
    posterior_sd = np.sqrt(1 / (n + 1))

    draws = mean_draws(NutsSampler())  # the defaults: 4 chains of 500 + 500

    assert draws.shape == (2000,)
    assert abs(draws.mean() - posterior_mean) < 3 * posterior_sd
