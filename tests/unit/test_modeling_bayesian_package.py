"""The Bayesian subpackage's import guards: LightGBM before torch, torch set once to one thread and float64, and Pyro's parameters kept on each module."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import age_group_prediction.modeling.bayesian as bayesian_package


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
import pyro
import torch
from lightgbm import LGBMRegressor

assert torch.get_num_threads() == 1
assert torch.get_default_dtype() == torch.float64
# Each guide keeps its parameters, not Pyro's one global store (M71).
assert pyro.settings.get("module_local_params") is True

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
LGBMRegressor(objective="poisson", n_estimators=20, verbosity=-1).fit(
    X, rng.poisson(2.0, size=200)
)
torch.randn(10_000_000).exp().sum()  # crashes or hangs at several threads
"""


def test_a_fresh_process_after_the_import() -> None:
    # The import sets torch once to one thread and float64 and Pyro's
    # parameters local to each module; then a LightGBM fit
    # and torch work after it run. A fresh process, since this one has loaded
    # both already. The LightGBM fit cannot fail while the package root imports
    # the old stack, which loads LightGBM first; it becomes the guard once that
    # stack is deleted.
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
