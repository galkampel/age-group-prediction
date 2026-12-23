"""SVI through Lightning on a model whose posterior is known in closed form.

The model: ``mean ~ N(0, 1)`` and each of 20 observations ``~ N(mean + offset, 1)``, so
the posterior is ``N(Σ(y − offset) / 21, 1 / 21)``, SD 0.218. The data's mean is 2, far
from the prior's 0, so a 50-step fit is still improving (the cut-at-the-maximum test
relies on it). Real SVI; short fits unless a test is about accuracy or stopping.
"""

from __future__ import annotations

import logging
import random
import warnings
from pathlib import Path

import numpy as np
import pytest
from joblib import Parallel, delayed

# The project before torch and Pyro: it loads LightGBM first, here and in
# the joblib worker that imports this module by name.
# isort: off
from age_group_prediction.modeling.bayesian import (
    LinkedBlocksGuide,
    NeighborhoodEffect,
    SVIFit,
    SVILightningModule,
    SVISettings,
    fit_svi,
)

import pyro
import pyro.distributions as dist
import torch
from pyro.infer import Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoMultivariateNormal, AutoNormal, init_to_mean
from pyro.infer.elbo import ELBOModule
from pyro.nn import PyroModule
from torch.optim.lr_scheduler import ReduceLROnPlateau

# isort: on

N_ROWS = 20
_rng = np.random.default_rng(0)
OFFSETS = torch.as_tensor(_rng.normal(size=N_ROWS))
OBSERVATIONS = OFFSETS + 2.0 + torch.as_tensor(_rng.normal(size=N_ROWS))
INPUTS = {"offsets": OFFSETS, "observations": OBSERVATIONS}
POSTERIOR_MEAN = float((OBSERVATIONS - OFFSETS).sum()) / (N_ROWS + 1)
POSTERIOR_SD = (1 / (N_ROWS + 1)) ** 0.5
SHORT = SVISettings(max_steps=50)


class NormalMean(PyroModule):
    """``mean ~ N(0, 1)``; each observation ``~ N(mean + offset, 1)``; minibatches as the steps'."""

    def forward(
        self,
        offsets: torch.Tensor,
        observations: torch.Tensor | None = None,
        n_buildings: int | None = None,
    ) -> None:
        n_buildings = len(offsets) if n_buildings is None else n_buildings
        mean = pyro.sample("mean", dist.Normal(0.0, 1.0))
        with pyro.plate("rows", size=n_buildings, subsample_size=len(offsets)):
            pyro.sample(
                "observations", dist.Normal(mean + offsets, 1.0), obs=observations
            )


def create_loss(model: NormalMean) -> ELBOModule:
    """The usual guide and loss for ``model``, as a caller builds them."""
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)
    return Trace_ELBO()(model, guide)


def short_fit(
    rng: int | np.random.Generator | None = 0, settings: SVISettings = SHORT
) -> SVIFit:
    return fit_svi(create_loss(NormalMean()), INPUTS, settings, rng=rng)


def mean_draws(fit: SVIFit, model: NormalMean) -> torch.Tensor:
    """1,000 draws of the mean from the fit's guide, (1000, 1)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return Predictive(model, guide=fit.guide, num_samples=1_000)(OFFSETS)["mean"]


def assert_the_posterior(fit: SVIFit, model: NormalMean) -> None:
    draws = mean_draws(fit, model)
    # The stop at 0.001 per building cannot resolve a scale error of about
    # 15%; the starting scale, 0.1, is 0.46 of the posterior's.
    assert abs(float(draws.mean()) - POSTERIOR_MEAN) < 0.25 * POSTERIOR_SD
    assert float(draws.std()) == pytest.approx(POSTERIOR_SD, rel=0.3)


@pytest.fixture(scope="module")
def default_fit() -> tuple[SVIFit, NormalMean]:
    """The defaults: the full batch, 100-step epochs, patience 10, at most 20,000 steps."""
    model = NormalMean()
    return fit_svi(create_loss(model), INPUTS, rng=0), model


def test_the_guide_matches_the_known_posterior(
    default_fit: tuple[SVIFit, NormalMean],
) -> None:
    assert_the_posterior(*default_fit)


def test_a_fit_stops_before_the_maximum_and_says_so(
    default_fit: tuple[SVIFit, NormalMean],
) -> None:
    fit, _ = default_fit

    assert fit.stopped_early
    assert len(fit.negative_elbo_per_building) < SVISettings().max_steps


def test_a_fit_cut_at_the_maximum_says_so() -> None:
    fit = short_fit()  # 50 steps: the loss still falls

    assert not fit.stopped_early
    assert len(fit.negative_elbo_per_building) == 50


@pytest.mark.parametrize("max_steps", [10_000, 40])
def test_the_settings_decide_when_a_fit_stops(max_steps: int) -> None:
    # No epoch can improve by 1e6, so each one after the first is flat: the fit
    # stops after 1 + 3 epochs of 10 steps, also when that is the last step
    # allowed.
    settings = SVISettings(
        max_steps=max_steps,
        steps_per_epoch=10,
        patience=3,
        min_improvement=1e6,
    )

    fit = short_fit(settings=settings)

    assert len(fit.negative_elbo_per_building) == 40
    assert fit.stopped_early


def test_the_learning_rates_reach_the_optimizer() -> None:
    loss_fn = create_loss(NormalMean())
    loss_fn(**INPUTS, n_buildings=N_ROWS)  # creates the guide's parameters
    settings = SVISettings(learning_rate=0.02, min_learning_rate=0.015)

    config = SVILightningModule(loss_fn, N_ROWS, settings).configure_optimizers()

    assert config["optimizer"].param_groups[0]["lr"] == 0.02
    assert isinstance(config["lr_scheduler"], dict)
    scheduler = config["lr_scheduler"]["scheduler"]
    assert isinstance(scheduler, ReduceLROnPlateau)
    assert scheduler.min_lrs == [0.015]


def test_another_guide_and_two_draws_per_step_train() -> None:
    model = NormalMean()
    guide = AutoNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)

    fit = fit_svi(Trace_ELBO(num_particles=2)(model, guide), INPUTS, SHORT, rng=0)

    assert fit.guide is guide
    losses = fit.negative_elbo_per_building
    assert losses[-10:].mean() < losses[:10].mean()


def test_minibatches_reach_the_same_posterior(
    default_fit: tuple[SVIFit, NormalMean],
) -> None:
    # Batches of 5 of the 20 rows: the plate counts each batch 4 times.
    model = NormalMean()

    fit = fit_svi(create_loss(model), INPUTS, SVISettings(batch_size=5), rng=0)

    assert fit.stopped_early
    assert_the_posterior(fit, model)
    # Per building of all 20, not of the batch's 5, which would be 4 times this.
    full_batch_fit, _ = default_fit
    assert fit.negative_elbo_per_building[-100:].mean() == pytest.approx(
        full_batch_fit.negative_elbo_per_building[-100:].mean(), abs=0.02
    )


def test_a_batch_size_at_or_above_the_rows_is_the_full_batch() -> None:
    full = short_fit()

    for batch_size in (N_ROWS, N_ROWS + 1):
        same = short_fit(settings=SVISettings(max_steps=50, batch_size=batch_size))
        np.testing.assert_array_equal(
            same.negative_elbo_per_building, full.negative_elbo_per_building
        )


def assert_the_same_fit(first: SVIFit, again: SVIFit) -> None:
    np.testing.assert_array_equal(
        first.negative_elbo_per_building, again.negative_elbo_per_building
    )
    first_state, again_state = first.guide.state_dict(), again.guide.state_dict()
    assert first_state.keys() == again_state.keys()
    for name, value in first_state.items():
        assert torch.equal(value, again_state[name]), name


def test_the_same_seed_gives_the_same_fit() -> None:
    first, again, other_seed = short_fit(7), short_fit(7), short_fit(8)

    assert_the_same_fit(first, again)
    assert not np.array_equal(
        first.negative_elbo_per_building, other_seed.negative_elbo_per_building
    )


def test_a_generator_gives_each_fit_its_own_numbers_and_repeats_from_its_seed() -> None:
    generator = np.random.default_rng(7)

    first, second = short_fit(generator), short_fit(generator)

    assert_the_same_fit(first, short_fit(np.random.default_rng(7)))
    assert not np.array_equal(
        first.negative_elbo_per_building, second.negative_elbo_per_building
    )


def test_without_a_seed_two_fits_differ() -> None:
    first, second = short_fit(None), short_fit(None)

    assert not np.array_equal(
        first.negative_elbo_per_building, second.negative_elbo_per_building
    )


def test_a_fit_leaves_the_caller_random_state_unchanged() -> None:
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state(legacy=False)["state"]
    python_state = random.getstate()

    short_fit(settings=SVISettings(max_steps=50, batch_size=5))

    assert torch.equal(torch.get_rng_state(), torch_state)
    numpy_after = np.random.get_state(legacy=False)["state"]
    np.testing.assert_array_equal(numpy_after["key"], numpy_state["key"])
    assert numpy_after["pos"] == numpy_state["pos"]
    assert random.getstate() == python_state


def test_a_fit_writes_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    short_fit()

    assert list(tmp_path.iterdir()) == []  # no lightning_logs/


class RecordList(logging.Handler):
    """Keeps every log record it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_a_fit_warns_and_logs_nothing() -> None:
    # Lightning's info lines ("GPU available", tips) all come from this logger.
    logger = logging.getLogger("lightning.pytorch.utilities.rank_zero")
    handler = RecordList()
    logger.addHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            short_fit()
            short_fit(settings=SVISettings(max_steps=50, batch_size=5))
    finally:
        logger.removeHandler(handler)

    assert handler.records == []


def test_a_fit_inside_a_joblib_worker_equals_the_same_fit_outside() -> None:
    # n_jobs=2 for the one job: with n_jobs=1 joblib would run it in this process.
    (inside,) = Parallel(n_jobs=2)(delayed(short_fit)(7) for _ in range(1))

    assert_the_same_fit(inside, short_fit(7))


# --- The linked-blocks guide ---------------------------------------------------

NEIGHBORHOODS = [f"N_{i % 4}" for i in range(N_ROWS)]
SHARED_PARAMETER_NAMES = ("mean", "neighborhood_scale")
NEIGHBORHOOD_EFFECTS_NAME = "neighborhood_standardized_effects"


class NeighborhoodMean(PyroModule):
    """``NormalMean`` with a hierarchical neighborhood effect, the steps' own class."""

    def __init__(self) -> None:
        super().__init__()
        self.neighborhood_effect = NeighborhoodEffect(NEIGHBORHOODS)

    def forward(
        self,
        neighborhood_indices: torch.Tensor,
        observations: torch.Tensor | None = None,
        n_buildings: int | None = None,
    ) -> None:
        mean = pyro.sample("mean", dist.Normal(0.0, 1.0))
        effects = self.neighborhood_effect(neighborhood_indices)[..., 0]
        with pyro.plate("rows", len(neighborhood_indices)):
            pyro.sample(
                "observations", dist.Normal(mean + effects, 1.0), obs=observations
            )


def linked_fit(
    shared_parameter_names: tuple[str, ...] = SHARED_PARAMETER_NAMES,
) -> SVIFit:
    model = NeighborhoodMean()
    indices = model.neighborhood_effect.create_neighborhood_indices(NEIGHBORHOODS)
    inputs = {
        "neighborhood_indices": torch.tensor(indices),
        "observations": OBSERVATIONS,
    }
    guide = LinkedBlocksGuide(model, shared_parameter_names)
    return fit_svi(Trace_ELBO()(model, guide), inputs, SHORT, rng=0)


def test_the_linked_guide_links_every_parameter_and_trains_the_links() -> None:
    # A missing link would give a weaker guide without an error.
    guide = linked_fit().guide

    # "mvn": a parameter's own elements are correlated, as the coefficients are.
    assert guide.conditionals == {
        "mean": "mvn",
        "neighborhood_scale": "mvn",
        NEIGHBORHOOD_EFFECTS_NAME: "normal",
    }
    links = {
        name.removeprefix("deps."): weights
        for name, weights in guide.named_parameters()
        if name.startswith("deps.")
    }
    assert set(links) == {
        "neighborhood_scale.mean.weight",
        f"{NEIGHBORHOOD_EFFECTS_NAME}.mean.weight",
        f"{NEIGHBORHOOD_EFFECTS_NAME}.neighborhood_scale.weight",
    }
    # They start at 0.
    assert all((weights != 0).all() for weights in links.values())


@pytest.mark.parametrize(
    ("shared_parameter_names", "error"),
    [(("mean",), KeyError), ((*SHARED_PARAMETER_NAMES, "size"), AssertionError)],
)
def test_the_linked_guide_refuses_a_missing_or_an_extra_name(
    shared_parameter_names: tuple[str, ...], error: type[Exception]
) -> None:
    with pytest.raises(error):
        linked_fit(shared_parameter_names)


def test_a_joblib_worker_returns_a_linked_guide() -> None:
    (inside,) = Parallel(n_jobs=2)(delayed(linked_fit)() for _ in range(1))

    assert_the_same_fit(inside, linked_fit())
