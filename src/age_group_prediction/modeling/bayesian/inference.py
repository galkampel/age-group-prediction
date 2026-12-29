"""Training a model by stochastic variational inference (SVI) through Lightning, as in Pyro's Lightning example.

A fit moves a guide, a distribution over the model's parameters, toward their
posterior by minimizing the negative ELBO with Adam. The caller builds the
guide and the loss::

    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_mean, init_scale=0.1)
    loss_fn = Trace_ELBO()(model, guide)
    fit = fit_svi(loss_fn, train_dataset, rng=0)

This guide, one Normal with a full covariance over every parameter, is the
usual one. It starts at the prior mean, the same point for every seed, with a
small spread (M83). With neighborhood effects the composite has about 500
parameters and takes one such Normal per step (``BayesianCompositeModel``).
The trained guide holds every trained number (each parameter is a
``pyro.sample`` site of the model), so draws come from
``Predictive(model, guide=fit.guide)``, seeded by the caller with
``torch.manual_seed``.

``train_dataset`` is a ``StackDataset`` of tensors, each named as the
``forward`` argument it feeds (``StackDataset(X=..., totals=...)``), with one
entry per training building. The fit makes the batches from it and adds
``n_buildings``, the training buildings' count, so ``forward`` must take it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import NamedTuple, cast

import numpy as np
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from pyro.infer.elbo import ELBOModule
from pyro.nn import PyroModule
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, StackDataset

__all__ = [
    "DEFAULT_SVI_SETTINGS",
    "SVIFit",
    "SVISettings",
    "SVITrainingPlan",
    "fit_svi",
]

# The epoch mean the rate's halving and the early stop watch (M90).
MONITORED_METRIC = "negative_elbo_per_building"


@dataclass(frozen=True, kw_only=True)
class SVISettings:
    """How long a fit trains and when it stops (M81); one record from the notebook to the fit.

    An epoch is ``steps_per_epoch`` training steps. It is flat when its mean
    negative ELBO per building improves by no more than ``min_improvement``;
    the rate is halved once more than ``patience // 2`` epochs in a row are
    flat, and the fit stops after ``patience`` flat epochs or at
    ``max_steps``. At ``patience`` 2 or less the stop comes before any halving.

    Adam starts at ``learning_rate``, and the halving stops at
    ``min_learning_rate``. Neither is searched: starts from 0.003 to 0.03 ended
    at the same loss (M80).

    ``batch_size``: None, or any size at or above the number of training
    buildings, gives every step all of them. A smaller size gives each step a
    random batch of that many; an epoch is still ``steps_per_epoch`` batches.
    The buildings are reshuffled after each full pass, so a batch across two
    passes may hold a building twice (harmless). ``min_improvement`` was chosen
    above the noise of the full batch's epoch mean (V2): a minibatch's mean is
    noisier, so the halving and the stop may react to chance.
    """

    max_steps: int = 20_000
    steps_per_epoch: int = 100
    patience: int = 10
    min_improvement: float = 0.001
    learning_rate: float = 0.01
    min_learning_rate: float = 0.001
    batch_size: int | None = None


# The default settings: M81's numbers, the maximum raised at V11b, the full batch.
DEFAULT_SVI_SETTINGS = SVISettings()


class SVIFit(NamedTuple):
    """What one ``fit_svi`` call gives back.

    ``stopped_early`` is True when the loss went flat, False when the fit was
    cut at ``max_steps`` before that; a cut fit has not converged (M73). A
    non-finite loss after the first epoch would also stop the fit and read as
    True; Pyro normally raises before that.
    """

    guide: PyroModule  # the caller's guide, trained
    negative_elbo_per_building: np.ndarray  # (n_steps,): each training step's loss
    stopped_early: bool


class SVITrainingPlan(LightningModule):
    """Pyro's Lightning example: each training step is one Adam step on the negative ELBO."""

    def __init__(
        self, loss_fn: ELBOModule, n_buildings: int, settings: SVISettings
    ) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.n_buildings = n_buildings
        self.settings = settings
        self.negative_elbo_per_building: list[float] = []  # one per training step

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        # The plate counts a batch's likelihood n_buildings / batch size times,
        # so the loss estimates the full data's at any batch size.
        loss = self.loss_fn(**batch, n_buildings=self.n_buildings)
        loss_per_building = loss.detach() / self.n_buildings
        self.negative_elbo_per_building.append(loss_per_building.item())
        self.log(
            MONITORED_METRIC,
            loss_per_building,
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )
        return loss

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        optimizer = torch.optim.Adam(
            self.loss_fn.parameters(), lr=self.settings.learning_rate
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            factor=0.5,
            # Half the stop's patience, so the rate drops before the fit stops.
            patience=self.settings.patience // 2,
            # Flat by the same rule as the stop: ``min_improvement``, absolute.
            threshold=self.settings.min_improvement,
            threshold_mode="abs",
            min_lr=self.settings.min_learning_rate,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": MONITORED_METRIC,
                "interval": "epoch",
            },
        }


def create_train_dataloader(
    train_dataset: StackDataset, settings: SVISettings
) -> DataLoader:
    """Shuffled batches of the training buildings, ``steps_per_epoch`` of them an epoch.

    The early stop counts epochs, so an epoch must hold many batches, also when
    one batch is all the buildings: the sampler goes through them again and again.
    """
    n_buildings = len(train_dataset)
    batch_size = (
        n_buildings
        if settings.batch_size is None
        else min(settings.batch_size, n_buildings)
    )
    building_sampler = RandomSampler(
        train_dataset, num_samples=settings.steps_per_epoch * batch_size
    )
    return DataLoader(
        train_dataset,
        sampler=BatchSampler(building_sampler, batch_size, drop_last=False),
        batch_size=None,  # the sampler already gives whole batches
    )


def fit_svi(
    loss_fn: ELBOModule,
    train_dataset: StackDataset,
    settings: SVISettings = DEFAULT_SVI_SETTINGS,
    *,
    rng: int | np.random.Generator | None = None,
) -> SVIFit:
    """Trains ``loss_fn``'s guide on the training buildings of ``train_dataset``.

    ``loss_fn`` binds a model, a guide and a loss: ``Trace_ELBO()(model, guide)``.
    The guide is trained in place, so an already trained one continues. A
    hand-written guide takes the model's arguments, with the targets and
    ``n_buildings`` optional as in the model's ``forward``: draws omit them.
    ``Trace_ELBO`` (any ``num_particles``) suits these models. In this form
    ``RenyiELBO`` and ``TraceGraph_ELBO`` raise, and ``TraceMeanField_ELBO`` is
    silently wrong with an autoguide on a positive parameter (M64).

    ``rng`` decides the fit's random numbers (the guide's draws, the batches):
    a number repeats the fit, a generator passed to several calls gives each
    its own numbers, and None gives a fit that cannot be repeated. In parallel
    processes, give each task its own number or a child of ``rng.spawn``, since
    copies of one generator repeat. The global random states are left as they were.
    """
    n_buildings = len(train_dataset)
    train_dataloader = create_train_dataloader(train_dataset, settings)
    early_stopping = EarlyStopping(
        monitor=MONITORED_METRIC,
        min_delta=settings.min_improvement,
        patience=settings.patience,
        check_on_train_epoch_end=True,
    )
    rng = np.random.default_rng(rng)
    # Pyro draws only from torch's global state, so it is seeded here from rng;
    # fork_rng puts the caller's state back on exit (M86).
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        torch.manual_seed(int(rng.integers(2**63)))
        # Known and harmless here; filtered inside the fit, since a joblib
        # worker does not inherit the caller's warning filters.
        warnings.filterwarnings(
            "ignore",
            message=r".*isinstance\(treespec, LeafSpec\)",
            category=FutureWarning,
        )
        warnings.filterwarnings("ignore", message="GPU available but not used")
        warnings.filterwarnings("ignore", message=".*does not have many workers")
        # The composite's scopes rename the neighborhoods' plate in the model's
        # trace (total/neighborhoods); the effects' own plate still matches.
        warnings.filterwarnings(
            "ignore",
            message=r"Found plate statements in guide but not model: \{'neighborhoods'\}",
        )

        # The first call creates an autoguide's parameters, which the optimizer needs.
        loss_fn(**train_dataset[:], n_buildings=n_buildings)
        training_plan = SVITrainingPlan(loss_fn, n_buildings, settings)
        trainer = Trainer(
            accelerator="cpu",  # "auto" would pick a Mac's GPU, which has no float64
            devices=1,
            logger=False,
            enable_checkpointing=False,  # else lightning_logs/ is written
            enable_progress_bar=False,
            enable_model_summary=False,
            max_steps=settings.max_steps,
            callbacks=[early_stopping],
        )
        trainer.fit(training_plan, train_dataloaders=train_dataloader)

    return SVIFit(
        guide=cast(PyroModule, loss_fn.guide),  # Pyro types it as a plain Module
        negative_elbo_per_building=np.array(training_plan.negative_elbo_per_building),
        # 0 unless the callback stopped the fit; a flat loss never stops the first epoch.
        stopped_early=early_stopping.stopped_epoch > 0,
    )
