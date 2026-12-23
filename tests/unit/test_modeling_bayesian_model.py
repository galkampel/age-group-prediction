"""The Bayesian total-times-probability model: each step's tensors from X and y, the log exposure, the checks, and draws from the priors (each draw's counts summing to its total, split as §3's Dirichlet-multinomial) or from short-fitted guides."""

from __future__ import annotations

import random
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from age_group_prediction.feature_engineering import FeatureTransformer, Plan

# The project before torch: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    BayesianCohortProbabilityModel,
    BayesianTotalModel,
    BayesianTotalTimesProbabilityModel,
    LinkedBlocksGuide,
    NeighborhoodEffect,
    ProbabilityPriors,
    SVISettings,
    TotalPriors,
    compute_cohort_intercept_centers,
    compute_total_intercept_center,
    fit_svi,
)

import torch
from pyro.infer import Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoMultivariateNormal, init_to_mean
from pyro.infer.elbo import ELBOModule
from pyro.nn import PyroModule

import age_group_prediction.modeling.bayesian.model as model_module

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 60
N_DRAWS = 20
TOTAL_COLUMNS = ["a", "b", "c"]
PROBABILITY_COLUMNS = ["a", "b", "c", "d"]
X = pd.DataFrame(RNG.normal(size=(N_ROWS, 4)), columns=PROBABILITY_COLUMNS)
X["neighborhood_id"] = RNG.choice(["N_40", "N_10", "N_30", "N_20"], size=N_ROWS)
# The exposure, never among the identity transformers' columns.
X["n_apartments"] = RNG.integers(4, 60, size=N_ROWS).astype(float)
COHORTS = ["n_kindergarten", "n_elementary", "n_highschool"]
Y = pd.DataFrame(RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)), columns=COHORTS)
# Elementary, the reference (M60).
REFERENCE_INDEX = 1

# 7 new rows: seen neighborhoods mixed with two unseen ones, N_99 on two rows.
NEW_X = pd.DataFrame(RNG.normal(size=(7, 4)), columns=PROBABILITY_COLUMNS)
NEW_X["neighborhood_id"] = ["N_10", "N_99", "N_98", "N_99", "N_40", "N_98", "N_20"]
NEW_X["n_apartments"] = RNG.integers(4, 60, size=7).astype(float)
# A total whose priors are pinned (widths 1e-9) at 1/δ = 1e6: with no
# exposure and a center of log C, every total is Poisson(C) in practice.
PINNED = 1e-9
POISSON_TOTAL_PRIORS = TotalPriors(
    intercept_width=PINNED,
    coefficient_width=PINNED,
    log_inverse_dispersion_center=float(np.log(1e6)),
    log_inverse_dispersion_width=PINNED,
)


def _identity_transformer(columns: list[str]) -> FeatureTransformer:
    """A transformer fitted on X that passes ``columns`` through unchanged."""
    return FeatureTransformer(column_plans=((Plan(name="identity"), columns),)).fit(X)


def _model(
    *,
    exposure_column: str | None = "n_apartments",
    neighborhood_column: str = "neighborhood_id",
    with_effects: bool = False,
    log_exposure_center: float | None = None,
    total_columns: list[str] = TOTAL_COLUMNS,
    probability_columns: list[str] = PROBABILITY_COLUMNS,
) -> BayesianTotalTimesProbabilityModel:
    """The model built from the training rows as a caller builds it, the centers by the package's functions.

    With effects, the two steps' effects see the training ids in opposite
    orders, so their indices differ and a step reading the other's shows.
    """
    total_effect = probability_effect = None
    if with_effects:
        total_effect = NeighborhoodEffect(
            X["neighborhood_id"], handle_unseen_neighborhoods="drawn"
        )
        probability_effect = NeighborhoodEffect(
            X["neighborhood_id"][::-1],
            handle_unseen_neighborhoods="drawn",
            effects_per_neighborhood=2,
        )
    total_model = BayesianTotalModel(
        3,
        compute_total_intercept_center(
            Y.sum(axis=1), X["n_apartments"] if exposure_column else None
        ),
        log_exposure_center=log_exposure_center,
        neighborhood_effect=total_effect,
    )
    probability_model = BayesianCohortProbabilityModel(
        4,
        compute_cohort_intercept_centers(Y, REFERENCE_INDEX),
        REFERENCE_INDEX,
        neighborhood_effect=probability_effect,
    )
    return BayesianTotalTimesProbabilityModel(
        total_model=total_model,
        probability_model=probability_model,
        total_feature_transformer=_identity_transformer(total_columns),
        probability_feature_transformer=_identity_transformer(probability_columns),
        exposure_column=exposure_column,
        neighborhood_column=neighborhood_column,
    )


# --- Draws -------------------------------------------------------------------


def test_each_draws_cohort_counts_sum_to_that_draws_total() -> None:
    model = _model(with_effects=True)

    draws = model.sample_draws(X, n_draws=N_DRAWS, rng=3)

    np.testing.assert_array_equal(
        draws.cohort_counts.sum(axis=-1), draws.total_draws["total"].numpy()
    )


def test_many_draws_come_in_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    # Predictive keeps every draw's record until its call ends, so one call
    # for all the draws can fill the memory.
    batch_sizes: list[int] = []

    def recording_predictive(
        model: PyroModule, *, guide: PyroModule | None, num_samples: int
    ) -> Predictive:
        batch_sizes.append(num_samples)
        return Predictive(model, guide=guide, num_samples=num_samples)

    monkeypatch.setattr(model_module, "Predictive", recording_predictive)
    model = _model(with_effects=True)

    draws = model.sample_draws(NEW_X, n_draws=450, rng=3)

    assert batch_sizes == [200, 200, 50] * 2  # the total's, the probability step's
    assert draws.cohort_counts.shape == (450, len(NEW_X), 3)
    np.testing.assert_array_equal(
        draws.cohort_counts.sum(axis=-1), draws.total_draws["total"].numpy()
    )
    for step_draws in (draws.total_draws, draws.probability_draws):
        assert "unseen_neighborhood_donors" in step_draws
        assert all(len(values) == 450 for values in step_draws.values())
        # Every draw its own: a batch that repeated the seed would repeat these.
        assert len(step_draws["neighborhood_scale"].unique(dim=0)) == 450


def test_the_totals_are_split_as_a_dirichlet_multinomial() -> None:
    # Every prior pinned: totals Poisson(200), and every building's shares p
    # the softmax of the centers with the reference's 0, ξ = 4. Given C, a
    # cohort's share C_k / C has mean p and variance
    # p (1 - p) (C + ξ) / (C (1 + ξ)) (§3); a plain multinomial, a wrong ξ or
    # swapped cohorts each change one of the two.
    centers = (-0.34, -0.11)
    concentration = 4.0
    total_model = BayesianTotalModel(
        3, float(np.log(200.0)), priors=POISSON_TOTAL_PRIORS
    )
    probability_model = BayesianCohortProbabilityModel(
        4,
        centers,
        REFERENCE_INDEX,
        priors=ProbabilityPriors(
            intercept_width=PINNED,
            coefficient_width=PINNED,
            log_concentration_center=float(np.log(concentration)),
            log_concentration_width=PINNED,
        ),
    )
    model = BayesianTotalTimesProbabilityModel(
        total_model=total_model,
        probability_model=probability_model,
        total_feature_transformer=_identity_transformer(TOTAL_COLUMNS),
        probability_feature_transformer=_identity_transformer(PROBABILITY_COLUMNS),
        exposure_column=None,
    )

    counts = model.sample_draws(X, n_draws=4_000, rng=0).cohort_counts

    totals = counts.sum(axis=-1, keepdims=True)  # C: (4000, 60, 1)
    shares = (counts / totals).reshape(-1, 3)  # C_k / C, pooled over draws and rows
    logits = np.array([centers[0], 0.0, centers[1]])  # kg, el (the reference), hs
    expected_shares = np.exp(logits) / np.exp(logits).sum()  # p, about 0.27/0.38/0.35
    expected_variances = (
        expected_shares
        * (1 - expected_shares)
        * ((totals + concentration) / (totals * (1 + concentration))).mean()
    )  # about 0.040/0.048/0.046
    np.testing.assert_allclose(shares.mean(axis=0), expected_shares, atol=0.003)
    np.testing.assert_allclose(shares.var(axis=0), expected_variances, rtol=0.03)


def test_each_rows_counts_follow_that_draws_shares_of_that_row() -> None:
    # The probability step's priors as they are, its neighborhood effect on:
    # the shares differ per row and per draw. Totals Poisson(10,000) and
    # ξ = 1e8 leave the split almost no noise (a share's SD about 0.005), so
    # each draw's C_k / C is that draw's p_b of that row.
    total_model = BayesianTotalModel(3, float(np.log(1e4)), priors=POISSON_TOTAL_PRIORS)
    probability_model = BayesianCohortProbabilityModel(
        4,
        compute_cohort_intercept_centers(Y, REFERENCE_INDEX),
        REFERENCE_INDEX,
        priors=ProbabilityPriors(
            log_concentration_center=float(np.log(1e8)),
            log_concentration_width=PINNED,
        ),
        neighborhood_effect=NeighborhoodEffect(
            X["neighborhood_id"], effects_per_neighborhood=2
        ),
    )
    model = BayesianTotalTimesProbabilityModel(
        total_model=total_model,
        probability_model=probability_model,
        total_feature_transformer=_identity_transformer(TOTAL_COLUMNS),
        probability_feature_transformer=_identity_transformer(PROBABILITY_COLUMNS),
        exposure_column=None,
    )

    draws = model.sample_draws(X, n_draws=N_DRAWS, rng=3)

    counts = draws.cohort_counts
    np.testing.assert_allclose(
        counts / counts.sum(axis=-1, keepdims=True),
        draws.probability_draws["shares"].numpy(),
        atol=0.03,
    )


def test_the_exposure_reaches_the_total() -> None:
    # Poisson totals at 10 children per apartment, θ on and pinned at 0 (its
    # center the training mean): each row's mean total is A_b × 10, which
    # zeros in place of the log exposure would make 10 for every row. The
    # mean over 200 draws of a total of at least 40 is within about 1.1%.
    children_per_apartment = 10.0
    log_apartments = np.log(X["n_apartments"])
    total_model = BayesianTotalModel(
        3,
        float(np.log(children_per_apartment)),
        priors=TotalPriors(
            intercept_width=PINNED,
            coefficient_width=PINNED,
            log_inverse_dispersion_center=float(np.log(1e6)),
            log_inverse_dispersion_width=PINNED,
            size_coefficient_width=PINNED,
        ),
        log_exposure_center=float(log_apartments.mean()),
    )
    model = BayesianTotalTimesProbabilityModel(
        total_model=total_model,
        probability_model=_model().probability_model,
        total_feature_transformer=_identity_transformer(TOTAL_COLUMNS),
        probability_feature_transformer=_identity_transformer(PROBABILITY_COLUMNS),
    )

    totals = model.sample_draws(X, n_draws=200, rng=3).total_draws["total"]

    np.testing.assert_allclose(
        totals.numpy().mean(axis=0),
        X["n_apartments"] * children_per_apartment,
        rtol=0.05,
    )


@pytest.mark.parametrize("with_effects", [False, True], ids=["no effects", "effects"])
@pytest.mark.parametrize(
    "rows", [X, NEW_X], ids=["same rows", "new rows with unseen neighborhoods"]
)
def test_draws_have_one_value_per_draw_building_and_cohort(
    rows: pd.DataFrame, with_effects: bool
) -> None:
    model = _model(with_effects=with_effects)

    draws = model.sample_draws(rows, n_draws=N_DRAWS, rng=3)

    assert draws.cohort_counts.shape == (N_DRAWS, len(rows), 3)
    assert np.issubdtype(draws.cohort_counts.dtype, np.integer)
    assert draws.total_draws["total"].shape == (N_DRAWS, len(rows))
    assert draws.probability_draws["shares"].shape == (N_DRAWS, len(rows), 3)


def test_the_same_seed_gives_the_same_draws_and_the_callers_random_state_is_untouched() -> (
    None
):
    model = _model(with_effects=True)
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state(legacy=False)["state"]
    python_state = random.getstate()

    first = model.sample_draws(X, n_draws=N_DRAWS, rng=3)
    again = model.sample_draws(X, n_draws=N_DRAWS, rng=3)
    other = model.sample_draws(X, n_draws=N_DRAWS, rng=4)

    np.testing.assert_array_equal(first.cohort_counts, again.cohort_counts)
    for first_draws, again_draws in (
        (first.total_draws, again.total_draws),
        (first.probability_draws, again.probability_draws),
    ):
        assert first_draws.keys() == again_draws.keys()
        for site in first_draws:
            assert torch.equal(first_draws[site], again_draws[site]), site
    assert not np.array_equal(first.cohort_counts, other.cohort_counts)
    # The seed reaches torch too, not only numpy's split.
    assert not torch.equal(first.total_draws["total"], other.total_draws["total"])
    assert torch.equal(torch.get_rng_state(), torch_state)
    numpy_state_after = np.random.get_state(legacy=False)["state"]
    np.testing.assert_array_equal(numpy_state_after["key"], numpy_state["key"])
    assert numpy_state_after["pos"] == numpy_state["pos"]
    assert random.getstate() == python_state


def test_a_generator_or_no_seed_gives_each_call_its_own_draws() -> None:
    model = _model()
    generator = np.random.default_rng(3)

    first = model.sample_draws(X, n_draws=N_DRAWS, rng=generator)
    second = model.sample_draws(X, n_draws=N_DRAWS, rng=generator)
    repeated = model.sample_draws(X, n_draws=N_DRAWS, rng=np.random.default_rng(3))
    unseeded = [model.sample_draws(X, n_draws=N_DRAWS) for _ in range(2)]

    np.testing.assert_array_equal(first.cohort_counts, repeated.cohort_counts)
    # The parameters too: torch's draws, not only numpy's split.
    for one, other in ((first, second), unseeded):
        assert not np.array_equal(one.cohort_counts, other.cohort_counts)
        assert not torch.equal(
            one.total_draws["intercept"], other.total_draws["intercept"]
        )


def _create_loss(step: PyroModule) -> ELBOModule:
    """The usual guide and loss for a step, as a caller builds them."""
    guide = AutoMultivariateNormal(step, init_loc_fn=init_to_mean, init_scale=0.1)
    return Trace_ELBO()(step, guide)


def test_draws_from_fitted_guides_use_the_guides() -> None:
    # Two 50-step fits: the total's with the linked-blocks guide; the
    # probability step's with the usual one, on batches of 16 rows with its
    # neighborhood effect, so the indices are sliced with the rows.
    model = _model(with_effects=True)
    settings = SVISettings(max_steps=50)
    total_guide = LinkedBlocksGuide(
        model.total_model,
        shared_parameter_names=(
            "intercept",
            "coefficients",
            "log_inverse_dispersion",
            "neighborhood_scale",
        ),
    )
    total_fit = fit_svi(
        Trace_ELBO()(model.total_model, total_guide),
        model.create_step_inputs("total", X, Y),
        settings,
        rng=0,
    )
    probability_fit = fit_svi(
        _create_loss(model.probability_model),
        model.create_step_inputs("probability", X, Y),
        SVISettings(max_steps=50, batch_size=16),
        rng=0,
    )

    draws = model.sample_draws(
        NEW_X,
        total_guide=total_fit.guide,
        probability_guide=probability_fit.guide,
        n_draws=N_DRAWS,
        rng=3,
    )
    prior_draws = model.sample_draws(NEW_X, n_draws=N_DRAWS, rng=3)

    assert draws.cohort_counts.shape == (N_DRAWS, len(NEW_X), 3)
    np.testing.assert_array_equal(
        draws.cohort_counts.sum(axis=-1), draws.total_draws["total"].numpy()
    )
    # The guides' parameters, not the priors': the same seed, other values.
    assert not torch.equal(
        draws.total_draws["intercept"], prior_draws.total_draws["intercept"]
    )
    assert not torch.equal(
        draws.probability_draws["intercepts"],
        prior_draws.probability_draws["intercepts"],
    )


# --- Each step's inputs and the log exposure -------------------------------------


def test_each_steps_inputs_hold_its_features_and_its_own_effects_indices() -> None:
    model = _model(with_effects=True)

    total_inputs = model.create_step_inputs("total", X)
    probability_inputs = model.create_step_inputs("probability", X)

    assert set(total_inputs) == {"X", "log_exposure", "neighborhood_indices"}
    assert set(probability_inputs) == {"X", "neighborhood_indices"}
    assert total_inputs["X"].dtype == torch.float64
    np.testing.assert_array_equal(total_inputs["X"].numpy(), X[TOTAL_COLUMNS])
    np.testing.assert_array_equal(
        probability_inputs["X"].numpy(), X[PROBABILITY_COLUMNS]
    )
    # Each step's indices from its own effect: the ids in order of first
    # appearance for the total, from the last row for the probability step.
    ids = X["neighborhood_id"].tolist()
    total_order = list(dict.fromkeys(ids))
    probability_order = list(dict.fromkeys(reversed(ids)))
    assert total_order != probability_order
    assert total_inputs["neighborhood_indices"].tolist() == [
        total_order.index(i) for i in ids
    ]
    assert probability_inputs["neighborhood_indices"].tolist() == [
        probability_order.index(i) for i in ids
    ]


def test_without_an_effect_the_inputs_have_no_indices() -> None:
    model = _model()

    assert set(model.create_step_inputs("total", X)) == {"X", "log_exposure"}
    assert set(model.create_step_inputs("probability", X)) == {"X"}


def test_with_y_the_inputs_hold_each_steps_targets_from_the_same_rows() -> None:
    model = _model(with_effects=True)

    total_inputs = model.create_step_inputs("total", X, Y)
    probability_inputs = model.create_step_inputs("probability", X, Y)

    assert set(total_inputs) == {"X", "log_exposure", "totals", "neighborhood_indices"}
    assert set(probability_inputs) == {"X", "cohort_counts", "neighborhood_indices"}
    np.testing.assert_array_equal(total_inputs["totals"].numpy(), Y.sum(axis=1))
    np.testing.assert_array_equal(probability_inputs["cohort_counts"].numpy(), Y)
    torch.testing.assert_close(
        total_inputs["log_exposure"], model.create_log_exposure(X)
    )


@pytest.mark.parametrize("step", ["total", "probability"])
def test_a_y_of_other_rows_or_order_raises(
    step: Literal["total", "probability"],
) -> None:
    # The same length and values, its rows reversed: it would train silently.
    reversed_y = Y.iloc[::-1]

    with pytest.raises(ValueError, match="y's index must equal X's"):
        _model().create_step_inputs(step, X, reversed_y)


def test_an_unknown_step_raises() -> None:
    with pytest.raises(ValueError, match="step must be 'total' or 'probability'"):
        _model().create_step_inputs("count", X)  # type: ignore[arg-type]


def test_the_log_exposure_is_the_log_of_the_column_or_zeros_without_one() -> None:
    np.testing.assert_allclose(
        _model().create_log_exposure(X).numpy(), np.log(X["n_apartments"]), rtol=1e-12
    )
    # Every building counts as 1 apartment: log 1 = 0.
    np.testing.assert_array_equal(
        _model(exposure_column=None).create_log_exposure(X).numpy(), np.zeros(N_ROWS)
    )


def test_the_exposure_and_neighborhood_columns_are_read_by_their_names() -> None:
    renamed = X.rename(
        columns={"n_apartments": "apartments", "neighborhood_id": "area_id"}
    )
    model = _model(
        with_effects=True, exposure_column="apartments", neighborhood_column="area_id"
    )
    default = _model(with_effects=True)

    torch.testing.assert_close(
        model.create_log_exposure(renamed), default.create_log_exposure(X)
    )
    steps: tuple[Literal["total", "probability"], ...] = ("total", "probability")
    for step in steps:
        torch.testing.assert_close(
            model.create_step_inputs(step, renamed)["neighborhood_indices"],
            default.create_step_inputs(step, X)["neighborhood_indices"],
        )


# --- Checks ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "step, total_columns, probability_columns",
    [
        ("total", ["a"], PROBABILITY_COLUMNS),
        ("probability", TOTAL_COLUMNS, ["a"]),
    ],
)
def test_a_one_column_transformer_against_its_steps_features_raises(
    step: Literal["total", "probability"],
    total_columns: list[str],
    probability_columns: list[str],
) -> None:
    model = _model(total_columns=total_columns, probability_columns=probability_columns)

    # One column would spread over every coefficient silently.
    with pytest.raises(ValueError, match=f"the {step} feature transformer gives 1"):
        model.create_step_inputs(step, X)


def test_the_size_coefficient_without_an_exposure_column_raises() -> None:
    with pytest.raises(ValueError, match="needs an exposure_column"):
        _model(exposure_column=None, log_exposure_center=3.5)
