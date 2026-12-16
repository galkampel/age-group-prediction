"""The Bayesian probability step: its Pyro model against the equations written with scipy, its fit and predict, and its recovery of known values."""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first.
# isort: off
from age_group_prediction.feature_engineering import (
    Center,
    DomainScale,
    FeatureTransformer,
    Interaction,
    OneHot,
    Plan,
    Standardize,
)
from age_group_prediction.modeling.bayesian import NutsDiagnostics, NutsSampler
from age_group_prediction.modeling.bayesian.probability import (
    BayesianCohortProbabilityModel,
    ProbabilityInputs,
)
from tests.unit.bayesian_simulation import (
    posterior_beside_truth,
    simulate_cohort_counts,
    simulated_buildings,
)

import torch
from pyro import poutine

# isort: on

RNG = np.random.default_rng(0)
N_ROWS = 100
# 4 features against 3 cohorts and 2 draws, so a swapped axis changes a shape.
FEATURES = RNG.normal(size=(N_ROWS, 4))
# kg, el, hs: unequal means, every cohort with a child. Float, so a forgotten
# copy of the counts would come out read-only (pandas 3).
COUNTS = RNG.poisson([2.0, 4.0, 3.0], size=(N_ROWS, 3)).astype(float)

X = pd.DataFrame(FEATURES, columns=["a", "b", "c", "d"])
Y = pd.DataFrame(COUNTS, columns=["kg", "el", "hs"])
# The middle column, so a reference taken by position, first or last, fails.
REFERENCE = "el"
# y's columns as the fit orders them: the free cohorts in y's order, the reference last.
FIT_ORDER = [0, 2, 1]  # kg, hs, el

# Two hand-written draws far apart, so the mean of p over the draws differs
# from p at one draw or at the mean draw. The free cohorts are kg, hs.
DRAWS = {
    # (D, K - 1)
    "probability_intercepts": np.array([[-0.5, 0.3], [0.4, -0.2]]),
    # (D, P, K - 1)
    "probability_coefficients": np.array(
        [
            [[0.2, -0.1], [0.0, 0.3], [-0.4, 0.1], [0.1, 0.05]],
            [[-0.3, 0.2], [0.25, -0.15], [0.1, 0.0], [-0.05, 0.4]],
        ]
    ),
    # (D,)
    "probability_log_concentration": np.array([3.0, 5.0]),
}
DIAGNOSTICS = NutsDiagnostics(
    worst_r_hat=1.0, smallest_effective_sample_size=2.0, n_divergences=0
)


class _HandWrittenDrawsSampler(NutsSampler):
    """Returns ``DRAWS`` in place of NUTS, and records the inputs it was given."""

    def sample(
        self, pyro_model: Callable[..., None], *model_args: object
    ) -> tuple[dict[str, np.ndarray], NutsDiagnostics]:
        self.model_args_ = model_args
        return DRAWS, DIAGNOSTICS


class _FailingSampler(NutsSampler):
    """Fails at ``sample``, after the feature transformer was fitted."""

    def sample(self, *args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("sampling failed")


def _centered() -> FeatureTransformer:
    """Each column centered on its training mean."""
    return FeatureTransformer(
        tuple(
            (Plan(name=column, transforms=(Center(),)), [column])
            for column in X.columns
        )
    )


def _model(
    sampler: NutsSampler, feature_transformer: FeatureTransformer | None = None
) -> BayesianCohortProbabilityModel:
    return BayesianCohortProbabilityModel(
        sampler=sampler,
        reference_cohort=REFERENCE,
        feature_transformer=feature_transformer,
    )


def _recorded_inputs(sampler: _HandWrittenDrawsSampler) -> ProbabilityInputs:
    (inputs,) = sampler.model_args_
    assert isinstance(inputs, ProbabilityInputs)
    return inputs


def _expected_shares(features: np.ndarray) -> np.ndarray:
    """The mean over the two draws of p_b, (n_rows, 3) in y's order kg, el, hs, written out."""
    shares_per_draw = []
    for intercepts, coefficients in zip(
        DRAWS["probability_intercepts"], DRAWS["probability_coefficients"], strict=True
    ):
        free_logits = intercepts + features @ coefficients  # (n_rows, 2): kg, hs
        # The reference el's logit 0 in the middle, as in y.
        exp_kg = np.exp(free_logits[:, 0])
        exp_el = np.ones(len(features))
        exp_hs = np.exp(free_logits[:, 1])
        total = exp_kg + exp_el + exp_hs
        shares_per_draw.append(
            np.column_stack((exp_kg, exp_el, exp_hs)) / total[:, None]
        )
    return (shares_per_draw[0] + shares_per_draw[1]) / 2


def test_the_log_density_equals_section_3_written_with_scipy() -> None:
    counts = COUNTS[:, FIT_ORDER]  # kg, hs, el: the reference last
    children_per_cohort = counts.sum(axis=0)
    centers = np.log(children_per_cohort[:2] / children_per_cohort[2])
    inputs = ProbabilityInputs(
        X=FEATURES, intercept_prior_centers=centers, counts=counts
    )
    intercepts = np.array([-0.3, 0.2])  # (K - 1,)
    coefficients = DRAWS["probability_coefficients"][0]  # (P, K - 1)
    log_concentration = 4.0

    parameters = {
        "probability_intercepts": torch.as_tensor(intercepts),
        "probability_coefficients": torch.as_tensor(coefficients),
        "probability_log_concentration": torch.tensor(log_concentration),
    }
    conditioned = poutine.condition(
        BayesianCohortProbabilityModel.pyro_model, data=parameters
    )
    pyro_log_density = poutine.trace(conditioned).get_trace(inputs).log_prob_sum()

    # The equations with the prior numbers written out, not the module's constants.
    free_logits = intercepts + FEATURES @ coefficients  # (n_rows, 2)
    exp_logits = np.column_stack((np.exp(free_logits), np.ones(N_ROWS)))  # (n_rows, 3)
    shares = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # p_b
    expected = (
        stats.norm.logpdf(intercepts, centers, 0.5).sum()
        + stats.norm.logpdf(coefficients, 0.0, 0.25).sum()
        + stats.norm.logpdf(log_concentration, 3.0, 1.5)
        # Each building's counts given its total, DM(C_b, ξ p_b).
        + stats.dirichlet_multinomial.logpmf(
            counts, np.exp(log_concentration) * shares, counts.sum(axis=1)
        ).sum()
    )
    assert float(pyro_log_density) == pytest.approx(expected, rel=1e-10)


def test_fit_hands_the_sampler_the_fitted_features_the_counts_and_the_prior_centers() -> (
    None
):
    sampler = _HandWrittenDrawsSampler()

    model = _model(sampler, feature_transformer=_centered()).fit(X, Y)

    inputs = _recorded_inputs(sampler)
    np.testing.assert_allclose(inputs.X, (X - X.mean()).to_numpy(), rtol=1e-12)
    # The free cohorts kg, hs in y's order, then the reference el.
    np.testing.assert_array_equal(inputs.counts, COUNTS[:, FIT_ORDER])
    # Each free cohort's children against the reference's.
    n_kg, n_el, n_hs = COUNTS.sum(axis=0)
    np.testing.assert_allclose(
        inputs.intercept_prior_centers, np.log([n_kg / n_el, n_hs / n_el]), rtol=1e-12
    )
    assert model.diagnostics_ is DIAGNOSTICS
    # The draws' cohort axis, in y's order without the reference.
    assert model.free_cohorts_ == ["kg", "hs"]
    # predict centers new rows on the training means, not on their own.
    shifted = (X + 5.0 - X.mean()).to_numpy()
    np.testing.assert_allclose(
        model.predict(X + 5.0).to_numpy(), _expected_shares(shifted), rtol=1e-12
    )


def test_predict_averages_the_shares_over_the_draws() -> None:
    model = _model(_HandWrittenDrawsSampler()).fit(X, Y)
    new_rows = X.set_axis(np.arange(1000, 1000 + N_ROWS))

    predictions = model.predict(new_rows)

    assert list(predictions.columns) == ["kg", "el", "hs"]
    pd.testing.assert_index_equal(predictions.index, new_rows.index)
    np.testing.assert_allclose(
        predictions.to_numpy(), _expected_shares(FEATURES), rtol=1e-12
    )
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0, rtol=1e-12)
    # The columns are picked by name, so their order does not matter.
    pd.testing.assert_frame_equal(
        model.predict(new_rows[["d", "c", "b", "a"]]), predictions
    )
    # As fitted, not as currently set.
    model.set_params(reference_cohort="kg")
    pd.testing.assert_frame_equal(model.predict(new_rows), predictions)


@pytest.mark.parametrize(
    ("y", "reference_cohort", "message"),
    [
        (Y["kg"], REFERENCE, "one column of counts per cohort"),
        (Y[["kg"]], "kg", "one column of counts per cohort"),
        (Y, "middle", "is not among y's columns"),
    ],
    ids=["series", "one column", "unknown reference"],
)
def test_a_one_cohort_y_or_an_unknown_reference_raises(
    y: pd.Series | pd.DataFrame, reference_cohort: str, message: str
) -> None:
    model = BayesianCohortProbabilityModel(
        sampler=_HandWrittenDrawsSampler(), reference_cohort=reference_cohort
    )
    with pytest.raises(ValueError, match=message):
        model.fit(X, y)


def test_a_cohort_without_a_child_raises() -> None:
    # Its prior center would be log 0.
    with pytest.raises(ValueError, match=r"no child is observed in cohorts \['hs'\]"):
        _model(_HandWrittenDrawsSampler()).fit(X, Y.assign(hs=0.0))


def test_x_and_y_of_different_lengths_raise() -> None:
    # A one-row X would broadcast its shares to every building silently.
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        _model(_HandWrittenDrawsSampler()).fit(X.iloc[:1], Y)


def test_a_failed_run_leaves_a_fitted_model_as_it_was() -> None:
    # A transformer, a reference or cohorts set before the sampling succeeded
    # would read the old draws with the failed run's statistics or cohorts.
    model = _model(_HandWrittenDrawsSampler(), feature_transformer=_centered()).fit(
        X, Y
    )
    before = model.predict(X)

    with pytest.raises(RuntimeError, match="sampling failed"):
        model.set_params(sampler=_FailingSampler(), reference_cohort="kg").fit(
            X + 5.0, Y[["hs", "kg", "el"]]
        )

    pd.testing.assert_frame_equal(model.predict(X), before)


def test_fit_builds_fresh_writable_float_arrays() -> None:
    # torch.as_tensor warns on the read-only arrays pandas 3 gives, and an
    # integer X would break the matrix product with the float coefficients.
    sampler = _HandWrittenDrawsSampler()

    _model(sampler).fit(X.round().astype(int), Y.astype(int))

    inputs = _recorded_inputs(sampler)
    for array in (inputs.X, inputs.counts):
        assert array.dtype == np.float64
        assert array.flags.writeable
    assert not np.shares_memory(inputs.X, X.to_numpy())


# The recovery case: the true values are what the real training buildings
# show, the fit of this step on the 913 training buildings with these same
# columns. That fit had high school as the reference; each value here is
# converted exactly to elementary (kindergarten: γ_kg - γ_el; high school:
# -γ_el), then rounded. The intercepts are the logits at zero features, not
# the log ratios of the training shares (about -0.34 and -0.11): the daycare
# column and the indicators are not centered.
COHORTS = ["n_kindergarten", "n_elementary", "n_highschool"]
TRUE_REFERENCE = "n_elementary"
TRUE_INTERCEPTS = {"n_kindergarten": -0.66, "n_highschool": 0.23}
TRUE_COEFFICIENTS = pd.DataFrame(
    {
        "n_kindergarten": {
            "ses": 0.01,
            "avg_household_size": -0.05,
            "median_age": -0.15,
            "4_rooms_share": -0.07,
            "5_rooms_share": -0.06,
            "6_rooms_share": 0.01,
            "n_daycares_500m": 0.06,
            "school_status_existing": -0.02,
            "school_status_planned": 0.20,
            "project_type_new_area": 0.27,
            "4_rooms_share_x_n_daycares_500m": 0.01,
            "5_rooms_share_x_n_daycares_500m": 0.00,
            "6_rooms_share_x_n_daycares_500m": -0.05,
        },
        "n_highschool": {
            "ses": 0.02,
            "avg_household_size": 0.04,
            "median_age": 0.14,
            "4_rooms_share": -0.01,
            "5_rooms_share": 0.07,
            "6_rooms_share": 0.06,
            "n_daycares_500m": -0.06,
            "school_status_existing": -0.03,
            "school_status_planned": -0.34,
            "project_type_new_area": -0.31,
            "4_rooms_share_x_n_daycares_500m": 0.00,
            "5_rooms_share_x_n_daycares_500m": -0.02,
            "6_rooms_share_x_n_daycares_500m": 0.01,
        },
    }
)  # (13 features, 2 free cohorts)
# ξ, the training fit's (log ξ = 5.07): a building follows its expected shares
# closely, its kindergarten count about 10% noisier than pure chance.
TRUE_CONCENTRATION = 160.0


def _real_probability_feature_transformer() -> FeatureTransformer:
    """The transformer of the real probability step's 13 columns, as notebook 03's probability__room_share_x_daycare."""
    room_shares = ["4_rooms_share", "5_rooms_share", "6_rooms_share"]
    categories = {
        "school_status": ("none", "existing", "planned"),
        "project_type": ("urban_renewal", "new_area"),
    }
    return FeatureTransformer(
        column_plans=(
            (
                Plan(name="standardize", transforms=(Standardize(),)),
                ["ses", "avg_household_size", "median_age"],
            ),
            (
                Plan(
                    name="center_scale_by_0.1",
                    transforms=(Center(), DomainScale(scale=0.1)),
                ),
                room_shares,
            ),
            (
                # Uncentered: 0 is no daycare, where each share's main effect is read.
                Plan(name="scale_by_2", transforms=(DomainScale(scale=2.0),)),
                ["n_daycares_500m"],
            ),
            (
                Plan(
                    name="one_hot_drop_first",
                    transforms=(OneHot(categories=categories, drop="first"),),
                ),
                list(categories),
            ),
        ),
        interactions=tuple(
            Interaction(left=share, right="n_daycares_500m") for share in room_shares
        ),
    )


def _assert_the_diagnostics_meet_the_limits(
    model: BayesianCohortProbabilityModel,
) -> None:
    """The limits a fit must meet to count."""
    print(model.diagnostics_)
    assert model.diagnostics_.worst_r_hat <= 1.01
    assert model.diagnostics_.smallest_effective_sample_size >= 400
    assert model.diagnostics_.n_divergences == 0


@pytest.mark.slow
def test_the_fit_recovers_the_values_the_counts_were_simulated_with() -> None:
    # Real-looking buildings keep their number of children; only how the
    # children divide into cohorts is drawn, from the step's own equation with
    # known values.
    buildings = simulated_buildings(n_buildings=913, random_state=0)
    features = _real_probability_feature_transformer().fit_transform(buildings)
    children = buildings[COHORTS].sum(axis=1).to_numpy(dtype=int)  # (n,)
    free_cohorts = [cohort for cohort in COHORTS if cohort != TRUE_REFERENCE]
    counts = simulate_cohort_counts(
        features=features.to_numpy(dtype=float),
        totals=children,
        intercepts=np.array([TRUE_INTERCEPTS[cohort] for cohort in free_cohorts]),
        # By name, in the features' order: a misspelled column raises.
        coefficients=TRUE_COEFFICIENTS.loc[features.columns, free_cohorts].to_numpy(),
        concentration=TRUE_CONCENTRATION,
        rng=np.random.default_rng(0),
    )  # (n, 3): the free cohorts, then the reference
    # In y's usual order, the reference in the middle.
    y = pd.DataFrame(
        counts, columns=[*free_cohorts, TRUE_REFERENCE], index=features.index
    )[COHORTS]

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianCohortProbabilityModel(
        sampler=NutsSampler(), reference_cohort=TRUE_REFERENCE
    ).fit(features, y)

    truth: dict[str, float] = {}
    draws: dict[str, np.ndarray] = {}
    # The draws' cohort axis, in order.
    for i, cohort in enumerate(model.free_cohorts_):
        truth[f"intercept[{cohort}]"] = TRUE_INTERCEPTS[cohort]
        draws[f"intercept[{cohort}]"] = model.parameter_draws_[
            "probability_intercepts"
        ][:, i]
        for j, feature in enumerate(model.feature_names_):
            truth[f"{feature}[{cohort}]"] = TRUE_COEFFICIENTS.loc[feature, cohort]
            draws[f"{feature}[{cohort}]"] = model.parameter_draws_[
                "probability_coefficients"
            ][:, j, i]
    truth["log(concentration)"] = np.log(TRUE_CONCENTRATION)
    draws["log(concentration)"] = model.parameter_draws_[
        "probability_log_concentration"
    ]
    posterior = posterior_beside_truth(pd.Series(truth), pd.DataFrame(draws))
    print(posterior.round(4).to_string())

    # Each true value within 3 posterior standard deviations of the posterior
    # mean: a correct model fails this about 7.5% of the time over 29 values,
    # a little more since the prior pulls the largest coefficients (about
    # ±0.3) some 0.2 SD toward 0; a wrong sign or a missing term is tens of
    # deviations off.
    assert len(posterior) == 29
    assert (posterior["sds_off"].abs() < 3).all()
    _assert_the_diagnostics_meet_the_limits(model)
