"""The Bayesian probability step: its Pyro model against the equations written with scipy, its fit and predict, its neighborhood effect, and its recovery of known values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, NoReturn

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
from age_group_prediction.modeling.bayesian import (
    NeighborhoodEffect,
    NutsDiagnostics,
    NutsSampler,
)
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

# J = 3 neighborhoods, ids 20, 10, 30 in order of first appearance, so their
# indices 0, 1, 2 differ from the ids. Integers: the ids that would silently
# become a feature if their column reached the design matrix.
NEIGHBORHOOD_IDS = np.array([20, 10, 30])[np.arange(N_ROWS) % 3]  # (n_rows,)
NEIGHBORHOOD_INDICES = np.arange(N_ROWS) % 3  # (n_rows,)
# The id column first, so a column picked by position would be the ids.
X_WITH_NEIGHBORHOODS = pd.DataFrame({"neighborhood_id": NEIGHBORHOOD_IDS, **X})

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
    # Read only by a model fitted with the neighborhood effect: σ_v, (D, K - 1),
    # different per draw and per free cohort, so a swapped axis changes the
    # numbers; and z, (D, J, K - 1).
    "probability_neighborhood_scale": np.array([[0.5, 1.5], [2.0, 0.3]]),
    "probability_neighborhood_standardized_effects": np.array(
        [
            [[1.0, -0.5], [-1.0, 0.2], [0.4, 0.8]],
            [[0.3, -0.7], [0.2, 0.6], [-0.6, -0.1]],
        ]
    ),
}
# v per draw, neighborhood and free cohort, (D, J, K - 1): each draw's σ_v,
# one per free cohort, meets that draw's z of every neighborhood.
NEIGHBORHOOD_EFFECTS = (
    DRAWS["probability_neighborhood_scale"][:, None, :]
    * DRAWS["probability_neighborhood_standardized_effects"]
)
# v at each row's neighborhood, (D, n_rows, K - 1)
NEIGHBORHOOD_EFFECTS_PER_ROW = NEIGHBORHOOD_EFFECTS[:, NEIGHBORHOOD_INDICES]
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


def _with_neighborhoods(
    unseen_neighborhoods: Literal["error", "zero", "drawn"] = "error",
    level: Literal["hierarchical", "fixed_effects"] = "hierarchical",
) -> BayesianCohortProbabilityModel:
    """A model with the probability step's neighborhood effect on the hand-written draws, ids in ``neighborhood_id``."""
    return BayesianCohortProbabilityModel(
        sampler=_HandWrittenDrawsSampler(),
        reference_cohort=REFERENCE,
        neighborhood_effect=NeighborhoodEffect(
            step="probability", level=level, unseen_neighborhoods=unseen_neighborhoods
        ),
        neighborhood_column="neighborhood_id",
    )


def _recorded_inputs(sampler: _HandWrittenDrawsSampler) -> ProbabilityInputs:
    (inputs,) = sampler.model_args_
    assert isinstance(inputs, ProbabilityInputs)
    return inputs


def _expected_shares(
    features: np.ndarray, neighborhood_effects_per_row: np.ndarray | None = None
) -> np.ndarray:
    """The mean over the two draws of p_b, (n_rows, 3) in y's order kg, el, hs, written out.

    ``neighborhood_effects_per_row``, (D, n_rows, 2), is each row's v per
    draw, added to the logits before the softmax; None: no effect.
    """
    shares_per_draw = []
    for draw, (intercepts, coefficients) in enumerate(
        zip(
            DRAWS["probability_intercepts"],
            DRAWS["probability_coefficients"],
            strict=True,
        )
    ):
        free_logits = intercepts + features @ coefficients  # (n_rows, 2): kg, hs
        if neighborhood_effects_per_row is not None:
            free_logits = free_logits + neighborhood_effects_per_row[draw]
        # The reference el's logit 0 in the middle, as in y.
        exp_kg = np.exp(free_logits[:, 0])
        exp_el = np.ones(len(features))
        exp_hs = np.exp(free_logits[:, 1])
        total = exp_kg + exp_el + exp_hs
        shares_per_draw.append(
            np.column_stack((exp_kg, exp_el, exp_hs)) / total[:, None]
        )
    return (shares_per_draw[0] + shares_per_draw[1]) / 2


@pytest.mark.parametrize(
    "with_neighborhoods", [False, True], ids=["ignored", "neighborhood effect"]
)
def test_the_log_density_equals_section_3_written_with_scipy(
    with_neighborhoods: bool,
) -> None:
    counts = COUNTS[:, FIT_ORDER]  # kg, hs, el: the reference last
    children_per_cohort = counts.sum(axis=0)
    centers = np.log(children_per_cohort[:2] / children_per_cohort[2])
    neighborhood_effect = None
    if with_neighborhoods:
        neighborhood_effect = NeighborhoodEffect(step="probability").fit(
            NEIGHBORHOOD_IDS
        )
    inputs = ProbabilityInputs(
        X=FEATURES,
        neighborhood_effect=neighborhood_effect,
        neighborhood_indices=NEIGHBORHOOD_INDICES if with_neighborhoods else None,
        intercept_prior_centers=centers,
        counts=counts,
    )
    intercepts = np.array([-0.3, 0.2])  # (K - 1,)
    coefficients = DRAWS["probability_coefficients"][0]  # (P, K - 1)
    log_concentration = 4.0

    parameters = {
        "probability_intercepts": torch.as_tensor(intercepts),
        "probability_coefficients": torch.as_tensor(coefficients),
        "probability_log_concentration": torch.tensor(log_concentration),
    }
    if with_neighborhoods:
        # One draw of σ_v, (K - 1,), and z, (J, K - 1).
        scales = DRAWS["probability_neighborhood_scale"][0]
        standardized_effects = DRAWS["probability_neighborhood_standardized_effects"][0]
        parameters["probability_neighborhood_scale"] = torch.as_tensor(scales)
        parameters["probability_neighborhood_standardized_effects"] = torch.as_tensor(
            standardized_effects
        )
    conditioned = poutine.condition(
        BayesianCohortProbabilityModel.pyro_model, data=parameters
    )
    pyro_log_density = poutine.trace(conditioned).get_trace(inputs).log_prob_sum()

    # The equations with the prior numbers written out, not the module's constants.
    free_logits = intercepts + FEATURES @ coefficients  # (n_rows, 2)
    neighborhood_prior = 0.0
    if with_neighborhoods:
        # v_j[b],k = σ_v,k z_j[b],k at each row's neighborhood, (n_rows, 2).
        free_logits = (
            free_logits + (scales * standardized_effects)[NEIGHBORHOOD_INDICES]
        )
        # Each σ_v,k ~ HalfNormal(0.5) and each z_j,k ~ N(0, 1).
        neighborhood_prior = (
            stats.halfnorm.logpdf(scales, scale=0.5).sum()
            + stats.norm.logpdf(standardized_effects).sum()
        )
    exp_logits = np.column_stack((np.exp(free_logits), np.ones(N_ROWS)))  # (n_rows, 3)
    shares = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # p_b
    expected = (
        neighborhood_prior
        + stats.norm.logpdf(intercepts, centers, 0.5).sum()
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


@pytest.mark.parametrize("with_effect", [False, True], ids=["ignored", "effect"])
def test_the_id_column_never_enters_the_design_matrix(with_effect: bool) -> None:
    # Without a transformer X is the design matrix itself, so only the
    # model's own drop keeps the integer ids out of it.
    sampler = _HandWrittenDrawsSampler()
    neighborhood_effect = (
        NeighborhoodEffect(step="probability") if with_effect else None
    )

    model = BayesianCohortProbabilityModel(
        sampler=sampler,
        reference_cohort=REFERENCE,
        neighborhood_effect=neighborhood_effect,
        neighborhood_column="neighborhood_id",
    ).fit(X_WITH_NEIGHBORHOODS, Y)

    np.testing.assert_array_equal(_recorded_inputs(sampler).X, FEATURES)  # (n_rows, 4)
    assert model.feature_names_ == ["a", "b", "c", "d"]


def test_fit_hands_the_sampler_each_rows_neighborhood_index_and_a_fitted_copy_of_the_effect() -> (
    None
):
    sampler = _HandWrittenDrawsSampler()
    neighborhood_effect = NeighborhoodEffect(step="probability")

    model = BayesianCohortProbabilityModel(
        sampler=sampler,
        reference_cohort=REFERENCE,
        neighborhood_effect=neighborhood_effect,
        neighborhood_column="neighborhood_id",
    ).fit(X_WITH_NEIGHBORHOODS, Y)

    inputs = _recorded_inputs(sampler)
    # Indices, not ids, in order of first appearance: 20 → 0, 10 → 1, 30 → 2.
    np.testing.assert_array_equal(inputs.neighborhood_indices, NEIGHBORHOOD_INDICES)
    assert inputs.neighborhood_effect is model.neighborhood_effect_
    assert model.neighborhood_effect_ is not None
    assert model.neighborhood_effect_.neighborhood_ids_.tolist() == [20, 10, 30]
    # A fitted copy: the setting stays unfitted, for the next fit.
    assert not hasattr(neighborhood_effect, "neighborhood_ids_")


def test_without_a_neighborhood_effect_the_sampler_gets_none() -> None:
    sampler = _HandWrittenDrawsSampler()

    BayesianCohortProbabilityModel(
        sampler=sampler,
        reference_cohort=REFERENCE,
        neighborhood_column="neighborhood_id",
    ).fit(X_WITH_NEIGHBORHOODS, Y)

    inputs = _recorded_inputs(sampler)
    assert inputs.neighborhood_effect is None
    assert inputs.neighborhood_indices is None


@pytest.mark.parametrize(
    ("neighborhood_effect", "neighborhood_column", "message"),
    [
        (NeighborhoodEffect(step="probability"), None, "needs neighborhood_column"),
        (
            NeighborhoodEffect(step="total"),
            "neighborhood_id",
            "needs step='probability'",
        ),
    ],
    ids=["no column", "another step"],
)
def test_a_neighborhood_effect_without_a_column_or_of_another_step_raises(
    neighborhood_effect: NeighborhoodEffect,
    neighborhood_column: str | None,
    message: str,
) -> None:
    model = BayesianCohortProbabilityModel(
        sampler=_HandWrittenDrawsSampler(),
        reference_cohort=REFERENCE,
        neighborhood_effect=neighborhood_effect,
        neighborhood_column=neighborhood_column,
    )
    with pytest.raises(ValueError, match=message):
        model.fit(X_WITH_NEIGHBORHOODS, Y)


def test_predict_adds_each_rows_neighborhood_effect_per_draw_before_the_softmax() -> (
    None
):
    model = _with_neighborhoods().fit(X_WITH_NEIGHBORHOODS, Y)

    predictions = model.predict(X_WITH_NEIGHBORHOODS)

    np.testing.assert_allclose(
        predictions.to_numpy(),
        _expected_shares(FEATURES, NEIGHBORHOOD_EFFECTS_PER_ROW),
        rtol=1e-12,
    )
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0, rtol=1e-12)
    # As fitted, not as currently set.
    model.set_params(neighborhood_effect=None, neighborhood_column=None)
    pd.testing.assert_frame_equal(model.predict(X_WITH_NEIGHBORHOODS), predictions)


@pytest.mark.parametrize(
    ("level", "seen_effects_per_row"),
    [
        # σ_v z per draw at each row's neighborhood, (D, n_rows, K - 1)
        ("hierarchical", NEIGHBORHOOD_EFFECTS_PER_ROW),
        # z itself: σ is 1, and the hand-written σ draws are not read
        (
            "fixed_effects",
            DRAWS["probability_neighborhood_standardized_effects"][
                :, NEIGHBORHOOD_INDICES
            ],
        ),
    ],
    ids=["hierarchical", "fixed effects"],
)
def test_an_unseen_neighborhood_gets_the_features_shares_under_zero(
    level: Literal["hierarchical", "fixed_effects"], seen_effects_per_row: np.ndarray
) -> None:
    # Under "zero" an unseen neighborhood gets no effect, so its rows get the
    # features' shares; the seen ones keep theirs. The other rules are the
    # effect's own tests.
    model = _with_neighborhoods(unseen_neighborhoods="zero", level=level).fit(
        X_WITH_NEIGHBORHOODS, Y
    )
    new_rows = X_WITH_NEIGHBORHOODS.assign(
        neighborhood_id=np.where(np.arange(N_ROWS) < 10, 40, NEIGHBORHOOD_IDS)
    )

    predictions = model.predict(new_rows)

    # The first 10 rows' effect replaced by 0, (D, n_rows, K - 1).
    neighborhood_effects_per_row = seen_effects_per_row.copy()
    neighborhood_effects_per_row[:, :10] = 0.0
    np.testing.assert_allclose(
        predictions.to_numpy(),
        _expected_shares(FEATURES, neighborhood_effects_per_row),
        rtol=1e-12,
    )
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0, rtol=1e-12)


def test_a_failed_run_leaves_the_neighborhood_effect_as_it_was() -> None:
    # Set before the sampling, the failed run's ids would map the old draws'
    # effects to other neighborhoods.
    model = _with_neighborhoods().fit(X_WITH_NEIGHBORHOODS, Y)
    before = model.predict(X_WITH_NEIGHBORHOODS)
    # The ids in another order of first appearance: 20, 30, 10.
    reordered = X_WITH_NEIGHBORHOODS.iloc[::-1]

    with pytest.raises(RuntimeError, match="sampling failed"):
        model.set_params(sampler=_FailingSampler()).fit(reordered, Y)

    pd.testing.assert_frame_equal(model.predict(X_WITH_NEIGHBORHOODS), before)


# The recovery case: the true values are what the real training buildings
# show, the fit of this step on the 913 training buildings with these same
# columns. That fit had high school as the reference; each value here is
# converted exactly to elementary (kindergarten: γ_kg - γ_el; high school:
# -γ_el), then rounded. The intercepts are the logits at zero features, not
# the log ratios of the training shares (about -0.34 and -0.11): the daycare
# column and the indicators are not centered.
COHORTS = ["n_kindergarten", "n_elementary", "n_highschool"]
TRUE_REFERENCE = "n_elementary"
# The free cohorts in y's order: the draws' cohort axis, and the columns of
# the simulated counts before the reference.
FREE_COHORTS = [cohort for cohort in COHORTS if cohort != TRUE_REFERENCE]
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


def _real_buildings() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """913 real-looking buildings, as many as the training rows.

    The buildings themselves, the real probability step's 13 features
    (n, 13), and each building's number of children (n,), which it keeps:
    only how its children divide into cohorts is drawn by each test.
    """
    buildings = simulated_buildings(n_buildings=913, random_state=0)
    features = _real_probability_feature_transformer().fit_transform(buildings)
    children = buildings[COHORTS].sum(axis=1).to_numpy(dtype=int)  # (n,)
    return buildings, features, children


def _simulated_y(
    features: pd.DataFrame,
    children: np.ndarray,
    neighborhood_effects: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Cohort counts drawn from the step's own equation with the true values, (n, 3), in y's usual order.

    ``neighborhood_effects`` is each building's v_j[b],k, (n, 2), its columns
    in ``FREE_COHORTS``' order.
    """
    counts = simulate_cohort_counts(
        features=features.to_numpy(dtype=float),
        totals=children,
        intercepts=np.array([TRUE_INTERCEPTS[cohort] for cohort in FREE_COHORTS]),
        # By name, in the features' order: a misspelled column raises.
        coefficients=TRUE_COEFFICIENTS.loc[features.columns, FREE_COHORTS].to_numpy(),
        neighborhood_effects=neighborhood_effects,
        concentration=TRUE_CONCENTRATION,
        rng=rng,
    )  # (n, 3): the free cohorts, then the reference
    # In y's usual order, the reference in the middle.
    return pd.DataFrame(
        counts, columns=[*FREE_COHORTS, TRUE_REFERENCE], index=features.index
    )[COHORTS]


def _intercepts_coefficients_and_concentration(
    model: BayesianCohortProbabilityModel,
) -> tuple[pd.Series, pd.DataFrame]:
    """The true γ0, γ and log ξ by name, and their draws, one column each, (n_draws, 29)."""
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
    return pd.Series(truth), pd.DataFrame(draws)


@pytest.mark.slow
def test_the_fit_recovers_the_values_the_counts_were_simulated_with() -> None:
    # Real-looking buildings keep their number of children; only how the
    # children divide into cohorts is drawn, from the step's own equation with
    # known values.
    _, features, children = _real_buildings()
    y = _simulated_y(
        features,
        children,
        neighborhood_effects=np.zeros((len(features), len(FREE_COHORTS))),
        rng=np.random.default_rng(0),
    )

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianCohortProbabilityModel(
        sampler=NutsSampler(), reference_cohort=TRUE_REFERENCE
    ).fit(features, y)

    truth, draws = _intercepts_coefficients_and_concentration(model)
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())

    # Each true value within 3 posterior standard deviations of the posterior
    # mean: a correct model fails this about 7.5% of the time over 29 values,
    # a little more since the prior pulls the largest coefficients (about
    # ±0.3) some 0.2 SD toward 0; a wrong sign or a missing term is tens of
    # deviations off.
    assert len(posterior) == 29
    assert (posterior["sds_off"].abs() < 3).all()
    _assert_the_diagnostics_meet_the_limits(model)


# σ_v, the same for both free cohorts. The real training buildings show a
# spread of about 0.02-0.04, which their data cannot tell from 0: a
# typical neighborhood's ~210 children know its log-odds to only about ±0.19, so a
# fit could neither find such a spread nor miss it. 0.20, about 7 times the
# real one, is what those children can reveal: each neighborhood's estimate
# is pulled about halfway to 0, as in the total's case. It is a typical value
# under σ_v's prior, HalfNormal(0.5) (its 31st percentile).
TRUE_NEIGHBORHOOD_SCALE = 0.20


def _neighborhood_case() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The real buildings with their ids, counts simulated with a neighborhood effect, and the true effects.

    Returns X with the ``neighborhood_id`` column, y, and the true
    v_j,k = σ_v z_j,k, one row per id and one column per free cohort, (J, 2).
    """
    buildings, features, children = _real_buildings()
    neighborhood_ids = buildings["neighborhood_id"].to_numpy()  # (n,)
    rng = np.random.default_rng(0)
    # The true v_j,k, indexed by the sorted ids, not in the fit's order of
    # first appearance, so a match by position would fail.
    sorted_ids = np.unique(neighborhood_ids)
    true_effects = pd.DataFrame(
        TRUE_NEIGHBORHOOD_SCALE
        * rng.standard_normal((len(sorted_ids), len(FREE_COHORTS))),
        index=sorted_ids,
        columns=FREE_COHORTS,
    )
    y = _simulated_y(
        features,
        children,
        # Each building's v_j[b],k, (n, 2), looked up by its id.
        neighborhood_effects=true_effects.loc[neighborhood_ids].to_numpy(),
        rng=rng,
    )
    return features.assign(neighborhood_id=neighborhood_ids), y, true_effects


def _coverage_and_correlation_of_the_effects(
    model: BayesianCohortProbabilityModel, true_effects: pd.DataFrame
) -> pd.DataFrame:
    """How well the fitted v_j,k find the true ones, per free cohort, matched by id and by cohort name.

    One row per free cohort: the share of the true v_j,k inside their 95%
    posterior intervals, the intervals' mean width, and the correlation of the
    posterior means with the true v_j,k.
    """
    neighborhood_effect = model.neighborhood_effect_
    assert neighborhood_effect is not None
    # v per draw, fitted neighborhood and free cohort, (n_draws, J, 2), in the
    # fit's orders.
    effect_draws = neighborhood_effect.predict_draws(
        model.parameter_draws_, neighborhood_effect.neighborhood_ids_
    )
    rows = {}
    for i, cohort in enumerate(model.free_cohorts_):
        cohort_draws = effect_draws[:, :, i]  # (n_draws, J)
        lower, upper = np.quantile(cohort_draws, [0.025, 0.975], axis=0)  # (J,) each
        # The true v in the same order, matched by id and cohort name, (J,).
        fitted_true_effects = true_effects.loc[
            neighborhood_effect.neighborhood_ids_, cohort
        ].to_numpy()
        rows[cohort] = {
            "coverage": np.mean(
                (lower <= fitted_true_effects) & (fitted_true_effects <= upper)
            ),
            "mean_interval_width": np.mean(upper - lower),
            # Wide intervals cover the truth even when matched to the wrong
            # ids; the posterior means' correlation with the truth would then
            # be about 0.
            "correlation": np.corrcoef(cohort_draws.mean(axis=0), fitted_true_effects)[
                0, 1
            ],
        }
    table = pd.DataFrame(rows).T  # one row per free cohort
    print(f"{len(neighborhood_effect.neighborhood_ids_)} neighborhoods")
    print(table.round(3).to_string())
    return table


@pytest.mark.slow
def test_the_hierarchical_fit_recovers_the_spreads_and_each_neighborhoods_effects() -> (
    None
):
    X_with_ids, y, true_effects = _neighborhood_case()

    # The defaults: 4 chains of 500 warmup + 500 draws.
    model = BayesianCohortProbabilityModel(
        sampler=NutsSampler(),
        reference_cohort=TRUE_REFERENCE,
        neighborhood_effect=NeighborhoodEffect(step="probability"),
        neighborhood_column="neighborhood_id",
    ).fit(X_with_ids, y)

    truth, draws = _intercepts_coefficients_and_concentration(model)
    scale_names = [f"neighborhood scale[{cohort}]" for cohort in model.free_cohorts_]
    for i, name in enumerate(scale_names):
        truth[name] = TRUE_NEIGHBORHOOD_SCALE
        draws[name] = model.parameter_draws_["probability_neighborhood_scale"][:, i]
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())
    effects = _coverage_and_correlation_of_the_effects(model, true_effects)

    # A correct model fails this case about 10% of the time: about 8% from the
    # 3-SD rule over 31 values, about 1% per cohort from the coverage rule.
    # Each single value within 3 posterior standard deviations.
    assert len(posterior) == 31
    assert (posterior["sds_off"].abs() < 3).all()
    # Each σ_v learned from the data: a σ_v left at its wide prior (mean 0.40,
    # SD 0.30) would pass the rule above but not this one.
    scales = posterior.loc[scale_names]
    assert (scales["posterior_mean"] > 3 * scales["posterior_sd"]).all()
    # Per free cohort, the 149 effects: a correct model's 95% interval misses
    # 5% of the time, so each inside would fail a correct model; at least 90%
    # inside does not. And found, not only covered: a correlation of about
    # 0.55-0.7 if found, about 0 if matched to the wrong neighborhoods.
    assert (effects["coverage"] >= 0.90).all()
    assert (effects["correlation"] > 0.3).all()
    _assert_the_diagnostics_meet_the_limits(model)


@pytest.mark.slow
def test_the_fixed_effects_fit_recovers_the_values_and_each_neighborhoods_effects() -> (
    None
):
    # The hierarchical case's buildings, counts and true effects
    # (σ_v = 0.20), fitted with σ fixed at 1: each neighborhood free.
    X_with_ids, y, true_effects = _neighborhood_case()

    # 4 chains of 1,500 warmup + 500 draws, with a dense mass matrix: the
    # intercepts and the neighborhood-level coefficients trade off against the
    # free effects, along directions the default diagonal one barely moves
    # along. NUTS learns the dense matrix from the warmup's last window, which
    # must hold more draws than the 327 parameters: 1,000 at 1,500 steps, only
    # 200 at the default 500 (which passed, but at R-hat 1.0066 against 1.0018).
    model = BayesianCohortProbabilityModel(
        sampler=NutsSampler(full_mass=True, n_warmup=1500),
        reference_cohort=TRUE_REFERENCE,
        neighborhood_effect=NeighborhoodEffect(
            step="probability", level="fixed_effects"
        ),
        neighborhood_column="neighborhood_id",
    ).fit(X_with_ids, y)

    truth, draws = _intercepts_coefficients_and_concentration(model)
    posterior = posterior_beside_truth(truth, draws)
    print(posterior.round(4).to_string())
    effects = _coverage_and_correlation_of_the_effects(model, true_effects)

    # σ is the constant 1, not a parameter: without this, a level that was
    # silently ignored would pass every rule below.
    assert "probability_neighborhood_scale" not in model.parameter_draws_
    # A correct model fails this case about 9% of the time: about 7.5% from
    # the 3-SD rule over 29 values, about 1% per cohort from the coverage rule.
    # Each single value within 3 posterior standard deviations (29 values).
    # The free effects can take over the intercepts' and the
    # neighborhood-level features' job, so their posteriors are wide, and on
    # them this rule is weak.
    assert len(posterior) == 29
    assert (posterior["sds_off"].abs() < 3).all()
    # Per free cohort, as in the hierarchical case.
    assert (effects["coverage"] >= 0.90).all()
    assert (effects["correlation"] > 0.3).all()
    _assert_the_diagnostics_meet_the_limits(model)
