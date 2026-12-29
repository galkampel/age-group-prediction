"""The neighborhood effect as a Pyro sub-module, without a fit: ids to indices (the fitted transformer), each building's effect and its log density against scipy at both levels (hierarchical, fixed effects), one effect or one per cohort, the unseen rules."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import (
    NeighborhoodEffect,
    NeighborhoodIndexTransformer,
)

import torch
from pyro import poutine

# isort: on

# Hand-set values for J = 4 seen neighborhoods: σ_u not 1 and every z
# different, so a building reading another neighborhood's effect, or σ_u
# dropped, changes the result. At the fixed level SCALE is conditioned on too:
# a σ sampled there by mistake would give SCALE z, not s z.
# One effect per neighborhood (the default), so σ_u is (1,) and z (J, 1).
SCALE = np.array([0.3])  # σ_u: (1,)
STANDARDIZED_EFFECTS = np.array([[0.5], [-1.2], [0.8], [2.0]])  # z: (J, 1)
EFFECTS = SCALE * STANDARDIZED_EFFECTS  # u_j: (J, 1)
J = len(STANDARDIZED_EFFECTS)
# Two effects per neighborhood (the concentration step's free cohorts): a scale
# per cohort and z different per cohort and per neighborhood, so cohorts
# swapped or a donor per cohort change the result.
COHORT_SCALES = np.array([0.3, 0.7])  # σ_v: (2,)
COHORT_STANDARDIZED_EFFECTS = np.array(  # z: (J, 2)
    [[0.5, -0.3], [-1.2, 0.9], [0.8, 1.6], [2.0, -0.4]]
)
COHORT_EFFECTS = COHORT_SCALES * COHORT_STANDARDIZED_EFFECTS  # v_j,k: (J, 2)


def _conditioned_trace(
    effect: NeighborhoodEffect,
    neighborhood_indices: list[int],
    donors: list[int] | None = None,
) -> poutine.Trace:
    """The effect's trace at the hand-set σ and z (and donors, if given).

    The one-effect values, or the per-cohort ones when the effect has two.
    """
    if effect.effects_per_neighborhood == 1:
        scale, standardized_effects = SCALE, STANDARDIZED_EFFECTS
    else:
        scale, standardized_effects = COHORT_SCALES, COHORT_STANDARDIZED_EFFECTS
    data = {
        "neighborhood_scale": torch.tensor(scale),
        "neighborhood_standardized_effects": torch.tensor(standardized_effects),
    }
    if donors is not None:
        data["unseen_neighborhood_donors"] = torch.tensor(donors)
    conditioned = poutine.condition(effect, data=data)
    return poutine.trace(conditioned).get_trace(torch.tensor(neighborhood_indices))


def _returned_effects(trace: poutine.Trace) -> np.ndarray:
    """The effects ``forward`` returned in ``trace``, a row per building."""
    value = trace.nodes["_RETURN"]["value"]
    assert isinstance(value, torch.Tensor)  # a trace value is typed Any | None
    return value.numpy()


def test_the_seen_ids_are_the_training_ids_once_each_in_order_of_first_appearance() -> (
    None
):
    transformer = NeighborhoodIndexTransformer().fit(["N_20", "N_10", "N_20", "N_30"])

    assert transformer.seen_neighborhood_ids_.tolist() == ["N_20", "N_10", "N_30"]
    assert transformer.n_neighborhoods_ == 3


def test_seen_ids_get_their_position_and_unseen_ids_the_next_numbers() -> None:
    training_ids = ["N_20", "N_10", "N_20", "N_30"]
    transformer = NeighborhoodIndexTransformer().fit(training_ids)

    assert transformer.transform(training_ids).tolist() == [0, 1, 0, 2]
    # Each unseen id one number from J = 3 on, in order of first appearance,
    # shared by its rows.
    assert transformer.transform(["N_30", "N_99", "N_05", "N_99"]).tolist() == [
        2,
        3,
        4,
        3,
    ]


def test_a_missing_id_is_an_unseen_neighborhood_of_its_own() -> None:
    # Not -1, which would land on the last seen neighborhood, J - 1 = 2.
    transformer = NeighborhoodIndexTransformer().fit([1.0, 2.0, 3.0])

    assert transformer.transform([1.0, np.nan, 7.0]).tolist() == [0, 3, 4]


def test_missing_training_ids_are_one_seen_neighborhood() -> None:
    # None and NaN mixed are one missing neighborhood, so the stored ids stay
    # unique and a missing id finds it.
    transformer = NeighborhoodIndexTransformer().fit(
        ["N_10", None, np.nan, "N_20", None]
    )

    assert transformer.n_neighborhoods_ == 3
    assert transformer.transform([np.nan, "N_20", None]).tolist() == [1, 2, 1]


def test_a_training_nan_is_not_the_string_nan() -> None:
    # np.asarray would turn a list's NaN into the string 'nan' (no None to
    # keep the array of objects), matching the wrong id on either side.
    transformer = NeighborhoodIndexTransformer().fit(["N_10", np.nan])

    assert transformer.transform(["nan", np.nan]).tolist() == [2, 1]


def test_the_indices_follow_the_rows_order_not_a_series_index() -> None:
    transformer = NeighborhoodIndexTransformer().fit(["N_20", "N_10", "N_30"])
    # Sorted by its index, the Series would read N_99, N_20, N_30.
    rows = pd.Series(["N_30", "N_99", "N_20"], index=[12, 10, 11])

    indices = transformer.transform(rows)

    assert indices.dtype == np.int64
    assert indices.tolist() == [2, 3, 0]


def test_fit_transform_fits_on_the_rows_and_gives_their_indices() -> None:
    training_ids = pd.Series(["N_20", "N_10", "N_20"], index=[5, 3, 4])

    assert NeighborhoodIndexTransformer().fit_transform(training_ids).tolist() == [
        0,
        1,
        0,
    ]


def test_transform_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        NeighborhoodIndexTransformer().transform(["N_10"])


def test_a_clone_of_a_fitted_transformer_is_unfitted() -> None:
    # Each tuning fold clones the transformer and fits it on its own rows.
    fitted = NeighborhoodIndexTransformer().fit(["N_10", "N_20"])

    with pytest.raises(NotFittedError):
        clone(fitted).transform(["N_10"])


def test_each_building_gets_its_neighborhoods_effect() -> None:
    # Indices repeated and out of order. fixed_effects_scale is ignored at the
    # hierarchical level: u = σ_u z, not σ_u s z.
    trace = _conditioned_trace(
        NeighborhoodEffect(J, fixed_effects_scale=2.0),
        [2, 0, 2, 3, 1],
    )

    assert _returned_effects(trace) == pytest.approx(
        EFFECTS[[2, 0, 2, 3, 1]], rel=1e-12
    )


@pytest.mark.parametrize("fixed_effects_scale", [1.0, 2.0])
def test_the_fixed_level_gives_s_z_with_no_scale_site_and_normal_effects(
    fixed_effects_scale: float,
) -> None:
    # Indices repeated and out of order. At 2.0 a dropped s fails too.
    effect = NeighborhoodEffect(
        J,
        level="fixed_effects",
        fixed_effects_scale=fixed_effects_scale,
    )

    trace = _conditioned_trace(effect, [2, 0, 2, 3, 1])

    assert _returned_effects(trace) == pytest.approx(
        fixed_effects_scale * STANDARDIZED_EFFECTS[[2, 0, 2, 3, 1]], rel=1e-12
    )
    assert "neighborhood_scale" not in trace.nodes
    # s is set, not drawn: only z's N(0, 1) terms are in the density.
    assert float(trace.log_prob_sum()) == pytest.approx(
        stats.norm.logpdf(STANDARDIZED_EFFECTS).sum(), rel=1e-12
    )


@pytest.mark.parametrize("scale_prior_width", [0.5, 0.9])
def test_the_log_density_is_the_half_normal_spread_and_the_normal_effects(
    scale_prior_width: float,
) -> None:
    effect = NeighborhoodEffect(J, scale_prior_width=scale_prior_width)

    trace = _conditioned_trace(effect, [0, 1, 2, 3])

    expected = (
        stats.halfnorm.logpdf(SCALE, scale=scale_prior_width).sum()
        + stats.norm.logpdf(STANDARDIZED_EFFECTS).sum()
    )
    assert float(trace.log_prob_sum()) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("level", ["hierarchical", "fixed_effects"])
def test_each_building_gets_a_row_of_its_neighborhoods_effects_per_cohort(
    level: Literal["hierarchical", "fixed_effects"],
) -> None:
    # Indices repeated and out of order. Hierarchical: σ_v,k z_j,k, each
    # cohort its own scale; fixed effects: s z_j,k with s = 2.0, no σ site
    # (the conditioned σ_v unused).
    effect = NeighborhoodEffect(
        J,
        level=level,
        fixed_effects_scale=2.0,
        effects_per_neighborhood=2,
    )

    trace = _conditioned_trace(effect, [2, 0, 2, 3, 1])

    hierarchical = level == "hierarchical"
    effects = COHORT_EFFECTS if hierarchical else 2.0 * COHORT_STANDARDIZED_EFFECTS
    assert _returned_effects(trace) == pytest.approx(
        effects[[2, 0, 2, 3, 1]], rel=1e-12
    )  # (n, 2)
    # One HalfNormal(0.5) per cohort's σ_v (hierarchical only), N(0, 1) per z.
    expected = stats.norm.logpdf(COHORT_STANDARDIZED_EFFECTS).sum()
    if hierarchical:
        expected += stats.halfnorm.logpdf(COHORT_SCALES, scale=0.5).sum()
        # σ_v is one event of the two cohorts, not two independent sites.
        scale_distribution = trace.nodes["neighborhood_scale"]["fn"]
        assert isinstance(scale_distribution, torch.distributions.Distribution)
        assert scale_distribution.event_shape == (2,)
    else:
        assert "neighborhood_scale" not in trace.nodes
    assert float(trace.log_prob_sum()) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("handle_unseen_neighborhoods", ["zero", "drawn"])
def test_an_unseen_neighborhood_gets_a_whole_row_per_cohort(
    handle_unseen_neighborhoods: Literal["zero", "drawn"],
) -> None:
    effect = NeighborhoodEffect(
        J,
        handle_unseen_neighborhoods=handle_unseen_neighborhoods,
        effects_per_neighborhood=2,
    )
    # Two unseen neighborhoods, J and J + 1, the first on two rows; under
    # "drawn" their donors 3 and 0.
    trace = _conditioned_trace(effect, [J, 1, J + 1, J, 3], donors=[3, 0])

    if handle_unseen_neighborhoods == "zero":
        # A row of zeros: neither cohort gets an effect.
        unseen_rows = np.zeros((2, 2))
        assert "unseen_neighborhood_donors" not in trace.nodes
    else:
        # The donor's whole row, both cohorts from one seen neighborhood.
        unseen_rows = COHORT_EFFECTS[[3, 0]]
        # Drawn, not conditioned: one donor per unseen neighborhood, (U,),
        # not one per cohort, (U, 2).
        drawn_trace = _conditioned_trace(effect, [J, 1, J + 1, J, 3])
        donor_indices = drawn_trace.nodes["unseen_neighborhood_donors"]["value"]
        assert isinstance(donor_indices, torch.Tensor)  # typed Any | None
        assert donor_indices.shape == (2,)
    expected = np.stack(
        (
            unseen_rows[0],
            COHORT_EFFECTS[1],
            unseen_rows[1],
            unseen_rows[0],
            COHORT_EFFECTS[3],
        )
    )  # (n, 2)
    assert _returned_effects(trace) == pytest.approx(expected, rel=1e-12)


def test_no_seen_neighborhood_raises() -> None:
    # With J = 0 every index would read as unseen.
    with pytest.raises(ValueError, match="n_neighborhoods must be 1 or more; got 0"):
        NeighborhoodEffect(0)


def test_a_negative_index_raises() -> None:
    # torch would read -1 as the last neighborhood.
    with pytest.raises(ValueError, match="neighborhood_indices must be 0 or more"):
        NeighborhoodEffect(J)(torch.tensor([0, -1]))


@pytest.mark.parametrize("effects_per_neighborhood", [1, 2])
def test_an_unseen_neighborhood_raises_under_error_naming_the_rows(
    effects_per_neighborhood: int,
) -> None:
    effect = NeighborhoodEffect(J, effects_per_neighborhood=effects_per_neighborhood)

    with pytest.raises(ValueError, match=r"2 rows .* not seen in training.*\[1, 3\]"):
        effect(torch.tensor([0, J, 2, J + 1]))


def test_an_unknown_unseen_rule_raises() -> None:
    with pytest.raises(ValueError, match="handle_unseen_neighborhoods must be"):
        NeighborhoodEffect(
            J,
            handle_unseen_neighborhoods="nearest",  # type: ignore[arg-type]
        )


def test_an_unknown_level_raises() -> None:
    # forward would read it as fixed effects.
    with pytest.raises(ValueError, match="level must be"):
        NeighborhoodEffect(
            J,
            level="fixed",  # type: ignore[arg-type]
        )


def test_drawn_at_the_fixed_level_raises_when_built() -> None:
    with pytest.raises(ValueError, match="'drawn' needs the hierarchical level"):
        NeighborhoodEffect(
            J,
            level="fixed_effects",
            handle_unseen_neighborhoods="drawn",
        )


@pytest.mark.parametrize(
    "level, effects",
    [("hierarchical", EFFECTS), ("fixed_effects", STANDARDIZED_EFFECTS)],
)
def test_zero_gives_unseen_rows_no_effect_and_keeps_the_seen_rows(
    level: Literal["hierarchical", "fixed_effects"], effects: np.ndarray
) -> None:
    effect = NeighborhoodEffect(J, level=level, handle_unseen_neighborhoods="zero")
    # Two unseen neighborhoods, J and J + 1, the first on two rows.
    trace = _conditioned_trace(effect, [J, 1, J + 1, J, 3])

    # (n, 1): a row of one effect per building.
    expected = np.vstack(([0.0], effects[1], [0.0], [0.0], effects[3]))
    assert _returned_effects(trace) == pytest.approx(expected, rel=1e-12)
    assert "unseen_neighborhood_donors" not in trace.nodes


def test_drawn_gives_each_unseen_neighborhood_its_donors_effect() -> None:
    effect = NeighborhoodEffect(J, handle_unseen_neighborhoods="drawn")
    # Two unseen neighborhoods, J and J + 1, the first on two rows. Their
    # donors 3 and 0 differ from each other and from their own positions.
    trace = _conditioned_trace(effect, [J, 1, J + 1, J], donors=[3, 0])

    assert _returned_effects(trace) == pytest.approx(EFFECTS[[3, 1, 0, 3]], rel=1e-12)
    # Each seen neighborhood equally likely.
    donor_distribution = trace.nodes["unseen_neighborhood_donors"]["fn"]
    assert isinstance(donor_distribution, torch.distributions.Categorical)
    # (U, J): the plate repeats the uniform probabilities per unseen neighborhood.
    assert donor_distribution.probs.numpy() == pytest.approx(np.full((2, J), 1 / J))


@pytest.mark.parametrize("effects_per_neighborhood", [1, 2])
@pytest.mark.parametrize("handle_unseen_neighborhoods", ["drawn", "zero"])
def test_each_draw_reads_its_own_effects(
    handle_unseen_neighborhoods: Literal["drawn", "zero"],
    effects_per_neighborhood: int,
) -> None:
    # Three draws of σ_u, z and the donors, as Predictive(parallel=True) passes
    # them: (3, 1, k), (3, J, k) and (3, U), with U = 2 unseen neighborhoods and
    # other donors in each draw. Reading one draw's effects or donors in
    # another changes the result.
    if effects_per_neighborhood == 1:
        scales = np.array([[[0.3]], [[0.5]], [[0.9]]])  # (3, 1, 1)
        first_draw_effects = STANDARDIZED_EFFECTS  # (J, 1)
    else:
        scales = np.array([[[0.3, 0.6]], [[0.5, 0.2]], [[0.9, 0.4]]])  # (3, 1, 2)
        first_draw_effects = COHORT_STANDARDIZED_EFFECTS  # (J, 2)
    standardized_effects = np.stack(
        (first_draw_effects, -2 * first_draw_effects, first_draw_effects + 1)
    )  # (3, J, k)
    donors = np.array([[2, 0], [1, 3], [3, 2]])  # (3, U)
    effect = NeighborhoodEffect(
        J,
        handle_unseen_neighborhoods=handle_unseen_neighborhoods,
        effects_per_neighborhood=effects_per_neighborhood,
    )
    conditioned = poutine.condition(
        effect,
        data={
            "neighborhood_scale": torch.tensor(scales),
            "neighborhood_standardized_effects": torch.tensor(standardized_effects),
            "unseen_neighborhood_donors": torch.tensor(donors),
        },
    )

    # Rows in neighborhoods 3, J, 0, J + 1, J; J and J + 1 are unseen.
    indices = [3, J, 0, J + 1, J]
    trace = poutine.trace(conditioned).get_trace(torch.tensor(indices))

    expected = []
    for draw_effects, draw_donors in zip(
        scales * standardized_effects, donors, strict=True
    ):
        unseen_effects = (
            draw_effects[draw_donors]
            if handle_unseen_neighborhoods == "drawn"
            else np.zeros_like(draw_effects[draw_donors])
        )  # (U, k)
        expected.append(np.vstack((draw_effects, unseen_effects))[indices])
    assert _returned_effects(trace) == pytest.approx(np.stack(expected), rel=1e-12)


def test_drawn_adds_no_donor_site_when_every_neighborhood_is_seen() -> None:
    # As in training: a discrete site there would break the autoguide.
    effect = NeighborhoodEffect(J, handle_unseen_neighborhoods="drawn")

    trace = poutine.trace(effect).get_trace(torch.tensor([0, 3, 1]))

    assert "unseen_neighborhood_donors" not in trace.nodes
