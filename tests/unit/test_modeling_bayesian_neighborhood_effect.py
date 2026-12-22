"""The neighborhood effect as a Pyro sub-module, without a fit: ids to indices, each building's effect, its log density against scipy, the unseen rules."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first and sets float64.
# isort: off
from age_group_prediction.modeling.bayesian import NeighborhoodEffect

import torch
from pyro import poutine

# isort: on

# Hand-set values for J = 4 seen neighborhoods: σ_u not 1 and every z
# different, so a building reading another neighborhood's effect, or σ_u
# dropped, changes the result.
SCALE = 0.3
STANDARDIZED_EFFECTS = np.array([0.5, -1.2, 0.8, 2.0])
EFFECTS = SCALE * STANDARDIZED_EFFECTS  # u_j: (J,)
J = len(STANDARDIZED_EFFECTS)
# The training rows' ids, repeated and not in index order: J = 4 seen neighborhoods.
TRAINING_NEIGHBORHOOD_IDS = ["N_40", "N_10", "N_40", "N_30", "N_20", "N_10"]


def _conditioned_trace(
    effect: NeighborhoodEffect,
    neighborhood_indices: list[int],
    donors: list[int] | None = None,
) -> poutine.Trace:
    """The effect's trace at the hand-set σ_u and z (and donors, if given)."""
    data = {
        "neighborhood_scale": torch.tensor(SCALE),
        "neighborhood_standardized_effects": torch.tensor(STANDARDIZED_EFFECTS),
    }
    if donors is not None:
        data["unseen_neighborhood_donors"] = torch.tensor(donors)
    conditioned = poutine.condition(effect, data=data)
    return poutine.trace(conditioned).get_trace(torch.tensor(neighborhood_indices))


def _returned_effects(trace: poutine.Trace) -> np.ndarray:
    """The effects ``forward`` returned in ``trace``, one per building."""
    value = trace.nodes["_RETURN"]["value"]
    assert isinstance(value, torch.Tensor)  # a trace value is typed Any | None
    return value.numpy()


def test_the_seen_ids_are_the_training_ids_once_each_in_order_of_first_appearance() -> (
    None
):
    effect = NeighborhoodEffect(["N_20", "N_10", "N_20", "N_30"])

    assert effect.seen_neighborhood_ids.tolist() == ["N_20", "N_10", "N_30"]
    assert effect.n_neighborhoods == 3


def test_seen_ids_get_their_position_and_unseen_ids_the_next_numbers() -> None:
    training_ids = ["N_20", "N_10", "N_20", "N_30"]
    effect = NeighborhoodEffect(training_ids)

    assert effect.create_neighborhood_indices(training_ids).tolist() == [0, 1, 0, 2]
    # Each unseen id one number from J = 3 on, in order of first appearance,
    # shared by its rows.
    assert effect.create_neighborhood_indices(
        ["N_30", "N_99", "N_05", "N_99"]
    ).tolist() == [2, 3, 4, 3]


def test_a_missing_id_is_an_unseen_neighborhood_of_its_own() -> None:
    # Not -1, which would land on the last seen neighborhood, J - 1 = 2.
    effect = NeighborhoodEffect([1.0, 2.0, 3.0])

    assert effect.create_neighborhood_indices([1.0, np.nan, 7.0]).tolist() == [0, 3, 4]


def test_missing_training_ids_are_one_seen_neighborhood() -> None:
    # None and NaN mixed are one missing neighborhood, so the stored ids stay
    # unique and a missing id finds it.
    effect = NeighborhoodEffect(["N_10", None, np.nan, "N_20", None])

    assert effect.n_neighborhoods == 3
    assert effect.create_neighborhood_indices([np.nan, "N_20", None]).tolist() == [
        1,
        2,
        1,
    ]


def test_a_training_nan_is_not_the_string_nan() -> None:
    # np.asarray would turn a list's NaN into the string 'nan' (no None to
    # keep the array of objects), matching the wrong id on either side.
    effect = NeighborhoodEffect(["N_10", np.nan])

    assert effect.create_neighborhood_indices(["nan", np.nan]).tolist() == [2, 1]


def test_each_building_gets_its_neighborhoods_effect() -> None:
    # Indices repeated and out of order.
    trace = _conditioned_trace(
        NeighborhoodEffect(TRAINING_NEIGHBORHOOD_IDS), [2, 0, 2, 3, 1]
    )

    assert _returned_effects(trace) == pytest.approx(
        EFFECTS[[2, 0, 2, 3, 1]], rel=1e-12
    )


@pytest.mark.parametrize("scale_prior_width", [0.5, 0.9])
def test_the_log_density_is_the_half_normal_spread_and_the_normal_effects(
    scale_prior_width: float,
) -> None:
    effect = NeighborhoodEffect(
        TRAINING_NEIGHBORHOOD_IDS, scale_prior_width=scale_prior_width
    )

    trace = _conditioned_trace(effect, [0, 1, 2, 3])

    expected = (
        stats.halfnorm.logpdf(SCALE, scale=scale_prior_width)
        + stats.norm.logpdf(STANDARDIZED_EFFECTS).sum()
    )
    assert float(trace.log_prob_sum()) == pytest.approx(expected, rel=1e-12)


def test_a_negative_index_raises() -> None:
    # torch would read -1 as the last neighborhood.
    with pytest.raises(ValueError, match="neighborhood_indices must be 0 or more"):
        NeighborhoodEffect(TRAINING_NEIGHBORHOOD_IDS)(torch.tensor([0, -1]))


def test_an_unseen_neighborhood_raises_under_error_naming_the_rows() -> None:
    with pytest.raises(ValueError, match=r"2 rows .* not seen in training.*\[1, 3\]"):
        NeighborhoodEffect(TRAINING_NEIGHBORHOOD_IDS)(torch.tensor([0, J, 2, J + 1]))


def test_an_unknown_unseen_rule_raises() -> None:
    with pytest.raises(ValueError, match="handle_unseen_neighborhoods must be"):
        NeighborhoodEffect(
            TRAINING_NEIGHBORHOOD_IDS,
            handle_unseen_neighborhoods="zero",  # type: ignore[arg-type]
        )


def test_drawn_gives_each_unseen_neighborhood_its_donors_effect() -> None:
    effect = NeighborhoodEffect(
        TRAINING_NEIGHBORHOOD_IDS, handle_unseen_neighborhoods="drawn"
    )
    # Two unseen neighborhoods, J and J + 1, the first on two rows. Their
    # donors 3 and 0 differ from each other and from their own positions.
    trace = _conditioned_trace(effect, [J, 1, J + 1, J], donors=[3, 0])

    assert _returned_effects(trace) == pytest.approx(EFFECTS[[3, 1, 0, 3]], rel=1e-12)
    # Each seen neighborhood equally likely.
    donor_distribution = trace.nodes["unseen_neighborhood_donors"]["fn"]
    assert isinstance(donor_distribution, torch.distributions.Categorical)
    # (U, J): the plate repeats the uniform probabilities per unseen neighborhood.
    assert donor_distribution.probs.numpy() == pytest.approx(np.full((2, J), 1 / J))


def test_each_draw_reads_its_own_effects() -> None:
    # Two draws of σ_u and z, as a vectorized flow would pass them: (2, 1)
    # and (2, J). Indexing the last dimension (effects[..., index]) gives
    # each draw its own effects; effects[index] would pick draws, not
    # neighborhoods. Under "drawn" the donor line is indexed the same way.
    scales = np.array([[0.3], [0.5]])  # (2, 1)
    standardized_effects = np.stack(
        (STANDARDIZED_EFFECTS, -2 * STANDARDIZED_EFFECTS)
    )  # (2, J)
    effect = NeighborhoodEffect(
        TRAINING_NEIGHBORHOOD_IDS, handle_unseen_neighborhoods="drawn"
    )
    conditioned = poutine.condition(
        effect,
        data={
            "neighborhood_scale": torch.tensor(scales),
            "neighborhood_standardized_effects": torch.tensor(standardized_effects),
            "unseen_neighborhood_donors": torch.tensor([2]),
        },
    )

    # Rows in neighborhoods 3, J (unseen, donor 2), 0, J.
    trace = poutine.trace(conditioned).get_trace(torch.tensor([3, J, 0, J]))

    effects = scales * standardized_effects  # (2, J)
    assert _returned_effects(trace) == pytest.approx(
        effects[:, [3, 2, 0, 2]], rel=1e-12
    )


def test_drawn_adds_no_donor_site_when_every_neighborhood_is_seen() -> None:
    # As in training: a discrete site there would break the autoguide.
    effect = NeighborhoodEffect(
        TRAINING_NEIGHBORHOOD_IDS, handle_unseen_neighborhoods="drawn"
    )

    trace = poutine.trace(effect).get_trace(torch.tensor([0, 3, 1]))

    assert "unseen_neighborhood_donors" not in trace.nodes
