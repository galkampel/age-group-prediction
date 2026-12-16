"""The neighborhood effect: the neighborhoods seen at fit, its Pyro parameters, and each building's effect from the draws."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The project before torch and Pyro: it loads LightGBM first.
# isort: off
from age_group_prediction.modeling.bayesian import NeighborhoodEffect

import torch
from pyro import poutine
from pyro.poutine.util import site_is_subsample

# isort: on

# J = 3 neighborhoods, b first: their order is that of first appearance, not sorted.
TRAINING_NEIGHBORHOOD_IDS = pd.Series(["b", "a", "b", "c", "a", "c"])

# Two hand-written draws (D = 2) of the total step: σ (D,) and z (D, J). The
# spreads differ per draw, and the last neighborhood's effect is not 0, so an
# unseen building left at index -1 would show.
TOTAL_SCALES = np.array([0.5, 2.0])
TOTAL_STANDARDIZED_EFFECTS = np.array([[1.0, -1.0, 0.4], [0.3, 0.2, -0.6]])
TOTAL_PARAMETER_DRAWS = {
    "total_neighborhood_scale": TOTAL_SCALES,
    "total_neighborhood_standardized_effects": TOTAL_STANDARDIZED_EFFECTS,
}
TOTAL_NEIGHBORHOOD_EFFECTS = (
    TOTAL_SCALES[:, None] * TOTAL_STANDARDIZED_EFFECTS
)  # u: (D, J)
# The probability step: σ (D, K - 1) and z (D, J, K - 1), two free cohorts.
PROBABILITY_SCALES = np.array([[0.5, 1.0], [2.0, 0.1]])
PROBABILITY_STANDARDIZED_EFFECTS = np.array(
    [
        [[1.0, 0.5], [-1.0, 0.2], [0.4, -0.3]],
        [[0.3, -0.7], [0.2, 0.9], [-0.6, 1.1]],
    ]
)
PROBABILITY_PARAMETER_DRAWS = {
    "probability_neighborhood_scale": PROBABILITY_SCALES,
    "probability_neighborhood_standardized_effects": PROBABILITY_STANDARDIZED_EFFECTS,
}
# u: (D, J, K - 1)
PROBABILITY_NEIGHBORHOOD_EFFECTS = (
    PROBABILITY_SCALES[:, None] * PROBABILITY_STANDARDIZED_EFFECTS
)

# (n,) = (4,), repeated and out of order, so one value per neighborhood, or the
# neighborhoods in their own order, would fail.
NEIGHBORHOOD_INDICES = torch.tensor([0, 2, 2, 1])


def _fitted_effect(step: str = "total", **settings: object) -> NeighborhoodEffect:
    return NeighborhoodEffect(step=step, **settings).fit(TRAINING_NEIGHBORHOOD_IDS)  # type: ignore[arg-type]


def _donor_effects(
    unseen_neighborhood_id: str,
    neighborhood_effects: np.ndarray,
    random_state: int = 0,
) -> np.ndarray:
    """What "drawn" gives one unseen neighborhood: per draw, the effect of the neighborhood its own stream picks."""
    n_draws, n_neighborhoods = neighborhood_effects.shape[:2]  # D, J
    seed = np.random.SeedSequence(
        random_state, spawn_key=(zlib.crc32(unseen_neighborhood_id.encode()),)
    )
    donor_neighborhood_indices = np.random.default_rng(seed).integers(
        n_neighborhoods, size=n_draws
    )
    return neighborhood_effects[np.arange(n_draws), donor_neighborhood_indices]


def _sample_site_shapes(trace: poutine.Trace) -> dict[str, tuple[int, ...]]:
    """Each sampled parameter's name and the shape of its value."""
    shapes = {}
    for name, site in trace.nodes.items():
        # A plate is traced as a sample site too: skip it.
        if site["type"] == "sample" and not site_is_subsample(site):
            value = site["value"]
            assert isinstance(value, torch.Tensor)
            shapes[name] = tuple(value.shape)
    return shapes


def test_get_neighborhood_indices_maps_each_id_to_its_index_and_minus_one_if_unseen() -> (
    None
):
    neighborhood_effect = _fitted_effect()

    # In order of first appearance at fit.
    pd.testing.assert_index_equal(
        neighborhood_effect.neighborhood_ids_, pd.Index(["b", "a", "c"])
    )
    np.testing.assert_array_equal(
        neighborhood_effect.get_neighborhood_indices(["c", "b", "z", "a"]),
        [2, 0, -1, 1],
    )


def test_an_unknown_level_raises_at_fit() -> None:
    # Not only inside the sampling, where it would show late.
    with pytest.raises(ValueError, match="unknown level"):
        _fitted_effect(level="fixed")


def test_drawn_at_the_fixed_effects_level_raises_at_fit() -> None:
    # At this level an unseen neighborhood gets no effect.
    with pytest.raises(ValueError, match="no effect"):
        _fitted_effect(level="fixed_effects", unseen_neighborhoods="drawn")


def test_a_misspelled_step_raises() -> None:
    # It would otherwise become part of the parameters' names.
    with pytest.raises(ValueError, match="unknown step"):
        NeighborhoodEffect(step="totl").fit(TRAINING_NEIGHBORHOOD_IDS)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("step", "effect_shape", "scale", "standardized_effects"),
    [
        # σ (); z (J,)
        ("total", (), TOTAL_SCALES[1], TOTAL_STANDARDIZED_EFFECTS[1]),
        # σ (K - 1,); z (J, K - 1)
        (
            "probability",
            (2,),
            PROBABILITY_SCALES[1],
            PROBABILITY_STANDARDIZED_EFFECTS[1],
        ),
    ],
    ids=["total", "probability"],
)
def test_pyro_effects_returns_each_buildings_neighborhood_effect(
    step: str,
    effect_shape: tuple[int, ...],
    scale: np.ndarray,
    standardized_effects: np.ndarray,
) -> None:
    neighborhood_effect = _fitted_effect(step)

    def pyro_function() -> torch.Tensor:
        return neighborhood_effect.pyro_effects(
            NEIGHBORHOOD_INDICES, effect_shape=effect_shape
        )

    # The shapes from the priors, not from conditioned values, which carry
    # their own: σ () and z (J,) for the total; σ (2,) and z (J, 2) for the
    # probability step.
    prior_trace = poutine.trace(pyro_function).get_trace()
    assert _sample_site_shapes(prior_trace) == {
        f"{step}_neighborhood_scale": effect_shape,
        f"{step}_neighborhood_standardized_effects": (3, *effect_shape),
    }
    # One neighborhood's effect is one event: the cohorts together, not a batch.
    for name in ("scale", "standardized_effects"):
        prior = prior_trace.nodes[f"{step}_neighborhood_{name}"]["fn"]
        assert isinstance(prior, torch.distributions.Distribution)
        assert prior.event_shape == effect_shape
    # z sits in the step's plate over the J = 3 neighborhoods.
    plates = prior_trace.nodes[f"{step}_neighborhood_standardized_effects"][
        "cond_indep_stack"
    ]
    assert [(plate.name, plate.size) for plate in plates] == [
        (f"{step}_neighborhoods", 3)
    ]

    conditioned_values = {
        f"{step}_neighborhood_scale": torch.as_tensor(scale),
        f"{step}_neighborhood_standardized_effects": torch.as_tensor(
            standardized_effects
        ),
    }
    trace = poutine.trace(
        poutine.condition(pyro_function, data=conditioned_values)
    ).get_trace()
    # Each building's effect, σ z at its neighborhood: (n,) or (n, K - 1).
    np.testing.assert_array_equal(
        np.asarray(trace.nodes["_RETURN"]["value"]),
        (scale * standardized_effects)[NEIGHBORHOOD_INDICES.numpy()],
    )
    # The priors written out: σ ~ HalfNormal(0.5) and z ~ N(0, 1).
    expected_log_prob = (
        stats.halfnorm.logpdf(scale, scale=0.5).sum()
        + stats.norm.logpdf(standardized_effects).sum()
    )
    assert float(trace.log_prob_sum()) == pytest.approx(expected_log_prob, rel=1e-12)


@pytest.mark.parametrize(
    ("step", "effect_shape", "standardized_effects"),
    [
        ("total", (), TOTAL_STANDARDIZED_EFFECTS[1]),  # z (J,)
        ("probability", (2,), PROBABILITY_STANDARDIZED_EFFECTS[1]),  # z (J, K - 1)
    ],
    ids=["total", "probability"],
)
def test_pyro_effects_at_the_fixed_effects_level_samples_z_only_and_scales_it_by_1(
    step: str, effect_shape: tuple[int, ...], standardized_effects: np.ndarray
) -> None:
    neighborhood_effect = _fitted_effect(step, level="fixed_effects")

    def pyro_function() -> torch.Tensor:
        return neighborhood_effect.pyro_effects(
            NEIGHBORHOOD_INDICES, effect_shape=effect_shape
        )

    # No σ site: σ is the constant 1. z keeps its shape, event and plate.
    prior_trace = poutine.trace(pyro_function).get_trace()
    assert _sample_site_shapes(prior_trace) == {
        f"{step}_neighborhood_standardized_effects": (3, *effect_shape)
    }
    site = prior_trace.nodes[f"{step}_neighborhood_standardized_effects"]
    assert isinstance(site["fn"], torch.distributions.Distribution)
    assert site["fn"].event_shape == effect_shape
    assert [(plate.name, plate.size) for plate in site["cond_indep_stack"]] == [
        (f"{step}_neighborhoods", 3)
    ]

    conditioned_values = {
        f"{step}_neighborhood_standardized_effects": torch.as_tensor(
            standardized_effects
        )
    }
    trace = poutine.trace(
        poutine.condition(pyro_function, data=conditioned_values)
    ).get_trace()
    # Each building's effect, 1 × z at its neighborhood: (n,) or (n, K - 1).
    np.testing.assert_array_equal(
        np.asarray(trace.nodes["_RETURN"]["value"]),
        standardized_effects[NEIGHBORHOOD_INDICES.numpy()],
    )
    # The prior written out: z ~ N(0, 1²), and nothing else.
    expected_log_prob = stats.norm.logpdf(standardized_effects, 0.0, 1.0).sum()
    assert float(trace.log_prob_sum()) == pytest.approx(expected_log_prob, rel=1e-12)


def test_predict_draws_at_the_fixed_effects_level_gives_z_itself() -> None:
    # Draws of z only, as a fixed-effects fit holds them: reading σ would raise.
    total = _fitted_effect("total", level="fixed_effects").predict_draws(
        {"total_neighborhood_standardized_effects": TOTAL_STANDARDIZED_EFFECTS},
        ["c", "b"],
    )
    probability = _fitted_effect("probability", level="fixed_effects").predict_draws(
        {
            "probability_neighborhood_standardized_effects": (
                PROBABILITY_STANDARDIZED_EFFECTS
            )
        },
        ["c", "b"],
    )

    # Per draw: z of c (index 2), then of b (index 0); (D, n) and (D, n, K - 1).
    np.testing.assert_array_equal(total, TOTAL_STANDARDIZED_EFFECTS[:, [2, 0]])
    np.testing.assert_array_equal(
        probability, PROBABILITY_STANDARDIZED_EFFECTS[:, [2, 0]]
    )


def test_predict_draws_gives_a_seen_neighborhood_its_own_effect() -> None:
    total = _fitted_effect("total").predict_draws(TOTAL_PARAMETER_DRAWS, ["c", "b"])
    probability = _fitted_effect("probability").predict_draws(
        PROBABILITY_PARAMETER_DRAWS, ["c", "b"]
    )

    # Per draw: σ z of c (index 2), then of b (index 0); (D, n) and (D, n, K - 1).
    np.testing.assert_allclose(total, [[0.2, 0.5], [-1.2, 0.6]], rtol=1e-12)
    np.testing.assert_allclose(
        probability, PROBABILITY_NEIGHBORHOOD_EFFECTS[:, [2, 0]], rtol=1e-12
    )


def test_an_unseen_neighborhood_raises_by_default() -> None:
    # A mistyped or recoded id must not silently get an effect.
    with pytest.raises(ValueError, match=r"not seen at fit: \['d'\]"):
        _fitted_effect().predict_draws(TOTAL_PARAMETER_DRAWS, ["b", "d"])


def test_zero_gives_an_unseen_neighborhood_no_effect() -> None:
    effect_draws = _fitted_effect(unseen_neighborhoods="zero").predict_draws(
        TOTAL_PARAMETER_DRAWS, ["d", "b", "d"]
    )

    np.testing.assert_allclose(
        effect_draws, [[0.0, 0.5, 0.0], [0.0, 0.6, 0.0]], rtol=1e-12
    )


def test_drawn_gives_an_unseen_neighborhood_a_donors_effect_per_draw() -> None:
    neighborhood_effect = _fitted_effect(unseen_neighborhoods="drawn", random_state=0)

    effect_draws = neighborhood_effect.predict_draws(
        TOTAL_PARAMETER_DRAWS, ["e", "b", "d", "e"]
    )  # (D, n)

    np.testing.assert_allclose(
        effect_draws[:, 0], _donor_effects("e", TOTAL_NEIGHBORHOOD_EFFECTS)
    )
    np.testing.assert_allclose(effect_draws[:, 1], [0.5, 0.6], rtol=1e-12)
    np.testing.assert_allclose(
        effect_draws[:, 2], _donor_effects("d", TOTAL_NEIGHBORHOOD_EFFECTS)
    )
    # Two buildings of one unseen neighborhood share its donors.
    np.testing.assert_array_equal(effect_draws[:, 3], effect_draws[:, 0])
    # A building's effect does not depend on the buildings predicted with it.
    np.testing.assert_array_equal(
        neighborhood_effect.predict_draws(TOTAL_PARAMETER_DRAWS, ["d"])[:, 0],
        effect_draws[:, 2],
    )
    # The donors follow the setting's seed.
    reseeded = _fitted_effect(
        unseen_neighborhoods="drawn", random_state=3
    ).predict_draws(TOTAL_PARAMETER_DRAWS, ["d"])
    np.testing.assert_allclose(
        reseeded[:, 0],
        _donor_effects("d", TOTAL_NEIGHBORHOOD_EFFECTS, random_state=3),
    )


def test_drawn_without_a_seed_still_draws_from_the_seen_neighborhoods() -> None:
    effect_draws = _fitted_effect(unseen_neighborhoods="drawn").predict_draws(
        TOTAL_PARAMETER_DRAWS, ["d", "b", "d"]
    )  # (D, n)

    # Each draw's value is one of the seen neighborhoods' effects in that draw.
    for draw in range(2):
        assert effect_draws[draw, 0] in TOTAL_NEIGHBORHOOD_EFFECTS[draw]
    # Two buildings of one unseen neighborhood still share their donors.
    np.testing.assert_array_equal(effect_draws[:, 2], effect_draws[:, 0])


def test_drawn_takes_a_missing_id_as_a_neighborhood_of_its_own() -> None:
    neighborhood_ids = np.array(["d", None], dtype=object)

    effect_draws = _fitted_effect(
        unseen_neighborhoods="drawn", random_state=0
    ).predict_draws(TOTAL_PARAMETER_DRAWS, neighborhood_ids)

    np.testing.assert_allclose(
        effect_draws[:, 0], _donor_effects("d", TOTAL_NEIGHBORHOOD_EFFECTS)
    )
    np.testing.assert_allclose(
        effect_draws[:, 1], _donor_effects("nan", TOTAL_NEIGHBORHOOD_EFFECTS)
    )


def test_drawn_takes_one_donor_for_all_free_cohorts() -> None:
    effect_draws = _fitted_effect(
        "probability", unseen_neighborhoods="drawn", random_state=0
    ).predict_draws(PROBABILITY_PARAMETER_DRAWS, ["d"])  # (D, n, K - 1)

    np.testing.assert_allclose(
        effect_draws[:, 0], _donor_effects("d", PROBABILITY_NEIGHBORHOOD_EFFECTS)
    )


def test_an_unknown_unseen_neighborhoods_rule_raises_at_fit() -> None:
    # Not only at the first unseen neighborhood, possibly long after the fit.
    with pytest.raises(ValueError, match="unknown unseen_neighborhoods rule"):
        _fitted_effect(unseen_neighborhoods="mean")
