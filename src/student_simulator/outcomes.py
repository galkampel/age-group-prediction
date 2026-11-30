from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CohortSettings,
    SimulationSettings,
    TotalChildrenSettings,
    TransformSettings,
)
from .features import (
    center_rooms,
    daycare_saturation,
    log_household_size_excess,
    scale_household_size,
    scale_median_age,
    stable_row_normalize,
)

LatentEffects = dict[str, pd.Series]
"""Effect name -> one value per owner id (the Series index)."""

COHORT_COLUMNS: tuple[str, ...] = ("n_kindergarten", "n_elementary", "n_highschool")
"""The cohort count columns, in the order of the cohort probabilities."""


def _sample_random_effect(
    entity_ids: pd.Series,
    standard_deviation: float,
    rng: np.random.Generator,
) -> pd.Series:
    """Sample one zero-centered Gaussian effect per unique entity ID."""
    unique_entity_ids = pd.Index(
        pd.unique(entity_ids),
        dtype="object",
        name=entity_ids.name,
    )
    return pd.Series(
        rng.normal(
            loc=0.0,
            scale=standard_deviation,
            size=len(unique_entity_ids),
        ),
        index=unique_entity_ids,
        dtype=float,
    )


class TotalChildrenSimulator:
    """Generate apartment-level total child counts from the NB2 model."""

    def __init__(
        self,
        simulation: SimulationSettings,
        settings: TotalChildrenSettings,
        transforms: TransformSettings,
    ) -> None:
        """Extract total-children settings and shared feature scales."""
        self._default_seed = simulation.seed
        self._settings = settings
        self._transforms = transforms

    def sample_total_children(
        self,
        apartment_context: pd.DataFrame,
        rng: np.random.Generator | None = None,
    ) -> tuple[pd.DataFrame, LatentEffects]:
        """Sample total child counts for a joined apartment context.

        Draws, in order: one Gaussian effect per building, one per
        neighborhood, then an NB2 count per apartment from the room, SES,
        household-size, daycare, school, median-age and project-type terms plus
        both effects.
        The count is clipped at `max_children`; the clip uses no draw.

        Args:
            apartment_context: Apartment rows joined to building and
                neighborhood features. It must contain `building_id` and
                `neighborhood_id` for latent-effect ownership, and
                `project_type`.
            rng: Optional shared generator. When omitted, a fresh generator is
                created from the configured simulation seed.

        Returns:
            A copy of `apartment_context` with `n_children_total` added, and the
            effects `building_total_count_effect` (indexed by `building_id`)
            and `neighborhood_total_count_effect` (by `neighborhood_id`). The
            effects are never columns.
        """
        generator = (
            np.random.default_rng(self._default_seed) if rng is None else rng
        )
        building_effect = _sample_random_effect(
            apartment_context["building_id"],
            self._settings.building_effect_sd,
            rng=generator,
        )
        neighborhood_effect = _sample_random_effect(
            apartment_context["neighborhood_id"],
            self._settings.neighborhood_effect_sd,
            rng=generator,
        )
        log_mu = self.compute_log_mu(
            apartment_context,
            building_effect,
            neighborhood_effect,
        )
        if not np.isfinite(log_mu).all():
            raise ValueError(
                "total_children linear predictor contains non-finite values"
            )

        mu = np.exp(log_mu)
        if not np.isfinite(mu).all() or np.any(mu <= 0):
            raise ValueError(
                "total_children expected counts must be finite and > 0"
            )

        out = apartment_context.copy(deep=True)
        counts = np.minimum(
            self._sample_nb2(generator, mu), self._settings.max_children
        )
        out["n_children_total"] = counts.astype(int)
        return out, {
            "building_total_count_effect": building_effect,
            "neighborhood_total_count_effect": neighborhood_effect,
        }

    def compute_log_mu(
        self,
        apartment_context: pd.DataFrame,
        building_effect: pd.Series,
        neighborhood_effect: pd.Series,
    ) -> np.ndarray:
        """Compute deterministic log expected counts before NB2 sampling."""
        design = self.build_design_matrix(apartment_context)
        log_mu = np.zeros(len(design), dtype=float)
        for feature, coefficient in self._feature_coefficients().items():
            log_mu += coefficient * design[feature].to_numpy(dtype=float)

        building_values = apartment_context["building_id"].map(
            building_effect
        ).to_numpy(dtype=float)
        neighborhood_values = apartment_context["neighborhood_id"].map(
            neighborhood_effect
        ).to_numpy(dtype=float)
        if (
            not np.isfinite(building_values).all()
            or not np.isfinite(neighborhood_values).all()
        ):
            raise ValueError(
                "missing internal random effect for apartment owner"
            )
        return log_mu + building_values + neighborhood_values

    def build_design_matrix(
        self, apartment_context: pd.DataFrame
    ) -> pd.DataFrame:
        """Build observed total-children terms in coefficient-stable order."""
        features = self._build_features(apartment_context)
        design = pd.DataFrame(index=apartment_context.index)
        design["intercept"] = 1.0
        for room in sorted(self._settings.room_log_mean_effects):
            design[f"rooms_{room}"] = (
                apartment_context["rooms"] == room
            ).astype(float)

        ses = apartment_context["ses"].to_numpy(dtype=float)
        design["ses_squared"] = ses**2
        design["log_household_size_excess"] = features[
            "log_household_size_excess"
        ]
        design["daycare_saturation"] = features["daycare_saturation"]
        design["school_existing"] = (
            apartment_context["school_status"] == "existing"
        ).astype(float)
        design["school_planned"] = (
            apartment_context["school_status"] == "planned"
        ).astype(float)
        design["median_age_scaled"] = features["median_age_scaled"]
        design["rooms_household_interaction"] = (
            features["rooms_centered"] * features["log_household_size_excess"]
        )
        is_new_area = apartment_context["project_type"] == "new_area"
        design["new_area"] = is_new_area.astype(float)
        return design.loc[:, list(self._feature_coefficients())]

    def _build_features(self, apartment_context: pd.DataFrame) -> pd.DataFrame:
        """Apply configured transforms used by the expected-count formula."""
        features = pd.DataFrame(index=apartment_context.index)
        features["rooms_centered"] = center_rooms(
            apartment_context["rooms"].to_numpy(),
            reference=self._transforms.room_reference,
        )
        features["log_household_size_excess"] = log_household_size_excess(
            apartment_context["avg_household_size"].to_numpy(),
            reference=self._transforms.household_size_reference,
            childless=self._settings.childless_household_size,
        )
        features["median_age_scaled"] = scale_median_age(
            apartment_context["median_age"].to_numpy(),
            reference=self._transforms.median_age_reference,
            scale=self._transforms.median_age_scale,
        )
        features["daycare_saturation"] = daycare_saturation(
            apartment_context["n_daycares_500m"].to_numpy(),
            saturation_scale=self._settings.daycare_saturation_scale,
        )
        return features

    def _feature_coefficients(self) -> dict[str, float]:
        """Map semantic design features to their configured coefficients."""
        return {
            "intercept": self._settings.intercept,
            **{
                f"rooms_{room}": coefficient
                for room, coefficient in sorted(
                    self._settings.room_log_mean_effects.items()
                )
            },
            "ses_squared": self._settings.ses_quadratic_coef,
            "log_household_size_excess": self._settings.household_size_coef,
            "daycare_saturation": self._settings.daycare_saturation_coef,
            "school_existing": self._settings.existing_school_coef,
            "school_planned": self._settings.planned_school_coef,
            "median_age_scaled": self._settings.median_age_coef,
            "rooms_household_interaction": (
                self._settings.rooms_household_interaction_coef
            ),
            "new_area": self._settings.new_area_coef,
        }

    def _sample_nb2(
        self, rng: np.random.Generator, mu: np.ndarray
    ) -> np.ndarray:
        """Sample NB2 counts with variance `mu + mu**2 / phi`."""
        phi = self._settings.nb_dispersion_phi
        if phi <= 0:
            raise ValueError("phi must be > 0")
        if np.any(mu <= 0):
            raise ValueError("mu values must be > 0")
        probability = phi / (phi + mu)
        return rng.negative_binomial(n=phi, p=probability)


class CohortCompositionSimulator:
    """Generate apartment-level child counts for three age cohorts."""

    def __init__(
        self,
        simulation: SimulationSettings,
        settings: CohortSettings,
        transforms: TransformSettings,
        total_children: TotalChildrenSettings,
    ) -> None:
        """Extract cohort settings and shared feature scales."""
        self._default_seed = simulation.seed
        self._settings = settings
        self._transforms = transforms
        self._total_children = total_children

    def sample_cohorts(
        self,
        apartment_context: pd.DataFrame,
        rng: np.random.Generator | None = None,
    ) -> tuple[pd.DataFrame, LatentEffects]:
        """Sample cohort counts that sum to each apartment's child total.

        Draws, in order: one Gaussian effect per building, then per apartment a
        multinomial split of `n_children_total` with probabilities from the
        lifecycle score (rooms, daycares, median age, household size, a
        planned school, a new area, effect).

        Args:
            apartment_context: Apartment rows joined to building and
                neighborhood features, including `project_type` and
                `n_children_total`.
            rng: Optional shared generator. When omitted, a fresh generator is
                created from the configured simulation seed.

        Returns:
            A copy of `apartment_context` with kindergarten, elementary, and
            high-school counts, and the effect `building_cohort_effect`
            (indexed by `building_id`), which is never a column.
        """
        generator = (
            np.random.default_rng(self._default_seed) if rng is None else rng
        )
        building_effect = _sample_random_effect(
            apartment_context["building_id"],
            self._settings.building_effect_sd,
            rng=generator,
        )
        # Compute lifecycle scores and cohort probabilities for each apartment.
        theta = self.compute_theta(apartment_context, building_effect)
        probabilities = self.cohort_probabilities(theta)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
            raise ValueError(
                "cohort probabilities must be finite and non-negative"
            )
        if not np.allclose(probabilities.sum(axis=1), 1.0):
            raise ValueError(
                "cohort probabilities must sum to one per apartment"
            )

        totals = apartment_context["n_children_total"].to_numpy(dtype=int)
        draws = np.zeros((len(apartment_context), 3), dtype=int)
        for index, total in enumerate(totals):
            draws[index, :] = generator.multinomial(
                int(total), probabilities[index]
            )

        out = apartment_context.copy(deep=True)
        out[list(COHORT_COLUMNS)] = draws
        return out, {"building_cohort_effect": building_effect}

    def compute_theta(
        self,
        apartment_context: pd.DataFrame,
        building_effect: pd.Series,
    ) -> np.ndarray:
        """Compute deterministic lifecycle scores before cohort sampling."""
        features = self._build_lifecycle_features(apartment_context)
        theta = np.zeros(len(features), dtype=float)
        for feature, coefficient in self._feature_coefficients().items():
            theta += coefficient * features[feature].to_numpy(dtype=float)

        effect_values = apartment_context["building_id"].map(
            building_effect
        ).to_numpy(dtype=float)
        if not np.isfinite(effect_values).all():
            raise ValueError(
                "missing internal cohort effect for apartment building"
            )
        return theta + effect_values

    def cohort_probabilities(self, theta: np.ndarray) -> np.ndarray:
        """Map lifecycle scores to probabilities for the three age cohorts."""
        reference_shares = self._settings.reference_shares
        logits = np.column_stack(
            (
                np.log(reference_shares["kindergarten"])
                + self._settings.kindergarten_lifecycle_slope * theta,
                np.full_like(
                    theta,
                    np.log(reference_shares["elementary"]),
                    dtype=float,
                ),
                np.log(reference_shares["highschool"])
                + self._settings.highschool_lifecycle_slope * theta,
            )
        )
        return stable_row_normalize(logits)

    def _build_lifecycle_features(
        self, apartment_context: pd.DataFrame
    ) -> pd.DataFrame:
        """Build lifecycle features from observed apartment context."""
        rooms_centered = center_rooms(
            apartment_context["rooms"].to_numpy(),
            reference=self._transforms.room_reference,
        )
        household_size_scaled = scale_household_size(
            apartment_context["avg_household_size"].to_numpy(),
            reference=self._transforms.household_size_reference,
            scale=self._transforms.household_size_scale,
        )
        median_age_scaled = scale_median_age(
            apartment_context["median_age"].to_numpy(),
            reference=self._transforms.median_age_reference,
            scale=self._transforms.median_age_scale,
        )
        daycare = daycare_saturation(
            apartment_context["n_daycares_500m"].to_numpy(),
            saturation_scale=self._total_children.daycare_saturation_scale,
        )
        features = pd.DataFrame(index=apartment_context.index)
        features["rooms_centered"] = rooms_centered
        features["daycare_saturation"] = daycare
        features["median_age_scaled"] = median_age_scaled
        features["household_size_scaled"] = household_size_scaled
        features["school_planned"] = (
            apartment_context["school_status"] == "planned"
        ).astype(float)
        is_new_area = apartment_context["project_type"] == "new_area"
        features["new_area"] = is_new_area.astype(float)
        return features

    def _feature_coefficients(self) -> dict[str, float]:
        """Map lifecycle features to their configured coefficients."""
        return {
            "rooms_centered": self._settings.room_coef,
            "daycare_saturation": self._settings.daycare_coef,
            "median_age_scaled": self._settings.median_age_coef,
            "household_size_scaled": self._settings.household_size_coef,
            "school_planned": self._settings.planned_school_coef,
            "new_area": self._settings.new_area_coef,
        }

