from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)


SCHEMA_VERSION = "stage1-v1"


class ConfigError(ValueError):
    """Raised when configuration data fails validation."""


class _Settings(BaseModel):
    """Strict, immutable base for all validated settings sections."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SimulationSettings(_Settings):
    """Global controls for one population-generation run."""

    schema_version: Literal["stage1-v1"] = SCHEMA_VERSION
    seed: int = Field(ge=0)
    n_neighborhoods: int = Field(gt=0)


class TransformSettings(_Settings):
    """Shared feature centering and scaling parameters."""

    household_size_reference: float
    household_size_scale: float = Field(gt=0)
    median_age_reference: float
    median_age_scale: float = Field(gt=0)
    room_reference: float


class NeighborhoodSettings(_Settings):
    """Neighborhood context distribution parameters.

    Age is centered at ``median_age_baseline`` and household size at
    ``household_size_baseline`` in every draw that uses them. The household-size
    baseline is the mean household size at the baseline age (for ``ses_mean`` = 0):
    the squared SES term is centred on ``ses_mean**2 + ses_sd**2``.
    """

    ses_mean: float
    ses_sd: float = Field(gt=0)
    ses_min: float
    ses_max: float
    median_age_baseline: float
    median_age_ses_slope: float
    median_age_noise_sd: float = Field(gt=0)
    median_age_min: float
    median_age_max: float
    household_size_baseline: float
    household_size_age_slope: float
    household_size_ses_slope: float
    household_size_ses_quadratic_coef: float
    household_size_noise_sd: float = Field(gt=0)
    household_size_min: float
    household_size_max: float
    daycare_log_intercept: float
    daycare_household_size_coef: float
    daycare_ses_coef: float
    daycare_age_coef: float
    school_status_reference_shares: dict[str, float]
    school_existing_household_size_coef: float
    school_planned_age_coef: float

    @model_validator(mode="after")
    def validate_ranges_and_probabilities(self) -> NeighborhoodSettings:
        _validate_min_max(self.ses_min, self.ses_max, "neighborhood.ses")
        _validate_min_max(
            self.median_age_min,
            self.median_age_max,
            "neighborhood.median_age",
        )
        _validate_min_max(
            self.household_size_min,
            self.household_size_max,
            "neighborhood.household_size",
        )
        if not (
            self.median_age_min
            <= self.median_age_baseline
            <= self.median_age_max
        ):
            raise ValueError(
                "baseline must be within its bounds: "
                "neighborhood.median_age_baseline"
            )
        if not (
            self.household_size_min
            <= self.household_size_baseline
            <= self.household_size_max
        ):
            raise ValueError(
                "baseline must be within its bounds: "
                "neighborhood.household_size_baseline"
            )
        if self.household_size_min <= 1:
            raise ValueError(
                "household size minimum must exceed 1: "
                "neighborhood.household_size_min"
            )
        _validate_probability_map(
            self.school_status_reference_shares,
            {"existing", "planned", "none"},
            "neighborhood.school_status_reference_shares",
        )
        # The draw takes the log of each share.
        if any(
            share <= 0
            for share in self.school_status_reference_shares.values()
        ):
            raise ValueError(
                "reference shares must be positive: "
                "neighborhood.school_status_reference_shares"
            )
        return self


class RoomMixSettings(_Settings):
    """Apartment room-composition distribution within a building."""

    supported_rooms: tuple[int, ...]
    base_shares: dict[int, float]
    household_size_tilt: float
    ses_tilt: float
    building_size_tilt: float
    room_distance_divisor: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_rooms_and_shares(self) -> RoomMixSettings:
        if not self.supported_rooms:
            raise ValueError("supported rooms must not be empty: room_mix")
        _validate_probability_map(
            self.base_shares,
            set(self.supported_rooms),
            "room_mix.base_shares",
        )
        return self


class BuildingSettings(_Settings):
    """Building-count, apartment-count, and room-mix settings."""

    buildings_per_neighborhood_min: int = Field(gt=0)
    buildings_per_neighborhood_rate: float = Field(gt=0)
    urban_renewal_log_odds_intercept: float
    urban_renewal_median_age_coef: float
    urban_renewal_existing_school_coef: float
    urban_renewal_planned_school_coef: float
    urban_renewal_plan_sd: float = Field(gt=0)
    tower_log_odds_intercept: float
    tower_ses_coef: float
    tower_urban_renewal_coef: float
    tower_propensity_sd: float = Field(gt=0)
    texture_apartments_median: float
    tower_apartments_median: float
    apartments_neighborhood_log_sd: float = Field(gt=0)
    apartments_building_log_sd: float = Field(gt=0)
    # Positive: the room tilt takes the log of each building's size.
    apartments_per_building_min: int = Field(gt=0)
    apartments_per_building_max: int
    buildings_per_neighborhood: tuple[int, ...]
    apartments_per_building: tuple[int, ...]
    room_mix: RoomMixSettings

    @model_validator(mode="after")
    def validate_ranges_and_overrides(self) -> BuildingSettings:
        _validate_min_max(
            self.apartments_per_building_min,
            self.apartments_per_building_max,
            "building.apartments_per_building",
        )
        for name in ("texture_apartments_median", "tower_apartments_median"):
            if not (
                self.apartments_per_building_min
                <= getattr(self, name)
                <= self.apartments_per_building_max
            ):
                raise ValueError(
                    f"median must be within the apartment bounds: building.{name}"
                )
        if any(value <= 0 for value in self.buildings_per_neighborhood):
            raise ValueError("building counts must be positive")
        for value in self.apartments_per_building:
            if not (
                self.apartments_per_building_min
                <= value
                <= self.apartments_per_building_max
            ):
                raise ValueError(
                    "building apartment overrides must be within configured "
                    "bounds"
                )
        return self


class ApartmentSettings(_Settings):
    """Reserved settings boundary for future apartment generation controls."""


class TotalChildrenSettings(_Settings):
    """NB2 total-children model coefficients and dispersion settings."""

    intercept: float
    room_log_mean_effects: dict[int, float]
    ses_quadratic_coef: float
    # Household size with no children aged 3-18; the household-size term is
    # log((H - childless) / (reference - childless)).
    childless_household_size: float
    household_size_coef: float
    daycare_saturation_coef: float
    existing_school_coef: float
    planned_school_coef: float
    median_age_coef: float
    rooms_household_interaction_coef: float
    new_area_coef: float
    daycare_saturation_scale: float = Field(gt=0)
    building_effect_sd: float = Field(gt=0)
    neighborhood_effect_sd: float = Field(gt=0)
    nb_dispersion_phi: float = Field(gt=0)
    # The NB2 draw is clipped here.
    max_children: int = Field(ge=1)


class CohortSettings(_Settings):
    """Age-cohort composition model coefficients and reference shares."""

    reference_shares: dict[str, float]
    room_coef: float
    daycare_coef: float
    median_age_coef: float
    household_size_coef: float
    planned_school_coef: float
    new_area_coef: float
    building_effect_sd: float = Field(gt=0)
    kindergarten_lifecycle_slope: float
    highschool_lifecycle_slope: float

    @model_validator(mode="after")
    def validate_reference_shares(self) -> CohortSettings:
        _validate_probability_map(
            self.reference_shares,
            {"kindergarten", "elementary", "highschool"},
            "cohort.reference_shares",
        )
        return self


class ValidationSettings(_Settings):
    """Test-only calibration and coefficient-recovery acceptance thresholds."""

    mean_children_min: float
    mean_children_max: float
    zero_share_min: float
    zero_share_max: float
    recovery_abs_tolerance: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_ranges(self) -> ValidationSettings:
        _validate_min_max(
            self.mean_children_min,
            self.mean_children_max,
            "validation.mean_children",
        )
        _validate_min_max(
            self.zero_share_min,
            self.zero_share_max,
            "validation.zero_share",
        )
        return self


class Config(_Settings):
    """Complete generation configuration loaded from the stage YAML file."""

    simulation: SimulationSettings
    transforms: TransformSettings = Field(validation_alias="features")
    neighborhood: NeighborhoodSettings
    building: BuildingSettings
    apartment: ApartmentSettings
    total_children: TotalChildrenSettings
    cohort: CohortSettings

    @model_validator(mode="after")
    def validate_cross_section_contracts(self) -> Config:
        building_override = self.building.buildings_per_neighborhood
        if (
            building_override
            and len(building_override) != self.simulation.n_neighborhoods
        ):
            raise ValueError(
                "building.buildings_per_neighborhood length must match "
                "simulation.n_neighborhoods"
            )

        # The outcome models' reference neighborhood is the one the
        # neighborhood draws center on.
        for reference_path, reference, baseline_path, baseline in (
            (
                "features.household_size_reference",
                self.transforms.household_size_reference,
                "neighborhood.household_size_baseline",
                self.neighborhood.household_size_baseline,
            ),
            (
                "features.median_age_reference",
                self.transforms.median_age_reference,
                "neighborhood.median_age_baseline",
                self.neighborhood.median_age_baseline,
            ),
        ):
            if reference != baseline:
                raise ValueError(f"{reference_path} must equal {baseline_path}")

        # The household-size term takes log(H - childless) for every drawn H.
        if (
            self.total_children.childless_household_size
            >= self.neighborhood.household_size_min
        ):
            raise ValueError(
                "total_children.childless_household_size must be below "
                "neighborhood.household_size_min"
            )

        supported_rooms = set(self.building.room_mix.supported_rooms)
        reference_room = min(supported_rooms)
        expected_effect_rooms = supported_rooms - {reference_room}
        if (
            set(self.total_children.room_log_mean_effects)
            != expected_effect_rooms
        ):
            raise ValueError(
                "total_children.room_log_mean_effects must include every "
                "supported room except the smallest reference room"
            )
        return self

    def with_overrides(self, overrides: Mapping[str, Mapping[str, object]]) -> Config:
        """A copy with ``overrides`` (section -> field -> value) applied and validated.

        Unlike ``model_copy(update=...)``, which skips validation, every value
        is coerced to its field's type (``9`` to ``9.0`` for a float) and every
        section and cross-section check runs again; a bad value raises
        ``ConfigError``. The transform settings may be named ``transforms``,
        the attribute, or ``features``, the file's key; errors use the latter.
        """
        raw = self.model_dump()
        # The dump names the section by its attribute; validation reads the
        # file's key. Renamed before merging, so an override under either name
        # lands in the one section validation reads.
        raw["features"] = raw.pop("transforms")
        for section, fields in overrides.items():
            key = "features" if section == "transforms" else section
            # An unknown section or field is left to extra="forbid".
            raw[key] = {**raw.get(key, {}), **fields}
        try:
            return Config.model_validate(raw)
        except ValidationError as error:
            _raise_config_error(error)
            raise AssertionError("unreachable")


def _validate_min_max(minimum: float, maximum: float, path: str) -> None:
    """Require a coherent inclusive numeric range."""
    if minimum > maximum:
        raise ValueError(f"minimum must not exceed maximum: {path}")


def _validate_probability_map(
    values: Mapping[str | int, float],
    expected_keys: set[str | int],
    path: str,
) -> None:
    """Require exact labels, non-negative values, and a unit total."""
    actual_keys = set(values)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys, key=str)
        unknown = sorted(actual_keys - expected_keys, key=str)
        messages = [
            *(f"missing key: {path}.{key}" for key in missing),
            *(f"unknown key: {path}.{key}" for key in unknown),
        ]
        raise ValueError("; ".join(messages))
    if any(value < 0 for value in values.values()):
        raise ValueError(f"probabilities must be non-negative: {path}")
    total = sum(values.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            f"probabilities must sum to 1.0: {path} (got {total})"
        )


def _load_yaml(path: str | Path) -> object:
    """Load YAML into the raw data the typed models validate.

    An empty file loads as ``None`` and fails validation like any other
    non-mapping, so nothing is checked here.
    """
    with Path(path).open(encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj)


def _raise_config_error(error: ValidationError) -> None:
    """Present Pydantic validation failures through the public error type."""
    messages: list[str] = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"])
        message = item["msg"]
        messages.append(f"{location}: {message}" if location else message)
    raise ConfigError("; ".join(messages)) from error


def load_simulation_config(path: str | Path) -> Config:
    """Load strict immutable generation settings from a stage YAML file."""
    raw = _load_yaml(path)
    try:
        return Config.model_validate(raw)
    except ValidationError as error:
        _raise_config_error(error)
        raise AssertionError("unreachable")
