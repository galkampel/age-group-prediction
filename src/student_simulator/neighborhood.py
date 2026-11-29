from __future__ import annotations

import numpy as np
import pandas as pd

from .config import NeighborhoodSettings, SimulationSettings


class NeighborhoodSimulator:
    """Generate configured neighborhood context as a public DataFrame."""

    def __init__(
        self,
        simulation: SimulationSettings,
        settings: NeighborhoodSettings,
    ) -> None:
        """Extract the seed, row-count default, and neighborhood settings."""
        self._default_seed = simulation.seed
        self._default_n_neighborhoods = simulation.n_neighborhoods
        self._settings = settings

    def sample_neighborhoods(
        self,
        n_neighborhoods: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Sample one public row per neighborhood.

        Draws, in order (demographics first, facilities last): SES, median
        age (from SES), household size (from median age and SES), daycare
        counts (from household size, SES and median age), and school status
        (from household size and median age). The generator is consumed in
        that order: three normals, one Poisson and one uniform per row.

        Args:
            n_neighborhoods: Number of rows to generate. Uses the configured
                simulation default when omitted.
            rng: Optional shared generator. When omitted, a fresh generator is
                created from the configured simulation seed.

        Returns:
            Neighborhood features with stable IDs and no latent model effects.

        Raises:
            ValueError: If `n_neighborhoods` is not positive.
        """
        n = (
            self._default_n_neighborhoods
            if n_neighborhoods is None
            else n_neighborhoods
        )
        if n <= 0:
            raise ValueError("n_neighborhoods must be greater than zero")
        generator = (
            np.random.default_rng(self._default_seed) if rng is None else rng
        )

        neighborhood_ids = self._generate_ids(n)
        ses = self._sample_ses(n, generator)
        median_age = self._sample_median_age(ses, generator)
        household_size = self._sample_household_size(
            ses=ses,
            median_age=median_age,
            rng=generator,
        )
        n_daycares = self._sample_daycares(
            ses=ses,
            household_size=household_size,
            median_age=median_age,
            rng=generator,
        )
        school_status = self._sample_school_status(
            household_size=household_size,
            median_age=median_age,
            rng=generator,
        )

        return pd.DataFrame(
            {
                "neighborhood_id": neighborhood_ids,
                "ses": ses,
                "avg_household_size": household_size,
                "median_age": median_age,
                "n_daycares_500m": n_daycares,
                "school_status": school_status,
            }
        )

    def _generate_ids(self, n_neighborhoods: int) -> list[str]:
        """Return sequential, zero-padded IDs for generated neighborhoods."""
        return [f"N_{idx:03d}" for idx in range(1, n_neighborhoods + 1)]

    def _sample_ses(
        self,
        n_neighborhoods: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw SES values from the configured clipped normal distribution."""
        ncfg = self._settings
        return np.clip(
            rng.normal(
                loc=ncfg.ses_mean,
                scale=ncfg.ses_sd,
                size=n_neighborhoods,
            ),
            ncfg.ses_min,
            ncfg.ses_max,
        )

    def _sample_median_age(
        self,
        ses: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw SES-dependent median ages within configured bounds."""
        ncfg = self._settings
        age_noise = rng.normal(
            loc=0.0,
            scale=ncfg.median_age_noise_sd,
            size=len(ses),
        )
        return np.clip(
            ncfg.median_age_baseline + ncfg.median_age_ses_slope * ses + age_noise,
            ncfg.median_age_min,
            ncfg.median_age_max,
        )

    def _sample_household_size(
        self,
        ses: np.ndarray,
        median_age: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw age- and SES-dependent household sizes within configured bounds.

        The squared SES term is centred on its mean, ``ses_mean**2 + ses_sd**2``,
        so the baseline is the mean household size at the baseline age (for
        ``ses_mean`` = 0). The SES-0 level is computed first and the terms are
        then added in the order used before the centring, so a config re-solved
        at the new baseline draws exactly the earlier household sizes.
        """
        ncfg = self._settings
        hh_noise = rng.normal(
            loc=0.0,
            scale=ncfg.household_size_noise_sd,
            size=len(median_age),
        )
        ses_zero_level = (
            ncfg.household_size_baseline
            - ncfg.household_size_ses_quadratic_coef
            * (ncfg.ses_mean**2 + ncfg.ses_sd**2)
        )
        return np.clip(
            ses_zero_level
            + ncfg.household_size_age_slope
            * (median_age - ncfg.median_age_baseline)
            + ncfg.household_size_ses_slope * ses
            + ncfg.household_size_ses_quadratic_coef * ses**2
            + hh_noise,
            ncfg.household_size_min,
            ncfg.household_size_max,
        )

    def _sample_daycares(
        self,
        ses: np.ndarray,
        household_size: np.ndarray,
        median_age: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw daycare counts from the configured log-linear Poisson model."""
        ncfg = self._settings
        daycare_log_mu = (
            ncfg.daycare_log_intercept
            + ncfg.daycare_household_size_coef
            * (household_size - ncfg.household_size_baseline)
            + ncfg.daycare_ses_coef * ses
            + ncfg.daycare_age_coef
            * (median_age - ncfg.median_age_baseline)
        )
        return rng.poisson(lam=np.exp(daycare_log_mu)).astype(int)

    def _sample_school_status(
        self,
        household_size: np.ndarray,
        median_age: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw school status from per-row multinomial-logit probabilities.

        The reference shares are exact at the reference neighborhood
        (baseline household size and age). One uniform per row is inverted
        through the row's cumulative probabilities, since ``rng.choice``
        cannot take per-row probabilities.
        """
        ncfg = self._settings
        shares = ncfg.school_status_reference_shares
        school_labels = np.array(["existing", "planned", "none"], dtype=object)
        logits = np.column_stack(
            [
                np.log(shares["existing"])
                + ncfg.school_existing_household_size_coef
                * (household_size - ncfg.household_size_baseline),
                np.log(shares["planned"])
                + ncfg.school_planned_age_coef
                * (median_age - ncfg.median_age_baseline),
                np.full(len(household_size), np.log(shares["none"])),
            ]
        )
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        uniforms = rng.random(len(household_size))
        # Only the first two cumulative edges: the last is 1 up to rounding.
        cumulative = np.cumsum(probabilities, axis=1)[:, :-1]
        label_index = (uniforms[:, None] >= cumulative).sum(axis=1)
        return school_labels[label_index]
