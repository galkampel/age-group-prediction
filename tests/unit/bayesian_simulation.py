"""The Bayesian models' recovery tests: real-looking buildings, simulated children, and the posterior beside the truth.

The buildings (their features, apartments and neighborhoods) come from the
project's simulator; only the children are drawn here, from the model's own
equations with known parameter values, so a test can check that a fit finds
those values again. The equations are in docs/MODEL3_PLAN.md §3.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from age_group_prediction.preprocessing import ShareTransformer
from student_simulator import StudentPopulationSimulator, load_simulation_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "simulation.yml"


def simulated_buildings(n_buildings: int, random_state: int) -> pd.DataFrame:
    """``n_buildings`` buildings drawn at random from a city simulated as notebook 03's.

    Only their features and apartments are meant to be used: their own
    children counts come from the simulator's equations, not the model's.
    """
    # Notebook 03's city: 150 neighborhoods at 9 buildings each on average,
    # about 1,500 buildings (the config alone has 60 neighborhoods).
    config = load_simulation_config(CONFIG_PATH).with_overrides(
        {
            "simulation": {"n_neighborhoods": 150},
            "building": {"buildings_per_neighborhood_rate": 9.0},
        }
    )
    city = StudentPopulationSimulator.from_config(config).simulate().dataset
    # The room shares the feature plans read, the 3-room share their reference.
    city = ShareTransformer(
        ("3_rooms", "4_rooms", "5_rooms", "6_rooms"), reference_column="3_rooms"
    ).fit_transform(city)
    return city.sample(n=n_buildings, random_state=random_state)


def simulate_totals(
    *,
    features: np.ndarray,
    apartments: np.ndarray,
    intercept: float,
    coefficients: np.ndarray,
    size_coefficient: float,
    neighborhood_effects: np.ndarray,
    dispersion: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each building's total, ``C_b ~ NB2(μ_b, δ)``.

    ``log μ_b = log A_b + θ (log A_b - mean log A) + β0 + x_bᵀβ + u_j[b]``,
    the mean over these buildings, as the model centers on its training rows.
    ``size_coefficient`` is θ (0: children proportional to apartments),
    ``neighborhood_effects`` is each building's u_j[b], (n,) (zeros: no
    neighborhood effect), and ``dispersion`` is δ:
    ``Var(C_b) = μ_b (1 + δ μ_b)``.
    """
    log_apartments = np.log(apartments)  # (n,)
    size_term = size_coefficient * (log_apartments - log_apartments.mean())  # (n,)
    # μ_b = A_b × exp(the rest of log μ_b), (n,)
    mean = apartments * np.exp(
        size_term + intercept + features @ coefficients + neighborhood_effects
    )
    # numpy's negative binomial with n = 1/δ and p = n / (n + μ) has mean μ
    # and variance μ (1 + δ μ): the model's NB2.
    inverse_dispersion = 1.0 / dispersion
    totals = rng.negative_binomial(
        inverse_dispersion, inverse_dispersion / (inverse_dispersion + mean)
    )
    return totals.astype(float)


def simulate_cohort_counts(
    *,
    features: np.ndarray,
    totals: np.ndarray,
    intercepts: np.ndarray,
    coefficients: np.ndarray,
    neighborhood_effects: np.ndarray,
    concentration: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each building's cohort counts given its total, ``(C_b,1 … C_b,K) | C_b ~ DM(C_b, ξ p_b)``, (n, K).

    ``features`` is (n, P); ``totals`` the buildings' numbers of children,
    integers, (n,); ``intercepts`` γ0, (K - 1,), and ``coefficients`` γ,
    (P, K - 1), one per free cohort; ``neighborhood_effects`` is each
    building's v_j[b],k, (n, K - 1) (zeros: no neighborhood effect);
    ``concentration`` is ξ. The free cohorts' columns come first and the
    reference cohort's, logit 0, last.
    """
    # Each free cohort's log-odds against the reference, (n, K - 1): G_b,k
    free_logits = intercepts + features @ coefficients + neighborhood_effects
    # The reference's logit 0 appended last, (n, K)
    cohort_logits = np.column_stack((free_logits, np.zeros(len(features))))
    expected_shares = softmax(cohort_logits, axis=1)  # (n, K): p_b
    # A building's own shares ~ Dirichlet(ξ p_b): independent gamma draws
    # over their sum (numpy's dirichlet takes one concentration vector).
    gammas = rng.gamma(concentration * expected_shares)  # (n, K)
    shares = gammas / gammas.sum(axis=1, keepdims=True)  # (n, K), rows sum to 1
    # Its children divided by those shares; numpy wants integer totals.
    return rng.multinomial(totals, shares).astype(float)  # (n, K)


def posterior_beside_truth(true_values: pd.Series, draws: pd.DataFrame) -> pd.DataFrame:
    """Each parameter's true value, posterior mean and SD, and how many SDs the mean is off.

    ``true_values`` is indexed by parameter name; ``draws`` has one column per
    parameter and one row per draw. They are matched by name: a name missing
    from either side gives NaN, which fails any "within 3 SDs" check.
    """
    table = pd.DataFrame(
        {
            "true": true_values,
            "posterior_mean": draws.mean(),
            # ddof=0, numpy's default: the SD of the draws themselves.
            "posterior_sd": draws.std(ddof=0),
        }
    )
    table["sds_off"] = (table["posterior_mean"] - table["true"]) / table["posterior_sd"]
    return table
