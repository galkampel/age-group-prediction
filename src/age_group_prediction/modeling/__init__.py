"""Age-group models as scikit-learn-style estimators.

Each model subclasses :class:`BaseAgeGroupModel`: settings in the constructor,
``fit(X, y, exposure=None)`` and ``predict(X, exposure=None)``; a caller
scores the predictions with :mod:`~age_group_prediction.scoring`. The
Bayesian classes (:mod:`.bayesian`) do not subclass it: they give draws,
not a point prediction (M63). This package replaces
``models/`` and ``modeling_config``, which are deleted once every model is
rebuilt here.
"""

from .base import BaseAgeGroupModel
from .bayesian import (
    BayesianCohortConcentrationModel,
    BayesianCompositeModel,
    BayesianTotalModel,
    ConcentrationPriors,
    NeighborhoodEffect,
    NeighborhoodIndexTransformer,
    SVIFit,
    SVISettings,
    TotalPriors,
)
from .cohort_probability import (
    CalibrationMethod,
    Classifier,
    CohortProbabilityModel,
    ReplicationMethod,
)
from .count_model import CountModel, ExposureRegressor, Regressor
from .independent_cohorts import CohortModels, IndependentCohortModels
from .negative_binomial import NegativeBinomialRegressor
from .total_times_probability import TotalTimesProbabilityModel

__all__ = [
    "BaseAgeGroupModel",
    "BayesianCohortConcentrationModel",
    "BayesianCompositeModel",
    "BayesianTotalModel",
    "CalibrationMethod",
    "Classifier",
    "CohortModels",
    "CohortProbabilityModel",
    "ConcentrationPriors",
    "CountModel",
    "ExposureRegressor",
    "IndependentCohortModels",
    "NegativeBinomialRegressor",
    "NeighborhoodEffect",
    "NeighborhoodIndexTransformer",
    "Regressor",
    "ReplicationMethod",
    "SVIFit",
    "SVISettings",
    "TotalPriors",
    "TotalTimesProbabilityModel",
]
