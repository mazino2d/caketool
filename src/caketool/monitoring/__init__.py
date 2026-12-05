"""Monitoring: input and prediction drift, and performance with delayed ground truth.

- `ReferenceProfile`: compact JSON summary of the training distribution, saved by the
  `Trainer` as ``reference.json`` and carried by every registered version.
- `DriftDetector`: PSI, Jensen–Shannon, KS and chi-square per feature and for the
  prediction → `DriftReport` with ``ok``/``warn``/``drift`` per feature.
- `join_ground_truth` / `performance_over_time`: match logged predictions with labels
  that arrive later and compute metrics per period.
"""

from .drift import (
    DriftDetector,
    DriftReport,
    DriftThresholds,
    FeatureDrift,
    chi2_pvalue,
    js_divergence,
    ks_from_quantiles,
    psi,
)
from .performance import evaluate_predictions, join_ground_truth, performance_over_time
from .reference import CategoricalProfile, NumericProfile, ReferenceProfile

__all__ = [
    "CategoricalProfile",
    "DriftDetector",
    "DriftReport",
    "DriftThresholds",
    "FeatureDrift",
    "NumericProfile",
    "ReferenceProfile",
    "chi2_pvalue",
    "evaluate_predictions",
    "join_ground_truth",
    "js_divergence",
    "ks_from_quantiles",
    "performance_over_time",
    "psi",
]
