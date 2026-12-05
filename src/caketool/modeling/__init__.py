"""Modeling: adapters, metrics, evaluation, tuning and the end-to-end `Trainer`.

- `build_model` / `ModelAdapter`: one interface over scikit-learn, XGBoost and LightGBM,
  with preprocessing and label encoding built in (``model`` plugin kind).
- `Evaluator`: task-aware metrics (``metric`` plugin kind), per split and per CV fold.
- `OptunaTuner`: hyperparameter search on validation rows or CV folds (``tuner`` kind).
- `Trainer`: checks → split → schema → tune → fit → evaluate → track.
"""

from .adapters import LightGBMAdapter, ModelAdapter, SklearnAdapter, XGBoostAdapter, build_model
from .evaluator import Evaluator, aggregate_folds, primary_metric, resolve_metrics
from .metrics import DEFAULT_METRICS, DEFAULT_PRIMARY, Metric, get_metric, register_metric
from .preprocess import TabularPreprocessor
from .trainer import Trainer, TrainResult
from .tuning import OptunaTuner, Tuner, TuningResult, validate_search_space

__all__ = [
    "DEFAULT_METRICS",
    "DEFAULT_PRIMARY",
    "Evaluator",
    "LightGBMAdapter",
    "Metric",
    "ModelAdapter",
    "OptunaTuner",
    "SklearnAdapter",
    "TabularPreprocessor",
    "TrainResult",
    "Trainer",
    "Tuner",
    "TuningResult",
    "XGBoostAdapter",
    "aggregate_folds",
    "build_model",
    "get_metric",
    "primary_metric",
    "register_metric",
    "resolve_metrics",
    "validate_search_space",
]
