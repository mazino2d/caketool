"""Serving: the same validated scoring path for notebooks, batch jobs and APIs.

- `ModelBundle`: fitted model + feature schema + reference profile + metadata, loaded
  from a registry version (``churn@prod``) or an exported directory.
- `Predictor`: schema-checked ``predict`` / ``predict_proba`` / ``predict_frame`` and
  chunked `Predictor.predict_batch` over DataFrames, CSV and Parquet files.
- `PredictionLog`: records scored inputs and predictions for monitoring.
- `create_app` / `serve`: FastAPI service (extra ``caketool[serve]``).
"""

from .bundle import BundleMetadata, ModelBundle
from .logs import PredictionLog
from .online import create_app, records_to_frame, serve
from .predictor import Predictor

__all__ = [
    "BundleMetadata",
    "ModelBundle",
    "PredictionLog",
    "Predictor",
    "create_app",
    "records_to_frame",
    "serve",
]
