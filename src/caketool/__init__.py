"""caketool: an opinionated layer over the machine learning lifecycle.

caketool ties together the steps between a dataset and a monitored model in production,
with one config and one interface from experiment to serving:

- **core**: validated experiment config (YAML + overrides), plugin registry, seeding,
  environment capture.
- **data**: data sources (local or ``gs://`` CSV/Parquet, source plugins), data quality
  checks, dataset/split fingerprints, schema inference and drift-aware validation, reproducible
  splitters (random, stratified, time, group, k-fold).
- **features**: point-in-time aggregates of related tables, derived columns in a
  portable expression language, and feature selection on training rows.
- **tracking**: `start_run` records config, seed, environment, git state, params,
  metrics and artifacts; local SQLite/file tracker by default.
- **modeling**: scikit-learn/XGBoost/LightGBM adapters with built-in preprocessing,
  task-aware metrics, Optuna tuning, and the end-to-end `Trainer`.
- **registry**: model versions registered from training runs, aliases
  (candidate/staging/prod) and promotion gates.
- **serving**: `ModelBundle` and the schema-checked `Predictor` for DataFrames, batch
  files and a FastAPI service; prediction logs for monitoring.
- **monitoring**: reference profiles saved with every model version, `DriftDetector`
  (PSI, JS, KS, chi-square) and performance over time with delayed ground truth.
- **pipelines**: the lifecycle as plain functions (`run_training_pipeline`,
  ``reproduce_run``, ``run_batch_inference``, ``run_monitoring``) for any scheduler.
- **cli**: ``caketool init | check | train | runs | models | reproduce | register | promote |
  eval | predict | serve | drift``.

Quick start
-----------
>>> import caketool
>>> cfg = caketool.load_config("config.yaml", overrides=["seed=7"])
>>> result = caketool.Trainer(cfg).fit()  # doctest: +SKIP
>>> result.metrics["test.auc"]  # doctest: +SKIP
>>> caketool.Predictor.from_registry("churn@prod").predict_frame(new_df)  # doctest: +SKIP
"""

try:
    from ._version import version as __version__
except ImportError:  # pragma: no cover - only without an installed build
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("caketool")
    except PackageNotFoundError:
        __version__ = "unknown"

from .core import ExperimentConfig, load_config, seed_everything  # noqa: E402
from .modeling import Trainer  # noqa: E402
from .monitoring import DriftDetector  # noqa: E402
from .pipelines import run_training_pipeline  # noqa: E402
from .serving import ModelBundle, Predictor  # noqa: E402
from .tracking import start_run  # noqa: E402

__all__ = [
    "DriftDetector",
    "ExperimentConfig",
    "ModelBundle",
    "Predictor",
    "Trainer",
    "__version__",
    "load_config",
    "run_training_pipeline",
    "seed_everything",
    "start_run",
]
