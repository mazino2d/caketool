"""caketool: an opinionated layer over the machine learning lifecycle.

caketool ties together the steps between a dataset and a monitored model in production,
with one config and one interface from experiment to serving:

- **core**: validated experiment config (YAML + overrides), plugin registry, seeding,
  environment capture.
- **data**: data quality checks, dataset/split fingerprints, schema inference and
  enforcement, reproducible splitters (random, stratified, time, group, k-fold).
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

More lands during the 2.0 pre-releases: ``pipelines`` and the full ``caketool`` CLI.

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
    "seed_everything",
    "start_run",
]
