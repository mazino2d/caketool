"""caketool: an opinionated layer over the machine learning lifecycle.

caketool ties together the steps between a dataset and a monitored model in production,
with one config and one interface from experiment to serving:

- **core**: validated experiment config (YAML + overrides), plugin registry, seeding,
  environment capture.
- **data**: data quality checks, dataset/split fingerprints, schema inference and
  enforcement, reproducible splitters (random, stratified, time, group, k-fold).

More packages land during the 2.0 pre-releases: ``modeling`` (adapters, trainer, evaluator, tuning), ``tracking`` (runs,
local tracker, MLflow/W&B), ``registry`` (model versions and aliases), ``serving``
(batch and online prediction), ``monitoring`` (drift, delayed ground truth),
``pipelines`` and the ``caketool`` CLI.

Quick start
-----------
>>> import caketool
>>> cfg = caketool.load_config("config.yaml", overrides=["seed=7"])
>>> cfg.config_hash()  # doctest: +SKIP
"""

from .core import ExperimentConfig, load_config, seed_everything

try:
    from ._version import version as __version__
except ImportError:  # pragma: no cover - only without an installed build
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("caketool")
    except PackageNotFoundError:
        __version__ = "unknown"

__all__ = ["ExperimentConfig", "__version__", "load_config", "seed_everything"]
