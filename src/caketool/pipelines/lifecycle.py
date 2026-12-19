"""Lifecycle pipelines: plain functions that chain caketool's steps.

They are not an orchestrator: call them from a script, a notebook, cron, Airflow or
any scheduler. Each returns a result object and records what it did in the tracker.

- `run_training_pipeline`: checks → split → (tune) → train → evaluate → register →
  promote if the gate passes.
- `reproduce_run`: retrain from a run's stored config and compare the metrics.
- `evaluate_model`: score a registered model on new labeled data.
- `run_batch_inference`: validated, chunked scoring of a file or DataFrame.
- `run_monitoring`: drift of new data (or of the prediction log) against the model's
  reference profile, tracked as a ``monitor`` run.
"""

import math
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from caketool.core.config import EvaluationConfig, ExperimentConfig, PromotionGate, load_config
from caketool.core.errors import ConfigError
from caketool.core.logging import get_logger
from caketool.data.io import load_dataset, load_from_config
from caketool.modeling.trainer import Trainer, TrainResult
from caketool.monitoring.drift import DriftDetector, DriftReport, DriftThresholds
from caketool.registry.base import ModelRegistry, ModelVersion, PromotionResult
from caketool.registry.runs import get_registry, register_run
from caketool.serving.bundle import ModelBundle, resolve_registry
from caketool.serving.logs import PredictionLog
from caketool.serving.predictor import Predictor
from caketool.tracking.base import Tracker
from caketool.tracking.run import get_tracker, start_run

logger = get_logger(__name__)


def _frame(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    return source if isinstance(source, pd.DataFrame) else load_dataset(source)


# -- training -------------------------------------------------------------------------------


@dataclass
class TrainingPipelineResult:
    """Outcome of `run_training_pipeline`."""

    train: TrainResult
    version: ModelVersion | None = None
    promotion: PromotionResult | None = None

    @property
    def run_id(self) -> str:
        return self.train.run_id

    @property
    def metrics(self) -> dict[str, float]:
        return self.train.metrics


def run_training_pipeline(
    config: ExperimentConfig | str | Path,
    df: pd.DataFrame | None = None,
    *,
    overrides: list[str] | None = None,
    register: bool = True,
    promote_to: str | None = None,
    gate: PromotionGate | None = None,
    tracker: Tracker | None = None,
    registry: ModelRegistry | None = None,
    tables: dict | None = None,
) -> TrainingPipelineResult:
    """Train, then register the run as a new version and promote it if asked.

    Parameters
    ----------
    config : ExperimentConfig or path to YAML
    df : DataFrame, optional
        Training data; default: ``config.data.path``.
    overrides : list of str, optional
        ``dotted.key=value`` overrides (only when ``config`` is a path).
    register : bool
        Register the run as a version of ``registry.model_name`` (default: ``name``).
    promote_to : str, optional
        Alias to move to the new version if it passes ``gate``
        (default ``config.registry.gate``). A rejected promotion is not an error:
        check ``result.promotion.promoted``.
    tables : dict, optional
        DataFrames or sources replacing configured ``features.tables`` by name.
    """
    if not isinstance(config, ExperimentConfig):
        config = load_config(config, overrides=overrides or [])
    elif overrides:
        raise ConfigError("overrides apply only when config is a path")
    if promote_to and not register:
        raise ConfigError("promote_to needs register=True")
    tracker = tracker or get_tracker(config)
    result = TrainingPipelineResult(train=Trainer(config, tracker=tracker).fit(df, tables=tables))
    if not register:
        return result
    registry = registry or get_registry(config)
    name = config.registry.model_name or config.name
    result.version = register_run(result.run_id, name, tracker, registry)
    logger.info("Registered %s from run %s", result.version.ref, result.run_id)
    if promote_to:
        result.promotion = registry.promote(name, result.version.version, promote_to, gate or config.registry.gate)
        if result.promotion.promoted:
            logger.info("Promoted %s to @%s", result.version.ref, promote_to)
        else:
            logger.warning(
                "%s not promoted to @%s: %s", result.version.ref, promote_to, "; ".join(result.promotion.reasons)
            )
    return result


# -- reproduce ------------------------------------------------------------------------------


@dataclass
class ReproduceResult:
    """Outcome of `reproduce_run`."""

    original_run_id: str
    new_run_id: str
    original_metrics: dict[str, float]
    new_metrics: dict[str, float]
    data_fingerprint_match: bool | None
    warnings: list[str] = field(default_factory=list)

    @property
    def differences(self) -> dict[str, tuple[float, float]]:
        """Metrics whose values differ (``(original, new)``), NaN equal to NaN."""
        out = {}
        for key in sorted(set(self.original_metrics) | set(self.new_metrics)):
            a = self.original_metrics.get(key, math.nan)
            b = self.new_metrics.get(key, math.nan)
            if not (a == b or (math.isnan(a) and math.isnan(b))):
                out[key] = (a, b)
        return out

    @property
    def identical(self) -> bool:
        return not self.differences and self.data_fingerprint_match is not False


def _compared(metrics: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in metrics.items() if k.startswith(("train.", "valid.", "test.", "cv.", "tuning."))}


def reproduce_run(
    run_id: str,
    *,
    df: pd.DataFrame | None = None,
    data_path: str | Path | None = None,
    tracker: Tracker | None = None,
    uri: str | Path = ".caketool",
    tables: dict | None = None,
) -> ReproduceResult:
    """Retrain from the config stored with ``run_id`` and compare metrics.

    The data comes from ``df``, ``data_path`` or the config's data source; its
    fingerprint is checked against the one the original run recorded, and so is the
    fingerprint of the built features (``tables`` replaces configured related tables).
    The new run is tagged ``reproduces=<run_id>``.
    """
    tracker = tracker or _local_tracker(uri)
    info = tracker.get_run(run_id)
    if "config.yaml" not in tracker.list_artifacts(run_id):
        raise ConfigError(f"Run {run_id} has no stored config.yaml; it was not started from a config")
    with tempfile.TemporaryDirectory() as tmp:
        config = load_config(tracker.download_artifact(run_id, "config.yaml", Path(tmp)))
    if df is None:
        df = load_dataset(data_path) if data_path is not None else load_from_config(config.data, config.connections)

    from caketool import __version__
    from caketool.core.env import git_info
    from caketool.data.fingerprint import dataset_fingerprint

    warnings = []
    recorded = info.params.get("data.full.fingerprint")
    match = None if recorded is None else dataset_fingerprint(df) == recorded
    if match is False:
        warnings.append("dataset fingerprint differs from the original run: the data changed")
    if info.tags.get("caketool.version") not in (None, __version__):
        warnings.append(f"original run used caketool {info.tags['caketool.version']}, now {__version__}")
    git = git_info()
    if info.tags.get("git.sha") and git and git["sha"] != info.tags["git.sha"]:
        warnings.append(f"code is at commit {git['sha'][:12]}, the original run at {info.tags['git.sha'][:12]}")
    for w in warnings:
        logger.warning("reproduce %s: %s", run_id, w)

    new = Trainer(config, tracker=tracker).fit(
        df, run_name=f"reproduce-{run_id[:8]}", tags={"reproduces": run_id}, tables=tables
    )
    new_info = tracker.get_run(new.run_id)
    recorded_features = info.params.get("data.features.fingerprint")
    if recorded_features is not None and new_info.params.get("data.features.fingerprint") != recorded_features:
        message = "built features differ from the original run: a related table or the feature config changed"
        logger.warning("reproduce %s: %s", run_id, message)
        warnings.append(message)
    return ReproduceResult(
        original_run_id=run_id,
        new_run_id=new.run_id,
        original_metrics=_compared(info.metrics),
        new_metrics=_compared(new_info.metrics),
        data_fingerprint_match=match,
        warnings=warnings,
    )


def _local_tracker(uri: str | Path) -> Tracker:
    from caketool.core.config import TrackingConfig

    return get_tracker(TrackingConfig(uri=str(uri)))


# -- evaluation and inference ---------------------------------------------------------------


def evaluate_model(
    model: str | ModelBundle,
    data: pd.DataFrame | str | Path,
    *,
    registry: ModelRegistry | str | Path | None = None,
    target: str | None = None,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """Metrics of a registered model on labeled data (schema-checked).

    ``target`` and the metric list default to the model's training config.
    """
    from caketool.modeling.evaluator import Evaluator

    bundle = model if isinstance(model, ModelBundle) else ModelBundle.from_registry(model, registry)
    config = load_config_text(bundle.config_text)
    target = target or (config.data.target if config else None)
    if target is None:
        raise ConfigError(f"{bundle.ref} has no stored config; pass target=")
    df = _frame(data)
    if target not in df.columns:
        raise ConfigError(f"target column {target!r} not in the data")
    evaluation = config.evaluation if config else EvaluationConfig()
    if metrics is not None:
        evaluation = evaluation.model_copy(update={"metrics": metrics, "primary_metric": None})
    X = Predictor(bundle).prepare(df)
    return Evaluator(bundle.task, evaluation).evaluate(bundle.model, X, df[target])  # type: ignore[arg-type]


def load_config_text(text: str | None) -> ExperimentConfig | None:
    """Parse a stored ``config.yaml`` text (``None`` if there is none)."""
    if text is None:
        return None
    import yaml

    return load_config(yaml.safe_load(text))


def run_batch_inference(
    model: str | Predictor,
    source: pd.DataFrame | str | Path,
    output_path: str | Path | None = None,
    *,
    registry: ModelRegistry | str | Path | None = None,
    id_columns: list[str] | None = None,
    output: str = "all",
    chunk_size: int = 100_000,
    log: PredictionLog | str | Path | None = None,
    tables: dict | None = None,
) -> pd.DataFrame | Path:
    """Score ``source`` with ``model`` (``name@alias``, ``name:3`` or a `Predictor`).

    Features in the training config are built per chunk; ``tables`` replaces the
    configured related tables by name."""
    predictor = model if isinstance(model, Predictor) else Predictor.from_registry(model, registry)
    if log is not None and not isinstance(log, PredictionLog):
        log = PredictionLog(log)
    return predictor.predict_batch(
        source,
        output_path,
        id_columns=id_columns,
        output=output,
        chunk_size=chunk_size,
        log=log,  # type: ignore[arg-type]
        tables=tables,
    )


# -- monitoring -----------------------------------------------------------------------------


def run_monitoring(
    model: str | ModelBundle,
    current: pd.DataFrame | str | Path | None = None,
    *,
    registry: ModelRegistry | str | Path | None = None,
    log: PredictionLog | str | Path | None = None,
    start: datetime | str | None = None,
    end: datetime | str | None = None,
    thresholds: DriftThresholds | None = None,
    tracker: Tracker | None = None,
    experiment: str | None = None,
) -> DriftReport:
    """Drift report for ``model`` on ``current`` data or on its prediction log.

    With ``current``, features are taken from it (and scored to get prediction drift).
    Without, rows logged for this model version between ``start`` and ``end`` are used.
    The report is logged to a ``monitor`` run (experiment ``monitor-<model>`` by
    default) when a tracker is given.
    """
    bundle = model if isinstance(model, ModelBundle) else ModelBundle.from_registry(model, registry)
    detector = DriftDetector.from_bundle(bundle, thresholds)
    if current is not None:
        df = _frame(current)
        scores: np.ndarray | None = None
        predictor = Predictor(bundle)
        try:
            df = predictor.build(df)
        except Exception as e:  # noqa: BLE001 - drift on the raw inputs is still useful
            logger.warning("Could not build features for monitoring: %s", e)
        try:
            scores = predictor.predict_score(df)
        except Exception as e:  # noqa: BLE001 - drift on inputs is still useful
            logger.warning("Could not score current data for prediction drift: %s", e)
        report = detector.detect(df, scores=scores)
    else:
        if log is None:
            raise ConfigError("Give current data or a prediction log")
        log = log if isinstance(log, PredictionLog) else PredictionLog(log)
        rows = log.read(bundle.metadata.name, bundle.metadata.version, start=start, end=end)
        if rows.empty:
            raise ConfigError(f"No logged predictions for {bundle.ref} in the given window")
        report = detector.detect_log(rows)
    logger.info("%s", report.summary())
    if tracker is not None:
        with start_run(
            tracker=tracker,
            experiment=experiment or f"monitor-{bundle.metadata.name or 'model'}",
            name=f"drift-{bundle.ref}",
            tags={"kind": "monitor", "model": bundle.ref, "drift.status": report.status},
        ) as run:
            report.log(run)
    return report


def promote_version(
    name: str,
    version: int,
    alias: str = "prod",
    *,
    registry: ModelRegistry | str | Path | None = None,
    gate: PromotionGate | None = None,
) -> PromotionResult:
    """`ModelRegistry.promote` with a registry given by object or local path."""
    return resolve_registry(registry).promote(name, version, alias, gate)


__all__ = [
    "ReproduceResult",
    "TrainingPipelineResult",
    "evaluate_model",
    "load_config_text",
    "promote_version",
    "reproduce_run",
    "run_batch_inference",
    "run_monitoring",
    "run_training_pipeline",
]
