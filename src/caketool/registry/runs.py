"""Register a tracked training run as a model version."""

import tempfile
from pathlib import Path

from caketool.core.config import ExperimentConfig, RegistryConfig
from caketool.core.errors import RegistryError, TrackingError
from caketool.core.registry import build_plugin
from caketool.tracking.base import Tracker

from .base import ModelRegistry, ModelVersion

# Files copied from the run into the version, when the run has them.
VERSION_FILES = ("schema.json", "reference.json", "feature_importance.csv", "config.yaml", "quality.json")


def get_registry(config: RegistryConfig | ExperimentConfig | None = None) -> ModelRegistry:
    """Build the registry named by ``config.backend`` (default: local at ``.caketool``)."""
    if isinstance(config, ExperimentConfig):
        config = config.registry
    config = config or RegistryConfig()
    return build_plugin("registry", config.backend, uri=config.uri)


def _primary(task: str | None, params: dict, metrics: dict[str, float]) -> tuple[str | None, bool]:
    """Pick the gate metric of a run: test, then valid, then CV mean of the primary metric."""
    if task is None:
        return None, True
    from caketool.modeling.metrics import DEFAULT_PRIMARY, get_metric

    name = params.get("config.evaluation.primary_metric") or DEFAULT_PRIMARY.get(task)
    if name is None:
        return None, True
    greater = get_metric(name, task).greater_is_better  # type: ignore[arg-type]
    for key in (f"test.{name}", f"valid.{name}", f"cv.{name}.mean"):
        if key in metrics:
            return key, greater
    return None, greater


def register_run(
    run_id: str,
    name: str,
    tracker: Tracker,
    registry: ModelRegistry,
    *,
    description: str | None = None,
    tags: dict[str, str] | None = None,
) -> ModelVersion:
    """Create a new version of model ``name`` from the artifacts of training run ``run_id``.

    The run must have finished and logged a ``model`` artifact (as `Trainer` does). Its
    metrics, task, experiment, config hash and schema travel with the version.
    """
    info = tracker.get_run(run_id)
    if info.status != "finished":
        raise RegistryError(f"Run {run_id} is {info.status}; only finished runs can be registered")
    artifacts = set(tracker.list_artifacts(run_id))
    if not any(a.startswith("model/") for a in artifacts):
        raise RegistryError(f"Run {run_id} has no 'model' artifact")
    task = info.tags.get("task") or info.params.get("config.task")
    primary, greater = _primary(task, info.params, info.metrics)
    version_tags = {
        k: v for k, v in info.tags.items() if k in ("config_hash", "git.sha", "git.dirty", "caketool.version")
    }
    version_tags.update(tags or {})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            model_dir = tracker.download_artifact(run_id, "model", Path(tmp) / "dl")
            extras = {f: tracker.download_artifact(run_id, f, Path(tmp) / "x") for f in VERSION_FILES if f in artifacts}
        except TrackingError as e:
            raise RegistryError(f"Cannot fetch artifacts of run {run_id}: {e}") from e
        return registry.create_version(
            name,
            model_dir,
            run_id=run_id,
            experiment=info.experiment,
            task=task,
            metrics=info.metrics,
            primary_metric=primary,
            greater_is_better=greater,
            tags=version_tags,
            description=description,
            extra_files=extras,
        )
