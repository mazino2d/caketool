"""Run context: one ``with`` block records everything needed to reproduce a result.

Entering `start_run` with a config:

- seeds Python/NumPy from ``config.seed``;
- logs the flattened config as params and the resolved YAML as ``config.yaml``;
- tags the run with the config hash, caketool version and git commit/dirty state;
- stores the environment snapshot as ``environment.json``.

Leaving the block ends the run as ``finished``, or ``failed``/``killed`` on an exception.
Runs nest: a run started inside another becomes its child.
"""

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from caketool.core.config import ExperimentConfig, TrackingConfig, save_config
from caketool.core.env import capture_environment
from caketool.core.errors import TrackingError
from caketool.core.logging import get_logger
from caketool.core.registry import build_plugin
from caketool.core.seed import seed_everything

from .base import RunInfo, RunStatus, Tracker

logger = get_logger(__name__)

_active: ContextVar[tuple["Run", ...]] = ContextVar("caketool_active_runs", default=())


def get_tracker(config: TrackingConfig | ExperimentConfig | None = None) -> Tracker:
    """Build the tracker named by ``config.backend`` (default: local at ``.caketool``)."""
    if isinstance(config, ExperimentConfig):
        config = config.tracking
    config = config or TrackingConfig()
    return build_plugin("tracker", config.backend, uri=config.uri)


class Run:
    """Handle on an active run. Obtain one from `start_run`.

    Attributes
    ----------
    run_id : str
    tracker : Tracker
    config : ExperimentConfig or None
    """

    def __init__(self, tracker: Tracker, run_id: str, config: ExperimentConfig | None = None) -> None:
        self.tracker = tracker
        self.run_id = run_id
        self.config = config

    def __repr__(self) -> str:
        return f"Run(run_id={self.run_id!r}, tracker={self.tracker!r})"

    @property
    def info(self) -> RunInfo:
        """Current record of the run from the tracker."""
        return self.tracker.get_run(self.run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log parameters; nested mappings become dotted keys. Immutable per key."""
        self.tracker.log_params(self.run_id, params)

    def log_param(self, key: str, value: Any) -> None:
        self.log_params({key: value})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log numeric metrics, optionally at a ``step``."""
        self.tracker.log_metrics(self.run_id, metrics, step=step)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        self.log_metrics({key: value}, step=step)

    def set_tags(self, tags: dict[str, Any]) -> None:
        self.tracker.set_tags(self.run_id, {k: str(v) for k, v in tags.items()})

    def log_artifact(self, local_path: str | Path, artifact_path: str | None = None) -> str:
        """Copy a file or directory into the run. Returns its relative artifact path."""
        return self.tracker.log_artifact(self.run_id, local_path, artifact_path)

    def log_dict(self, data: Any, artifact_path: str) -> str:
        """Store a JSON-serialisable object as a ``.json`` artifact."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(artifact_path).name
            path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
            return self.log_artifact(path, artifact_path)

    def log_text(self, text: str, artifact_path: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(artifact_path).name
            path.write_text(text, encoding="utf-8")
            return self.log_artifact(path, artifact_path)

    def log_object(self, obj: Any, artifact_path: str) -> str:
        """Store any picklable object with joblib (e.g. a fitted estimator)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(artifact_path).name
            joblib.dump(obj, path)
            return self.log_artifact(path, artifact_path)

    def log_frame(self, df: pd.DataFrame, artifact_path: str) -> str:
        """Store a DataFrame as CSV (small tables: predictions sample, report, importance)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(artifact_path).name
            df.to_csv(path, index=False)
            return self.log_artifact(path, artifact_path)

    def log_dataset(self, df: pd.DataFrame, name: str, sample: int | None = None) -> str:
        """Record a dataset's fingerprint, shape and columns (not its content).

        Logs params ``data.<name>.rows`` / ``.columns`` / ``.fingerprint``, and
        returns the fingerprint.
        """
        from caketool.data.fingerprint import dataset_fingerprint

        fp = dataset_fingerprint(df, sample=sample)
        self.log_params({f"data.{name}": {"rows": len(df), "columns": df.shape[1], "fingerprint": fp}})
        return fp

    def load_artifact_path(self, artifact_path: str) -> Path:
        return self.tracker.download_artifact(self.run_id, artifact_path)


def active_run() -> Run | None:
    """The innermost active run in this context, if any."""
    stack = _active.get()
    return stack[-1] if stack else None


def _require_active() -> Run:
    run = active_run()
    if run is None:
        raise TrackingError("No active run; use `with caketool.start_run(...)`")
    return run


def log_params(params: dict[str, Any]) -> None:
    """Log params to the active run."""
    _require_active().log_params(params)


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log metrics to the active run."""
    _require_active().log_metrics(metrics, step=step)


def _record_config(run: Run, config: ExperimentConfig) -> None:
    run.log_params({"config": config.to_dict()})
    with tempfile.TemporaryDirectory() as tmp:
        run.log_artifact(save_config(config, Path(tmp) / "config.yaml"), "config.yaml")


def _record_environment(run: Run) -> None:
    from caketool import __version__

    env = capture_environment()
    run.log_dict(env, "environment.json")
    tags = {"caketool.version": __version__}
    git = env.get("git")
    if git:
        tags["git.sha"] = git["sha"]
        tags["git.dirty"] = str(git["dirty"]).lower()
        if git["dirty"]:
            logger.warning("Git work tree has uncommitted changes; the run may not be reproducible from its commit")
    run.set_tags(tags)


@contextmanager
def start_run(
    config: ExperimentConfig | None = None,
    *,
    experiment: str | None = None,
    name: str | None = None,
    tags: dict[str, Any] | None = None,
    tracker: Tracker | None = None,
    nested: bool | None = None,
    seed: bool = True,
) -> Iterator[Run]:
    """Start a tracked run.

    Parameters
    ----------
    config : ExperimentConfig, optional
        Recorded in full (params, ``config.yaml``, ``config_hash`` tag) and used for the
        experiment name, tracker and seed.
    experiment : str, optional
        Experiment name; default ``config.tracking.experiment``, then ``config.name``,
        then ``"default"``.
    name : str, optional
        Run name.
    tags : dict, optional
        Extra tags, merged over ``config.tracking.tags``.
    tracker : Tracker, optional
        Default: the parent run's tracker, else built from ``config.tracking``.
    nested : bool, optional
        Make this run a child of the active run. Default: ``True`` when a run is active.
    seed : bool
        Call `seed_everything` with ``config.seed``.

    Yields
    ------
    Run

    Examples
    --------
    >>> with start_run(cfg) as run:  # doctest: +SKIP
    ...     run.log_metrics({"auc": 0.81})
    """
    parent = active_run()
    if nested is None:
        nested = parent is not None
    if nested and parent is None:
        raise TrackingError("nested=True but there is no active run")
    if tracker is None:
        tracker = parent.tracker if (nested and parent is not None) else get_tracker(config)
    if experiment is None:
        if config is not None:
            experiment = config.tracking.experiment or config.name
        elif nested and parent is not None:
            experiment = parent.info.experiment
        else:
            experiment = "default"
    all_tags = dict(config.tracking.tags) if config is not None else {}
    all_tags.update({k: str(v) for k, v in (tags or {}).items()})
    if config is not None:
        all_tags["config_hash"] = config.config_hash()
        all_tags["task"] = config.task

    run_id = tracker.create_run(
        experiment, name=name, tags=all_tags, parent_run_id=parent.run_id if nested and parent else None
    )
    run = Run(tracker, run_id, config)
    token = _active.set((*_active.get(), run))
    status: RunStatus = "finished"
    try:
        if config is not None:
            if seed:
                seed_everything(config.seed)
            _record_config(run, config)
        if not nested:
            _record_environment(run)
        yield run
    except KeyboardInterrupt:
        status = "killed"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        _active.reset(token)
        try:
            tracker.end_run(run_id, status)
        except TrackingError as e:  # pragma: no cover - never mask the original error
            logger.error("Could not end run %s: %s", run_id, e)
