"""Tracking: runs, params, metrics, artifacts and the environment behind every result.

- `start_run`: context manager that records config, seed, environment and git state.
- `Run`: log params/metrics/artifacts/objects/dataset fingerprints.
- `Tracker`: backend interface; `LocalTracker` (SQLite + files under ``.caketool``) is
  the default. MLflow and W&B backends plug in through the ``tracker`` plugin kind.
- `runs_to_frame`, `compare_runs`, `best_run`: query helpers.
"""

from .base import MetricPoint, RunInfo, RunStatus, Tracker, flatten
from .local import LocalTracker
from .query import best_run, compare_runs, runs_to_frame
from .run import Run, active_run, get_tracker, log_metrics, log_params, start_run

__all__ = [
    "LocalTracker",
    "MetricPoint",
    "Run",
    "RunInfo",
    "RunStatus",
    "Tracker",
    "active_run",
    "best_run",
    "compare_runs",
    "flatten",
    "get_tracker",
    "log_metrics",
    "log_params",
    "runs_to_frame",
    "start_run",
]
