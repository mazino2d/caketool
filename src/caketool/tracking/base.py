"""Tracker interface and run records shared by every tracking backend."""

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

RunStatus = Literal["running", "finished", "failed", "killed"]


class RunInfo(BaseModel):
    """A run as stored by a tracker. ``metrics`` holds the latest value per key."""

    run_id: str
    experiment: str
    name: str | None = None
    status: RunStatus
    start_time: datetime
    end_time: datetime | None = None
    parent_run_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    artifact_uri: str | None = None


class MetricPoint(BaseModel):
    """One logged value of a metric."""

    step: int | None
    value: float
    timestamp: datetime


def flatten(data: dict[str, Any], prefix: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys: ``{"a": {"b": 1}} -> {"a.b": 1}``.
    Empty mappings are kept as ``{}`` values so they stay visible."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        full = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(flatten(value, full, sep))
        else:
            out[full] = value
    return out


def check_metric_value(key: str, value: Any) -> float:
    """Coerce a metric value to float. Bools and strings are rejected; NaN and inf pass."""
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"Metric {key!r} must be a number, got {type(value).__name__}")
    try:
        return float(value)
    except (TypeError, ValueError) as e:
        raise TypeError(f"Metric {key!r} must be a number, got {type(value).__name__}") from e


class Tracker(ABC):
    """Backend that records runs: params, metrics, tags and artifacts.

    Parameters are immutable within a run: logging an existing key with a different value
    raises `TrackingError`. Metrics keep their full history (``step`` optional).
    """

    @abstractmethod
    def create_run(
        self,
        experiment: str,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        """Create a run in ``running`` state and return its id."""

    @abstractmethod
    def end_run(self, run_id: str, status: RunStatus = "finished") -> None:
        """Mark a run as ended."""

    @abstractmethod
    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        """Log parameters (nested mappings are flattened to dotted keys)."""

    @abstractmethod
    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metric values."""

    @abstractmethod
    def set_tags(self, run_id: str, tags: dict[str, str]) -> None:
        """Set (or overwrite) string tags."""

    @abstractmethod
    def log_artifact(self, run_id: str, local_path: str | Path, artifact_path: str | None = None) -> str:
        """Copy a file or directory into the run's artifacts. Returns the stored relative path."""

    @abstractmethod
    def download_artifact(self, run_id: str, artifact_path: str, dst: str | Path | None = None) -> Path:
        """Return a local path to an artifact (a copy in ``dst`` if given)."""

    @abstractmethod
    def list_artifacts(self, run_id: str) -> list[str]:
        """Relative paths of every artifact file of a run."""

    @abstractmethod
    def get_run(self, run_id: str) -> RunInfo:
        """Return a run. Raises `TrackingError` if unknown."""

    @abstractmethod
    def search_runs(
        self,
        experiment: str | None = None,
        status: RunStatus | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RunInfo]:
        """Runs matching every given filter, most recent first."""

    @abstractmethod
    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        """Every logged value of a metric, in logging order."""
