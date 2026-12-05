"""MLflow tracker (extra ``caketool[mlflow]``): ``tracking.backend: mlflow``.

``uri`` is an MLflow tracking URI (``http://host:5000``, ``sqlite:///mlflow.db``,
``databricks``). A plain path such as the default ``.caketool`` becomes a local SQLite
store ``<path>/mlflow.db`` with artifacts in ``<path>/mlartifacts``.

Mapping: experiment → MLflow experiment, run → run (``mlflow.parentRunId`` for nesting),
params → params (non-string values stored as JSON and decoded on read), metrics →
metrics, tags → tags, artifacts → run artifacts. Parameters stay immutable, as with the
local tracker.
"""

import json
import math
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caketool.core.deps import check_dependencies
from caketool.core.errors import TrackingError

from .base import MetricPoint, RunInfo, RunStatus, Tracker, check_metric_value, flatten
from .local import _safe_relpath

PARENT_TAG = "mlflow.parentRunId"
_STATUS_IN = {
    "RUNNING": "running",
    "SCHEDULED": "running",
    "FINISHED": "finished",
    "FAILED": "failed",
    "KILLED": "killed",
}
_BATCH = 100


def resolve_uri(uri: str | Path) -> tuple[str, str | None]:
    """MLflow tracking URI and, for local paths, the artifact root to use."""
    text = str(uri)
    if "://" in text or text in ("databricks",) or text.startswith("databricks"):
        return text, None
    root = Path(text).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{root / 'mlflow.db'}", (root / "mlartifacts").as_uri()


def _encode(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _decode(value: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _metric(value: float | None) -> float:
    """MLflow stores NaN as None in some stores and ±inf as ±float max."""
    if value is None:
        return math.nan
    value = float(value)
    if abs(value) >= sys.float_info.max:
        return math.copysign(math.inf, value)
    return value


def _ts(ms: int | None) -> datetime | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


class MLflowTracker(Tracker):
    """Tracker backed by an MLflow tracking server or local store."""

    def __init__(self, uri: str | Path = ".caketool") -> None:
        check_dependencies("mlflow")
        from mlflow.tracking import MlflowClient

        self.uri, self.artifact_root = resolve_uri(uri)
        self.client = MlflowClient(tracking_uri=self.uri)
        self._experiments: dict[str, str] = {}

    def __repr__(self) -> str:
        return f"MLflowTracker(uri={self.uri!r})"

    def _error(self, e: Exception, what: str) -> TrackingError:
        return TrackingError(f"MLflow: {what}: {e}")

    # -- helpers ------------------------------------------------------------------------

    def _experiment_id(self, name: str, create: bool) -> str | None:
        exp = self.client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        if not create:
            return None
        location = f"{self.artifact_root}/{name}" if self.artifact_root else None
        return self.client.create_experiment(name, artifact_location=location)

    def _experiment_name(self, experiment_id: str) -> str:
        if experiment_id not in self._experiments:
            self._experiments[experiment_id] = self.client.get_experiment(experiment_id).name
        return self._experiments[experiment_id]

    def _mlflow_run(self, run_id: str, active: bool = False) -> Any:
        from mlflow.exceptions import MlflowException

        try:
            run = self.client.get_run(run_id)
        except MlflowException as e:
            raise TrackingError(f"Unknown run {run_id!r}") from e
        if active and run.info.status != "RUNNING":
            raise TrackingError(f"Run {run_id!r} is {_STATUS_IN[run.info.status]}; it no longer accepts logging")
        return run

    # -- runs ---------------------------------------------------------------------------

    def create_run(
        self,
        experiment: str,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        if not experiment:
            raise TrackingError("experiment name must not be empty")
        all_tags = {str(k): str(v) for k, v in (tags or {}).items()}
        if parent_run_id:
            self._mlflow_run(parent_run_id)
            all_tags[PARENT_TAG] = parent_run_id
        exp_id = self._experiment_id(experiment, create=True)
        run = self.client.create_run(exp_id, tags=all_tags, run_name=name)
        return run.info.run_id

    def end_run(self, run_id: str, status: RunStatus = "finished") -> None:
        self._mlflow_run(run_id)
        self.client.set_terminated(run_id, status.upper())

    # -- logging ------------------------------------------------------------------------

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        from mlflow.entities import Param

        run = self._mlflow_run(run_id, active=True)
        existing = run.data.params
        new = []
        for key, value in flatten(params).items():
            encoded = _encode(value)
            if key in existing:
                if existing[key] != encoded:
                    raise TrackingError(
                        f"Parameter {key!r} already logged as {_decode(existing[key])!r}; parameters are immutable"
                    )
                continue
            new.append(Param(key, encoded))
        for i in range(0, len(new), _BATCH):
            self.client.log_batch(run_id, params=new[i : i + _BATCH])

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int | None = None) -> None:
        from mlflow.entities import Metric

        values = {k: check_metric_value(k, v) for k, v in metrics.items()}
        self._mlflow_run(run_id, active=True)
        now = int(time.time() * 1000)
        items = [Metric(k, v, now, step or 0) for k, v in values.items()]
        for i in range(0, len(items), _BATCH):
            self.client.log_batch(run_id, metrics=items[i : i + _BATCH])

    def set_tags(self, run_id: str, tags: dict[str, str]) -> None:
        from mlflow.entities import RunTag

        self._mlflow_run(run_id)
        items = [RunTag(str(k), str(v)) for k, v in tags.items()]
        for i in range(0, len(items), _BATCH):
            self.client.log_batch(run_id, tags=items[i : i + _BATCH])

    # -- artifacts ----------------------------------------------------------------------

    def log_artifact(self, run_id: str, local_path: str | Path, artifact_path: str | None = None) -> str:
        src = Path(local_path)
        if not src.exists():
            raise TrackingError(f"Artifact source not found: {src}")
        self._mlflow_run(run_id, active=True)
        rel = _safe_relpath(artifact_path) if artifact_path else src.name
        parent = str(Path(rel).parent.as_posix()) if Path(rel).parent != Path(".") else None
        if src.is_dir():
            self.client.log_artifacts(run_id, str(src), artifact_path=rel)
        elif Path(rel).name == src.name:
            self.client.log_artifact(run_id, str(src), artifact_path=parent)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                renamed = Path(tmp) / Path(rel).name
                shutil.copy2(src, renamed)
                self.client.log_artifact(run_id, str(renamed), artifact_path=parent)
        return rel

    def download_artifact(self, run_id: str, artifact_path: str, dst: str | Path | None = None) -> Path:
        from mlflow.exceptions import MlflowException

        rel = _safe_relpath(artifact_path)
        self._mlflow_run(run_id)
        if rel not in self.list_artifacts(run_id) and not any(
            a.startswith(rel + "/") for a in self.list_artifacts(run_id)
        ):
            raise TrackingError(f"Run {run_id!r} has no artifact {artifact_path!r}")
        target = Path(dst) if dst is not None else Path(tempfile.mkdtemp(prefix="caketool-mlflow-"))
        target.mkdir(parents=True, exist_ok=True)
        try:
            return Path(self.client.download_artifacts(run_id, rel, str(target)))
        except (MlflowException, OSError) as e:
            raise self._error(e, f"cannot download {artifact_path!r}") from e

    def list_artifacts(self, run_id: str) -> list[str]:
        self._mlflow_run(run_id)
        out: list[str] = []
        stack: list[str | None] = [None]
        while stack:
            for item in self.client.list_artifacts(run_id, stack.pop()):
                (stack.append(item.path) if item.is_dir else out.append(item.path))
        return sorted(out)

    # -- queries ------------------------------------------------------------------------

    def _info(self, run: Any) -> RunInfo:
        tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
        return RunInfo(
            run_id=run.info.run_id,
            experiment=self._experiment_name(run.info.experiment_id),
            name=run.info.run_name,
            status=_STATUS_IN.get(run.info.status, "running"),  # type: ignore[arg-type]
            start_time=_ts(run.info.start_time) or datetime.now(timezone.utc),
            end_time=_ts(run.info.end_time),
            parent_run_id=run.data.tags.get(PARENT_TAG),
            params={k: _decode(v) for k, v in run.data.params.items()},
            metrics={k: _metric(v) for k, v in run.data.metrics.items()},
            tags=tags,
            artifact_uri=run.info.artifact_uri,
        )

    def get_run(self, run_id: str) -> RunInfo:
        return self._info(self._mlflow_run(run_id))

    def search_runs(
        self,
        experiment: str | None = None,
        status: RunStatus | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RunInfo]:
        if experiment is not None:
            exp_id = self._experiment_id(experiment, create=False)
            if exp_id is None:
                return []
            exp_ids = [exp_id]
        else:
            exp_ids = [e.experiment_id for e in self.client.search_experiments()]
        filters = []
        if status is not None:
            filters.append(f"attributes.status = '{status.upper()}'")
        if parent_run_id is not None:
            filters.append(f"tags.`{PARENT_TAG}` = '{parent_run_id}'")
        for key, value in (tags or {}).items():
            filters.append(f"tags.`{key}` = '{str(value)}'")
        runs = self.client.search_runs(
            exp_ids,
            filter_string=" and ".join(filters),
            max_results=limit or 50_000,
            order_by=["attributes.start_time DESC"],
        )
        return [self._info(r) for r in runs]

    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        self._mlflow_run(run_id)
        history = sorted(self.client.get_metric_history(run_id, key), key=lambda m: m.timestamp)
        return [MetricPoint(step=m.step, value=_metric(m.value), timestamp=_ts(m.timestamp)) for m in history]  # type: ignore[arg-type]
