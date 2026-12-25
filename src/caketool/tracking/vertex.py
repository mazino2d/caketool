"""Vertex AI Experiments tracker (extra ``caketool[vertex]``): ``tracking.backend: vertex``.

``uri`` is ``vertex://<project>/<location>/<bucket>[/<prefix>]``: runs live in Vertex AI
Experiments in that project and location, artifacts in ``gs://<bucket>/<prefix>``. Every
part is explicit, so nothing falls back to the default project of the credentials.

Mapping: experiment → Vertex Experiment (created on first use, never with a TensorBoard);
run → ExperimentRun named by a random hex id, so a caketool run id is
``<experiment>-<hex>``; params → run params (numbers as numbers, other values JSON-encoded,
decoded on read); metrics → run summary metrics (latest value per key); run name, tags,
parent run, start/end time and status → params under ``caketool:``; status → Vertex state
too; artifacts → ``gs://<bucket>/<prefix>/<experiment>/<run_id>/artifacts/``.

Metric history: Vertex keeps a time series only in a Vertex TensorBoard, which is billed,
so the tracker keeps every logged value in memory and writes it to ``metrics.jsonl`` next
to the artifacts when the run ends. A run that never ends has only its summary metrics.

Experiment names must be lowercase letters, digits and hyphens (Vertex resource ids), at
most 95 characters. Parameters stay immutable, as with the local tracker.
"""

import contextlib
import functools
import json
import math
import re
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from caketool.core.deps import check_dependencies
from caketool.core.errors import TrackingError

from .base import MetricPoint, RunInfo, RunStatus, Tracker, check_metric_value, flatten
from .local import _safe_relpath

PREFIX = "caketool:"
NAME, EXPERIMENT, PARENT, STATUS = (PREFIX + k for k in ("name", "experiment", "parent_run_id", "status"))
START, END, TAG = PREFIX + "start_time", PREFIX + "end_time", PREFIX + "tag:"
_EXPERIMENT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,94}$")
_RUN_RE = re.compile(r"^(?P<experiment>[a-z0-9][a-z0-9-]{0,94})-(?P<name>[0-9a-f]{32})$")
_STATE_OUT = {"running": "RUNNING", "finished": "COMPLETE", "failed": "FAILED", "killed": "CANCELLED"}
_STATE_IN = {"NEW": "running", "RUNNING": "running", "COMPLETE": "finished", "FAILED": "failed", "CANCELLED": "killed"}


def parse_uri(uri: str | Path) -> tuple[str, str, str, str]:
    """``(project, location, bucket, prefix)`` from ``vertex://project/location/bucket[/prefix]``."""
    text = str(uri)
    parts = text[len("vertex://") :].strip("/").split("/") if text.startswith("vertex://") else []
    if len(parts) < 3 or not all(parts[:3]):
        raise TrackingError(
            f"Vertex tracking uri must be vertex://<project>/<location>/<bucket>[/<prefix>], got {text!r}"
        )
    return parts[0], parts[1], parts[2], "/".join(p for p in parts[3:] if p)


def _encode(value: Any) -> Any:
    if isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def _decode(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)  # Vertex stores every number as a double
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _metric_out(value: float) -> float | str:
    return value if math.isfinite(value) else ("nan" if math.isnan(value) else ("inf" if value > 0 else "-inf"))


def _metric_in(value: Any) -> float:
    return float(value)  # also parses "nan", "inf" and "-inf"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _created(run: Any) -> datetime:
    """When Vertex created the run (for runs without caketool's start time)."""
    created = getattr(getattr(run, "_metadata_node", None), "create_time", None)
    return created if isinstance(created, datetime) else datetime.now(timezone.utc)


_SDK_LOCK = threading.RLock()


@contextlib.contextmanager
def _sdk_defaults(project: str, location: str) -> Iterator[None]:
    """Point the Vertex SDK's process-wide defaults at ``project``/``location`` for a call.

    Some SDK calls ignore the resource's own location: ``ExperimentRun.log_params`` updates
    its context through a client built for the default location (us-central1), which then
    reports "Metadata Store default not found". Without a default project the SDK would also
    fall back to the credentials' project. The previous defaults are restored afterwards.
    """
    from google.cloud.aiplatform import initializer

    config = initializer.global_config
    with _SDK_LOCK:
        saved = config._project, config._location
        config._project, config._location = project, location
        try:
            yield
        finally:
            config._project, config._location = saved


def _scoped(method: Callable) -> Callable:
    @functools.wraps(method)
    def wrapper(self: "VertexTracker", *args: Any, **kwargs: Any) -> Any:
        with _sdk_defaults(self.project, self.location):
            return method(self, *args, **kwargs)

    return wrapper


class VertexTracker(Tracker):
    """Tracker logging to Vertex AI Experiments, with artifacts in Cloud Storage."""

    def __init__(self, uri: str | Path) -> None:
        check_dependencies("google.cloud.aiplatform", "google.cloud.storage")
        self.project, self.location, self.bucket, self.prefix = parse_uri(uri)
        self._runs: dict[str, Any] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._storage: Any = None

    def __repr__(self) -> str:
        return f"VertexTracker(project={self.project!r}, location={self.location!r}, bucket={self.bucket!r})"

    # -- helpers ------------------------------------------------------------------------

    @property
    def _where(self) -> dict[str, str]:
        return {"project": self.project, "location": self.location}

    def _check_experiment(self, name: str) -> None:
        if not _EXPERIMENT_RE.match(name or ""):
            raise TrackingError(
                f"Vertex experiment names are lowercase letters, digits and hyphens (at most 95), got {name!r}"
            )

    def _experiment(self, name: str, create: bool) -> Any:
        from google.cloud.aiplatform.metadata.experiment_resources import Experiment

        self._check_experiment(name)
        if create:
            return Experiment.get_or_create(name, **self._where)
        return Experiment.get(name, **self._where)

    def _vertex_run(self, run_id: str) -> Any:
        from google.api_core import exceptions
        from google.cloud.aiplatform.metadata.experiment_run_resource import ExperimentRun

        if run_id in self._runs:
            return self._runs[run_id]
        match = _RUN_RE.match(run_id)
        if not match:
            raise TrackingError(f"Unknown run {run_id!r}")
        try:
            return ExperimentRun(match["name"], match["experiment"], **self._where)
        except (exceptions.NotFound, ValueError) as e:
            raise TrackingError(f"Unknown run {run_id!r}") from e

    def _status(self, run: Any, params: dict[str, Any] | None = None) -> RunStatus:
        params = run.get_params() if params is None else params
        if params.get(STATUS) in _STATE_OUT:
            return params[STATUS]
        state = run.get_state()  # an enum, or its name for runs read through ExperimentRun.list
        return _STATE_IN.get(getattr(state, "name", state), "running")  # type: ignore[return-value]

    def _active(self, run_id: str) -> Any:
        run = self._vertex_run(run_id)
        if run_id not in self._runs:
            status = self._status(run)
            if status != "running":
                raise TrackingError(f"Run {run_id!r} is {status}; it no longer accepts logging")
        return run

    def _gcs(self) -> Any:
        if self._storage is None:
            from google.cloud import storage

            self._storage = storage.Client(project=self.project).bucket(self.bucket)
        return self._storage

    def _root(self, run_id: str) -> str:
        experiment = _RUN_RE.match(run_id)["experiment"]  # type: ignore[index]
        return "/".join(p for p in (self.prefix, experiment, run_id) if p)

    def _artifact_prefix(self, run_id: str) -> str:
        return f"{self._root(run_id)}/artifacts/"

    # -- runs ---------------------------------------------------------------------------

    @_scoped
    def create_run(
        self,
        experiment: str,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        from google.cloud.aiplatform.metadata.experiment_run_resource import ExperimentRun

        if not experiment:
            raise TrackingError("experiment name must not be empty")
        self._check_experiment(experiment)
        if parent_run_id:
            self._vertex_run(parent_run_id)
        exp = self._experiment(experiment, create=True)
        # no tensorboard: the run gets one only if the experiment has a backing TensorBoard,
        # which this tracker never assigns
        run = ExperimentRun.create(uuid.uuid4().hex, experiment=exp, **self._where)
        run_id = run.resource_id  # "<experiment>-<hex>"
        params: dict[str, Any] = {EXPERIMENT: experiment, START: _now(), STATUS: "running"}
        if name:
            params[NAME] = name
        if parent_run_id:
            params[PARENT] = parent_run_id
        params.update({TAG + str(k): str(v) for k, v in (tags or {}).items()})
        try:
            run.log_params(params)
        except Exception:
            run.delete()  # no half-made run without caketool's fields
            raise
        self._runs[run_id] = run
        self._history[run_id] = []
        return run_id

    @_scoped
    def end_run(self, run_id: str, status: RunStatus = "finished") -> None:
        from google.cloud.aiplatform_v1.types.execution import Execution

        run = self._vertex_run(run_id)
        history = self._history.pop(run_id, None)
        if history:
            body = "".join(json.dumps(h) + "\n" for h in history)
            self._gcs().blob(f"{self._root(run_id)}/metrics.jsonl").upload_from_string(
                body, content_type="application/x-ndjson"
            )
        run.log_params({STATUS: status, END: _now()})
        run.end_run(state=getattr(Execution.State, _STATE_OUT[status]))
        self._runs.pop(run_id, None)

    # -- logging ------------------------------------------------------------------------

    @_scoped
    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        run = self._active(run_id)
        existing = run.get_params()
        new = {}
        for key, value in flatten(params).items():
            if key.startswith(PREFIX):
                raise TrackingError(f"Parameter names starting with {PREFIX!r} are reserved, got {key!r}")
            encoded = _encode(value)
            if key in existing:
                if _decode(existing[key]) != _decode(encoded):
                    raise TrackingError(
                        f"Parameter {key!r} already logged as {_decode(existing[key])!r}; parameters are immutable"
                    )
                continue
            new[key] = encoded
        if new:
            run.log_params(new)

    @_scoped
    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int | None = None) -> None:
        values = {k: check_metric_value(k, v) for k, v in metrics.items()}
        run = self._active(run_id)
        run.log_metrics({k: _metric_out(v) for k, v in values.items()})
        ts = _now()
        self._history.setdefault(run_id, []).extend(
            {"key": k, "value": _metric_out(v), "step": step, "timestamp": ts} for k, v in values.items()
        )

    @_scoped
    def set_tags(self, run_id: str, tags: dict[str, str]) -> None:
        run = self._vertex_run(run_id)
        if tags:
            run.log_params({TAG + str(k): str(v) for k, v in tags.items()})

    # -- artifacts ----------------------------------------------------------------------

    @_scoped
    def log_artifact(self, run_id: str, local_path: str | Path, artifact_path: str | None = None) -> str:
        src = Path(local_path)
        if not src.exists():
            raise TrackingError(f"Artifact source not found: {src}")
        self._active(run_id)
        rel = _safe_relpath(artifact_path) if artifact_path else src.name
        prefix = self._artifact_prefix(run_id)
        files = (
            [(p, f"{rel}/{p.relative_to(src).as_posix()}") for p in src.rglob("*") if p.is_file()]
            if src.is_dir()
            else [(src, rel)]
        )
        for path, name in files:
            self._gcs().blob(prefix + name).upload_from_filename(str(path))
        return rel

    @_scoped
    def list_artifacts(self, run_id: str) -> list[str]:
        self._vertex_run(run_id)
        prefix = self._artifact_prefix(run_id)
        return sorted(b.name[len(prefix) :] for b in self._gcs().client.list_blobs(self.bucket, prefix=prefix))

    def download_artifact(self, run_id: str, artifact_path: str, dst: str | Path | None = None) -> Path:
        rel = _safe_relpath(artifact_path)
        names = self.list_artifacts(run_id)
        if rel in names:
            chosen = [(rel, PurePosixPath(rel).name)]
        else:
            chosen = [(n, f"{PurePosixPath(rel).name}/{n[len(rel) + 1 :]}") for n in names if n.startswith(rel + "/")]
        if not chosen:
            raise TrackingError(f"Run {run_id!r} has no artifact {artifact_path!r}")
        root = Path(dst) if dst is not None else Path(tempfile.mkdtemp(prefix="caketool-vertex-"))
        prefix = self._artifact_prefix(run_id)
        for name, local in chosen:
            target = root / local
            target.parent.mkdir(parents=True, exist_ok=True)
            self._gcs().blob(prefix + name).download_to_filename(str(target))
        return root / PurePosixPath(rel).name

    # -- queries ------------------------------------------------------------------------

    def _info(self, run_id: str, run: Any) -> RunInfo:
        raw = run.get_params()
        params = {k: _decode(v) for k, v in raw.items() if not k.startswith(PREFIX)}
        end = raw.get(END)
        return RunInfo(
            run_id=run_id,
            experiment=raw.get(EXPERIMENT) or _RUN_RE.match(run_id)["experiment"],  # type: ignore[index]
            name=raw.get(NAME),
            status=self._status(run, raw),
            start_time=datetime.fromisoformat(raw[START]) if START in raw else _created(run),
            end_time=datetime.fromisoformat(end) if end else None,
            parent_run_id=raw.get(PARENT),
            params=params,
            metrics={k: _metric_in(v) for k, v in run.get_metrics().items()},
            tags={k[len(TAG) :]: str(v) for k, v in raw.items() if k.startswith(TAG)},
            artifact_uri=f"gs://{self.bucket}/{self._artifact_prefix(run_id)}".rstrip("/"),
        )

    @_scoped
    def get_run(self, run_id: str) -> RunInfo:
        return self._info(run_id, self._vertex_run(run_id))

    @_scoped
    def search_runs(
        self,
        experiment: str | None = None,
        status: RunStatus | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RunInfo]:
        from google.cloud.aiplatform.metadata.experiment_resources import Experiment
        from google.cloud.aiplatform.metadata.experiment_run_resource import ExperimentRun

        if experiment is not None:
            exp = self._experiment(experiment, create=False)
            experiments = [exp] if exp is not None else []
        else:
            experiments = Experiment.list(**self._where)
        runs: list[RunInfo] = []
        for exp in experiments:
            for run in ExperimentRun.list(experiment=exp, **self._where):
                run_id = run.resource_id
                if not _RUN_RE.match(run_id):
                    continue  # not made by caketool
                info = self._info(run_id, run)
                if status is not None and info.status != status:
                    continue
                if parent_run_id is not None and info.parent_run_id != parent_run_id:
                    continue
                if any(info.tags.get(k) != str(v) for k, v in (tags or {}).items()):
                    continue
                runs.append(info)
        runs.sort(key=lambda r: r.start_time, reverse=True)
        return runs[:limit] if limit else runs

    @_scoped
    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        run = self._vertex_run(run_id)
        if run_id in self._history:
            history = self._history[run_id]
        else:
            blob = self._gcs().blob(f"{self._root(run_id)}/metrics.jsonl")
            if blob.exists():
                history = [json.loads(line) for line in blob.download_as_text().splitlines() if line]
            else:  # never ended: only the summary is known
                metrics = run.get_metrics()
                if key not in metrics:
                    return []
                info = self._info(run_id, run)
                return [MetricPoint(step=None, value=_metric_in(metrics[key]), timestamp=info.start_time)]
        return [
            MetricPoint(step=h["step"], value=_metric_in(h["value"]), timestamp=datetime.fromisoformat(h["timestamp"]))
            for h in history
            if h["key"] == key
        ]
