"""Weights & Biases tracker (extra ``caketool[wandb]``): ``tracking.backend: wandb``.

``uri`` names the W&B project: ``"entity/project"`` or ``"project"``. A path such as the
default ``.caketool`` means project ``caketool`` with local W&B files under that path.

Mapping: experiment → run group and config key ``caketool.experiment``; parent run →
config key ``caketool.parent_run_id``; params → run config (immutable); metrics →
``run.log`` (latest values in the summary); tags → config keys ``caketool.tags.<key>``;
artifacts → one W&B artifact (type ``caketool``) per logged file or directory.

Logging works online and offline (``WANDB_MODE=offline``). Reading runs back
(``get_run``, ``search_runs``, artifacts, so also `register_run` and `reproduce_run`)
goes through the W&B public API and needs online mode.
"""

import math
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caketool.core.deps import check_dependencies
from caketool.core.errors import TrackingError

from .base import MetricPoint, RunInfo, RunStatus, Tracker, check_metric_value, flatten
from .local import _safe_relpath

EXPERIMENT_KEY = "caketool.experiment"
PARENT_KEY = "caketool.parent_run_id"
TAG_PREFIX = "caketool.tags."
STATUS_KEY = "caketool.status"
_STATE = {"running": "running", "finished": "finished", "failed": "failed", "crashed": "failed", "killed": "killed"}


def _artifact_name(run_id: str, rel: str) -> str:
    return f"run-{run_id}-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", rel)


def _time(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    return datetime.now(timezone.utc)


class WandbTracker(Tracker):
    """Tracker logging to Weights & Biases."""

    def __init__(self, uri: str | Path = ".caketool", mode: str | None = None) -> None:
        check_dependencies("wandb")
        text = str(uri)
        looks_like_path = text.startswith((".", "/", "~")) or "\\" in text or Path(text).exists()
        self.dir: str | None = None
        if looks_like_path:
            self.entity, self.project = None, "caketool"
            Path(text).expanduser().mkdir(parents=True, exist_ok=True)
            self.dir = str(Path(text).expanduser())
        elif "/" in text:
            self.entity, self.project = text.split("/", 1)
        else:
            self.entity, self.project = None, text
        self.mode = mode
        self._active: dict[str, Any] = {}
        self._ended: set[str] = set()

    def __repr__(self) -> str:
        path = f"{self.entity}/{self.project}" if self.entity else self.project
        return f"WandbTracker(project={path!r})"

    # -- helpers ------------------------------------------------------------------------

    def _run(self, run_id: str) -> Any:
        if run_id in self._active:
            return self._active[run_id]
        if run_id in self._ended:
            raise TrackingError(f"Run {run_id!r} is finished; it no longer accepts logging")
        raise TrackingError(f"Run {run_id!r} is not active in this process; W&B runs accept logging only while open")

    def _api(self) -> Any:
        import wandb

        return wandb.Api()

    def _path(self, run_id: str = "") -> str:
        base = f"{self.entity}/{self.project}" if self.entity else self.project
        return f"{base}/{run_id}" if run_id else base

    def _api_run(self, run_id: str) -> Any:
        try:
            return self._api().run(self._path(run_id))
        except Exception as e:  # noqa: BLE001 - wandb raises several error types
            raise TrackingError(f"Unknown run {run_id!r} (W&B: {e})") from e

    # -- runs ---------------------------------------------------------------------------

    def create_run(
        self,
        experiment: str,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        import wandb

        if not experiment:
            raise TrackingError("experiment name must not be empty")
        if parent_run_id and parent_run_id not in self._active and parent_run_id not in self._ended:
            self._api_run(parent_run_id)
        config: dict[str, Any] = {EXPERIMENT_KEY: experiment}
        if parent_run_id:
            config[PARENT_KEY] = parent_run_id
        config.update({TAG_PREFIX + str(k): str(v) for k, v in (tags or {}).items()})
        run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=name,
            group=experiment,
            config=config,
            dir=self.dir,
            mode=self.mode,
            reinit="create_new",
        )
        self._active[run.id] = run
        return run.id

    def end_run(self, run_id: str, status: RunStatus = "finished") -> None:
        run = self._run(run_id)
        run.summary[STATUS_KEY] = status
        run.finish(exit_code=0 if status == "finished" else 1)
        del self._active[run_id]
        self._ended.add(run_id)

    # -- logging ------------------------------------------------------------------------

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        run = self._run(run_id)
        new = {}
        for key, value in flatten(params).items():
            if key in run.config:
                if run.config[key] != value:
                    raise TrackingError(
                        f"Parameter {key!r} already logged as {run.config[key]!r}; parameters are immutable"
                    )
                continue
            new[key] = value
        if new:
            run.config.update(new)

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int | None = None) -> None:
        values = {k: check_metric_value(k, v) for k, v in metrics.items()}
        run = self._run(run_id)
        if step is None:
            run.log(values)
        else:
            run.log(values, step=step)

    def set_tags(self, run_id: str, tags: dict[str, str]) -> None:
        run = self._run(run_id)
        run.config.update({TAG_PREFIX + str(k): str(v) for k, v in tags.items()}, allow_val_change=True)

    # -- artifacts ----------------------------------------------------------------------

    def log_artifact(self, run_id: str, local_path: str | Path, artifact_path: str | None = None) -> str:
        import wandb

        src = Path(local_path)
        if not src.exists():
            raise TrackingError(f"Artifact source not found: {src}")
        run = self._run(run_id)
        rel = _safe_relpath(artifact_path) if artifact_path else src.name
        artifact = wandb.Artifact(_artifact_name(run_id, rel), type="caketool", metadata={"path": rel})
        if src.is_dir():
            artifact.add_dir(str(src), name=rel)
        else:
            artifact.add_file(str(src), name=rel)
        run.log_artifact(artifact)
        return rel

    def _artifacts(self, run_id: str) -> list[Any]:
        return [a for a in self._api_run(run_id).logged_artifacts() if a.type == "caketool"]

    def list_artifacts(self, run_id: str) -> list[str]:
        return sorted({f.name for a in self._artifacts(run_id) for f in a.files()})

    def download_artifact(self, run_id: str, artifact_path: str, dst: str | Path | None = None) -> Path:
        rel = _safe_relpath(artifact_path)
        for artifact in self._artifacts(run_id):
            names = [f.name for f in artifact.files()]
            if rel in names or any(n.startswith(rel + "/") for n in names):
                root = Path(dst) if dst is not None else Path(tempfile.mkdtemp(prefix="caketool-wandb-"))
                with tempfile.TemporaryDirectory() as tmp:
                    artifact.download(root=tmp)
                    found = Path(tmp) / rel
                    target = root / found.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (shutil.copytree if found.is_dir() else shutil.copy2)(found, target)
                return target
        raise TrackingError(f"Run {run_id!r} has no artifact {artifact_path!r}")

    # -- queries ------------------------------------------------------------------------

    def _info(self, run: Any) -> RunInfo:
        config = dict(run.config)
        summary = dict(run.summary)
        params = {
            k: v for k, v in config.items() if not k.startswith(("caketool.", "_")) and k not in (EXPERIMENT_KEY,)
        }
        metrics = {}
        for k, v in summary.items():
            if k.startswith("_") or k == STATUS_KEY or isinstance(v, (bool, str, dict, list)) or v is None:
                continue
            try:
                metrics[k] = float(v)
            except (TypeError, ValueError):
                continue
        state = summary.get(STATUS_KEY) or _STATE.get(getattr(run, "state", "running"), "running")
        return RunInfo(
            run_id=run.id,
            experiment=config.get(EXPERIMENT_KEY) or getattr(run, "group", None) or self.project,
            name=getattr(run, "name", None),
            status=state,
            start_time=_time(getattr(run, "created_at", None)),
            end_time=None,
            parent_run_id=config.get(PARENT_KEY),
            params=params,
            metrics=metrics,
            tags={k[len(TAG_PREFIX) :]: str(v) for k, v in config.items() if k.startswith(TAG_PREFIX)},
            artifact_uri=getattr(run, "url", None),
        )

    def get_run(self, run_id: str) -> RunInfo:
        return self._info(self._api_run(run_id))

    def search_runs(
        self,
        experiment: str | None = None,
        status: RunStatus | None = None,
        tags: dict[str, str] | None = None,
        parent_run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RunInfo]:
        filters: dict[str, Any] = {}
        if experiment is not None:
            filters[f"config.{EXPERIMENT_KEY}"] = experiment
        if parent_run_id is not None:
            filters[f"config.{PARENT_KEY}"] = parent_run_id
        for key, value in (tags or {}).items():
            filters[f"config.{TAG_PREFIX}{key}"] = str(value)
        try:
            runs = self._api().runs(self._path(), filters=filters or None, order="-created_at")
        except Exception as e:  # noqa: BLE001
            raise TrackingError(f"W&B search failed: {e}") from e
        out = []
        for run in runs:
            info = self._info(run)
            if status is not None and info.status != status:
                continue
            out.append(info)
            if limit is not None and len(out) >= limit:
                break
        return out

    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        run = self._api_run(run_id)
        points = []
        for row in run.scan_history(keys=[key, "_step", "_timestamp"]):
            value = row.get(key)
            if value is None:
                continue
            ts = row.get("_timestamp")
            points.append(
                MetricPoint(
                    step=row.get("_step"),
                    value=float(value) if not isinstance(value, str) else math.nan,
                    timestamp=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc),
                )
            )
        return points
