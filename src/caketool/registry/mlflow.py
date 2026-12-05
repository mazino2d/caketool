"""MLflow Model Registry backend (extra ``caketool[mlflow]``): ``registry.backend: mlflow``.

``uri`` is resolved as for `MLflowTracker` (a plain path becomes a local SQLite store).

Each version is backed by a registration run in experiment ``caketool-registry/<name>``
holding the bundle (``bundle/model``, ``bundle/schema.json``, ``bundle/reference.json``,
``bundle/version.json``, ...), and an MLflow model version whose source is that bundle.
Aliases are MLflow aliases; their history is kept in the registered model's
``caketool.alias_history`` tag (last 200 events). `version_path` downloads the bundle
into a local cache, so `ModelBundle` and `Predictor` work unchanged.
"""

import hashlib
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caketool.core.deps import check_dependencies
from caketool.core.errors import RegistryError

from .base import ModelRegistry, ModelVersion, check_alias, check_name

HISTORY_TAG = "caketool.alias_history"
_HISTORY_MAX = 200
_PREFIX = "caketool-registry/"


class MLflowRegistry(ModelRegistry):
    """Model registry on an MLflow tracking server or local store."""

    def __init__(self, uri: str | Path = ".caketool", cache_dir: str | Path | None = None) -> None:
        check_dependencies("mlflow")
        from mlflow.tracking import MlflowClient

        from caketool.tracking.mlflow import resolve_uri

        self.uri, self.artifact_root = resolve_uri(uri)
        self.client = MlflowClient(tracking_uri=self.uri, registry_uri=self.uri)
        digest = hashlib.sha256(self.uri.encode()).hexdigest()[:12]
        self.cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "caketool-mlflow" / digest

    def __repr__(self) -> str:
        return f"MLflowRegistry(uri={self.uri!r})"

    # -- helpers ------------------------------------------------------------------------

    def _exception(self) -> type[Exception]:
        from mlflow.exceptions import MlflowException

        return MlflowException

    def _experiment_id(self, name: str) -> str:
        exp_name = _PREFIX + name
        exp = self.client.get_experiment_by_name(exp_name)
        if exp is not None:
            return exp.experiment_id
        location = f"{self.artifact_root}/{exp_name}" if self.artifact_root else None
        return self.client.create_experiment(exp_name, artifact_location=location)

    def _mlflow_version(self, name: str, version: int) -> Any:
        try:
            return self.client.get_model_version(name, str(version))
        except self._exception() as e:
            raise RegistryError(f"Model {name!r} has no version {version}") from e

    def _record(self, mv: Any) -> ModelVersion:
        path = self.version_path(mv.name, int(mv.version))
        record = ModelVersion.model_validate_json((path / "version.json").read_text(encoding="utf-8"))
        record.aliases = sorted(getattr(mv, "aliases", []) or [])
        record.path = str(path.resolve())
        return record

    def _versions(self, name: str) -> list[Any]:
        try:
            found = self.client.search_model_versions(f"name = '{name}'")
        except self._exception():
            return []
        return sorted(found, key=lambda v: int(v.version))

    def _history(self, name: str) -> list[dict[str, Any]]:
        try:
            model = self.client.get_registered_model(name)
        except self._exception() as e:
            raise RegistryError(f"Unknown model {name!r}") from e
        return json.loads(model.tags.get(HISTORY_TAG, "[]"))

    def _append_history(self, name: str, alias: str, version: int | None, action: str) -> None:
        events = self._history(name)
        events.append({"alias": alias, "version": version, "action": action, "timestamp": time.time()})
        self.client.set_registered_model_tag(name, HISTORY_TAG, json.dumps(events[-_HISTORY_MAX:]))

    # -- versions -----------------------------------------------------------------------

    def create_version(
        self,
        name: str,
        model_dir: str | Path,
        *,
        run_id: str | None = None,
        experiment: str | None = None,
        task: str | None = None,
        metrics: dict[str, float] | None = None,
        primary_metric: str | None = None,
        greater_is_better: bool = True,
        tags: dict[str, str] | None = None,
        description: str | None = None,
        extra_files: dict[str, str | Path] | None = None,
    ) -> ModelVersion:
        check_name(name)
        src = Path(model_dir)
        if not (src / "model.joblib").exists():
            raise RegistryError(f"{src} is not a saved model directory (no model.joblib)")
        for target, path in (extra_files or {}).items():
            if not Path(path).exists():
                raise RegistryError(f"Extra file for {target!r} not found: {path}")
            if Path(target).is_absolute() or ".." in Path(target).parts or target in ("model", "version.json"):
                raise RegistryError(f"Invalid extra file name {target!r}")
        try:
            self.client.get_registered_model(name)
        except self._exception():
            self.client.create_registered_model(name)
        reg_run = self.client.create_run(
            self._experiment_id(name), run_name=f"{name}-registration", tags={"caketool.source_run": run_id or ""}
        )
        reg_id = reg_run.info.run_id
        try:
            with tempfile.TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "bundle"
                shutil.copytree(src, bundle / "model")
                for target, path in (extra_files or {}).items():
                    out = bundle / target
                    out.parent.mkdir(parents=True, exist_ok=True)
                    (shutil.copytree if Path(path).is_dir() else shutil.copy2)(path, out)
                self.client.log_artifacts(reg_id, str(bundle), artifact_path="bundle")
            source = f"{reg_run.info.artifact_uri}/bundle"
            created = self.client.create_model_version(
                name,
                source,
                run_id=reg_id,
                tags={k: str(v) for k, v in (tags or {}).items()},
                description=description,
            )
            version = int(created.version)
            mv = ModelVersion(
                name=name,
                version=version,
                created_at=datetime.now(timezone.utc),
                run_id=run_id,
                experiment=experiment,
                task=task,
                metrics=dict(metrics or {}),
                primary_metric=primary_metric,
                greater_is_better=greater_is_better,
                tags={k: str(v) for k, v in (tags or {}).items()},
                description=description,
            )
            with tempfile.TemporaryDirectory() as tmp:
                record = Path(tmp) / "version.json"
                record.write_text(mv.model_dump_json(exclude={"aliases", "path"}), encoding="utf-8")
                self.client.log_artifact(reg_id, str(record), artifact_path="bundle")
            if primary_metric and primary_metric in mv.metrics:
                self.client.set_model_version_tag(name, str(version), primary_metric, str(mv.metrics[primary_metric]))
            self.client.set_terminated(reg_id, "FINISHED")
        except BaseException:
            self.client.set_terminated(reg_id, "FAILED")
            raise
        mv.path = str(self.version_path(name, version).resolve())
        return mv

    def version_path(self, name: str, version: int) -> Path:
        """Local copy of the version's bundle (downloaded once into the cache)."""
        path = self.cache_dir / name / f"v{version}"
        if (path / "version.json").exists():
            return path
        mv = self._mlflow_version(name, version)
        if not mv.run_id:
            raise RegistryError(f"{name}:{version} was not created by caketool (no registration run)")
        tmp = Path(tempfile.mkdtemp(prefix="caketool-dl-"))
        try:
            downloaded = Path(self.client.download_artifacts(mv.run_id, "bundle", str(tmp)))
            if not (downloaded / "version.json").exists():
                raise RegistryError(f"{name}:{version} was not created by caketool (no version.json)")
            if path.exists():
                shutil.rmtree(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(downloaded), str(path))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return path

    def get_version(self, name: str, version: int) -> ModelVersion:
        return self._record(self._mlflow_version(name, version))

    def latest_version(self, name: str) -> ModelVersion:
        versions = self._versions(name)
        if not versions:
            raise RegistryError(f"Unknown model {name!r}")
        return self._record(versions[-1])

    def list_versions(self, name: str) -> list[ModelVersion]:
        return [self._record(v) for v in self._versions(name)]

    def list_models(self) -> list[str]:
        return sorted(m.name for m in self.client.search_registered_models())

    # -- aliases ------------------------------------------------------------------------

    def get_alias(self, name: str, alias: str) -> ModelVersion:
        try:
            mv = self.client.get_model_version_by_alias(name, alias)
        except self._exception() as e:
            raise RegistryError(f"Model {name!r} has no alias @{alias}") from e
        return self._record(mv)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        check_alias(alias)
        self._mlflow_version(name, version)
        self.client.set_registered_model_alias(name, alias, str(version))
        self._append_history(name, alias, version, "set")

    def delete_alias(self, name: str, alias: str) -> None:
        self.get_alias(name, alias)
        self.client.delete_registered_model_alias(name, alias)
        self._append_history(name, alias, None, "delete")

    def alias_history(self, name: str, alias: str | None = None) -> list[dict[str, Any]]:
        events = [e for e in self._history(name) if alias is None or e["alias"] == alias]
        return [{**e, "timestamp": datetime.fromtimestamp(e["timestamp"], tz=timezone.utc)} for e in events]
